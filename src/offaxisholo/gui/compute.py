"""Where the GUI's computations run (design ``docs/gui/DESIGN.md`` §5.4, GUI-E2, L14).

The panels never call the core directly; they hand requests to a :class:`ComputeBackend`.

- :class:`LocalCompute` calls ``offaxisholo.realtime`` in the calling thread — the GUI calls it
  from its single compute worker (``nfqt.jobs.LatestOnly`` / ``Job``), which therefore owns the
  backend state (design §5.2). Used when the GUI is started on its own (decision 2026-12-02: a
  standalone GUI computes on the PC that starts it).
- :class:`RemoteCompute` (L14) sends the same requests to the DHM service.

No Qt here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

__all__ = ["ComputeBackend", "LocalCompute"]


class ComputeBackend(Protocol):
    """Requests the GUI can make."""

    location: str  #: "local" or "remote"

    def demod(self, hologram: np.ndarray, background: Any, config: Any, *,
              z_m: float | None = None, propagation_index: float | None = None,
              filter_mask: np.ndarray | None = None) -> Any: ...

    def unwrap(self, phase: np.ndarray, method: str) -> np.ndarray: ...

    def calibrate_order(self, frames: Sequence[np.ndarray], dc_radius: float) -> Any: ...


class LocalCompute:
    """Computations with the local ``offaxisholo`` core (CPU or GPU per ``config.backend``)."""

    location = "local"

    def __init__(self):
        self._session = None
        self._session_key = None

    def repropagate(self, key, hologram, background, config, z_m, propagation_index=None):
        """Phase and intensity at ``z_m`` from the cached compensated field (z slider, L3).

        ``key`` identifies frame, background and configuration; for the same key the kernel
        session is kept and only the propagation runs again (``ReconstructionSession.result``).
        Returns a ``ReconstructionResult``.
        """
        from ..realtime import ReconstructionSession

        if self._session is None or self._session_key != key:
            session = ReconstructionSession(config, metrics=False)
            session.set_background([np.asarray(b) for b in background])
            session.push(np.asarray(hologram))
            self._session, self._session_key = session, key
        return self._session.result(z=z_m, propagation_index=propagation_index)

    def demod(self, hologram, background, config, *, z_m=None, propagation_index=None,
              filter_mask=None):
        """All demodulation stages of one hologram (``realtime.preview.demod_preview``, K23)."""
        from ..realtime.preview import demod_preview

        return demod_preview(hologram, background, config, z=z_m,
                             propagation_index=propagation_index, filter_mask=filter_mask)

    def spectrum(self, hologram):
        """Centred ``log10 |FFT|`` of a raw hologram for display (live view without background).

        Same formula as ``DemodPreview.log_spectrum`` (without the edge window).
        """
        image = np.asarray(hologram, dtype=float)
        return np.fft.fftshift(np.log10(np.abs(np.fft.fft2(image)) + 1e-12))

    def unwrap(self, phase, method="fast2d"):
        """Spatial unwrapping (``realtime.unwrapping.unwrap``); ``"none"`` returns the input."""
        from ..realtime.unwrapping import unwrap

        if method == "none":
            return np.asarray(phase)
        return np.asarray(unwrap(np.asarray(phase), method))

    def calibrate_order(self, frames, dc_radius):
        """``realtime.calibration.calibrate_order`` → ``OrderCalibration``."""
        from ..realtime.calibration import calibrate_order

        return calibrate_order([np.asarray(f) for f in frames], dc_radius)

    def reconstruct(self, frames, background, config, *, outputs=("phase", "intensity_rel"),
                    z_m=None, progress=None, cancel=None):
        """``realtime.reconstruct_frames`` → ``ReconstructionResult`` (averaging over N frames)."""
        from ..realtime import reconstruct_frames

        kwargs = {"outputs": tuple(outputs)}
        if z_m is not None:
            kwargs["z"] = z_m
        if progress is not None:
            kwargs["progress"] = progress
        if cancel is not None:
            kwargs["cancel"] = cancel
        return reconstruct_frames([np.asarray(f) for f in frames],
                                  [np.asarray(b) for b in background], config, **kwargs)

    def radial_psd(self, values, pixel_um, *, n_bins=32):
        """Radial PSD of a map (``analysis.spectral.radial_psd``, P15): (frequency 1/µm, PSD)."""
        from ..analysis.spectral import radial_psd

        return radial_psd(np.asarray(values, dtype=float), pixel_um, n_bins=n_bins)

    def averaged_with_stability(self, frames, background, config, *, z_m=None, progress=None,
                                cancel=None):
        """Averaged reconstruction of a stack with the stability map (K24)."""
        return self.reconstruct(frames, background, config,
                                outputs=("phase", "intensity_rel", "stability"), z_m=z_m,
                                progress=progress, cancel=cancel)

    def frame_fields(self, frames, background, config, *, z_m=None, progress=None, cancel=None):
        """Complex field of every frame (one reconstruction per frame) for the probes (K25)."""
        fields = []
        for i, frame in enumerate(frames):
            if cancel is not None and getattr(cancel, "is_set", lambda: False)():
                from ..progress import OperationCancelled

                raise OperationCancelled("cancelled")
            result = self.reconstruct([frame], background, config, outputs=("field",), z_m=z_m)
            fields.append(np.asarray(result.field))
            if progress is not None:
                progress((i + 1) / len(frames), f"frame {i + 1} / {len(frames)}")
        return fields

    def probe_series(self, fields, points_yx, **kwargs):
        """``realtime.probes.probe_series`` (K25)."""
        from ..realtime.probes import probe_series

        return probe_series(fields, points_yx, **kwargs)
