"""Where the GUI's computations run (design ``docs/gui/DESIGN.md`` §5.4, GUI-E2, L14).

The panels never call the core directly; they hand requests to a
:class:`ComputeBackend`.

- :class:`LocalCompute` calls ``offaxisholo.realtime`` in the calling thread — the GUI
calls it
  from its single compute worker (``nfqt.jobs.LatestOnly`` / ``Job``), which therefore
  owns the backend state (design §5.2). Used when the GUI is started on its own
  (decision 2026-12-02: a standalone GUI computes on the PC that starts it).
- :class:`RemoteCompute` (L14) sends the same requests to the DHM service.

No Qt here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, Protocol

import numpy as np

__all__ = [
    "ComputeBackend",
    "LocalCompute",
    "RemoteCompute",
    "RemotePreview",
    "RemoteOnlyError",
    "make_compute",
    "COMPUTE_MODES",
]

#: ``local`` (default when started on its own), ``remote`` (DHM service, falls back
#: to nothing locally), ``remote_only`` (every local call raises; embedded in the
#: system GUI, GUI-E2).
COMPUTE_MODES = ("local", "remote", "remote_only")


class RemoteOnlyError(RuntimeError):
    """A local computation was requested although the GUI runs with
    ``compute="remote_only"``."""


class ComputeBackend(Protocol):
    """Requests the GUI can make."""

    location: str  #: "local" or "remote"

    def demod(
        self,
        hologram: np.ndarray,
        background: Any,
        config: Any,
        *,
        z_m: float | None = None,
        propagation_index: float | None = None,
        filter_mask: np.ndarray | None = None,
    ) -> Any: ...

    def unwrap(self, phase: np.ndarray, method: str) -> np.ndarray: ...

    def calibrate_order(
        self, frames: Sequence[np.ndarray], dc_radius: float
    ) -> Any: ...


class LocalCompute:
    """Computations with the local ``offaxisholo`` core (CPU or GPU per
    ``config.backend``)."""

    location = "local"

    def __init__(self):
        self._session = None
        self._session_key = None

    def repropagate(
        self, key, hologram, background, config, z_m, propagation_index=None
    ):
        """Phase and intensity at ``z_m`` from the cached compensated field (z slider,
        L3).

        ``key`` identifies frame, background and configuration; for the same key the
        kernel session is kept and only the propagation runs again
        (``ReconstructionSession.result``). Returns a ``ReconstructionResult``.
        """
        from ..realtime import ReconstructionSession

        if self._session is None or self._session_key != key:
            session = ReconstructionSession(config, metrics=False)
            session.set_background([np.asarray(b) for b in background])
            session.push(np.asarray(hologram))
            self._session, self._session_key = session, key
        return self._session.result(z=z_m, propagation_index=propagation_index)

    def demod(
        self,
        hologram,
        background,
        config,
        *,
        z_m=None,
        propagation_index=None,
        filter_mask=None,
    ):
        """All demodulation stages of one hologram (``realtime.preview.demod_preview``,
        K23)."""
        from ..realtime.preview import demod_preview

        return demod_preview(
            hologram,
            background,
            config,
            z=z_m,
            propagation_index=propagation_index,
            filter_mask=filter_mask,
        )

    def spectrum(self, hologram):
        """Centred ``log10 |FFT|`` of a raw hologram for display (live view without
        background).

        Same formula as ``DemodPreview.log_spectrum`` (without the edge window).
        """
        image = np.asarray(hologram, dtype=float)
        return np.fft.fftshift(np.log10(np.abs(np.fft.fft2(image)) + 1e-12))

    def unwrap(self, phase, method="fast2d"):
        """Spatial unwrapping (``realtime.unwrapping.unwrap``); ``"none"`` returns the
        input."""
        from ..realtime.unwrapping import unwrap

        if method == "none":
            return np.asarray(phase)
        return np.asarray(unwrap(np.asarray(phase), method))

    def calibrate_order(self, frames, dc_radius):
        """``realtime.calibration.calibrate_order`` → ``OrderCalibration``."""
        from ..realtime.calibration import calibrate_order

        return calibrate_order([np.asarray(f) for f in frames], dc_radius)

    def reconstruct(
        self,
        frames,
        background,
        config,
        *,
        outputs=("phase", "intensity_rel"),
        z_m=None,
        progress=None,
        cancel=None,
    ):
        """``realtime.reconstruct_frames`` → ``ReconstructionResult`` (averaging over N
        frames)."""
        from ..realtime import reconstruct_frames

        kwargs = {"outputs": tuple(outputs)}
        if z_m is not None:
            kwargs["z"] = z_m
        if progress is not None:
            kwargs["progress"] = progress
        if cancel is not None:
            kwargs["cancel"] = cancel
        return reconstruct_frames(
            [np.asarray(f) for f in frames],
            [np.asarray(b) for b in background],
            config,
            **kwargs,
        )

    def radial_psd(self, values, pixel_um, *, n_bins=32):
        """Radial PSD of a map (``analysis.spectral.radial_psd``, P15): (frequency 1/µm,
        PSD)."""
        from ..analysis.spectral import radial_psd

        return radial_psd(np.asarray(values, dtype=float), pixel_um, n_bins=n_bins)

    def averaged_with_stability(
        self, frames, background, config, *, z_m=None, progress=None, cancel=None
    ):
        """Averaged reconstruction of a stack with the stability map (K24)."""
        return self.reconstruct(
            frames,
            background,
            config,
            outputs=("phase", "intensity_rel", "stability"),
            z_m=z_m,
            progress=progress,
            cancel=cancel,
        )

    def frame_fields(
        self, frames, background, config, *, z_m=None, progress=None, cancel=None
    ):
        """Complex field of every frame (one reconstruction per frame) for the probes
        (K25)."""
        fields = []
        for i, frame in enumerate(frames):
            if cancel is not None and getattr(cancel, "is_set", lambda: False)():
                from ..progress import OperationCancelled

                raise OperationCancelled("cancelled")
            result = self.reconstruct(
                [frame], background, config, outputs=("field",), z_m=z_m
            )
            fields.append(np.asarray(result.field))
            if progress is not None:
                progress((i + 1) / len(frames), f"frame {i + 1} / {len(frames)}")
        return fields

    def probe_series(self, fields, points_yx, **kwargs):
        """``realtime.probes.probe_series`` (K25)."""
        from ..realtime.probes import probe_series

        return probe_series(fields, points_yx, **kwargs)


class _Forbidden:
    """Every attribute access raises :class:`RemoteOnlyError`
    (``compute="remote_only"``)."""

    location = "none"

    def __getattr__(self, name):
        raise RemoteOnlyError(
            f"local computation '{name}' refused: this GUI runs with "
            f"compute='remote_only' (GUI-E2); computations go to the DHM service"
        )


@dataclass
class RemotePreview:
    """The stages of a remote ``preview.demod`` in the shape of ``DemodPreview`` (no
    field)."""

    hologram: np.ndarray
    log_spectrum: np.ndarray
    mask: np.ndarray
    order_px: tuple
    phase: np.ndarray
    intensity: np.ndarray
    z: float
    propagation_index: float
    field: np.ndarray | None = None
    meta: dict = dc_field(default_factory=dict)


class RemoteCompute:
    """Requests forwarded to the DHM service (``DhmServiceClient.previews``, DL-A12 /
    DL-C4).

    The newest request of each kind wins on the client side (``PreviewSuperseded`` for
    older ones); the GUI's ``LatestOnly`` worker adds the same rule. Background,
    parameter set and the GPU stay on the DHM-PC; only the frames shown (or a source
    reference) are sent.

    Parameters
    ----------
    previews : dhmconnect.client.PreviewClient
        ``client.previews`` of a connected client (observer role is enough, DL-A12).
    source : mapping, optional
        A preview source (``job_source``, ``product_source``, ``live_source``); when
        given it is used instead of sending the frames.
    allow_local : bool
        With False (``remote_only``) nothing falls back to the local core.
    """

    location = "remote"

    def __init__(self, previews: Any, *, source: Any = None, allow_local: bool = False):
        self.previews = previews
        self.source = source
        self.local = LocalCompute() if allow_local else _Forbidden()

    def _src(self, frames):
        return (
            {"source": self.source}
            if self.source is not None
            else {"frames": np.asarray(frames)}
        )

    def demod(
        self,
        hologram,
        background,
        config,
        *,
        z_m=None,
        propagation_index=None,
        filter_mask=None,
    ):
        """``preview.demod`` with the stages the views need."""
        order = None
        if config is not None and config.demod.order is not None:
            fx, fy = config.demod.order
            center = config.demod.size // 2
            order = [int(center + fy), int(center + fx)]
        result, buffers = self.previews.demod(
            **self._src(hologram),
            order_px=order,
            filter_mask=filter_mask,
            z_um=None if z_m is None else z_m * 1e6,
            stages=["log_spectrum", "filter_mask", "phase", "intensity"],
        )
        phase = buffers.get("phase_rad")
        return RemotePreview(
            hologram=np.asarray(hologram),
            log_spectrum=np.asarray(buffers["log_spectrum"]),
            mask=np.asarray(buffers["filter_mask"]),
            order_px=tuple(result["order_px"]),
            phase=np.asarray(phase),
            intensity=np.asarray(
                buffers.get("intensity_rel", np.full_like(phase, np.nan))
            ),
            z=float(result.get("z_um") or 0.0) * 1e-6,
            propagation_index=float(result.get("propagation_index", 1.0)),
            meta={
                "remote": True,
                "config_hash": result.get("config_hash"),
                "parameter_set_id": result.get("parameter_set_id"),
                "pixel_um": result.get("pixel_um"),
                "downsample": result.get("downsample"),
            },
        )

    def repropagate(
        self, key, hologram, background, config, z_m, propagation_index=None
    ):
        """``preview.repropagate`` → object with ``phase_rad`` and ``intensity_rel``."""
        result, buffers = self.previews.repropagate(
            **self._src(hologram), z_um=float(z_m or 0.0) * 1e6
        )
        return _Result(
            np.asarray(buffers["phase_rad"]),
            np.asarray(buffers["intensity_rel"]),
            result,
        )

    def unwrap(self, phase, method="fast2d"):
        """``preview.unwrap`` of a sent phase map."""
        if method == "none":
            return np.asarray(phase)
        _, buffers = self.previews.unwrap(
            phase_rad=np.asarray(phase, dtype=np.float32), method=method
        )
        return np.asarray(buffers["phase_unwrapped_rad"])

    def spectrum(self, hologram):
        """Log spectrum of a live hologram (``preview.demod`` stage
        ``log_spectrum``)."""
        _, buffers = self.previews.demod(**self._src(hologram), stages=["log_spectrum"])
        return np.asarray(buffers["log_spectrum"])

    def averaged_with_stability(
        self, frames, background, config, *, z_m=None, progress=None, cancel=None
    ):
        """``preview.stability`` (the averaged phase stays on the DHM-PC)."""
        result, buffers = self.previews.stability(**self._src(np.stack(frames)))
        stability = np.asarray(buffers["stability"])
        return _Result(
            np.full(stability.shape, np.nan, np.float32),
            None,
            result,
            stability=stability,
        )

    def probe_series(self, fields, points_yx, **kwargs):
        """Probes need frames on the service: use a source; local fields are refused."""
        raise RemoteOnlyError(
            "remote probe series need a service source (job / products); "
            "the GUI does not send reconstructed fields"
        )

    def __getattr__(self, name):
        # calibrate_order, radial_psd, reconstruct, frame_fields … have no remote
        # preview
        return getattr(self.local, name)


class _Result:
    """Minimal result of a remote preview (``phase_rad``, ``intensity_rel``,
    ``stability``)."""

    def __init__(self, phase_rad, intensity_rel, result, stability=None):
        self.phase_rad = phase_rad
        self.intensity_rel = intensity_rel
        self.stability = stability
        self.pixel_um = tuple(result.get("pixel_um") or (1.0, 1.0))
        self.config_hash = result.get("config_hash", "")
        self.meta = dict(result)


def make_compute(
    mode: str = "local", previews: Any = None, *, source: Any = None
) -> Any:
    """Compute backend for a mode of :data:`COMPUTE_MODES`."""
    if mode not in COMPUTE_MODES:
        raise ValueError(f"unknown compute mode {mode!r}; use one of {COMPUTE_MODES}")
    if mode == "local":
        return LocalCompute()
    if previews is None:
        raise ValueError(
            f"compute mode {mode!r} needs a DHM service client (client.previews)"
        )
    return RemoteCompute(previews, source=source, allow_local=(mode == "remote"))
