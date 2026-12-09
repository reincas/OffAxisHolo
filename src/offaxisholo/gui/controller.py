"""Controller of the reconstruction views (L2, L11): source + configuration → displayed
result.

The controller holds the current source, frame, background, configuration and display
options. Every change schedules a recomputation that runs in one
``nfqt.jobs.LatestOnly`` worker (the single compute worker of design §5.2): cheap steps
recompute automatically after a short delay (~150 ms, decision G7), and while a
computation runs only the newest request waits.

The computation itself goes through a ``ComputeBackend`` (``LocalCompute`` standalone,
``RemoteCompute`` embedded, L14); the controller never touches arrays beyond picking
frames.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np
from nfqt.jobs import LatestOnly
from PySide6.QtCore import QObject, QTimer, Signal

from .compute import ComputeBackend, LocalCompute
from .display import PreviewDisplay, build_display, build_live_display
from .sources import Frame

__all__ = ["ReconstructionController"]

PHASE_MODES = ("unwrapped", "wrapped", "height")


class ReconstructionController(QObject):
    """State and recomputation of the central views.

    Signals
    -------
    display_ready(object)
        A :class:`~offaxisholo.gui.display.PreviewDisplay` for the current state.
    failed(str)
        Why the current state cannot be shown (missing background, invalid configuration
        …).
    busy(bool)
    config_changed(object)
        The configuration after a change (the editor panels follow it).
    frames_changed(int)
        Number of frames of the new source.
    state_changed()
        Source, background or configuration changed (the readiness checklist follows
        it, L19).
    """

    display_ready = Signal(object)
    failed = Signal(str)
    busy = Signal(bool)
    config_changed = Signal(object)
    frames_changed = Signal(int)
    state_changed = Signal()

    def __init__(
        self,
        compute: ComputeBackend | None = None,
        parent: QObject | None = None,
        *,
        delay_ms: int = 150,
    ):
        super().__init__(parent)
        self.compute = compute or LocalCompute()
        self.source: Any = None
        self.frames: list[Frame] = []
        self.background: list[np.ndarray] | None = None
        self.config: Any = None
        self.frame_index = 0
        self.z_m: float | None = None
        self.phase_mode = "unwrapped"
        self.unwrap_method = "fast2d"
        self.delta_n: float | None = None
        self.filter_mask: np.ndarray | None = None
        self.last_display: PreviewDisplay | None = None
        self.last_preview: Any = None
        self._last_state_key: Any = None
        self.repropagations = 0
        self._keys = itertools.count(1)
        self._wanted = 0
        self._runner = LatestOnly(self, name="offaxisholo-gui-compute")
        self._runner.result.connect(self._on_result)
        self._runner.error.connect(self._on_error)
        self._runner.busy.connect(self.busy)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(int(delay_ms))
        self._timer.timeout.connect(self.recompute_now)

    # -- state -------------------------------------------------------------------------
    def set_source(self, source: Any, *, max_frames: int | None = None) -> None:
        """Use a finite source (reads its frames and its background, if any)."""
        self.source = source
        self.frames = list(source.frames(count=max_frames))
        background = source.background()
        if background:
            self.background = [np.asarray(f.image) for f in background]
        self.frame_index = 0
        self.frames_changed.emit(len(self.frames))
        self.schedule()

    def set_live_frame(self, frame: Frame) -> None:
        """Show a frame from a live source (replaces the frame list by this frame).

        A frame of another size than the previous one is announced through
        ``frames_changed`` (a preset in use then locates the order again).
        """
        previous = self._frame_shape()
        self.frames = [frame]
        self.frame_index = 0
        if previous is not None and previous != self._frame_shape():
            self.frames_changed.emit(1)
        # a steady stream must not keep restarting the delay (it would never fire)
        self.schedule(restart=False)

    def _frame_shape(self) -> tuple[int, ...] | None:
        """Shape of the current hologram, or None without frames."""
        if not self.frames:
            return None
        frame = self.frames[min(self.frame_index, len(self.frames) - 1)]
        return tuple(np.shape(frame.image))

    def _size_problems(self) -> tuple[str, str]:
        """Messages for a configuration and a background that do not fit the size of
        the current hologram (empty strings where they fit)."""
        shape = self._frame_shape()
        if shape is None:
            return "", ""
        config = ""
        if self.config is not None and tuple(shape) != (self.config.demod.size,) * 2:
            config = self.tr(
                "The configuration is for {n} x {n} holograms, this one is {h} x {w}: "
                "choose the preset again or load a matching parameter set."
            ).format(n=self.config.demod.size, h=shape[0], w=shape[1])
        background = ""
        if self.background and tuple(np.shape(self.background[0])) != tuple(shape):
            bh, bw = np.shape(self.background[0])[:2]
            background = self.tr(
                "The background is {bh} x {bw}, the hologram {h} x {w}: open a "
                "background of the same size."
            ).format(bh=bh, bw=bw, h=shape[0], w=shape[1])
        return config, background

    def set_background(self, frames: Sequence[Any] | None) -> None:
        """Background frames (arrays or :class:`Frame`)."""
        self.background = (
            None
            if frames is None
            else [np.asarray(getattr(f, "image", f)) for f in frames]
        )
        self.schedule()

    def set_config(self, config: Any) -> None:
        """A new ``RealtimeConfig`` (validated before it is used)."""
        config.validate()
        self.config = config
        self.config_changed.emit(config)
        self.schedule()

    def update_demod(self, **changes: Any) -> None:
        """Change fields of ``config.demod`` (order, radius, mask, sideband_alpha,
        …)."""
        if self.config is None:
            self.failed.emit(
                self.tr("Choose a DHM preset or load a parameter set first.")
            )
            return
        demod = dataclasses.replace(self.config.demod, **changes)
        try:
            self.set_config(dataclasses.replace(self.config, demod=demod))
        except ValueError as exc:
            self.failed.emit(str(exc))

    def set_frame_index(self, index: int) -> None:
        """Show another frame of the stack."""
        if self.frames:
            self.frame_index = int(np.clip(index, 0, len(self.frames) - 1))
            self.schedule()

    def set_z(self, z_m: float | None) -> None:
        """Propagation distance in metres (None: from the configuration)."""
        self.z_m = z_m
        self.schedule()

    def set_phase_mode(self, mode: str, *, delta_n: float | None = None) -> None:
        """``"unwrapped"`` (default, G4), ``"wrapped"`` or ``"height"`` (needs Δn)."""
        if mode not in PHASE_MODES:
            raise ValueError(f"unknown phase mode {mode!r}")
        self.phase_mode = mode
        if delta_n is not None:
            self.delta_n = delta_n
        self.schedule()

    def set_filter_mask(self, mask: np.ndarray | None) -> None:
        """A drawn sideband filter (K30) or None for the configured circle / Tukey
        filter."""
        self.filter_mask = mask
        self.schedule()

    # -- computation -------------------------------------------------------------------
    def problem(self) -> str:
        """Why nothing can be computed now (empty string: ready)."""
        if not self.frames:
            return self.tr("Open a hologram (Open hologram… or File ▸ Open…).")
        if self.config is None:
            return self.tr(
                "Choose a DHM preset or load a parameter set (Parameters dock)."
            )
        if self.config.demod.order is None:
            return self.tr(
                "Calibrate the first order (Auto-calibrate or drag it on the spectrum)."
            )
        config_size, background_size = self._size_problems()
        if config_size:
            return config_size
        if (
            not self.background
            and getattr(self.compute, "location", "local") != "remote"
        ):
            return self.tr(
                "Open background frames (Open background…); the reconstruction "
                "divides by the background field."
            )
        if background_size and getattr(self.compute, "location", "local") != "remote":
            return background_size
        return ""

    def checklist(self) -> list[tuple[str, bool]]:
        """What a reconstruction needs, in order, with ``True`` where it is present.

        Hologram, background (not needed when the DHM service computes), preset or
        parameter set, first order (L19).
        """
        remote = getattr(self.compute, "location", "local") == "remote"
        config_size, background_size = self._size_problems()
        has_config = self.config is not None and not config_size
        return [
            (self.tr("Hologram"), bool(self.frames)),
            (
                self.tr("Background"),
                (bool(self.background) and not background_size) or remote,
            ),
            (self.tr("Preset or parameter set"), has_config),
            (
                self.tr("First order"),
                has_config and self.config.demod.order is not None,
            ),
        ]

    def schedule(self, *, restart: bool = True) -> None:
        """Recompute after the short delay.

        Parameters
        ----------
        restart : bool
            True (edits): restart the delay, so a burst of changes computes once.
            False (live frames): keep a running delay, so a stream faster than the
            delay still recomputes once per delay with the newest frame.
        """
        self.state_changed.emit()
        if restart or not self._timer.isActive():
            self._timer.start()

    def recompute_now(self) -> None:
        """Submit the current state to the compute worker."""
        self._timer.stop()
        problem = self.problem()
        frame = self.frames[self.frame_index] if self.frames else None
        if problem and frame is not None and "products" in frame.meta:
            # live frame without a local reconstruction setup: show the service's
            # products
            key = next(self._keys)
            self._wanted = key
            self._runner.submit(
                key,
                self._compute_live,
                np.asarray(frame.image),
                dict(frame.meta["products"]),
                self.config,
                self.phase_mode,
                self.unwrap_method,
            )
            return
        if problem:
            self.failed.emit(problem)
            return
        key = next(self._keys)
        self._wanted = key
        state_key = self.state_key()
        reuse = (
            self.last_preview is not None
            and state_key == self._last_state_key
            and self.filter_mask is None
            and hasattr(self.compute, "repropagate")
        )
        args = (
            np.asarray(self.frames[self.frame_index].image),
            list(self.background or []),
            self.config,
            self.z_m,
            self.phase_mode,
            self.unwrap_method,
            self.delta_n,
            self.filter_mask,
            state_key,
            self.last_preview if reuse else None,
        )
        self._runner.submit(key, self._compute, *args)

    def state_key(self) -> tuple:
        """Identity of frame, background and configuration (everything except z and
        display)."""
        frame = self.frames[self.frame_index]
        return (
            id(self.frames),
            self.frame_index,
            frame.index,
            id(self.background),
            self.config.config_hash(),
            id(self.filter_mask),
        )

    def _compute(
        self,
        hologram,
        background,
        config,
        z_m,
        phase_mode,
        unwrap_method,
        delta_n,
        filter_mask,
        state_key,
        cached_preview,
    ):
        if (
            cached_preview is not None
        ):  # only z changed: re-propagate the cached field (L3)
            result = self.compute.repropagate(
                state_key, hologram, background, config, z_m
            )
            preview = dataclasses.replace(
                cached_preview,
                phase=np.asarray(result.phase_rad),
                intensity=np.asarray(result.intensity_rel),
                z=float(z_m if z_m is not None else cached_preview.z),
            )
            self.repropagations += 1
        else:
            preview = self.compute.demod(
                hologram, background, config, z_m=z_m, filter_mask=filter_mask
            )
        unwrapped = None
        if phase_mode in ("unwrapped", "height"):
            unwrapped = self.compute.unwrap(preview.phase, unwrap_method)
        display = build_display(
            preview,
            config,
            unwrapped_phase=unwrapped,
            phase_mode=phase_mode,
            delta_n=delta_n,
        )
        return preview, display, state_key

    def _compute_live(self, hologram, products, config, phase_mode, unwrap_method):
        spectrum = self.compute.spectrum(hologram)
        unwrapped = None
        if phase_mode != "wrapped" and products.get("phase_rad") is not None:
            unwrapped = self.compute.unwrap(products["phase_rad"], unwrap_method)
        display = build_live_display(
            hologram, spectrum, products, config=config, unwrapped_phase=unwrapped
        )
        return None, display, None

    def _on_result(self, key: int, value: Any) -> None:
        if (
            key != self._wanted
        ):  # an older request finished after a newer one was submitted
            return
        self.last_preview, self.last_display, self._last_state_key = value
        self.display_ready.emit(self.last_display)

    def _on_error(self, key: int, message: str) -> None:
        if key == self._wanted:
            self.failed.emit(message)

    def calibrate_order(
        self, dc_radius: float | None = None, max_frames: int = 8
    ) -> Any:
        """Auto-calibrate the first order on the current frames (``calibrate_order``).

        Runs in the calling thread (the panels call it through ``MainWindow.run_job``).
        """
        if not self.frames or self.config is None:
            raise ValueError(self.problem() or "nothing to calibrate")
        radius = dc_radius if dc_radius is not None else self.config.dhm.dc_radius
        if radius is None or not np.isfinite(radius):
            raise ValueError(
                "The DC radius is not set in the parameter set (dhm.dc_radius)."
            )
        return self.compute.calibrate_order(
            [f.image for f in self.frames[:max_frames]], radius
        )

    def shutdown(self) -> None:
        """Stop the compute worker."""
        self._timer.stop()
        self._runner.shutdown()
