"""Analysis dock (L12, L13): line profile, radial PSD, averaging + stability map, point
probes.

- Profile: the line of the phase view sampled on the phase / height or the intensity
image, with
  band width (ConfocalStudio ``profile_line``).
- PSD: radial PSD of the phase / height view (P15, ``analysis.spectral.radial_psd``)
with three
  movable limits that cannot cross (ConfocalStudio ``spectrum.SpectrumPlot``).
- Stability: averaged phase of the stack next to the stability map (K24) with a
threshold
  overlay (Albameasure ``FourierAverage`` display).
- Probes: points placed on the phase view; their wrapped / unwrapped phase and amplitude
series
  with circular statistics in a time window (K25; Albameasure
  ``point_stability_panel``); in "live" mode every new local reconstruction appends a
  sample.

Every tab exports through ``nfqt.export.export_bundle`` with ``method`` /
``limitations``. Computations run in background jobs (``run_job``) through the compute
layer; nothing is computed in the GUI thread.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from nfqt.export import export_bundle
from nfqt.image import ImageView, OverlayItem, line_profile
from nfqt.plots import BoundedLines
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

__all__ = ["AnalysisPanel"]


def _run_now(area, operation, *, on_success=None, description=""):
    """Fallback of ``run_job`` for tests: run in the calling thread."""
    result = operation(None, lambda *_a: None)
    if on_success is not None:
        on_success(result)
    return result


class AnalysisPanel(QTabWidget):
    """Tabs for profile, PSD, stability and probes.

    Signals
    -------
    exported(str)
        Folder of a written bundle.
    """

    exported = Signal(str)

    def __init__(
        self,
        controller,
        views,
        *,
        run_job: Callable | None = None,
        operator: Callable[[], str] = lambda: "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.controller = controller
        self.views = views
        self.run_job = run_job or _run_now
        self.operator = operator
        self.addTab(self._build_profile(), self.tr("Profile"))
        self.addTab(self._build_psd(), self.tr("PSD"))
        self.addTab(self._build_stability(), self.tr("Stability"))
        self.addTab(self._build_probes(), self.tr("Probes"))
        views.phase.profile_changed.connect(lambda *_: self.update_profile())
        controller.display_ready.connect(self._on_display)
        self.profile_export.clicked.connect(
            lambda: self._ask_export(self.export_profile)
        )
        self.psd_export.clicked.connect(lambda: self._ask_export(self.export_psd))
        self.stability_export.clicked.connect(
            lambda: self._ask_export(self.export_stability)
        )
        self.probes_export.clicked.connect(lambda: self._ask_export(self.export_probes))

    def _ask_export(self, export: Callable[[str], Path]) -> Path | None:
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        folder = QFileDialog.getExistingDirectory(self, self.tr("Export into"))
        if not folder:
            return None
        try:
            return export(folder)
        except ValueError as exc:
            QMessageBox.information(self, self.tr("Export"), str(exc))
            return None

    # ======================================================================== profile
    # (L13)
    def _build_profile(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        row = QHBoxLayout()
        self.profile_source = QComboBox(tab)
        self.profile_source.addItem(self.tr("Phase / height view"), "phase")
        self.profile_source.addItem(self.tr("Intensity"), "intensity")
        self.profile_width = QDoubleSpinBox(tab)
        self.profile_width.setRange(0.0, 100.0)
        self.profile_width.setDecimals(2)
        self.profile_width.setSuffix(" µm")
        self.profile_export = QPushButton(self.tr("Export…"), tab)
        row.addWidget(QLabel(self.tr("Image"), tab))
        row.addWidget(self.profile_source)
        row.addWidget(QLabel(self.tr("Band width"), tab))
        row.addWidget(self.profile_width)
        row.addStretch(1)
        row.addWidget(self.profile_export)
        layout.addLayout(row)
        self.profile_plot = pg.PlotWidget(tab)
        self.profile_plot.setLabel("bottom", "distance [µm]")
        self.profile_curve = self.profile_plot.plot(
            [], [], pen=pg.mkPen("c", width=1.5)
        )
        layout.addWidget(self.profile_plot, 1)
        self.profile_data: tuple[np.ndarray, np.ndarray] | None = None
        self.profile_source.currentIndexChanged.connect(
            lambda *_: self.update_profile()
        )
        self.profile_width.valueChanged.connect(self._on_profile_width)
        return tab

    def _on_profile_width(self, width_um: float) -> None:
        if self.views.phase.profile is not None:
            self.views.phase.profile.width = width_um
        self.update_profile()

    def update_profile(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Sample the profile line on the chosen image."""
        display = self.views.display
        if display is None or self.views.phase.profile is None:
            return None
        image = (
            display.phase
            if self.profile_source.currentData() == "phase"
            else display.intensity
        )
        (x0, y0), (x1, y1) = self.views.phase.profile_endpoints()
        py, px = image.pixel
        width_px = max(self.views.phase.profile.width / px, 1.0)
        distance_px, values = line_profile(
            image.data, (y0 / py, x0 / px), (y1 / py, x1 / px), width_px=width_px
        )
        length = math.hypot(x1 - x0, y1 - y0)
        distance = distance_px * (
            length / distance_px[-1] if distance_px[-1] > 0 else 1.0
        )
        self.profile_data = (distance, values)
        self.profile_curve.setData(distance, values)
        self.profile_plot.setLabel("left", f"{image.title} [{image.unit}]")
        self.profile_meta = {
            "image": image.title,
            "unit": image.unit,
            "start_um": [x0, y0],
            "end_um": [x1, y1],
            "band_width_um": self.views.phase.profile.width,
        }
        return self.profile_data

    def export_profile(self, folder: str | Path) -> Path:
        """Export the current profile."""
        if self.profile_data is None:
            raise ValueError("no profile yet")
        distance, values = self.profile_data
        return self._export(
            folder,
            "PROFILE",
            {"distance_um": distance, "values": values},
            {
                "method": (
                    "Line profile, bilinear sampling, mean across the band "
                    "(nfqt.line_profile)"
                ),
                "limitations": (
                    "Samples with fewer than 50 % valid points across the band are "
                    "NaN; "
                    "the profile inherits the limits of the shown image."
                ),
                **self.profile_meta,
            },
        )

    # ============================================================================ PSD
    # (L13)
    def _build_psd(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        row = QHBoxLayout()
        self.psd_button = QPushButton(self.tr("Compute PSD"), tab)
        self.psd_export = QPushButton(self.tr("Export…"), tab)
        self.psd_label = QLabel("", tab)
        row.addWidget(self.psd_button)
        row.addWidget(self.psd_label, 1)
        row.addWidget(self.psd_export)
        layout.addLayout(row)
        self.psd_plot = pg.PlotWidget(tab)
        self.psd_plot.setLogMode(x=True, y=True)
        self.psd_plot.setLabel("bottom", "spatial frequency [1/µm]")
        self.psd_curve = self.psd_plot.plot([], [], pen=pg.mkPen("y", width=1.5))
        layout.addWidget(self.psd_plot, 1)
        self.psd_limits: BoundedLines | None = None
        self.psd_data: tuple[np.ndarray, np.ndarray] | None = None
        self.psd_button.clicked.connect(self.compute_psd)
        return tab

    def compute_psd(self) -> None:
        """Radial PSD of the phase / height view in a background job."""
        display = self.views.display
        if display is None:
            return
        image = display.phase
        compute = self.controller.compute

        def operation(cancel, progress):
            return compute.radial_psd(image.data, image.pixel)

        self.run_job(
            "analysis",
            operation,
            on_success=lambda r: self.show_psd(r, image),
            description=self.tr("Computing the radial PSD…"),
        )

    def show_psd(self, result, image) -> None:
        """Plot a PSD and place the three limits (f_min < f_c < f_max)."""
        frequency, psd = (np.asarray(a, dtype=float) for a in result)
        keep = (frequency > 0) & np.isfinite(psd) & (psd > 0)
        frequency, psd = frequency[keep], psd[keep]
        self.psd_data = (frequency, psd)
        self.psd_curve.setData(frequency, psd)
        self.psd_plot.setLabel("left", f"PSD [{image.unit}² µm²]")
        self.psd_unit = image.unit
        if frequency.size >= 3:
            lo, hi = math.log10(frequency[0]), math.log10(frequency[-1])
            positions = [lo + (hi - lo) * f for f in (0.1, 0.5, 0.9)]
            if self.psd_limits is None:
                self.psd_limits = BoundedLines(
                    self.psd_plot.getPlotItem(),
                    positions,
                    bounds=(lo, hi),
                    gap=0.01,
                    labels=["f_min", "f_c", "f_max"],
                    parent=self,
                )
            else:
                self.psd_limits.bounds = (lo, hi)
                self.psd_limits.set_positions(positions)
        self.psd_label.setText(
            self.tr("{n} bins of {title}").format(n=frequency.size, title=image.title)
        )

    def psd_limit_frequencies(self) -> tuple[float, ...]:
        """The three limits in 1/µm."""
        return (
            tuple(10**p for p in self.psd_limits.positions()) if self.psd_limits else ()
        )

    def export_psd(self, folder: str | Path) -> Path:
        """Export the PSD and its limits."""
        if self.psd_data is None:
            raise ValueError("no PSD yet")
        frequency, psd = self.psd_data
        return self._export(
            folder,
            "PSD",
            {"frequency_per_um": frequency, "psd": psd},
            {
                "method": (
                    "Radial PSD with plane detrend "
                    "(offaxisholo.analysis.spectral.radial_psd, "
                    "normalisation of mira.noise.radial_psd)"
                ),
                "limitations": (
                    "Radial average; band limits are display settings of the user."
                ),
                "limits_per_um": dict(
                    zip(
                        ("f_min", "f_c", "f_max"),
                        self.psd_limit_frequencies(),
                        strict=False,
                    )
                ),
                "unit": f"{getattr(self, 'psd_unit', '')}^2 um^2",
            },
        )

    # ===================================================================== stability
    # (L12)
    def _build_stability(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        row = QHBoxLayout()
        self.stability_button = QPushButton(
            self.tr("Average stack + stability map"), tab
        )
        self.threshold_box = QDoubleSpinBox(tab)
        self.threshold_box.setRange(0.0, 1.0)
        self.threshold_box.setSingleStep(0.05)
        self.threshold_box.setValue(0.5)
        self.stability_label = QLabel("", tab)
        self.stability_export = QPushButton(self.tr("Export…"), tab)
        row.addWidget(self.stability_button)
        row.addWidget(QLabel(self.tr("Threshold"), tab))
        row.addWidget(self.threshold_box)
        row.addWidget(self.stability_label, 1)
        row.addWidget(self.stability_export)
        layout.addLayout(row)
        views = QHBoxLayout()
        self.averaged_view = ImageView(tab, title=self.tr("Averaged phase"))
        self.stability_view = ImageView(tab, title=self.tr("Stability |⟨U⟩| / ⟨|U|⟩"))
        self.averaged_view.link(self.stability_view)
        views.addWidget(self.averaged_view)
        views.addWidget(self.stability_view)
        layout.addLayout(views, 1)
        self.stability_result: Any = None
        self.stability_button.clicked.connect(self.compute_stability)
        self.threshold_box.valueChanged.connect(lambda *_: self._update_threshold())
        return tab

    def compute_stability(self) -> None:
        """Average the stack with the stability map (K24) in a background job."""
        c = self.controller
        if not c.frames or c.config is None or not c.background:
            self.stability_label.setText(c.problem() or self.tr("nothing to average"))
            return
        frames = [f.image for f in c.frames]
        background, config, z_m, compute = (
            list(c.background),
            c.config,
            c.z_m,
            c.compute,
        )

        def operation(cancel, progress):
            return compute.averaged_with_stability(
                frames, background, config, z_m=z_m, progress=progress, cancel=cancel
            )

        self.run_job(
            "analysis",
            operation,
            on_success=self.show_stability,
            description=self.tr("Averaging the stack…"),
        )

    def show_stability(self, result) -> None:
        """Show the averaged phase and the stability map."""
        self.stability_result = result
        pixel = tuple(result.pixel_um)
        self.averaged_view.set_image(
            np.asarray(result.phase_rad), pixel_um=pixel, unit="rad", cmap="twilight"
        )
        self.stability_view.set_image(
            np.asarray(result.stability),
            pixel_um=pixel,
            unit="",
            cmap="viridis",
            levels=(0.0, 1.0),
        )
        self._update_threshold()

    def _update_threshold(self) -> None:
        if self.stability_result is None:
            return
        stability = np.asarray(self.stability_result.stability)
        below = stability < self.threshold_box.value()
        self.averaged_view.set_overlay([OverlayItem("mask", below, color="r")])
        self.stability_label.setText(
            self.tr(
                "{f:.1f} % of the pixels below the threshold " "({n} frames)"
            ).format(f=100.0 * below.mean(), n=len(self.controller.frames))
        )

    def export_stability(self, folder: str | Path) -> Path:
        """Export averaged phase, stability map and threshold mask."""
        r = self.stability_result
        if r is None:
            raise ValueError("no stability map yet")
        stability = np.asarray(r.stability)
        return self._export(
            folder,
            "STABILITY",
            {
                "phase_averaged_rad": np.asarray(r.phase_rad),
                "stability": stability,
                "below_threshold": stability < self.threshold_box.value(),
            },
            {
                "method": (
                    "Block average of the complex fields of the stack "
                    "(reconstruct_frames); "
                    "stability = |<U>| / <|U|> per pixel (K24)"
                ),
                "limitations": (
                    "1 = stable phase, 0 = random; the map mixes noise and real phase "
                    "changes during the stack; wrapped averaged phase."
                ),
                "threshold": self.threshold_box.value(),
                "config_hash": r.config_hash,
            },
        )

    # ======================================================================== probes
    # (L12)
    def _build_probes(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        row = QHBoxLayout()
        self.add_probes = QCheckBox(
            self.tr("Click on the phase view to add probes"), tab
        )
        self.clear_probes_button = QPushButton(self.tr("Clear"), tab)
        self.series_button = QPushButton(self.tr("Series over the stack"), tab)
        self.live_probes = QCheckBox(self.tr("Append every new frame"), tab)
        self.window_box = QSpinBox(tab)
        self.window_box.setRange(2, 100000)
        self.window_box.setValue(200)
        for w in (
            self.add_probes,
            self.clear_probes_button,
            self.series_button,
            self.live_probes,
        ):
            row.addWidget(w)
        row.addWidget(QLabel(self.tr("Window [frames]"), tab))
        row.addWidget(self.window_box)
        self.probes_export = QPushButton(self.tr("Export…"), tab)
        row.addWidget(self.probes_export)
        layout.addLayout(row)
        self.probe_plot = pg.PlotWidget(tab)
        self.probe_plot.setLabel("bottom", "frame")
        self.probe_plot.setLabel("left", "unwrapped phase [rad]")
        self.probe_plot.addLegend()
        layout.addWidget(self.probe_plot, 1)
        self.probe_label = QLabel("", tab)
        self.probe_label.setWordWrap(True)
        layout.addWidget(self.probe_label)
        self.probes_um: list[tuple[float, float]] = []  # (x, y) in µm
        self.probe_fields: list[np.ndarray] = []
        self.probe_stats: list[Any] = []
        self._probe_markers: list[Any] = []
        self.views.phase.plot.scene().sigMouseClicked.connect(self._on_phase_click)
        self.clear_probes_button.clicked.connect(self.clear_probes)
        self.series_button.clicked.connect(self.compute_series)
        self.window_box.valueChanged.connect(lambda *_: self._update_probe_stats())
        return tab

    def add_probe(self, x_um: float, y_um: float) -> None:
        """Add a probe at ``(x, y)`` in µm of the phase view."""
        self.probes_um.append((float(x_um), float(y_um)))
        marker = pg.ScatterPlotItem(
            [x_um],
            [y_um],
            symbol="+",
            size=14,
            pen=pg.mkPen(pg.intColor(len(self.probes_um) - 1), width=2),
        )
        self.views.phase.plot.addItem(marker)
        self._probe_markers.append(marker)
        self._update_probe_stats()

    def clear_probes(self) -> None:
        """Remove all probes and their series."""
        for marker in self._probe_markers:
            self.views.phase.plot.removeItem(marker)
        self._probe_markers, self.probes_um, self.probe_fields, self.probe_stats = (
            [],
            [],
            [],
            [],
        )
        self.probe_plot.clear()
        self.probe_label.setText("")

    def _on_phase_click(self, event) -> None:
        if not self.add_probes.isChecked() or self.views.display is None:
            return
        point = self.views.phase.plot.vb.mapSceneToView(event.scenePos())
        self.add_probe(point.x(), point.y())

    def _points_yx(self) -> list[tuple[float, float]]:
        py, px = self.views.display.phase.pixel
        return [(y / py, x / px) for x, y in self.probes_um]

    def compute_series(self) -> None:
        """Fields of every frame of the stack, then the probe series (background
        job)."""
        c = self.controller
        if not self.probes_um or not c.frames or c.config is None or not c.background:
            self.probe_label.setText(
                self.tr(
                    "Add probes and open a stack with background and "
                    "parameters first."
                )
            )
            return
        frames = [f.image for f in c.frames]
        background, config, z_m, compute = (
            list(c.background),
            c.config,
            c.z_m,
            c.compute,
        )

        def operation(cancel, progress):
            return compute.frame_fields(
                frames, background, config, z_m=z_m, progress=progress, cancel=cancel
            )

        def done(fields):
            self.probe_fields = list(fields)
            self._update_probe_stats()

        self.run_job(
            "analysis",
            operation,
            on_success=done,
            description=self.tr("Reconstructing every frame for the probes…"),
        )

    def _on_display(self, display) -> None:
        preview = self.controller.last_preview
        if self.live_probes.isChecked() and preview is not None and self.probes_um:
            self.probe_fields.append(np.asarray(preview.field))
            del self.probe_fields[: -self.window_box.value()]
            self._update_probe_stats()

    def _update_probe_stats(self) -> list[Any]:
        if not self.probe_fields or not self.probes_um or self.views.display is None:
            return []
        fields = self.probe_fields[-self.window_box.value() :]
        pixel = self.views.display.phase.pixel
        self.probe_stats = self.controller.compute.probe_series(
            fields, self._points_yx(), pixel_um=pixel
        )
        self.probe_plot.clear()
        lines = []
        for i, stats in enumerate(self.probe_stats):
            self.probe_plot.plot(
                np.arange(len(stats.phase_unwrapped_rad)),
                stats.phase_unwrapped_rad,
                pen=pg.mkPen(pg.intColor(i), width=1.5),
                name=f"P{i + 1}",
            )
            lines.append(
                f"P{i + 1}: circular mean {stats.circular_mean_rad:.3f} rad, circular "
                f"std {stats.circular_std_rad:.3f} rad, drift "
                f"{stats.drift_rad_per_frame:.2e} rad/frame"
            )
        self.probe_label.setText("\n".join(lines))
        return self.probe_stats

    def export_probes(self, folder: str | Path) -> Path:
        """Export the probe series and their statistics."""
        if not self.probe_stats:
            raise ValueError("no probe series yet")
        arrays = {}
        for i, s in enumerate(self.probe_stats):
            arrays[f"probe{i + 1}_phase_rad"] = np.asarray(s.phase_rad)
            arrays[f"probe{i + 1}_phase_unwrapped_rad"] = np.asarray(
                s.phase_unwrapped_rad
            )
            arrays[f"probe{i + 1}_amplitude"] = np.asarray(s.amplitude)
        return self._export(
            folder,
            "PROBES",
            arrays,
            {
                "method": (
                    "Bilinear sampling of the complex field per frame, circular "
                    "statistics "
                    "(offaxisholo.realtime.probes.probe_series, K25)"
                ),
                "limitations": (
                    "Samples whose four corner pixels cancel are rejected; drift "
                    "from a "
                    "linear fit of the unwrapped series; one reconstruction per frame."
                ),
                "probes_um_xy": [list(p) for p in self.probes_um],
                "statistics": [s.summary() for s in self.probe_stats],
            },
        )

    # ========================================================================== shared
    def _export(self, folder, kind, arrays, meta) -> Path:
        from ... import __version__

        config = self.controller.config
        meta = {
            "operator": self.operator(),
            "config_hash": config.config_hash() if config else "",
            **meta,
            "versions": {"offaxisholo": __version__},
        }
        path = export_bundle(folder, kind, arrays, meta)
        self.exported.emit(str(path))
        return path
