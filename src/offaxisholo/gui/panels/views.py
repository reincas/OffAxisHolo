"""Central 2 × 2 views (L2): hologram, spectrum, phase, intensity.

- Hologram in µm (camera pixel pitch), spectrum in spectrum pixels with the sideband
filter as a
  translucent mask, the order marker and the filter circle; phase and intensity on the
  reconstruction grid in µm.
- Phase and intensity share zoom and pan (same grid); hologram and spectrum have their
own axes.
- Each view has its colour map, a colour bar with the unit and a histogram
(``nfqt.ImageView``).
- A rectangle on the phase view gives region statistics (circular for wrapped phase); a
line on
  the phase view gives the profile in the plot below.

Adapted from Albameasure ``fourier_panel`` (2 × 2 layout) and ConfocalStudio views
(colleague, used with permission); no computation here.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from nfqt.image import ImageView, OverlayItem
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from ..display import PreviewDisplay, region_stats

__all__ = ["ReconstructionViews"]


def _circle(center_xy, radius, n=96):
    t = np.linspace(0, 2 * np.pi, n)
    return center_xy[0] + radius * np.cos(t), center_xy[1] + radius * np.sin(t)


class ReconstructionViews(QWidget):
    """The four linked views with region statistics and a line profile.

    Signals
    -------
    stats_changed(dict)
        Region statistics of the phase view.
    """

    stats_changed = Signal(dict)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.hologram = ImageView(self, title=self.tr("Hologram"))
        self.spectrum = ImageView(
            self, title=self.tr("Spectrum (log |FFT|)"), unit="px"
        )
        self.phase = ImageView(self, title=self.tr("Phase"))
        self.intensity = ImageView(self, title=self.tr("Intensity"))
        self.phase.link(self.intensity)

        grid_widget = QWidget(self)
        grid = QGridLayout(grid_widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(self.hologram, 0, 0)
        grid.addWidget(self.spectrum, 0, 1)
        grid.addWidget(self.phase, 1, 0)
        grid.addWidget(self.intensity, 1, 1)

        self.profile_plot = pg.PlotWidget(self)
        self.profile_plot.setLabel("bottom", "distance [µm]")
        self.profile_curve = self.profile_plot.plot(
            [], [], pen=pg.mkPen("c", width=1.5)
        )
        self.stats_label = QLabel(self)
        bottom = QWidget(self)
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.addWidget(self.stats_label)
        bottom_layout.addWidget(self.profile_plot, 1)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.addWidget(grid_widget)
        splitter.addWidget(bottom)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

        self.region: pg.RectROI | None = None
        self.display: PreviewDisplay | None = None
        self.phase.profile_changed.connect(self._on_profile)

    # -- data --------------------------------------------------------------------------
    def show_display(self, display: PreviewDisplay) -> None:
        """Show a computed result."""
        first = self.display is None
        self.display = display
        for view, image in (
            (self.hologram, display.hologram),
            (self.spectrum, display.spectrum),
            (self.phase, display.phase),
            (self.intensity, display.intensity),
        ):
            view.axis_unit = image.axis_unit
            view.set_image(
                image.data,
                pixel_um=image.pixel,
                unit=image.unit,
                cmap=image.cmap,
                symmetric=image.symmetric,
            )
            view.plot.setTitle(image.title)
        row, col = display.order_px
        overlays = [
            OverlayItem("mask", display.mask > 0, color="m"),
            OverlayItem("point", (col, row), color="r"),
        ]
        if np.isfinite(display.radius_px):
            overlays.append(
                OverlayItem(
                    "polyline", _circle((col, row), display.radius_px), color="r"
                )
            )
        self.spectrum.set_overlay(overlays)
        if first:
            self._install_tools()
        self.update_stats()

    def _install_tools(self) -> None:
        image = self.phase.data
        ny, nx = image.shape[:2]
        py, px = self.display.phase.pixel
        self.region = pg.RectROI(
            [nx * px * 0.4, ny * py * 0.4],
            [nx * px * 0.2, ny * py * 0.2],
            pen=pg.mkPen("y", width=1.5),
        )
        self.phase.plot.addItem(self.region)
        self.region.sigRegionChangeFinished.connect(lambda *_: self.update_stats())
        self.phase.add_line_profile(
            (0.1 * nx * px, 0.5 * ny * py), (0.9 * nx * px, 0.5 * ny * py), width=px
        )

    def region_mask(self) -> np.ndarray | None:
        """Boolean mask of the statistics rectangle on the phase grid."""
        if self.region is None or self.display is None:
            return None
        data = self.phase.data
        py, px = self.display.phase.pixel
        x0, y0 = self.region.pos()
        w, h = self.region.size()
        rows = np.arange(data.shape[0]) * py
        cols = np.arange(data.shape[1]) * px
        return (
            (rows[:, None] >= y0)
            & (rows[:, None] <= y0 + h)
            & (cols[None, :] >= x0)
            & (cols[None, :] <= x0 + w)
        )

    def update_stats(self) -> dict:
        """Recompute and show the statistics of the rectangle."""
        mask = self.region_mask()
        if mask is None:
            return {}
        wrapped = self.display.phase.title.endswith("(wrapped)")
        stats = region_stats(self.phase.data, mask, wrapped=wrapped)
        unit = self.display.phase.unit
        kind = self.tr("circular ") if wrapped else ""
        self.stats_label.setText(
            self.tr(
                "Region: n = {n}, {kind}mean = {mean:.4g} {u}, "
                "{kind}std = {std:.4g} {u}, "
                "min = {mn:.4g}, max = {mx:.4g}"
            ).format(
                n=stats["n"],
                kind=kind,
                mean=stats["mean"],
                std=stats["std"],
                mn=stats["min"],
                mx=stats["max"],
                u=unit,
            )
        )
        self.stats_changed.emit(stats)
        return stats

    def _on_profile(self, values) -> None:
        distance, profile = values
        self.profile_curve.setData(distance, profile)
        if self.display is not None:
            self.profile_plot.setLabel(
                "left", f"{self.display.phase.title} [{self.display.phase.unit}]"
            )
