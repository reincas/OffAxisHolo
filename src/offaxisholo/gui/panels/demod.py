"""Sideband (demodulation) editor (L11).

The user drags the filter circle on the log spectrum (or double-clicks a peak, or
presses "Auto-calibrate order"), chooses the mask shape, radius and feather, and the
views update through the controller (newest request wins). The panel shows the integer
order, a sub-pixel estimate as a diagnosis only (GUI-E7, P20), the distance to the DC
term and the largest radius without overlap. "Save as new parameter-set version…" stores
the order calibration in a **new** version of the loaded parameter set (decision G3;
``RealtimeConfig.with_order`` / K9); an existing file is never overwritten.

Adapted from Albameasure ``fourier_panel.SpectrumLabel`` / ``CenteredSpectrumLabel``
(drag the sideband, double click centres it) and the holography preset (colleague, used
with permission); all computation goes through K23 (``demod_preview``) in the
controller.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..display import derive_parameter_set, order_from_point, sideband_info

__all__ = ["DemodEditor"]

MASK_CHOICES = ("circle", "tukey")


class DemodEditor(QWidget):
    """Controls of the sideband filter plus the draggable circle on the spectrum view.

    Parameters
    ----------
    controller : ReconstructionController
    views : ReconstructionViews
        Its spectrum view receives the draggable circle.
    run_job : callable, optional
        ``run_job(area, operation, on_success=...)`` of the main window
        (auto-calibration runs in a background job); without it the calibration runs at
        once.

    Signals
    -------
    saved(str)
        Path of a newly written parameter-set version.
    """

    saved = Signal(str)

    def __init__(
        self,
        controller,
        views,
        *,
        run_job: Callable | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.controller = controller
        self.views = views
        self.run_job = run_job
        self.parameter_set: dict | None = None
        self.circle: pg.CircleROI | None = None
        self._updating = False

        form = QFormLayout()
        self.order_label = QLabel("–", self)
        self.subpixel_label = QLabel("–", self)
        self.subpixel_label.setToolTip(
            self.tr(
                "Diagnosis only: the reconstruction uses the " "integer order (GUI-E7)."
            )
        )
        self.distance_label = QLabel("–", self)
        self.max_radius_label = QLabel("–", self)
        self.problem_label = QLabel("", self)
        self.problem_label.setWordWrap(True)
        self.problem_label.setStyleSheet("color: #c0392b")
        self.mask_box = QComboBox(self)
        self.mask_box.addItems(MASK_CHOICES)
        self.radius_box = QDoubleSpinBox(self)
        self.radius_box.setRange(0.0, 4096.0)
        self.radius_box.setDecimals(1)
        self.radius_box.setSpecialValueText(self.tr("largest without overlap"))
        self.radius_box.setSuffix(" px")
        self.alpha_box = QDoubleSpinBox(self)
        self.alpha_box.setRange(0.0, 1.0)
        self.alpha_box.setSingleStep(0.05)
        self.alpha_box.setToolTip(
            self.tr("Feather of the Tukey window (0 = hard edge).")
        )
        form.addRow(self.tr("First order (fx, fy)"), self.order_label)
        form.addRow(self.tr("Sub-pixel peak (row, col)"), self.subpixel_label)
        form.addRow(self.tr("Distance to DC"), self.distance_label)
        form.addRow(self.tr("Largest radius without overlap"), self.max_radius_label)
        form.addRow(self.tr("Mask"), self.mask_box)
        form.addRow(self.tr("Radius"), self.radius_box)
        form.addRow(self.tr("Feather (Tukey alpha)"), self.alpha_box)

        self.calibrate_button = QPushButton(self.tr("Auto-calibrate order"), self)
        self.save_button = QPushButton(
            self.tr("Save as new parameter-set version…"), self
        )
        self.save_button.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.problem_label)
        layout.addWidget(self.calibrate_button)
        layout.addWidget(self.save_button)
        layout.addStretch(1)

        self.mask_box.currentTextChanged.connect(lambda m: self._edit(mask=m))
        self.radius_box.valueChanged.connect(
            lambda r: self._edit(radius=r if r > 0 else None)
        )
        self.alpha_box.valueChanged.connect(lambda a: self._edit(sideband_alpha=a))
        self.calibrate_button.clicked.connect(self.auto_calibrate)
        controller.config_changed.connect(self._on_config)
        controller.display_ready.connect(self._on_display)
        views.spectrum.plot.scene().sigMouseClicked.connect(self._on_spectrum_click)

    # -- configuration -> controls -----------------------------------------------------
    def _on_config(self, config: Any) -> None:
        self._updating = True
        try:
            d = config.demod
            self.mask_box.setCurrentText(d.mask)
            self.radius_box.setValue(d.radius or 0.0)
            self.alpha_box.setValue(d.sideband_alpha)
        finally:
            self._updating = False

    def _edit(self, **changes: Any) -> None:
        if not self._updating:
            self.controller.update_demod(**changes)

    def _on_display(self, display) -> None:
        config = self.controller.config
        if config is None or config.demod.order is None or display.meta.get("live"):
            return
        info = sideband_info(
            display.spectrum.data,
            config.demod.order,
            config.demod.size,
            (
                config.dhm.dc_radius
                if math.isfinite(config.dhm.dc_radius or math.nan)
                else 0.0
            ),
            config.demod.radius,
        )
        self.info = info
        self.order_label.setText(f"({info.order[0]}, {info.order[1]}) px")
        self.subpixel_label.setText(
            f"({info.subpixel_px[0]:.2f}, {info.subpixel_px[1]:.2f})"
        )
        self.distance_label.setText(f"{info.distance_to_dc_px:.1f} px")
        self.max_radius_label.setText(
            "–" if info.max_radius_px is None else f"{info.max_radius_px:.1f} px"
        )
        self.problem_label.setText(info.problem)
        self._place_circle(display)
        self.save_button.setEnabled(self.parameter_set is not None)

    # -- circle on the spectrum --------------------------------------------------------
    def _place_circle(self, display) -> None:
        row, col = display.order_px
        radius = display.radius_px if math.isfinite(display.radius_px) else 10.0
        if self.circle is None:
            self.circle = pg.CircleROI(
                [col - radius, row - radius],
                [2 * radius, 2 * radius],
                pen=pg.mkPen("y", width=2),
                movable=True,
            )
            self.views.spectrum.plot.addItem(self.circle)
            self.circle.sigRegionChangeFinished.connect(self._on_circle_moved)
        self.circle.blockSignals(True)
        self.circle.setPos([col - radius, row - radius])
        self.circle.setSize([2 * radius, 2 * radius])
        self.circle.blockSignals(False)

    def circle_center(self) -> tuple[float, float]:
        """Centre ``(x, y)`` of the circle in spectrum pixels."""
        x, y = self.circle.pos()
        w, h = self.circle.size()
        return x + w / 2, y + h / 2

    def _on_circle_moved(self, *_args) -> None:
        config = self.controller.config
        if config is None:
            return
        x, y = self.circle_center()
        order = order_from_point(x, y, config.demod.size)
        radius = self.circle.size()[0] / 2
        changes = {"order": order}
        current = config.radius if config.demod.order is not None else None
        if current is None or abs(radius - current) > 0.5:
            changes["radius"] = radius
        self.controller.update_demod(**changes)

    def _on_spectrum_click(self, event) -> None:
        if not event.double() or self.controller.config is None:
            return
        point = self.views.spectrum.plot.vb.mapSceneToView(event.scenePos())
        self.controller.update_demod(
            order=order_from_point(
                point.x(), point.y(), self.controller.config.demod.size
            )
        )

    # -- actions -----------------------------------------------------------------------
    def auto_calibrate(self) -> None:
        """Locate the first order with ``calibrate_order`` (holography preset of the
        colleague)."""

        def operation(cancel, progress):
            return self.controller.calibrate_order()

        def done(calibration) -> None:
            self.controller.update_demod(order=tuple(calibration.order))

        if self.run_job is not None:
            self.run_job(
                "calibration",
                operation,
                on_success=done,
                description=self.tr("Calibrating the first order…"),
            )
        else:
            done(operation(None, None))

    def set_parameter_set(self, parameter_set: dict | None) -> None:
        """The loaded parameter set (needed to save a new version)."""
        self.parameter_set = parameter_set
        self.save_button.setEnabled(
            parameter_set is not None and self.controller.config is not None
        )

    def save_new_version(self, folder: str | Path) -> Path:
        """Write a new version with the current order next to ``folder``; returns its
        path."""
        from ...config.parameter_set import save_parameter_set

        if self.parameter_set is None or self.controller.config is None:
            raise ValueError("load a parameter set and calibrate the order first")
        new = derive_parameter_set(
            self.parameter_set, order=self.controller.config.demod.order
        )
        path = Path(folder) / f"{new['parameter_set_id']}.json"
        if path.exists():
            raise FileExistsError(
                f"{path} exists; parameter sets are never overwritten (G3)"
            )
        written = save_parameter_set(new, path)
        self.parameter_set = written
        self.saved.emit(str(path))
        return path
