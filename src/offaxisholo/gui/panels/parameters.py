"""Parameter panel (L3): parameter set, demodulation, compensation, z, unwrapping, phase
view.

Forms come from the field metadata of the configuration classes (K26,
``nfqt.forms.ParamForm``). The z slider re-propagates the cached compensated field
(controller, ``ReconstructionSession``). Parameter sets are loaded with
``load_parameter_set`` and mapped with ``to_realtime_config``; saving happens only as a
new version (sideband editor, G3).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from nfqt.forms import ParamForm
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

__all__ = ["ParametersPanel", "Z_RANGE_UM"]

Z_RANGE_UM = (-50.0, 50.0)
_Z_STEPS = 1000


class ParametersPanel(QWidget):
    """Parameter controls bound to the controller.

    Signals
    -------
    parameter_set_loaded(dict, str)
        The loaded set and its path.
    """

    parameter_set_loaded = Signal(dict, str)

    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        from ...realtime.config import CompensationConfig, DemodConfig
        from ...realtime.unwrapping import METHODS

        self.controller = controller
        self.parameter_set: dict | None = None
        self._syncing = False

        set_box = QGroupBox(self.tr("Parameter set"), self)
        set_layout = QVBoxLayout(set_box)
        self.set_label = QLabel(self.tr("none loaded"), set_box)
        self.set_label.setWordWrap(True)
        self.load_button = QPushButton(self.tr("Load parameter set…"), set_box)
        self.dc_radius_box = QDoubleSpinBox(set_box)
        self.dc_radius_box.setRange(1.0, 4096.0)
        self.dc_radius_box.setValue(10.0)
        self.dc_radius_box.setSuffix(" px")
        self.dc_radius_box.setToolTip(
            self.tr(
                "Radius around the DC term excluded when the first "
                "order is searched (calibrate_order); a search "
                "setting, not a physical parameter."
            )
        )
        dc_row = QFormLayout()
        dc_row.addRow(self.tr("DC radius for the order search"), self.dc_radius_box)
        set_layout.addWidget(self.set_label)
        set_layout.addWidget(self.load_button)
        set_layout.addLayout(dc_row)

        self.demod_form = ParamForm(
            DemodConfig, DemodConfig(size=2), exclude=("size", "order"), parent=self
        )
        self.comp_form = ParamForm(
            CompensationConfig, exclude=("eps_rel",), parent=self
        )
        self.eps_box = QDoubleSpinBox(self)
        self.eps_box.setDecimals(8)
        self.eps_box.setRange(0.0, 1.0)
        self.eps_box.setSingleStep(1e-4)
        self.eps_box.setToolTip(
            self.tr(
                "Regularisation eps_rel of the background compensation "
                "(0 = machine epsilon)."
            )
        )

        z_box = QGroupBox(self.tr("Propagation"), self)
        z_layout = QHBoxLayout(z_box)
        self.z_slider = QSlider(Qt.Horizontal, z_box)
        self.z_slider.setRange(0, _Z_STEPS)
        self.z_spin = QDoubleSpinBox(z_box)
        self.z_spin.setRange(*Z_RANGE_UM)
        self.z_spin.setDecimals(2)
        self.z_spin.setSuffix(" µm")
        z_layout.addWidget(self.z_slider, 1)
        z_layout.addWidget(self.z_spin)

        view_box = QGroupBox(self.tr("Phase view"), self)
        view_layout = QFormLayout(view_box)
        self.unwrap_box = QComboBox(view_box)
        self.unwrap_box.addItems([m for m in METHODS if m != "none"])
        self.mode_box = QComboBox(view_box)
        self.mode_box.addItem(self.tr("Unwrapped phase [rad]"), "unwrapped")
        self.mode_box.addItem(self.tr("Wrapped phase [rad]"), "wrapped")
        self.mode_box.addItem(self.tr("Height [µm] (needs Δn)"), "height")
        self.delta_n_box = QDoubleSpinBox(view_box)
        self.delta_n_box.setDecimals(4)
        self.delta_n_box.setRange(0.0, 2.0)
        self.delta_n_box.setSingleStep(0.001)
        self.delta_n_box.setSpecialValueText(self.tr("not set"))
        view_layout.addRow(self.tr("Unwrapping"), self.unwrap_box)
        view_layout.addRow(self.tr("Show"), self.mode_box)
        view_layout.addRow(self.tr("Δn (structure − medium)"), self.delta_n_box)
        self.message = QLabel("", self)
        self.message.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(set_box)
        layout.addWidget(self.demod_form)
        layout.addWidget(self.comp_form)
        eps_row = QFormLayout()
        eps_row.addRow(self.tr("Regularisation eps_rel"), self.eps_box)
        layout.addLayout(eps_row)
        layout.addWidget(z_box)
        layout.addWidget(view_box)
        layout.addWidget(self.message)
        layout.addStretch(1)

        self.demod_form.changed.connect(self._on_demod)
        self.demod_form.invalid.connect(self.message.setText)
        self.comp_form.changed.connect(self._on_comp)
        self.eps_box.valueChanged.connect(self._on_eps)
        self.z_slider.valueChanged.connect(self._on_slider)
        self.z_spin.valueChanged.connect(self._on_z_spin)
        self.unwrap_box.currentTextChanged.connect(self._on_unwrap)
        self.mode_box.currentIndexChanged.connect(self._on_mode)
        self.delta_n_box.valueChanged.connect(self._on_mode)
        controller.config_changed.connect(self.sync_from_config)
        controller.failed.connect(self.message.setText)
        controller.display_ready.connect(lambda _d: self.message.setText(""))

    # -- parameter sets ----------------------------------------------------------------
    def load_parameter_set(
        self,
        path: str | Path,
        *,
        size: int | None = None,
        dc_radius: float | None = None,
    ) -> Any:
        """Load a parameter set and give its configuration to the controller.

        A set without an order calibration is calibrated on the open frames
        (``calibrate_order`` with the DC radius of the panel); without frames it is
        refused with the next step named. The file itself is never changed (save a new
        version in the sideband editor, G3).
        """
        from ...config.parameter_set import (
            load_parameter_set,
            order_from_parameter_set,
            to_realtime_config,
        )

        parameter_set = load_parameter_set(path)
        if size is None and self.controller.frames:
            size = int(self.controller.frames[0].image.shape[0])
        dc_radius = float(
            self.dc_radius_box.value() if dc_radius is None else dc_radius
        )
        order = order_from_parameter_set(parameter_set)
        if order is None:
            if not self.controller.frames:
                raise ValueError(
                    f"parameter set {parameter_set['parameter_set_id']!r} has no order "
                    "calibration: open a hologram first, the GUI then calibrates "
                    "the first order on it"
                )
            calibration = self.controller.compute.calibrate_order(
                [f.image for f in self.controller.frames[:8]], dc_radius
            )
            order = tuple(calibration.order)
            self.message.setText(
                self.tr(
                    "No order calibration in the set: calibrated "
                    "({fx}, {fy}) on the open frames."
                ).format(fx=order[0], fy=order[1])
            )
        config = to_realtime_config(
            parameter_set, size=size, order=order, dc_radius=dc_radius
        )
        self.parameter_set = parameter_set
        self.set_label.setText(
            f"{parameter_set['parameter_set_id']} — {parameter_set['name']}\n"
            f"config_hash {parameter_set['config_hash'][:12]}…"
        )
        self.controller.set_config(config)
        self.parameter_set_loaded.emit(parameter_set, str(path))
        return config

    # -- configuration -> controls -----------------------------------------------------
    def sync_from_config(self, config: Any) -> None:
        """Show the controller's configuration without feeding it back."""
        self._syncing = True
        try:
            self.demod_form.set_value(config.demod)
            self.comp_form.set_value(config.compensation)
            eps = config.compensation.eps_rel
            self.eps_box.setValue(0.0 if isinstance(eps, str) else float(eps))
            z = config.propagation.z_m
            z_um = (
                (z[0] if z else 0.0) * 1e6
                if self.controller.z_m is None
                else self.controller.z_m * 1e6
            )
            self.z_spin.setValue(z_um)
            self._set_slider(z_um)
        finally:
            self._syncing = False

    def _set_slider(self, z_um: float) -> None:
        lo, hi = Z_RANGE_UM
        self.z_slider.blockSignals(True)
        self.z_slider.setValue(int(round((z_um - lo) / (hi - lo) * _Z_STEPS)))
        self.z_slider.blockSignals(False)

    # -- controls -> controller --------------------------------------------------------
    def _replace(self, part: str, value: Any) -> None:
        if self._syncing or self.controller.config is None:
            return
        try:
            self.controller.set_config(
                dataclasses.replace(self.controller.config, **{part: value})
            )
        except ValueError as exc:
            self.message.setText(str(exc))

    def _on_demod(self, demod: Any) -> None:
        if self.controller.config is not None:
            demod = dataclasses.replace(
                demod,
                size=self.controller.config.demod.size,
                order=self.controller.config.demod.order,
            )
        self._replace("demod", demod)

    def _on_comp(self, comp: Any) -> None:
        if self.controller.config is not None:
            comp = dataclasses.replace(
                comp, eps_rel=self.controller.config.compensation.eps_rel
            )
        self._replace("compensation", comp)

    def _on_eps(self, value: float) -> None:
        if self.controller.config is None or self._syncing:
            return
        eps = "machine" if value == 0.0 else float(value)
        self._replace(
            "compensation",
            dataclasses.replace(self.controller.config.compensation, eps_rel=eps),
        )

    def _on_slider(self, step: int) -> None:
        lo, hi = Z_RANGE_UM
        self.z_spin.setValue(lo + (hi - lo) * step / _Z_STEPS)

    def _on_z_spin(self, z_um: float) -> None:
        self._set_slider(z_um)
        if not self._syncing:
            self.controller.set_z(z_um * 1e-6)

    def _on_unwrap(self, method: str) -> None:
        self.controller.unwrap_method = method
        self.controller.schedule()

    def _on_mode(self, *_args) -> None:
        mode = self.mode_box.currentData()
        delta_n = self.delta_n_box.value() or None
        if mode == "height" and delta_n is None:
            self.message.setText(
                self.tr(
                    "Set Δn first: the height needs an explicit "
                    "refractive-index difference (no default)."
                )
            )
            return
        self.controller.set_phase_mode(mode, delta_n=delta_n)
