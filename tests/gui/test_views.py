"""Central views, controller and sideband editor driven by a synthetic source (L2, L9,
L11)."""

import json
from pathlib import Path

import numpy as np
import pytest

from offaxisholo.gui.controller import ReconstructionController
from offaxisholo.gui.panels.demod import DemodEditor
from offaxisholo.gui.panels.views import ReconstructionViews

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"


@pytest.fixture
def setup(qtbot, synthetic_source, synthetic_config):
    controller = ReconstructionController(delay_ms=1)
    views = ReconstructionViews()
    qtbot.addWidget(views)
    editor = DemodEditor(controller, views)
    qtbot.addWidget(editor)
    controller.display_ready.connect(views.show_display)
    yield controller, views, editor, synthetic_source, synthetic_config
    controller.shutdown()


def _show(qtbot, controller, source, config):
    with qtbot.waitSignal(controller.display_ready, timeout=10000) as blocker:
        controller.set_config(config)
        controller.set_source(source)
    return blocker.args[0]


def test_missing_inputs_are_explained(qtbot, setup):
    controller, views, editor, source, config = setup
    with qtbot.waitSignal(controller.failed, timeout=2000) as blocker:
        controller.schedule()
    assert "Open a hologram" in blocker.args[0]
    controller.frames = list(source.frames())
    controller.set_config(config)
    with qtbot.waitSignal(controller.failed, timeout=2000) as blocker:
        controller.recompute_now()
    assert "background" in blocker.args[0]


def test_views_show_all_stages_linked_with_stats_and_profile(qtbot, setup):
    controller, views, editor, source, config = setup
    display = _show(qtbot, controller, source, config)
    assert views.hologram.data.shape == (128, 128) and views.phase.data.shape == (
        128,
        128,
    )
    assert (
        views.phase.value_unit == "rad" and views.spectrum.value_unit == "log10 |FFT|"
    )
    assert len(views.spectrum.overlay_items) == 3  # mask, order marker, circle
    views.phase.plot.setXRange(0, 3, padding=0)
    # linked: the left edge follows (aspect lock may widen the linked view)
    assert views.phase.plot.vb.linkedView(0) is views.intensity.plot.vb
    assert views.intensity.plot.viewRange()[0][0] == pytest.approx(0.0, abs=1e-6)
    assert views.hologram.plot.vb.linkedView(0) is None
    stats = views.update_stats()
    assert stats["n"] > 0 and np.isfinite(stats["mean"])
    assert "Region" in views.stats_label.text()
    distance, values = views.phase.profile_values()
    assert distance[-1] > 0 and np.isfinite(values).any()
    assert display.phase.title == "Phase (unwrapped)"


def test_frame_change_and_newest_request_wins(qtbot, setup):
    controller, views, editor, source, config = setup
    _show(qtbot, controller, source, config)
    with qtbot.waitSignal(controller.display_ready, timeout=10000):
        controller.set_frame_index(3)
        controller.set_frame_index(1)
        controller.set_phase_mode("wrapped")
    assert (
        controller.frame_index == 1 and views.display.phase.title == "Phase (wrapped)"
    )


def test_editor_drag_changes_order_and_shows_diagnosis(qtbot, setup):
    controller, views, editor, source, config = setup
    _show(qtbot, controller, source, config)
    assert editor.order_label.text() == "(-32, -32) px"
    assert editor.max_radius_label.text().endswith("px")
    x, y = editor.circle_center()
    assert (x, y) == pytest.approx((32, 32))
    with qtbot.waitSignal(controller.display_ready, timeout=10000):
        editor.circle.setPos([editor.circle.pos()[0] + 2, editor.circle.pos()[1]])
    assert controller.config.demod.order == (-30, -32)
    assert editor.order_label.text() == "(-30, -32) px"
    with qtbot.waitSignal(controller.display_ready, timeout=10000):
        editor.mask_box.setCurrentText("tukey")
    assert controller.config.demod.mask == "tukey"


def test_auto_calibrate_finds_the_order(qtbot, setup):
    controller, views, editor, source, config = setup
    _show(qtbot, controller, source, config.with_order((-20, -20)))
    with qtbot.waitSignal(controller.display_ready, timeout=10000):
        editor.auto_calibrate()
    assert controller.config.demod.order == (-32, -32)


def test_save_new_parameter_set_version(qtbot, setup, tmp_path):
    from offaxisholo.config.parameter_set import load_parameter_set, save_parameter_set

    controller, views, editor, source, config = setup
    _show(qtbot, controller, source, config)
    example = json.loads(
        (CONTRACTS / "ParameterSet.example.json").read_text(encoding="utf-8")
    )
    editor.set_parameter_set(save_parameter_set(example, tmp_path / "original.json"))
    assert editor.save_button.isEnabled()
    path = editor.save_new_version(tmp_path)
    stored = load_parameter_set(path)
    assert stored["reconstruction"]["order_calibration"]["peak_px"] == [-32, -32]
    with pytest.raises(FileExistsError):  # same version again: never overwritten (G3)
        editor.parameter_set = example
        editor.save_new_version(tmp_path)
