"""Workspace in the main window (L3, L5): files, parameters, z slider, export, live
(offscreen)."""

import json
from pathlib import Path

import numpy as np
import pytest

from offaxisholo.gui.workspace import build_workspace

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"


@pytest.fixture
def workspace(window):
    ws = build_workspace(window)
    ws.controller._timer.setInterval(1)
    yield ws
    ws.shutdown()


def _write_inputs(tmp_path, source):
    frames = np.stack([f.image for f in source.frames()]).astype(np.float32)
    background = np.stack([f.image for f in source.background()]).astype(np.float32)
    np.save(tmp_path / "holo.npy", frames)
    np.save(tmp_path / "bg.npy", background)
    return tmp_path / "holo.npy", tmp_path / "bg.npy"


def _ready(qtbot, ws, tmp_path, source, config):
    holo, bg = _write_inputs(tmp_path, source)
    with qtbot.waitSignal(ws.controller.display_ready, timeout=10000):
        ws.source.open_file(holo)
        ws.source.open_background(bg)
        ws.controller.set_config(config)
    return holo


def test_docks_menus_and_file_workflow(
    qtbot, workspace, window, tmp_path, synthetic_source, synthetic_config
):
    assert {"source", "experiment", "parameters", "sideband", "analysis", "log"} <= set(
        window.docks
    )
    file_actions = [a.text() for a in window.file_menu.actions()]
    assert file_actions[:4] == [
        "&Open hologram…",
        "Open &background…",
        "Open e&xperiment file…",
        "&Export reconstruction…",
    ]
    holo = _ready(qtbot, workspace, tmp_path, synthetic_source, synthetic_config)
    assert workspace.views.phase.data.shape == (128, 128)
    assert window.state.recent_files[0] == str(holo)
    assert workspace.source.frame_box.maximum() == 3
    assert "4 frame(s)" in workspace.source.background_label.text()


def test_parameter_forms_follow_and_edit_the_configuration(
    qtbot, workspace, tmp_path, synthetic_source, synthetic_config
):
    _ready(qtbot, workspace, tmp_path, synthetic_source, synthetic_config)
    params = workspace.parameters
    assert params.demod_form.editors["mask"].widget.currentData() == "circle"
    with qtbot.waitSignal(workspace.controller.display_ready, timeout=10000):
        params.demod_form.editors["crop"].set_box.setChecked(True)
        params.demod_form.editors["crop"].widget.setValue(96)
    assert workspace.controller.config.demod.crop == 96
    assert workspace.controller.config.demod.order == (-32, -32)  # kept by the panel
    assert workspace.views.phase.data.shape == (96, 96)
    with qtbot.waitSignal(workspace.controller.display_ready, timeout=10000):
        params.eps_box.setValue(1e-2)
    assert workspace.controller.config.compensation.eps_rel == pytest.approx(1e-2)


def test_z_slider_repropagates_the_cached_field(
    qtbot, workspace, tmp_path, synthetic_source, synthetic_config
):
    _ready(qtbot, workspace, tmp_path, synthetic_source, synthetic_config)
    before = workspace.controller.repropagations
    phase0 = workspace.views.phase.data.copy()
    with qtbot.waitSignal(workspace.controller.display_ready, timeout=10000):
        workspace.parameters.z_spin.setValue(5.0)
    assert workspace.controller.repropagations == before + 1
    assert workspace.controller.last_preview.z == pytest.approx(5e-6)
    assert not np.allclose(workspace.views.phase.data, phase0, equal_nan=True)
    assert workspace.parameters.z_slider.value() == 550  # -50..50 µm on 0..1000


def test_height_needs_delta_n_and_unwrap_choice(
    qtbot, workspace, tmp_path, synthetic_source, synthetic_config
):
    _ready(qtbot, workspace, tmp_path, synthetic_source, synthetic_config)
    params = workspace.parameters
    params.mode_box.setCurrentIndex(2)  # height without Δn
    assert (
        "Δn" in params.message.text() and workspace.controller.phase_mode == "unwrapped"
    )
    with qtbot.waitSignal(workspace.controller.display_ready, timeout=10000):
        params.delta_n_box.setValue(0.05)
    assert workspace.views.display.phase.unit == "µm"
    params.unwrap_box.setCurrentText("least_squares")
    assert workspace.controller.unwrap_method == "least_squares"


def test_load_parameter_set_builds_the_configuration(
    qtbot, workspace, tmp_path, synthetic_source
):
    from offaxisholo.config.parameter_set import save_parameter_set

    example = json.loads(
        (CONTRACTS / "ParameterSet.example.json").read_text(encoding="utf-8")
    )
    path = tmp_path / "set.json"
    save_parameter_set(example, path)
    with pytest.raises(ValueError, match="open a hologram first"):
        workspace.parameters.load_parameter_set(path)
    holo, _ = _write_inputs(tmp_path, synthetic_source)
    workspace.source.open_file(holo)
    example["objective"]["pixel_um"] = [0.1, 0.1]
    example["camera"]["roi_shape_px"] = [128, 128]
    example["reconstruction"]["crop_px"] = 128
    example["reconstruction"]["mask"][
        "size_px"
    ] = 30  # mask radius of the realtime config
    save_parameter_set(example, path)
    config = workspace.parameters.load_parameter_set(path, dc_radius=10)
    assert config.demod.size == 128 and workspace.controller.config is config
    assert config.demod.order == (-32, -32)  # calibrated on the open frames
    assert "calibrated" in workspace.parameters.message.text()
    assert example["parameter_set_id"] in workspace.parameters.set_label.text()
    assert (
        workspace.demod.parameter_set["parameter_set_id"] == example["parameter_set_id"]
    )


def test_export_writes_bundle_with_hash_method_and_limitations(
    qtbot, workspace, window, tmp_path, synthetic_source, synthetic_config
):
    _ready(qtbot, workspace, tmp_path, synthetic_source, synthetic_config)
    window.set_operator("HR")
    bundle = workspace.export(tmp_path / "out")
    meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
    assert meta["config_hash"] == synthetic_config.config_hash()
    assert "demod_preview" in meta["method"] and "unwrapping 'fast2d'" in meta["method"]
    assert "Herráez" in meta["limitations"] and meta["operator"] == "HR"
    assert np.load(bundle / "field.npy").dtype == np.complex64
    assert {"phase_view.npy", "hologram.npy", "log_spectrum.npy"} <= set(meta["files"])


def test_export_without_result_is_refused(workspace, tmp_path):
    with pytest.raises(ValueError, match="nothing to export"):
        workspace.export(tmp_path)


def test_live_with_the_simulated_service(qtbot, workspace):
    pytest.importorskip("zmq")
    pytest.importorskip("dhmconnect.testing")
    from offaxisholo.gui.live import start_simulated

    connection = start_simulated(shape=(64, 64), max_rate_hz=20)
    with qtbot.waitSignal(workspace.controller.display_ready, timeout=15000) as blocker:
        workspace.source.attach(connection)
    display = blocker.args[0]
    assert display.meta.get("live") and display.hologram.data.shape == (64, 64)
    assert "SIMULATED" in workspace.source.warning_label.text()
    qtbot.waitUntil(lambda: workspace.source.fps > 0, timeout=10000)
    status = workspace.source.poll_status()
    assert status["state"] == "LIVE" and "fps" in workspace.source.live_label.text()
    workspace.source.disconnect()
    assert (
        workspace.source.connection is None
        and workspace.source.warning_label.text() == ""
    )


def test_panel_buttons_open_their_dialogs(
    qtbot, workspace, tmp_path, synthetic_source, monkeypatch
):
    """Every file button of the source, parameter and sideband panels works.

    Found in the maintainer's GUI test of 2026-12-07: four buttons were never connected.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFileDialog

    from offaxisholo.config.parameter_set import save_parameter_set

    holo, bg = _write_inputs(tmp_path, synthetic_source)
    example = json.loads(
        (CONTRACTS / "ParameterSet.example.json").read_text(encoding="utf-8")
    )
    example["objective"]["pixel_um"] = [0.1, 0.1]
    example["camera"]["roi_shape_px"] = [128, 128]
    example["reconstruction"]["crop_px"] = 128
    example["reconstruction"]["mask"]["size_px"] = 30
    set_path = tmp_path / "set.json"
    save_parameter_set(example, set_path)
    answers = iter([str(holo), str(bg), str(set_path)])
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **k: (next(answers), "")),
    )
    out = tmp_path / "versions"
    out.mkdir()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(out))
    )

    qtbot.mouseClick(workspace.source.open_button, Qt.LeftButton)
    assert len(workspace.controller.frames) == 4
    qtbot.mouseClick(workspace.source.background_button, Qt.LeftButton)
    assert len(workspace.controller.background) == 4
    workspace.parameters.dc_radius_box.setValue(10)
    with qtbot.waitSignal(workspace.controller.display_ready, timeout=10000):
        qtbot.mouseClick(workspace.parameters.load_button, Qt.LeftButton)
    assert workspace.controller.config.demod.order == (-32, -32)
    assert workspace.demod.save_button.isEnabled()
    with qtbot.waitSignal(workspace.demod.saved, timeout=5000):
        qtbot.mouseClick(workspace.demod.save_button, Qt.LeftButton)
    assert len(list(out.glob("*.json"))) == 1


@pytest.fixture
def synthetic_preset(monkeypatch):
    """A DHM preset "Synthetic" matching ``synthetic_source`` (L18)."""
    from synthetic_dhm import PITCH, WAVELENGTH

    import offaxisholo.config.presets as library

    preset = {
        "name": "Synthetic",
        "dcRadius": 10,
        "magnification": 1.0,
        "pixelPitch": [PITCH, PITCH],
        "wavelength": WAVELENGTH,
        "propagationDistance": 1e-6,
    }
    original = library.load_dhm_preset
    monkeypatch.setattr(
        library, "DHM_PRESETS", {**library.DHM_PRESETS, "Synthetic": ""}
    )
    monkeypatch.setattr(
        library,
        "load_dhm_preset",
        lambda name: dict(preset) if name == "Synthetic" else original(name),
    )
    return preset


def test_preset_workflow_hologram_background_reconstruction(
    qtbot, window, tmp_path, synthetic_source, synthetic_preset
):
    """Preset of the last session → open hologram (order located) → open background →
    reconstruction, without typing a single value (L18, L19)."""
    from offaxisholo.gui.workspace import build_workspace

    window.state.preset = "Synthetic"
    ws = build_workspace(window)
    ws.controller._timer.setInterval(1)
    try:
        params = ws.parameters
        assert params.preset_box.currentData() == "Synthetic"
        assert "open a hologram" in params.message.text()
        holo, bg = _write_inputs(tmp_path, synthetic_source)
        ws.source.open_file(holo)
        config = ws.controller.config
        assert config.demod.order == (-32, -32)
        assert config.propagation.z_m == pytest.approx((1e-6,))
        assert params.dc_radius_box.value() == 10
        assert params.z_spin.value() == pytest.approx(1.0)
        with qtbot.waitSignal(ws.controller.display_ready, timeout=10000):
            ws.source.open_background(bg)
        assert ws.views.phase.data.shape == (128, 128)
        assert params.source_id == "preset:Synthetic"
        assert not ws.demod.save_button.isEnabled()  # presets are not parameter sets

        params.z_spin.setValue(3.0)  # a new hologram keeps the chosen z
        ws.source.open_file(holo)
        assert ws.controller.z_m == pytest.approx(3e-6)

        from offaxisholo.config.parameter_set import save_parameter_set

        example = json.loads(
            (CONTRACTS / "ParameterSet.example.json").read_text(encoding="utf-8")
        )
        example["objective"]["pixel_um"] = [0.1, 0.1]
        example["camera"]["roi_shape_px"] = [128, 128]
        example["reconstruction"]["crop_px"] = 128
        example["reconstruction"]["mask"]["size_px"] = 30
        save_parameter_set(example, tmp_path / "set.json")
        params.load_parameter_set(tmp_path / "set.json", dc_radius=10)
        assert params.preset_box.currentIndex() == 0
        assert params.source_id == example["parameter_set_id"]
        assert window.state.preset == ""
    finally:
        ws.shutdown()


def test_checklist_and_reconstruct_button(
    qtbot, workspace, tmp_path, synthetic_source, synthetic_config
):
    """The source dock shows what is missing; Reconstruct computes at once (L19)."""
    from PySide6.QtCore import Qt

    source = workspace.source
    assert [ok for _n, ok in workspace.controller.checklist()] == [False] * 4
    assert not source.reconstruct_button.isEnabled()
    assert "Open a hologram" in source.reconstruct_button.toolTip()
    holo, bg = _write_inputs(tmp_path, synthetic_source)
    source.open_file(holo)
    assert "✓ Hologram" in source.checklist_label.text()
    assert "✗ Background" in source.checklist_label.text()
    source.open_background(bg)
    workspace.controller.set_config(synthetic_config)
    assert all(ok for _n, ok in source.update_checklist())
    assert source.reconstruct_button.isEnabled()
    workspace.controller._timer.setInterval(60000)  # only the button may trigger now
    workspace.controller.schedule()
    with qtbot.waitSignal(workspace.controller.display_ready, timeout=10000):
        qtbot.mouseClick(source.reconstruct_button, Qt.LeftButton)


def test_a_reconstruction_clears_the_message_of_an_earlier_failure(
    qtbot, workspace, window, tmp_path, synthetic_source, synthetic_config
):
    """Hologram first, background later: the hint "Open background frames …" must not
    stay in the status bar once the reconstruction is shown (found during the GUI
    acceptance test of 2026-12-09)."""
    holo, bg = _write_inputs(tmp_path, synthetic_source)
    workspace.controller.set_config(synthetic_config)
    with qtbot.waitSignal(workspace.controller.failed, timeout=10000):
        workspace.source.open_file(holo)
    assert "background" in window.status_text.text()
    with qtbot.waitSignal(workspace.controller.display_ready, timeout=10000):
        workspace.source.open_background(bg)
    assert window.status_text.text() == ""
    window.show_status("Exported to somewhere")
    workspace.controller.display_ready.emit(workspace.controller.last_display)
    assert window.status_text.text() == "Exported to somewhere"


def test_live_buttons_without_dhmconnect_explain_instead_of_raising(
    workspace, monkeypatch
):
    """Connect and "Use simulated service" both answer with the install hint when
    dhmconnect is missing (EXE test step 8; found during the GUI acceptance test of
    2026-12-09: the simulated button raised ModuleNotFoundError in the slot)."""
    import offaxisholo.gui.live as live

    def missing(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'dhmconnect'")

    monkeypatch.setattr(live, "start_simulated", missing)
    monkeypatch.setattr(live, "connect", missing)
    source = workspace.source
    source.simulate_button.click()
    assert "dhmconnect" in source.live_label.text()
    assert source.connection is None
    source.live_label.setText("")
    source.connect_button.click()
    assert "dhmconnect" in source.live_label.text()


def test_a_hologram_of_another_size_is_reported_not_computed(
    qtbot, workspace, tmp_path, synthetic_source, synthetic_config
):
    """Switching from a 128 x 128 file to 64 x 64 live frames keeps the old background
    and configuration: the window says so instead of failing with an IndexError
    (found during the GUI acceptance test of 2026-12-09)."""
    from offaxisholo.gui.sources import Frame

    _ready(qtbot, workspace, tmp_path, synthetic_source, synthetic_config)
    controller = workspace.controller
    assert controller.problem() == ""
    changes = []
    controller.frames_changed.connect(changes.append)
    small = Frame(np.zeros((64, 64), np.float32), 0, None, {})
    controller._timer.setInterval(60000)
    controller.set_live_frame(small)
    assert changes == [1]  # a preset in use locates the order again
    problem = controller.problem()
    assert "128" in problem and "64" in problem
    checklist = dict(controller.checklist())
    assert not all(checklist.values())
    with qtbot.waitSignal(controller.failed, timeout=5000) as blocker:
        controller.recompute_now()
    assert "IndexError" not in blocker.args[0]
    changes.clear()
    controller.set_live_frame(small)  # same size again: nothing to re-locate
    assert changes == []


def test_live_frames_faster_than_the_delay_still_recompute(qtbot, workspace):
    """The recompute delay must not starve under a steady live stream: frames every
    20 ms with a 60 ms delay still give a recompute about every 60 ms (found during
    the GUI acceptance test of 2026-12-09: at 10 fps and 150 ms the live view never
    updated)."""
    import time

    from offaxisholo.gui.sources import Frame

    controller = workspace.controller
    controller._timer.setInterval(60)
    attempts = []
    controller.failed.connect(attempts.append)  # no configuration: every attempt fails
    frame = Frame(np.zeros((32, 32), np.float32), 0, None, {})
    end = time.monotonic() + 0.6
    while time.monotonic() < end:
        controller.set_live_frame(frame)
        qtbot.wait(20)
    assert len(attempts) >= 4
