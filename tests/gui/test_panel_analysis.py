"""Analysis dock (L12, L13): profile, PSD with limits, stability map, probes,
exports."""

import json

import numpy as np
import pytest

from offaxisholo.gui.controller import ReconstructionController
from offaxisholo.gui.panels.analysis import AnalysisPanel
from offaxisholo.gui.panels.views import ReconstructionViews


@pytest.fixture
def ready(qtbot, synthetic_source, synthetic_config):
    controller = ReconstructionController(delay_ms=1)
    views = ReconstructionViews()
    qtbot.addWidget(views)
    panel = AnalysisPanel(
        controller, views, operator=lambda: "HR"
    )  # runs jobs synchronously
    qtbot.addWidget(panel)
    controller.display_ready.connect(views.show_display)
    with qtbot.waitSignal(controller.display_ready, timeout=10000):
        controller.set_config(synthetic_config)
        controller.set_source(synthetic_source)
    yield controller, views, panel
    controller.shutdown()


def test_profile_on_phase_and_intensity_with_band_width(ready, tmp_path):
    controller, views, panel = ready
    distance, values = panel.update_profile()
    assert distance[-1] > 0 and np.isfinite(values).any()
    panel.profile_source.setCurrentIndex(1)
    _, intensity = panel.profile_data
    assert not np.allclose(values, intensity, equal_nan=True)
    panel.profile_width.setValue(1.0)
    assert views.phase.profile.width == 1.0
    meta = json.loads(
        (panel.export_profile(tmp_path) / "meta.json").read_text(encoding="utf-8")
    )
    assert (
        meta["band_width_um"] == 1.0
        and meta["operator"] == "HR"
        and meta["limitations"]
    )


def test_psd_with_limits_that_cannot_cross(ready, tmp_path):
    controller, views, panel = ready
    panel.compute_psd()
    frequency, psd = panel.psd_data
    assert frequency.size >= 3 and np.all(psd > 0)
    f_min, f_c, f_max = panel.psd_limit_frequencies()
    assert f_min < f_c < f_max
    panel.psd_limits.lines[0].setValue(
        np.log10(f_max) + 1
    )  # try to push f_min past f_c
    f_min2, f_c2, _ = panel.psd_limit_frequencies()
    assert f_min2 < f_c2
    meta = json.loads(
        (panel.export_psd(tmp_path) / "meta.json").read_text(encoding="utf-8")
    )
    assert set(meta["limits_per_um"]) == {"f_min", "f_c", "f_max"}


def test_stability_map_with_threshold_overlay(ready, tmp_path):
    controller, views, panel = ready
    panel.compute_stability()
    result = panel.stability_result
    assert result.stability.shape == result.phase_rad.shape
    assert (
        0.0
        <= float(np.nanmin(result.stability))
        <= float(np.nanmax(result.stability))
        <= 1.0001
    )
    assert len(panel.averaged_view.overlay_items) == 1
    panel.threshold_box.setValue(1.0)
    assert (
        "100.0 %" in panel.stability_label.text() or "%" in panel.stability_label.text()
    )
    bundle = panel.export_stability(tmp_path)
    assert (bundle / "stability.npy").exists()


def test_probes_series_statistics_live_append_and_export(qtbot, ready, tmp_path):
    controller, views, panel = ready
    panel.add_probe(6.4, 6.4)  # centre of the object (128 px × 0.1 µm)
    panel.add_probe(1.0, 1.0)  # object-free border
    panel.compute_series()
    assert len(panel.probe_stats) == 2
    assert all(len(s.phase_rad) == 4 for s in panel.probe_stats)
    assert "circular std" in panel.probe_label.text()
    panel.live_probes.setChecked(True)
    with qtbot.waitSignal(controller.display_ready, timeout=10000):
        controller.set_frame_index(2)
    assert len(panel.probe_stats[0].phase_rad) == 5
    meta = json.loads(
        (panel.export_probes(tmp_path) / "meta.json").read_text(encoding="utf-8")
    )
    assert len(meta["statistics"]) == 2 and meta["probes_um_xy"][0] == [6.4, 6.4]
    panel.clear_probes()
    assert panel.probes_um == [] and panel.probe_label.text() == ""


def test_exports_refuse_without_data(ready, tmp_path):
    controller, views, panel = ready
    for export in (panel.export_psd, panel.export_stability, panel.export_probes):
        with pytest.raises(ValueError):
            export(tmp_path)
