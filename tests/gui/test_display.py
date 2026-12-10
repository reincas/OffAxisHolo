"""Display helpers without Qt (L2, L11): core results → views, statistics, sideband
bookkeeping."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from offaxisholo.gui.compute import LocalCompute
from offaxisholo.gui.display import (
    build_display,
    derive_parameter_set,
    next_version_id,
    order_from_point,
    region_stats,
    sideband_info,
    subpixel_peak,
)

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"


@pytest.fixture
def preview(synthetic_source, synthetic_config):
    frames = [f.image for f in synthetic_source.frames()]
    background = [f.image for f in synthetic_source.background()]
    return LocalCompute().demod(frames[0], background, synthetic_config)


def test_build_display_units_pixels_and_overlays(preview, synthetic_config):
    unwrapped = LocalCompute().unwrap(preview.phase, "fast2d")
    display = build_display(preview, synthetic_config, unwrapped_phase=unwrapped)
    assert display.hologram.pixel == pytest.approx((0.1, 0.1))  # camera pitch 0.1 µm
    assert display.phase.pixel == pytest.approx((0.1, 0.1))  # no crop: camera pitch
    assert display.phase.title == "Phase (unwrapped)" and display.phase.unit == "rad"
    assert display.spectrum.axis_unit == "px" and display.spectrum.data.shape == (
        128,
        128,
    )
    assert display.order_px == (32, 32)  # centre 64 + (-32, -32)
    assert display.radius_px == pytest.approx(synthetic_config.radius)
    # the object (6 rad Gaussian) is reconstructed: unwrapped range covers it
    assert np.nanmax(display.phase.data) - np.nanmin(display.phase.data) > 4.0
    wrapped = build_display(preview, synthetic_config, phase_mode="wrapped")
    assert wrapped.phase.title == "Phase (wrapped)" and wrapped.phase.cmap == "twilight"


def test_height_view_needs_explicit_delta_n(preview, synthetic_config):
    unwrapped = LocalCompute().unwrap(preview.phase, "fast2d")
    with pytest.raises(ValueError, match="Δn"):
        build_display(
            preview, synthetic_config, unwrapped_phase=unwrapped, phase_mode="height"
        )
    height = build_display(
        preview,
        synthetic_config,
        unwrapped_phase=unwrapped,
        phase_mode="height",
        delta_n=0.05,
    )
    expected = 0.675e-6 * unwrapped / (2 * math.pi * 0.05) * 1e6
    assert height.phase.unit == "µm" and np.allclose(
        height.phase.data, expected, equal_nan=True
    )


def test_region_stats_linear_and_circular():
    data = np.array([[1.0, 2.0], [3.0, np.nan]])
    stats = region_stats(data)
    assert stats["n"] == 3 and stats["mean"] == 2.0
    phases = np.array([np.pi - 0.1, -np.pi + 0.1])
    circ = region_stats(phases, wrapped=True)
    assert abs(abs(circ["mean"]) - np.pi) < 1e-9 and circ["std"] < 0.2
    assert region_stats(data, np.zeros_like(data, bool))["n"] == 0


def test_order_point_and_subpixel_peak():
    assert order_from_point(31.6, 32.4, 128) == (-32, -32)
    spectrum = np.zeros((9, 9))
    spectrum[4, 4], spectrum[4, 5], spectrum[4, 3] = 10.0, 8.0, 6.0
    spectrum[3, 4], spectrum[5, 4] = 7.0, 7.0
    row, col = subpixel_peak(spectrum, (4, 4))
    assert row == pytest.approx(4.0) and 4.0 < col < 4.5


def test_sideband_info_distance_radius_and_problems(preview, synthetic_config):
    info = sideband_info(preview.log_spectrum, (-32, -32), 128, 10.0)
    assert info.order_px == (32, 32) and info.distance_to_dc_px == pytest.approx(
        45.25, abs=0.01
    )
    assert info.max_radius_px == pytest.approx(synthetic_config.radius)
    assert info.problem == ""
    too_big = sideband_info(preview.log_spectrum, (-32, -32), 128, 10.0, radius=50.0)
    assert "exceeds" in too_big.problem
    near_dc = sideband_info(preview.log_spectrum, (-3, -3), 128, 10.0)
    assert near_dc.max_radius_px is None and "DC" in near_dc.problem


def test_next_version_and_derived_parameter_set(tmp_path):
    from offaxisholo.config.parameter_set import load_parameter_set, save_parameter_set

    assert next_version_id("zeiss63x-insitu-v1") == "zeiss63x-insitu-v2"
    assert next_version_id("plain") == "plain-v2"
    example = json.loads(
        (CONTRACTS / "ParameterSet.example.json").read_text(encoding="utf-8")
    )
    original = save_parameter_set(example, tmp_path / "a.json")
    new = derive_parameter_set(
        original, order=(-30, 28), calibrated_utc="2026-12-05T10:00:00Z"
    )
    assert new["parameter_set_id"] == next_version_id(original["parameter_set_id"])
    assert new["reconstruction"]["order_calibration"]["peak_px"] == [28, -30]
    assert original["reconstruction"]["order_calibration"] is None  # source unchanged
    assert "Derived from" in new["description"]
    written = save_parameter_set(new, tmp_path / "b.json")
    assert written["config_hash"] != original["config_hash"]
    assert (
        load_parameter_set(tmp_path / "b.json")["parameter_set_id"]
        == new["parameter_set_id"]
    )
