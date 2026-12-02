"""Parameter sets: hash, file round trip and RealtimeConfig mapping (K9)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from synthetic_dhm import SyntheticDHM

from offaxisholo.config.parameter_set import (
    load_parameter_set,
    order_calibration_entry,
    order_from_parameter_set,
    parameter_set_hash,
    save_parameter_set,
    to_realtime_config,
)
from offaxisholo.realtime import ReconstructionSession, calibrate_order
from offaxisholo.realtime.config import AveragingConfig

CONTRACTS = Path(__file__).parents[1] / "contracts"


def example():
    return json.loads((CONTRACTS / "ParameterSet.example.json").read_text("utf-8"))


def test_hash_reproduces_the_vendored_example():
    value = example()
    assert parameter_set_hash(value) == value["config_hash"]
    renamed = {**value, "name": "other", "parameter_set_id": "x", "description": ""}
    assert parameter_set_hash(renamed) == value["config_hash"]
    changed = {**value, "phase_sign": -1}
    assert parameter_set_hash(changed) != value["config_hash"]


def test_hash_matches_dhmconnect_when_installed():
    schemas = pytest.importorskip("dhmconnect.schemas")
    value = example()
    value["reconstruction"]["z_um"] = -3.1
    assert parameter_set_hash(value) == schemas.parameter_set_hash(value)


def test_save_and_load(tmp_path):
    value = example()
    value["reconstruction"]["z_um"] = -2.0  # old hash no longer fits
    path = tmp_path / "sets" / "zeiss63x.json"
    saved = save_parameter_set(value, path)
    assert saved["config_hash"] == parameter_set_hash(value)
    assert load_parameter_set(path) == saved
    edited = json.loads(path.read_text("utf-8"))
    edited["n_surround"] = 1.52
    path.write_text(json.dumps(edited), "utf-8")
    with pytest.raises(ValueError, match="config_hash"):
        load_parameter_set(path)
    assert load_parameter_set(path, verify_hash=False)["n_surround"] == 1.52


def test_load_refuses_incomplete_or_foreign_files(tmp_path):
    path = tmp_path / "bad.json"
    value = example()
    del value["phase_sign"]
    path.write_text(json.dumps(value), "utf-8")
    with pytest.raises(ValueError, match="phase_sign"):
        load_parameter_set(path)
    value = example()
    value["message_type"] = "CaptureContext"
    path.write_text(json.dumps(value), "utf-8")
    with pytest.raises(ValueError, match="message_type"):
        load_parameter_set(path)


def test_mapping_to_realtime_config():
    value = example()
    value["objective"]["pixel_um"] = [0.09, 0.08]  # [y, x]
    value["reconstruction"]["order_calibration"] = {"peak_px": [-200, -150]}
    config = to_realtime_config(value, averaging=AveragingConfig(n_obj=8))
    assert config.dhm.wavelength_m == pytest.approx(0.674994e-6)
    assert config.dhm.pixel_pitch_m == pytest.approx((0.08e-6, 0.09e-6))  # (dx, dy)
    assert math.isnan(config.dhm.dc_radius)
    assert config.demod.size == 1024 and config.demod.crop == 512
    assert config.demod.order == (-150, -200)  # (fx, fy)
    assert config.demod.radius == 128 and config.demod.mask == "circle"
    assert config.compensation.eps_rel == 1e-3
    assert config.propagation.z_m == pytest.approx((-2.6e-6,))
    assert config.propagation.n_medium == 1.0
    assert config.precision == "double" and config.averaging.n_obj == 8


def test_mapping_needs_an_order_and_a_supported_mask():
    value = example()
    with pytest.raises(ValueError, match="no order calibration"):
        to_realtime_config(value)
    assert to_realtime_config(value, order=(-100, -100)).demod.order == (-100, -100)
    value["reconstruction"]["mask"] = {"shape": "ellipse", "size_px": [40, 60]}
    with pytest.raises(ValueError, match="not supported"):
        to_realtime_config(value, order=(-100, -100))
    value = example()
    value["camera"]["roi_shape_px"] = [1024, 1200]
    with pytest.raises(ValueError, match="square"):
        to_realtime_config(value, order=(-100, -100))


def test_order_calibration_round_trip_and_reconstruction():
    """Calibrate on synthetic holograms, store the order, reconstruct with it."""
    sim = SyntheticDHM(seed=1)
    frames = list(sim.frames(4, noise=0.01))
    background = list(SyntheticDHM(seed=1).frames(4, obj=False, noise=0.01))
    size = frames[0].shape[0]
    calibration = calibrate_order(background, dc_radius=size / 16)
    value = example()
    value["reconstruction"].update(
        order_calibration=order_calibration_entry(calibration, "2026-12-02T00:00:00Z"),
        crop_px=size // 2,
        mask={"shape": "circle", "size_px": size // 8},
        z_um=0.0,
        precision="double",
    )
    assert order_from_parameter_set(value) == tuple(calibration.order)
    config = to_realtime_config(value, size=size, dc_radius=size / 16)
    session = ReconstructionSession(
        config, metrics=False, parameter_set_id=value["parameter_set_id"]
    )
    session.set_background(background)
    for frame in frames:
        session.push(frame)
    result = session.result(0.0, propagation_index=1.0)
    assert result.parameter_set_id == value["parameter_set_id"]
    assert result.phase_rad.shape == (size // 2, size // 2)
    assert np.isfinite(result.phase_rad).all()
