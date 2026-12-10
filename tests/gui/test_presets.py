"""DHM presets in the GUI (L18): configuration from a library preset, without Qt."""

import pytest

from offaxisholo.gui import presets


def test_library_presets_are_offered():
    assert {"Zeiss 63x", "Zeiss 20x"} <= set(presets.preset_names())


def test_config_from_the_63x_preset_follows_the_offline_library():
    config = presets.config_from_preset("Zeiss 63x", 1024, (-250, -240))
    assert config.dhm.dc_radius == 304
    assert config.dhm.pixel_pitch_m == pytest.approx((0.0869e-6, 0.0869e-6))
    assert config.propagation.z_m == pytest.approx((-2e-6,))  # maintainer, 2026-12-07
    assert config.propagation.n_medium == 1.0  # HologramProcessor default (air)
    demod = config.demod
    assert (demod.size, demod.order, demod.crop, demod.mask) == (
        1024,
        (-250, -240),
        None,
        "circle",
    )
    # largest radius without touching the DC term
    # (as HologramProcessor._calc_radius_mask)
    assert config.radius == pytest.approx((250**2 + 240**2) ** 0.5 - 304)
    assert config.precision == "double"


def test_preset_without_distance_is_refused():
    preset = dict(presets.load_preset("Zeiss 20x"))
    del preset["propagationDistance"]
    with pytest.raises(ValueError, match="propagationDistance"):
        presets.config_from_preset(preset, 512, (-100, -100))


def test_detect_preset_from_the_container_magnification(monkeypatch, tmp_path):
    import offaxisholo.io.zdc as zdc

    class _Capture:
        def __init__(self, magnification):
            self.meta = {"magnification": magnification}

    path = tmp_path / "capture.zdc"
    path.write_bytes(b"")
    monkeypatch.setattr(zdc, "read_zdc", lambda p: _Capture(63.0))
    assert presets.detect_preset(path) == "Zeiss 63x"
    monkeypatch.setattr(zdc, "read_zdc", lambda p: _Capture(20.0))
    assert presets.detect_preset(path) == "Zeiss 20x"
    monkeypatch.setattr(zdc, "read_zdc", lambda p: _Capture(40.0))
    assert presets.detect_preset(path) is None
    monkeypatch.setattr(zdc, "read_zdc", lambda p: _Capture(None))
    assert presets.detect_preset(path) is None
    assert presets.detect_preset(tmp_path / "holo.npy") is None
