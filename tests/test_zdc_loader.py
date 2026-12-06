"""Load a .zdc capture container with its reconstruction metadata (P1)."""

import numpy as np
import pytest
from scidatacontainer import Container

from offaxisholo.io.zdc import read_zdc

META = {"title": "test", "author": "test", "email": "test@example.org"}


def _write(path, items):
    Container(items={"meta.json": META, **items}).write(str(path))
    return path


def test_dhm_container_gives_frames_and_physical_pixel_pitch(tmp_path):
    frames = [np.full((6, 8), v, np.uint16) for v in (10, 20, 30)]
    path = _write(tmp_path / "holo.zdc", {
        "content.json": {"containerType": {"name": "HologramImage", "version": 1.1}},
        "meas/image.png": frames[0], "meas/image_1.png": frames[1], "meas/image_2.png": frames[2],
        "meas/image_capture_times.json": {"0": 0.0, "1": 0.1, "2": 0.2},
        "data/hologram.json": {"camera": {"pixelSizeUm": 5.86, "bitPerPixel": 12},
                               "objective": {"name": "Zeiss 63x", "magnification": 63.0, "xPixelSizeUm": 0.2},
                               "laser": {"wavelengthUm": 0.675}},
        "data/objective.json": {"magnification": 63.0, "numericalAperture": 1.4},
        "data/location.json": {"X": 1000.0, "Y": 2000.0, "Z": 24000.0},
    })
    capture = read_zdc(path)
    assert capture.frames.shape == (3, 6, 8) and capture.frames.dtype == np.uint16
    assert [int(f[0, 0]) for f in capture.frames] == [10, 20, 30]  # frame order kept
    meta = capture.meta
    assert meta["container_type"] == "HologramImage" and meta["shape"] == [6, 8] and meta["bit_depth"] == 12
    assert meta["wavelength_um"] == pytest.approx(0.675)
    assert meta["sample_pixel_um"] == pytest.approx(5.86 / 63.0)  # not the Koala value (B17)
    assert meta["koala_pixel_um"] == pytest.approx(0.2) and "B17" in meta["notes"][0]
    assert meta["numerical_aperture"] == pytest.approx(1.4) and meta["objective"] == "Zeiss 63x"
    assert meta["location_um"]["X"] == 1000.0 and meta["capture_times"]["2"] == 0.2


def test_camera_container_without_wavelength_reports_the_gap(tmp_path):
    path = _write(tmp_path / "cam.zdc", {
        "content.json": {"containerType": {"name": "CameraImage", "version": 1.1}},
        "meas/image.png": np.zeros((4, 5), np.uint8), "data/camera.json": {"exposure": 100},
    })
    capture = read_zdc(path)
    assert capture.hologram.shape == (4, 5) and capture.meta["bit_depth"] == 8
    assert capture.meta["wavelength_um"] is None and capture.meta["sample_pixel_um"] is None
    assert "unknown" in capture.meta["notes"][0]


def test_container_without_hologram_or_with_mixed_frames_is_refused(tmp_path):
    empty = _write(tmp_path / "e.zdc", {"content.json": {"containerType": {"name": "X", "version": 1}},
                                        "data/x.json": {"a": 1}})
    with pytest.raises(ValueError, match="no hologram"):
        read_zdc(empty)
    mixed = _write(tmp_path / "m.zdc", {"content.json": {"containerType": {"name": "X", "version": 1}},
                                        "meas/image.png": np.zeros((4, 4), np.uint8),
                                        "meas/image_1.png": np.zeros((5, 4), np.uint8)})
    with pytest.raises(ValueError, match="different shape"):
        read_zdc(mixed)
    with pytest.raises(FileNotFoundError):
        read_zdc(tmp_path / "missing.zdc")
