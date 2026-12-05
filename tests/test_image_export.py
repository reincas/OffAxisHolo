"""Image data export without matplotlib (P6)."""

import json

import numpy as np
import pytest

from offaxisholo.io.image_export import export_data_image, read_data_image


def _map(nan=False):
    y, x = np.indices((40, 60))
    values = np.sin(x / 7.0) * 2.5 + y * 0.01
    if nan:
        values[5:8, 10:20] = np.nan
    return values


def test_tiff_keeps_float_values_and_nan(tmp_path):
    values = _map(nan=True)
    path = export_data_image(values, tmp_path / "phase.tif")
    back = read_data_image(path)
    assert back.dtype == np.float32
    assert np.array_equal(back, values.astype(np.float32), equal_nan=True)


@pytest.mark.parametrize("nan", [False, True])
def test_png_is_16_bit_with_a_recoverable_scale(tmp_path, nan):
    values = _map(nan)
    path = export_data_image(values, tmp_path / "height.png", unit="µm")
    meta = json.loads((tmp_path / "height.png.json").read_text(encoding="utf-8"))
    assert meta["unit"] == "µm" and meta["nan_count"] == (30 if nan else 0)
    back = read_data_image(path)
    finite = np.isfinite(values)
    assert np.array_equal(np.isnan(back), ~finite)
    assert np.abs(back[finite] - values[finite]).max() <= meta["scale"] / 2 + 1e-12


def test_holograms_are_written_unchanged(tmp_path):
    hologram = (np.random.default_rng(0).random((32, 48)) * 255).astype(np.uint8)
    for name in ("holo.png", "holo.tif"):
        assert np.array_equal(read_data_image(export_data_image(hologram, tmp_path / name)), hologram)
    assert not (tmp_path / "holo.png.json").exists()


def test_rows_are_written_as_stored(tmp_path):
    values = np.zeros((4, 5), np.uint8)
    values[0, :] = 200  # row 0 stays the first image row (no display flip)
    back = read_data_image(export_data_image(values, tmp_path / "rows.png"))
    assert back[0].tolist() == [200] * 5 and back[-1].tolist() == [0] * 5


def test_bad_inputs_are_refused(tmp_path):
    with pytest.raises(ValueError, match="2-D"):
        export_data_image(np.zeros((2, 2, 2)), tmp_path / "a.png")
    with pytest.raises(ValueError, match="format"):
        export_data_image(np.zeros((2, 2)), tmp_path / "a.jpg")
    with pytest.raises(ValueError, match="finite"):
        export_data_image(np.full((2, 2), np.nan), tmp_path / "a.png")
