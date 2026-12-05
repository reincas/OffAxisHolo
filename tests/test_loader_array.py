"""DataLoader with array input (P1); file loading unchanged."""

import cv2
import numpy as np
import pytest

from offaxisholo.io.loader import DataLoader


def test_array_input_is_returned_like_an_image():
    hologram = (np.random.default_rng(0).random((16, 24)) * 255).astype(np.uint8)
    loader = DataLoader(hologram)
    assert loader.file_type == "array" and loader.path is None
    assert np.array_equal(loader.get_data(), hologram)


def test_array_input_gets_the_same_preparation_as_a_file(tmp_path):
    colour = (np.random.default_rng(1).random((8, 10, 3)) * 4000).astype(np.uint16)
    cv2.imwrite(str(tmp_path / "c.png"), colour)
    from_file = DataLoader(str(tmp_path / "c.png"), allow_8bit=True).get_data()
    from_array = DataLoader(colour, allow_8bit=True).get_data()
    assert from_array.dtype == np.uint8 and np.array_equal(from_array, from_file)


def test_array_input_refuses_container_options():
    with pytest.raises(ValueError, match="zdc"):
        DataLoader(np.zeros((4, 4), np.uint8), structure_container=True)
    with pytest.raises(ValueError, match="dimensions"):
        DataLoader(np.zeros(4, np.uint8))
