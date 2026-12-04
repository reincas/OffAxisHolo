"""The reconstruction flag of Hologram and the deprecated setter (P9)."""

import numpy as np
import pytest

hologram_class = pytest.importorskip("offaxisholo.reconstruction.hologram_class")


def _hologram():
    n = 64
    y, x = np.mgrid[0:n, 0:n]
    data = 100 + 50 * np.cos(2 * np.pi * (x + y) / 4.0)
    params = {"dcRadius": 6, "name": "test"}
    return hologram_class.Hologram(data, params, first_diffraction_order_pos=(16, 16))


def test_the_flag_caches_the_reconstruction():
    holo = _hologram()
    assert holo.finished_reconstruction is False
    field = holo.reconstruct()
    assert holo.finished_reconstruction is True
    assert holo.reconstruct() is field  # cached
    assert holo.reconstruct(force=True) is not field


def test_set_full_reconstruction_warns():
    holo = _hologram()
    field = np.ones((64, 64), complex)
    with pytest.warns(DeprecationWarning, match="set_full_reconstruction"):
        holo.set_full_reconstruction(field, field, np.zeros((64, 64)))
    assert holo.finished_reconstruction is True
