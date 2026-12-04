"""Fresnel propagation against the angular spectrum method on analytic cases (P8)."""

import numpy as np
import pytest

from offaxisholo.reconstruction.fresnel import fresnel_propagate, fresnel_tf_valid
from offaxisholo.reconstruction.numericalPropagation import angularSpectrum

WAVELENGTH = 674.994e-9
PITCH = 0.2e-6
N = 256


def tilted_wave(sin_theta):
    """A plane wave whose x frequency lies exactly on the FFT grid."""
    cycles = round(sin_theta / WAVELENGTH * N * PITCH)
    x = np.arange(N) * PITCH
    fx = cycles / (N * PITCH)
    return np.tile(np.exp(2j * np.pi * fx * x), (N, 1)), fx


def exact(field, fx, z):
    kz = 2 * np.pi * np.sqrt(1 / WAVELENGTH**2 - fx**2)
    return field * np.exp(1j * kz * z)


def error(a, b):
    return float(np.max(np.abs(a - b)))


@pytest.mark.parametrize("sin_theta, fresnel_ok", [(0.05, True), (0.6, False)])
def test_tilted_plane_wave(sin_theta, fresnel_ok):
    field, fx = tilted_wave(sin_theta)
    z = 20e-6
    truth = exact(field, fx, z)
    asm = angularSpectrum(field, z, WAVELENGTH, PITCH, PITCH, band_limit=False)
    fresnel = fresnel_propagate(field, z, WAVELENGTH, PITCH, PITCH)
    assert error(asm, truth) < 1e-9  # the angular spectrum method is exact here
    if fresnel_ok:  # paraxial: the fourth-order term is negligible
        assert error(fresnel, truth) < 1e-2
    else:  # steep: the paraxial approximation fails
        assert error(fresnel, truth) > 0.5


def test_gaussian_beam_agrees_in_the_paraxial_regime():
    y, x = (np.indices((N, N)) - N / 2) * PITCH
    w0 = 6e-6
    field = np.exp(-(x**2 + y**2) / w0**2)
    z = 15e-6
    asm = angularSpectrum(field, z, WAVELENGTH, PITCH, PITCH)
    fresnel = fresnel_propagate(field, z, WAVELENGTH, PITCH, PITCH)
    # analytic paraxial Gaussian beam amplitude on axis: w0 / w(z)
    z_r = np.pi * w0**2 / WAVELENGTH
    amplitude = 1 / np.sqrt(1 + (z / z_r) ** 2)
    assert abs(np.abs(asm[N // 2, N // 2]) - amplitude) < 1e-3
    assert abs(np.abs(fresnel[N // 2, N // 2]) - amplitude) < 1e-3
    assert error(asm, fresnel) < 1e-3
    assert fresnel_tf_valid((N, N), PITCH, PITCH, WAVELENGTH, z)
    assert not fresnel_tf_valid((N, N), PITCH, PITCH, WAVELENGTH, 1e-2)


def test_zero_distance_and_shape():
    field = np.ones((8, 8), complex)
    assert fresnel_propagate(field, 0.0, WAVELENGTH, PITCH, PITCH) is not None
    with pytest.raises(ValueError):
        fresnel_propagate(np.ones(8), 1e-6, WAVELENGTH, PITCH, PITCH)
