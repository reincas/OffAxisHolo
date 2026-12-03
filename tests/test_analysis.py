"""
Zernike decomposition and radial PSD as pure functions (P15).
"""

import math

import numpy as np
import pytest

from offaxisholo.analysis import (
    NOLL_NAMES,
    noll_to_nm,
    radial_psd,
    zernike_decompose,
    zernike_map,
)

SHAPE = (96, 96)
CENTER = (47.5, 47.5)
RADIUS = 46.0


def test_noll_indices():
    expected = [(0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2), (3, -1), (3, 1)]
    assert [noll_to_nm(j) for j in range(1, 9)] == expected
    assert noll_to_nm(11) == (4, 0) and noll_to_nm(22) == (6, 0)
    assert NOLL_NAMES[4] == "defocus"
    with pytest.raises(ValueError):
        noll_to_nm(0)


def test_modes_have_unit_rms_and_are_orthogonal_on_the_disc():
    maps = [
        zernike_map({j: 1.0}, SHAPE, center=CENTER, radius=RADIUS)
        for j in (2, 4, 6, 11)
    ]
    inside = np.isfinite(maps[0])
    for m in maps:
        assert np.sqrt(np.mean(m[inside] ** 2)) == pytest.approx(1.0, abs=0.02)
    assert abs(np.mean(maps[1][inside] * maps[2][inside])) < 0.02


def test_tilt_x_grows_with_x():
    tilt = zernike_map({"tilt_x": 1.0}, SHAPE, center=CENTER, radius=RADIUS)
    assert tilt[48, 80] > 0 > tilt[48, 15] and abs(tilt[80, 48]) < 0.05


def test_known_coefficients_are_recovered():
    truth = {
        "piston": 0.2,
        "tilt_y": 0.3,
        "defocus": 0.5,
        "astigmatism_45": -0.1,
        "coma_x": -0.2,
        "spherical": 0.1,
        "quadrafoil_45": 0.05,
    }
    values = zernike_map(truth, SHAPE, center=CENTER, radius=RADIUS)
    fit = zernike_decompose(values, center=CENTER, radius=RADIUS)
    got = fit.as_dict()
    for name in NOLL_NAMES.values():
        assert got[name] == pytest.approx(truth.get(name, 0.0), abs=1e-9)
    assert fit.residual_rms < 1e-12 and fit.n_valid == np.isfinite(values).sum()
    share = dict(zip(fit.names, fit.variance_share, strict=True))
    assert (
        share["piston"] == 0.0
        and share["defocus"] > share["coma_x"] > share["spherical"]
    )
    # the default aperture (centroid, farthest valid pixel) fits the same map exactly
    assert zernike_decompose(values).residual_rms < 1e-9


def test_masked_aperture_and_noise():
    rng = np.random.default_rng(0)
    values = zernike_map(
        {"defocus": 1.0, "coma_y": 0.3}, SHAPE, center=CENTER, radius=RADIUS
    )
    values = values + 0.01 * rng.standard_normal(SHAPE)
    mask = np.ones(SHAPE, bool)
    mask[40:56, 40:56] = False  # central obstruction
    fit = zernike_decompose(values, mask, center=CENTER, radius=RADIUS)
    got = fit.as_dict()
    assert got["defocus"] == pytest.approx(1.0, abs=0.01)
    assert got["coma_y"] == pytest.approx(0.3, abs=0.01)
    assert fit.residual_rms == pytest.approx(0.01, rel=0.1)
    assert np.isnan(fit.fitted[48, 48]) and np.isnan(fit.fitted[0, 0])


def test_too_few_pixels():
    with pytest.raises(ValueError, match="valid pixels"):
        zernike_decompose(np.full((3, 3), 1.0), n_modes=15)


def test_psd_of_white_noise_integrates_to_the_variance():
    rng = np.random.default_rng(1)
    sigma, pixel = 0.3, (0.2, 0.2)
    values = sigma * rng.standard_normal((128, 128))
    freq, psd = radial_psd(values, pixel, detrend="none", n_bins=16)
    # white noise: flat PSD of sigma² · dy · dx
    assert np.nanmedian(psd) == pytest.approx(sigma**2 * 0.04, rel=0.1)
    assert freq[-1] < 0.5 / 0.2 and freq[0] > 0


def test_psd_peak_at_the_grating_frequency():
    pixel = (0.1, 0.1)
    y, x = np.indices((128, 128))
    values = np.sin(2 * math.pi * x * pixel[1] / 0.8)  # period 0.8 µm
    freq, psd = radial_psd(values, pixel, n_bins=64)
    assert freq[np.nanargmax(psd)] == pytest.approx(1 / 0.8, abs=0.1)
    with pytest.raises(ValueError, match="detrend"):
        radial_psd(values, pixel, detrend="cubic")


def test_psd_agrees_with_mira_for_a_real_map():
    noise = pytest.importorskip("mira.noise")
    rng = np.random.default_rng(2)
    values = rng.standard_normal((64, 64)) * 0.2 + 0.01 * np.arange(64)[None, :]
    mask = np.ones((64, 64), bool)
    mask[:10] = False
    ours = radial_psd(values, (0.1, 0.12), mask, n_bins=20)
    theirs = noise.radial_psd(values, (0.1, 0.12), mask, n_bins=20)
    np.testing.assert_allclose(ours[0], theirs[0])
    np.testing.assert_allclose(ours[1], theirs[1], rtol=1e-9)
