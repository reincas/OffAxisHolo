"""Power budget of the angular-spectrum propagation (P19)."""

import warnings

import numpy as np
import pytest
from synthetic_dhm import SyntheticDHM, make_config

from offaxisholo.realtime import reconstruct_frames
from offaxisholo.reconstruction.numericalPropagation import (
    POWER_WARNING_FRACTION,
    PropagationPowerWarning,
    angularSpectrum,
    power_outside_band,
    transfer_function,
)

WAVELENGTH = 674.994e-9
PITCH = 0.2e-6


def _field(cycles_per_um, n=128):
    """A tilted plane wave with the given spatial frequency along x."""
    x = np.arange(n) * PITCH
    return np.tile(np.exp(2j * np.pi * cycles_per_um * 1e6 * x), (n, 1))


def test_power_outside_band_is_a_fraction():
    transfer = np.ones((4, 4))
    transfer[0, 1] = 0.0
    spectrum = np.zeros((4, 4), complex)
    spectrum[0, 0], spectrum[0, 1] = 1.0, 1.0
    assert float(power_outside_band(spectrum, transfer)) == pytest.approx(0.5)
    assert float(power_outside_band(np.zeros((4, 4)), transfer)) == 0.0


def test_a_correctly_sampled_field_propagates_without_warning():
    field = _field(0.5)  # 0.5 cycles/um, far inside 1 / lambda
    with warnings.catch_warnings():
        warnings.simplefilter("error", PropagationPowerWarning)
        angularSpectrum(field, -2.6e-6, WAVELENGTH, PITCH, PITCH)


def test_an_evanescent_field_warns_and_gives_the_same_result():
    field = _field(2.4)  # 2.4 cycles/um > 1 / 0.675 um: evanescent in air
    transfer = transfer_function(field.shape, PITCH, PITCH, WAVELENGTH, 5e-6)
    lost = float(power_outside_band(np.fft.fft2(field), transfer))
    assert lost > 0.9 > POWER_WARNING_FRACTION
    with pytest.warns(PropagationPowerWarning, match="outside the propagated band"):
        warned = angularSpectrum(field, 5e-6, WAVELENGTH, PITCH, PITCH)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PropagationPowerWarning)
        quiet = angularSpectrum(
            field, 5e-6, WAVELENGTH, PITCH, PITCH, power_warning=None
        )
    np.testing.assert_array_equal(warned, quiet)


def test_the_realtime_result_reports_the_lost_power():
    config = make_config(demod={"crop": 64, "radius": 20})
    background = list(SyntheticDHM().frames(2, obj=False))
    frames = list(SyntheticDHM(seed=3).frames(2))
    near = reconstruct_frames(frames, background, config, z=-2.6e-6)
    assert near.quality["propagation_power_lost_fraction"] < POWER_WARNING_FRACTION
    assert not any("outside the propagated band" in w for w in near.warnings)
    # a metre away the band limitation keeps almost nothing of the spectrum
    far = reconstruct_frames(frames, background, config, z=1.0)
    assert far.quality["propagation_power_lost_fraction"] > 0.1
    assert any("outside the propagated band" in w for w in far.warnings)
    plane = reconstruct_frames(frames, background, config, z=0.0)
    assert plane.quality["propagation_power_lost_fraction"] == 0.0
