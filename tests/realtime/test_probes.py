"""
Point probes with circular statistics (K25), on synthetic fields of known drift.
"""

import math

import numpy as np
import pytest

from offaxisholo.realtime.probes import (
    circular_stats,
    probe_series,
    sample_complex,
    sliding_circular_mean,
)

N = 32


def ramp_field(phase0=0.0, amplitude=1.0):
    """Field with a phase ramp of 0.1 rad / px in x and 0.05 rad / px in y."""
    y, x = np.indices((N, N), dtype=float)
    return amplitude * np.exp(1j * (phase0 + 0.1 * x + 0.05 * y))


def test_bilinear_interpolation_of_the_complex_field():
    field = ramp_field(amplitude=2.0)
    value = sample_complex(field, [(3.5, 4.25)])[0]
    # interpolating the complex field shortens the vector slightly, the phase
    # stays the one of the point for a small ramp
    assert np.angle(value) == pytest.approx(0.1 * 4.25 + 0.05 * 3.5, abs=1e-3)
    assert abs(value) == pytest.approx(2.0, abs=0.01)
    assert sample_complex(field, [(5, 7)])[0] == pytest.approx(field[5, 7])
    with pytest.raises(ValueError, match="inside"):
        sample_complex(field, [(N, 0)])


def test_interpolation_never_uses_the_wrapped_phase():
    # a pixel pair across the +-pi jump: the complex mean has phase pi, the
    # mean of the wrapped phases would be 0
    field = np.ones((2, 2), complex)
    field[:, 0] = np.exp(1j * (math.pi - 0.1))
    field[:, 1] = np.exp(1j * (-math.pi + 0.1))
    phase = np.angle(sample_complex(field, [(0.5, 0.5)])[0])
    assert abs(abs(phase) - math.pi) < 1e-9


def test_circular_statistics_of_known_noise():
    rng = np.random.default_rng(0)
    sigma = 0.4
    phases = 3.0 + sigma * rng.standard_normal(20000)  # around the +-pi jump
    mean, r, std = circular_stats(np.angle(np.exp(1j * phases)))
    assert mean == pytest.approx(3.0, abs=0.01)
    assert r == pytest.approx(math.exp(-(sigma**2) / 2), abs=0.01)
    assert std == pytest.approx(sigma, abs=0.01)
    assert circular_stats([0.0, math.pi])[2] > 5  # R ~ 0


def test_series_with_drift_and_time():
    drift = 0.3  # rad per frame, beyond pi over the series
    times = 0.5 * np.arange(40)
    fields = [ramp_field(drift * k) for k in range(40)]
    probes = probe_series(
        fields, [(10, 10), (20.5, 3.25)], times_s=times, pixel_um=(0.2, 0.1)
    )
    assert len(probes) == 2
    for probe in probes:
        assert probe.drift_rad_per_frame == pytest.approx(drift, abs=1e-9)
        assert probe.drift_rad_per_s == pytest.approx(drift / 0.5, abs=1e-9)
        assert not probe.cancelled.any() and len(probe.phase_rad) == 40
        assert np.ptp(probe.phase_unwrapped_rad) == pytest.approx(39 * drift, abs=1e-6)
    assert probes[1].position_um == pytest.approx((4.1, 0.325))
    summary = probes[0].summary()
    assert summary["n_samples"] == 40 and summary["position_px"] == [10.0, 10.0]


def test_stable_and_random_points():
    rng = np.random.default_rng(1)
    fields = []
    for _ in range(200):
        field = ramp_field(0.05 * rng.standard_normal())
        field[0, 0] = np.exp(1j * rng.uniform(-math.pi, math.pi))  # random phase
        fields.append(field)
    stable, random = probe_series(fields, [(16, 16), (0, 0)])
    assert stable.resultant_length > 0.99 and stable.circular_std_rad < 0.07
    assert random.resultant_length < 0.2 and random.circular_std_rad > 1.5


def test_cancelled_samples_are_left_out():
    fields = []
    for k in range(10):
        field = ramp_field(0.2 * k)
        if k in (3, 7):  # corners of the probe with opposite phases
            field[4, 4], field[4, 5] = 1.0, -1.0
            field[5, 4], field[5, 5] = 1.0, -1.0
        fields.append(field)
    (probe,) = probe_series(fields, [(4.5, 4.5)])
    assert probe.cancelled.tolist() == [k in (3, 7) for k in range(10)]
    assert np.isnan(probe.phase_unwrapped_rad[[3, 7]]).all()
    assert probe.drift_rad_per_frame == pytest.approx(0.2, abs=1e-9)
    assert probe.summary()["n_cancelled"] == 2


def test_sliding_circular_mean():
    phases = np.concatenate([np.full(10, 3.1), np.full(10, -3.1)])  # across the jump
    mean, r = sliding_circular_mean(phases, 4)
    assert mean[0] == pytest.approx(3.1) and r[0] == pytest.approx(1.0)
    assert abs(abs(mean[11]) - math.pi) < 0.02  # 2 + 2 samples straddle pi
    assert mean[-1] == pytest.approx(-3.1)
    with pytest.raises(ValueError):
        sliding_circular_mean(phases, 0)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="At least one"):
        probe_series([], [(1, 1)])
    with pytest.raises(ValueError, match="shape"):
        probe_series([ramp_field(), np.ones((4, 4), complex)], [(1, 1)])
    with pytest.raises(ValueError, match="times"):
        probe_series([ramp_field()] * 3, [(1, 1)], times_s=[0, 1])
