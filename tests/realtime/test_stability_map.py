"""
Pixel-wise stability map |<U>| / <|U|> of a frame stack (K24).

For unit fields with Gaussian phase noise of standard deviation sigma per
pixel and frame, |E[exp(i theta)]| = exp(-sigma^2 / 2), so the stability of a
long stack approaches that value; with no noise it is 1.
"""

import numpy as np
import pytest
from synthetic_dhm import SyntheticDHM, make_config

from offaxisholo.realtime import ReconstructionResult, reconstruct_frames
from offaxisholo.realtime.accumulators import (
    BlockAccumulator,
    EMAAccumulator,
    SlidingAccumulator,
)


def noisy_fields(count, sigma, shape=(16, 16), seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(-np.pi, np.pi, shape)  # any fixed phase per pixel
    for _ in range(count):
        yield 2.0 * np.exp(1j * (base + sigma * rng.standard_normal(shape)))


@pytest.mark.parametrize("sigma", [0.0, 0.5, 1.0])
def test_block_stability_matches_the_phase_noise(sigma):
    acc = BlockAccumulator(np, track_magnitude=True)
    for field in noisy_fields(4000, sigma):
        acc.add(field)
    stability = acc.stability()
    assert stability.shape == (16, 16) and stability.dtype == np.float64
    assert stability.mean() == pytest.approx(np.exp(-(sigma**2) / 2), abs=0.01)
    assert acc.mean_magnitude() == pytest.approx(2.0)


def test_sliding_and_ema_follow_the_recent_frames():
    sliding = SlidingAccumulator(np, window=500, renorm_every=97, track_magnitude=True)
    ema = EMAAccumulator(np, alpha=0.005, track_magnitude=True)
    for sigma, seed in ((0.0, 1), (1.0, 2)):  # stable first, then noisy
        for field in noisy_fields(1500, sigma, seed=seed):
            sliding.add(field)
            ema.add(field)
    expected = np.exp(-0.5)
    assert sliding.stability().mean() == pytest.approx(expected, abs=0.02)
    assert ema.stability().mean() == pytest.approx(expected, abs=0.03)


def test_gated_frames_do_not_count():
    sliding = SlidingAccumulator(np, window=50, track_magnitude=True)
    ema = EMAAccumulator(np, alpha=0.1, track_magnitude=True)
    stable = next(noisy_fields(1, 0.0, seed=3))
    rng = np.random.default_rng(4)
    for k in range(60):
        rejected = k % 2 == 1
        field = (
            3.0 * np.exp(1j * rng.uniform(-np.pi, np.pi, (16, 16)))
            if rejected
            else stable
        )
        weight = np.asarray(0.0 if rejected else 1.0)
        sliding.add(field, weight)
        ema.add(field, weight)
    np.testing.assert_allclose(sliding.stability(), 1.0, atol=1e-12)
    np.testing.assert_allclose(ema.stability(), 1.0, atol=1e-12)


def test_stability_needs_tracking():
    acc = BlockAccumulator(np)
    acc.add(np.ones((4, 4), complex))
    with pytest.raises(RuntimeError, match="track_magnitude"):
        acc.stability()


def _config():
    return make_config(demod={"crop": 64, "radius": 20}, compensation={"ref_border": 8})


def test_result_carries_the_map_only_on_request():
    dhm = SyntheticDHM(seed=5)
    frames = list(dhm.frames(6, piston_std=0.5))  # piston jitter is corrected
    background = list(dhm.frames(4, obj=False))
    plain = reconstruct_frames(frames, background, _config())
    assert plain.stability is None
    assert [name for name, _ in plain.to_message()[1]] == ["phase_rad", "intensity_rel"]

    result = reconstruct_frames(
        frames, background, _config(), outputs=("phase", "stability")
    )
    assert result.stability.shape == result.phase_rad.shape
    assert result.stability.dtype == np.float32
    assert result.stability.min() > 0.999  # no noise: every frame has the same phase
    np.testing.assert_allclose(result.phase_rad, plain.phase_rad, atol=1e-6)

    header, buffers = result.to_message()
    assert header["buffers"][-1]["name"] == "stability"
    again = ReconstructionResult.from_message(header, buffers)
    np.testing.assert_array_equal(again.stability, result.stability)


def test_camera_noise_lowers_the_stability():
    dhm = SyntheticDHM(seed=6)
    background = list(dhm.frames(8, obj=False))
    quiet = reconstruct_frames(
        list(dhm.frames(8, noise=0.0)), background, _config(), outputs=("stability",)
    )
    noisy = reconstruct_frames(
        list(dhm.frames(8, noise=5.0)), background, _config(), outputs=("stability",)
    )
    assert noisy.stability.mean() < quiet.stability.mean() - 0.05
