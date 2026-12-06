"""
Speckle fusion of shifted fields (P22) on synthetic data.

The structure is a smooth, band-limited phase object; it is moved by known
sub-pixel shifts with the Fourier shift theorem. The coherent noise is fixed in
the camera frame (it does not move with the structure), so after the alignment
it decorrelates and the fusion reduces it.
"""

import numpy as np
import pytest

from offaxisholo.reconstruction.speckle_fusion import (
    FusionResult,
    fourier_shift,
    fuse_fields,
    fuse_processors,
    register_shift,
)

N = 128
SHIFTS = [(0.0, 0.0), (2.3, -1.7), (-3.6, 0.4), (1.25, 3.8), (-0.8, -2.9),
          (3.1, 2.2), (-2.4, -3.3), (0.6, 1.9), (-1.5, 2.7)]  # 9 positions (M4)


def _structure():
    """Smooth phase object (rad): three Gaussian bumps of 1–2 rad."""
    y, x = np.indices((N, N), dtype=float)
    phase = np.zeros((N, N))
    for cy, cx, s, a in ((50, 60, 9, 2.0), (80, 40, 6, 1.2), (70, 85, 12, 1.5)):
        phase += a * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s**2))
    return np.exp(1j * phase)


def _speckle(rng, sigma):
    """Coherent noise fixed in the camera frame: smooth complex multiplicative."""
    from scipy.ndimage import gaussian_filter

    noise = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    noise = gaussian_filter(noise.real, 1.0) + 1j * gaussian_filter(noise.imag, 1.0)
    noise /= np.std(noise)
    return np.exp(1j * sigma * noise.real) * (1 + 0.1 * sigma * noise.imag)


def _captures(pistons, tilts=None, speckle=None, rng=None):
    base = _structure()
    fields = []
    y, x = np.indices((N, N), dtype=float)
    for i, (shift, piston) in enumerate(zip(SHIFTS, pistons)):
        f = fourier_shift(base, shift) * np.exp(1j * piston)
        if tilts is not None:
            f = f * np.exp(1j * (tilts[i][0] * y + tilts[i][1] * x))
        if speckle is not None:
            f = f * speckle[i]
        fields.append(f)
    return base, fields


def _rms_phase_error(field, truth, mask):
    diff = np.angle(field * np.conj(truth))[mask]
    diff -= np.angle(np.mean(np.exp(1j * diff)))
    return float(np.sqrt(np.mean(np.angle(np.exp(1j * diff)) ** 2)))


def test_register_shift_recovers_subpixel_shift_and_piston():
    base = _structure()
    moving = fourier_shift(base, (2.35, -1.65)) * np.exp(1j * 0.9)
    shift, piston, peak = register_shift(base, moving, upsample=50, window=0.0)
    np.testing.assert_allclose(shift, (2.35, -1.65), atol=0.02)  # 1/50 px grid
    assert piston == pytest.approx(0.9, abs=0.02)
    assert peak > 0.95


def test_fourier_shift_round_trip_is_exact():
    base = _structure()
    back = fourier_shift(fourier_shift(base, (1.3, -2.7)), (-1.3, 2.7))
    np.testing.assert_allclose(back, base, atol=1e-12)


def test_fusion_without_noise_reproduces_the_structure():
    pistons = np.linspace(-2.5, 2.8, len(SHIFTS))
    base, fields = _captures(pistons)
    result = fuse_fields(fields, upsample=50, border_px=6)
    assert isinstance(result, FusionResult)
    for got, want in zip(result.shifts_px, SHIFTS):
        np.testing.assert_allclose(got, want, atol=0.03)
    # pistons relative to field 0
    np.testing.assert_allclose(
        np.angle(np.exp(1j * (np.array(result.pistons_rad) - (pistons - pistons[0])))),
        0.0, atol=0.02,
    )
    inner = result.count == len(SHIFTS)
    assert inner.sum() > 0.7 * N * N
    reference = base * np.exp(1j * pistons[0])
    # residual of a 1/50 px registration on a smooth object
    assert _rms_phase_error(result.field, reference, inner) < 5e-3
    assert np.isnan(result.field[~(result.count >= 1)]).all()


def test_fusion_reduces_camera_fixed_speckle():
    rng = np.random.default_rng(22)
    speckle = [_speckle(rng, 0.3) for _ in SHIFTS]
    base, fields = _captures(np.zeros(len(SHIFTS)), speckle=speckle)
    single = fields[0]
    result = fuse_fields(fields, border_px=6, iterations=2)
    inner = result.count == len(SHIFTS)
    err_single = _rms_phase_error(single, base, inner)
    err_fused = _rms_phase_error(result.field, base, inner)
    # independent noise: ≈ 1/√9 = 0.33; speckle correlation and alignment
    # residual leave some margin
    assert err_fused < 0.5 * err_single
    record = result.to_record()
    assert record["method"] == "speckle_fusion" and len(record["shifts_px"]) == 9


@pytest.mark.parametrize(
    "scale, tol_rad",
    [
        # up to 1 rad over the field (typical residual tilt of a stage move)
        (0.001, 0.01),
        # up to 4 rad over the field: the Fourier shift of what remains of a
        # non-periodic ramp leaves a larger residual
        (0.004, 0.03),
    ],
)
def test_fusion_removes_tilt_when_asked(scale, tol_rad):
    tilts = [(0.0, 0.0)] + [(scale * i, -0.75 * scale * i) for i in range(1, len(SHIFTS))]
    base, fields = _captures(np.zeros(len(SHIFTS)), tilts=tilts)
    result = fuse_fields(fields, fit_tilt=True, upsample=50, border_px=6)
    inner = result.count == len(SHIFTS)
    assert _rms_phase_error(result.field, base, inner) < tol_rad
    for got, want in zip(result.tilts_rad_per_px, tilts):
        np.testing.assert_allclose(got, want, atol=1e-3)


def test_reference_mask_restricts_the_piston_fit():
    pistons = np.array([0.0, 1.0, -1.0, 0.5, 2.0, -2.0, 0.3, -0.3, 1.5])
    base, fields = _captures(pistons)
    mask = np.zeros((N, N), bool)
    mask[5:25, 5:25] = True  # substrate corner, no structure
    result = fuse_fields(fields, reference_mask=mask, upsample=50,
                         border_px=6)
    np.testing.assert_allclose(
        np.angle(np.exp(1j * (np.array(result.pistons_rad) - pistons))), 0.0, atol=0.03
    )


def test_min_count_and_invalid_pixels():
    base, fields = _captures(np.zeros(len(SHIFTS)))
    fields[1] = fields[1].copy()
    fields[1][:, :40] = np.nan
    result = fuse_fields(fields, min_count=len(SHIFTS), border_px=6)
    assert np.isnan(result.field[result.count < len(SHIFTS)]).all()
    assert (result.count[:, 50:-50] == len(SHIFTS)).any()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"reference_index": 9}, "out of range"),
        ({"min_count": 0}, ">= 1"),
        ({"border_px": 64}, "whole field"),
    ],
)
def test_invalid_arguments(kwargs, message):
    _, fields = _captures(np.zeros(len(SHIFTS)))
    with pytest.raises(ValueError, match=message):
        fuse_fields(fields, **kwargs)


def test_empty_and_mismatched_inputs():
    with pytest.raises(ValueError, match="no fields"):
        fuse_fields([])
    with pytest.raises(ValueError, match="same shape"):
        fuse_fields([np.ones((8, 8), complex), np.ones((8, 9), complex)])


def test_fuse_processors_uses_the_reconstructed_fields():
    from types import SimpleNamespace

    _, fields = _captures(np.zeros(len(SHIFTS)))
    procs = [SimpleNamespace(field_reconstructed=f) for f in fields]
    direct = fuse_fields(fields, border_px=6)
    via = fuse_processors(procs, border_px=6)
    np.testing.assert_allclose(via.field, direct.field, equal_nan=True)
    with pytest.raises(ValueError, match=r"run\(\) first"):
        fuse_processors([SimpleNamespace(field_reconstructed=None)])


@pytest.mark.gpu
def test_cupy_parity():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # pragma: no cover - no CUDA device
        pytest.skip("no CUDA device")
    _, fields = _captures(np.linspace(0, 1, len(SHIFTS)))
    cpu = fuse_fields(fields, border_px=6)
    gpu = fuse_fields([cp.asarray(f) for f in fields], border_px=6)
    np.testing.assert_allclose(cp.asnumpy(gpu.field), cpu.field, atol=1e-9,
                               equal_nan=True)
