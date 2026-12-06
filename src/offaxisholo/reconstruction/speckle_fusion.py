"""
Speckle fusion of reconstructed fields taken at several sample positions (P22).

Coherent noise of the DHM (speckle, parasitic fringes, dust in the beam path) is
fixed in the camera frame, the structure moves with the stage. Several fields of
the same structure taken at slightly shifted positions are therefore combined
as follows (maintainer method, decided 2026-12-06):

1. **Registration**: the sub-pixel shift of every field against the reference
   is the peak of the complex cross-correlation, refined with the upsampled
   matrix DFT of Guizar-Sicairos et al. (Opt. Lett. 33, 156, 2008). The
   correlation magnitude does not depend on the piston, so the piston needs no
   prior removal.
2. **Shift**: the field is moved by the Fourier shift theorem (exact for
   band-limited fields); the band that wraps around is marked invalid.
3. **Piston (and optional tilt)** against the reference in the common valid
   region, optionally restricted to a reference mask (substrate).
4. **Combination**: complex mean ``Σ U / n`` per pixel over the valid fields
   (decision M3: the phase of the product is the phase of the fused field),
   with a count per pixel and ``min_count``.

With ``iterations > 1`` every field is registered again against the fused
result of the previous pass, which removes the bias of a single noisy
reference.

Scope: all fields share one pixel grid and the shifts are small compared with
the field (a few µm). Stitching of tiles, stage-position priors, global
adjustment and products stay in MIRA (``mira.mosaic``, MI-30/MI-40); MIRA may
import this kernel (pattern of :mod:`offaxisholo.reconstruction.fieldops`).

The functions work with NumPy and CuPy arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .. import backend

__all__ = [
    "FusionResult",
    "fourier_shift",
    "fuse_fields",
    "fuse_processors",
    "register_shift",
]

_TWO_PI = 2.0 * math.pi


@dataclass
class FusionResult:
    """
    Result of :func:`fuse_fields`.

    Attributes
    ----------
    field : array
        Fused complex field; NaN where fewer than ``min_count`` fields are valid.
    count : array of int
        Number of valid fields per pixel.
    shifts_px : list of (float, float)
        Shift (row, column) of every input field against the reference, in
        pixels; the field was moved by the negative value.
    pistons_rad : list of float
        Piston removed from every field.
    tilts_rad_per_px : list of (float, float)
        Tilt (row, column) removed from every field (zeros without tilt fit).
    residuals_rad : list of float
        RMS of the wrapped phase difference to the reference after the
        correction, in the common valid region (a quality number per field).
    reference_index : int
        Index of the field used as reference in the first pass.
    iterations : int
        Number of registration passes.
    """

    field: object
    count: object
    shifts_px: list = field(default_factory=list)
    pistons_rad: list = field(default_factory=list)
    tilts_rad_per_px: list = field(default_factory=list)
    residuals_rad: list = field(default_factory=list)
    reference_index: int = 0
    iterations: int = 1

    @property
    def phase(self):
        """Wrapped phase of the fused field (NaN where invalid)."""
        return backend.angle(self.field)

    def to_record(self) -> dict:
        """Per-field numbers as a JSON-ready mapping (no arrays)."""
        return {
            "method": "speckle_fusion",
            "reference_index": int(self.reference_index),
            "iterations": int(self.iterations),
            "shifts_px": [[float(a), float(b)] for a, b in self.shifts_px],
            "pistons_rad": [float(p) for p in self.pistons_rad],
            "tilts_rad_per_px": [[float(a), float(b)] for a, b in self.tilts_rad_per_px],
            "residuals_rad": [float(r) for r in self.residuals_rad],
        }


# --------------------------------------------------------------- helpers
def _freq(n: int, xp):
    """Integer FFT frequencies of length n (numpy.fft.fftfreq(n) * n)."""
    return xp.fft.fftfreq(n) * n


def _tukey(n: int, alpha: float, xp):
    if alpha <= 0:
        return xp.ones(n)
    x = xp.arange(n) / max(n - 1, 1)
    w = xp.ones(n)
    edge = alpha / 2
    lo = x < edge
    hi = x > 1 - edge
    w[lo] = 0.5 * (1 + xp.cos(math.pi * (2 * x[lo] / alpha - 1)))
    w[hi] = 0.5 * (1 + xp.cos(math.pi * (2 * x[hi] / alpha - 2 / alpha + 1)))
    return w


def _upsampled_dft(data, region: int, factor: int, offset):
    """Matrix DFT of ``data`` on a ``region``² patch upsampled by ``factor``
    around ``offset`` (in upsampled pixels), Guizar-Sicairos et al. 2008."""
    xp = backend._native(data)
    rows, cols = data.shape
    k_col = xp.fft.ifftshift(xp.arange(cols)) - cols // 2
    k_row = xp.fft.ifftshift(xp.arange(rows)) - rows // 2
    x_col = xp.arange(region) - offset[1]
    x_row = xp.arange(region) - offset[0]
    col_kernel = xp.exp(-1j * _TWO_PI / (cols * factor) * xp.outer(k_col, x_col))
    row_kernel = xp.exp(-1j * _TWO_PI / (rows * factor) * xp.outer(x_row, k_row))
    return row_kernel @ data @ col_kernel


# ------------------------------------------------------------ public API
def register_shift(
    reference,
    moving,
    *,
    upsample: int = 20,
    window: float = 0.25,
    reference_valid=None,
    moving_valid=None,
):
    """
    Sub-pixel shift and piston of ``moving`` relative to ``reference``.

    Parameters
    ----------
    reference, moving : array
        Complex fields of equal shape (NaN is treated as 0).
    upsample : int
        Upsampling factor of the refinement: the precision is ``1 / upsample``
        pixels.
    window : float
        Tukey window parameter, applied over the bounding box of the valid
        pixels before the correlation (0 = none); it suppresses the edge
        discontinuity of non-periodic fields and of the valid region.
    reference_valid, moving_valid : array of bool, optional
        Valid pixels (default: finite values). The mean is taken over the valid
        pixels and the invalid ones are set to 0, so an invalid band fixed in
        the camera frame does not correlate at zero shift.

    Returns
    -------
    shift_px : (float, float)
        ``moving(r) ≈ reference(r - shift) · exp(i piston)``.
    piston_rad : float
        Phase of the correlation peak.
    peak : float
        Normalised correlation peak in [0, 1] (a confidence measure).
    """
    xp = backend._native(reference)
    if reference.shape != moving.shape:
        raise ValueError(f"shapes differ: {reference.shape} vs {moving.shape}")
    if upsample < 1:
        raise ValueError("upsample must be >= 1")
    rows, cols = reference.shape

    def _prepare(data, valid):
        data = xp.asarray(data, dtype=complex)
        if not bool(valid.any()):
            raise ValueError("a field has no valid pixel")
        # Tukey window over the bounding box of the valid pixels: the data go
        # smoothly to 0 at the edge of the valid region, so its border (fixed in
        # the camera frame) does not correlate at zero shift
        r_any = backend.to_numpy(valid.any(axis=1)).nonzero()[0]
        c_any = backend.to_numpy(valid.any(axis=0)).nonzero()[0]
        win = xp.zeros((rows, cols))
        r0, r1, c0, c1 = r_any[0], r_any[-1] + 1, c_any[0], c_any[-1] + 1
        win[r0:r1, c0:c1] = xp.outer(_tukey(r1 - r0, window, xp),
                                     _tukey(c1 - c0, window, xp))
        win = win * valid
        # the flat substrate carries no position information; its level is the
        # median (a mean would include the structure and leave a constant times
        # the fixed window, which correlates at zero shift)
        inside = data[valid]
        level = xp.median(inside.real) + 1j * xp.median(inside.imag)
        return xp.where(valid, data - level, 0) * win

    def _valid(data, valid):
        data = xp.asarray(data, dtype=complex)
        return xp.isfinite(data) if valid is None else xp.asarray(valid, bool)

    ref_valid = _valid(reference, reference_valid)
    mov_valid = _valid(moving, moving_valid)
    # stage 1: whole-pixel shift, each field windowed on its own valid region
    ref = _prepare(reference, ref_valid)
    mov = _prepare(moving, mov_valid)
    corr = xp.fft.ifft2(xp.fft.fft2(mov) * xp.conj(xp.fft.fft2(ref)))
    peak_index = int(xp.argmax(xp.abs(corr)))
    r0, c0 = divmod(peak_index, cols)
    k_r = r0 - rows if r0 > rows // 2 else r0
    k_c = c0 - cols if c0 > cols // 2 else c0
    # stage 2: move by whole pixels and window both fields on their common
    # region, so the fixed window adds no bias towards zero shift
    rolled = xp.roll(xp.asarray(moving, dtype=complex), (-k_r, -k_c), axis=(0, 1))
    rolled_valid = _valid_after_shift(mov_valid, (-k_r, -k_c))
    common = ref_valid & rolled_valid
    ref = _prepare(reference, common)
    mov = _prepare(rolled, common)
    product = xp.fft.fft2(mov) * xp.conj(xp.fft.fft2(ref))
    shift = np.zeros(2)
    peak_value = xp.sum(mov * xp.conj(ref))
    if upsample > 1:
        region = int(math.ceil(upsample * 1.5))
        centre = region // 2
        # the matrix DFT evaluates the inverse transform: conjugate in, conjugate out
        patch = xp.conj(_upsampled_dft(xp.conj(product), region, upsample,
                                       (centre, centre)))
        patch = patch / (rows * cols)
        index = int(xp.argmax(xp.abs(patch)))
        pr, pc = divmod(index, region)
        shift = (np.array([pr, pc], dtype=float) - centre) / upsample
        peak_value = patch[pr, pc]
    shift = shift + np.array([k_r, k_c], dtype=float)
    # circular correlation: corr(s) = Σ mov(r + s) conj(ref(r)) (Cauchy-Schwarz bound)
    norm = float(xp.sqrt(xp.sum(xp.abs(ref) ** 2) * xp.sum(xp.abs(mov) ** 2)))
    peak = float(abs(peak_value)) / norm if norm > 0 else 0.0
    piston = float(np.angle(complex(peak_value)))
    return (float(shift[0]), float(shift[1])), piston, min(peak, 1.0)


def fourier_shift(field_, shift_px):
    """
    Move a complex field by ``shift_px`` (row, column) pixels with the Fourier
    shift theorem: ``result(r) = field(r - shift)`` (periodic boundary).
    """
    xp = backend._native(field_)
    rows, cols = field_.shape
    ramp_r = xp.exp(-1j * _TWO_PI * shift_px[0] * _freq(rows, xp) / rows)
    ramp_c = xp.exp(-1j * _TWO_PI * shift_px[1] * _freq(cols, xp) / cols)
    return xp.fft.ifft2(xp.fft.fft2(field_) * xp.outer(ramp_r, ramp_c))


def _valid_after_shift(valid, shift_px):
    """Valid mask moved by the rounded shift, with the wrapped band removed."""
    xp = backend._native(valid)
    rows, cols = valid.shape
    moved = xp.roll(valid, (int(round(shift_px[0])), int(round(shift_px[1]))), axis=(0, 1))
    out = moved.copy()
    for axis, s, n in ((0, shift_px[0], rows), (1, shift_px[1], cols)):
        band = int(math.ceil(abs(s))) + 1 if abs(s) > 0 else 0
        if band == 0:
            continue
        band = min(band, n)
        index = [slice(None), slice(None)]
        index[axis] = slice(0, band) if s > 0 else slice(n - band, n)
        out[tuple(index)] = False
    return out


def _gradient_tilt(diff, weight):
    """Tilt (row, column) in rad/px of ``arg(diff)`` from the weighted mean
    phasor of neighbouring pixels (no unwrapping; valid for |tilt| < π/px)."""
    xp = backend._native(diff)
    w_r = weight[1:, :] * weight[:-1, :]
    w_c = weight[:, 1:] * weight[:, :-1]
    t_r = complex(xp.sum(w_r * diff[1:, :] * xp.conj(diff[:-1, :])))
    t_c = complex(xp.sum(w_c * diff[:, 1:] * xp.conj(diff[:, :-1])))
    return float(np.angle(t_r)), float(np.angle(t_c))


def fuse_fields(
    fields: Sequence,
    *,
    reference_index: int = 0,
    reference_mask=None,
    fit_tilt: bool = False,
    upsample: int = 20,
    window: float = 0.25,
    border_px: int = 0,
    min_count: int = 1,
    iterations: int = 1,
) -> FusionResult:
    """
    Speckle fusion of complex fields of the same structure at shifted positions.

    Parameters
    ----------
    fields : sequence of array
        Reconstructed complex fields (same shape, same propagation distance);
        NaN marks invalid pixels.
    reference_index : int
        Field used as reference of the first pass (its frame is the frame of
        the result).
    reference_mask : array of bool, optional
        Region (in the reference frame) used for the piston / tilt fit, e.g.
        the substrate; default the whole common valid region.
    fit_tilt : bool
        Also remove a tilt per field.
    upsample : int
        Sub-pixel precision ``1 / upsample`` of the registration.
    window : float
        Tukey window parameter of the registration (see :func:`register_shift`).
    border_px : int
        Band discarded at every field edge before the fusion.
    min_count : int
        Pixels covered by fewer valid fields are NaN in the result.
    iterations : int
        Registration passes; from the second pass on, the reference is the
        fused field of the previous pass.

    Returns
    -------
    FusionResult
    """
    if len(fields) == 0:
        raise ValueError("no fields to fuse")
    if not 0 <= reference_index < len(fields):
        raise ValueError(f"reference_index {reference_index} out of range")
    if min_count < 1 or iterations < 1:
        raise ValueError("min_count and iterations must be >= 1")
    shape = fields[0].shape
    if any(f.shape != shape for f in fields):
        raise ValueError("all fields must have the same shape")
    if border_px < 0 or 2 * border_px >= min(shape):
        raise ValueError("border_px removes the whole field")
    xp = backend._native(fields[0])
    if reference_mask is not None:
        reference_mask = xp.asarray(reference_mask, dtype=bool)
        if reference_mask.shape != shape:
            raise ValueError("reference_mask does not match the fields")

    prepared = []
    for f in fields:
        f = xp.asarray(f, dtype=complex)
        valid = xp.isfinite(f)
        if border_px:
            valid[:border_px, :] = valid[-border_px:, :] = False
            valid[:, :border_px] = valid[:, -border_px:] = False
        prepared.append((xp.where(valid, f, 0), valid))

    reference, ref_valid = prepared[reference_index]
    result = None
    for _ in range(iterations):
        acc = xp.zeros(shape, dtype=complex)
        count = xp.zeros(shape, dtype=int)
        shifts, pistons, tilts, residuals = [], [], [], []
        rows, cols = xp.indices(shape)
        for f, valid in prepared:
            shift, _, _ = register_shift(
                reference, f, upsample=upsample, window=window,
                reference_valid=ref_valid, moving_valid=valid,
            )
            back = (-shift[0], -shift[1])
            tilt = (0.0, 0.0)
            if fit_tilt:
                # the tilt does not change with the shift: estimate it on the
                # field moved by whole pixels and remove it before the Fourier
                # shift (a ramp that is not periodic would ring); a tilt also
                # biases the registration, so register the levelled field again
                step = (int(round(back[0])), int(round(back[1])))
                rolled = xp.roll(f, step, axis=(0, 1))
                region = _valid_after_shift(valid, step) & ref_valid
                if reference_mask is not None:
                    region = region & reference_mask
                tilt = _gradient_tilt(rolled * xp.conj(reference),
                                      region * xp.abs(reference))
                f = f * xp.exp(-1j * (tilt[0] * rows + tilt[1] * cols))
                shift, _, _ = register_shift(
                    reference, f, upsample=upsample, window=window,
                    reference_valid=ref_valid, moving_valid=valid,
                )
                back = (-shift[0], -shift[1])
            moved = fourier_shift(f, back)
            moved_valid = _valid_after_shift(valid, back)
            common = moved_valid & ref_valid
            if reference_mask is not None:
                common = common & reference_mask
            if not bool(common.any()):
                raise ValueError("a field has no common valid region with the reference")
            weight = common * xp.abs(reference)
            if fit_tilt:
                # residual tilt after the sub-pixel alignment (small: no ringing)
                extra = _gradient_tilt(moved * xp.conj(reference), weight)
                moved = moved * xp.exp(-1j * (extra[0] * rows + extra[1] * cols))
                tilt = (tilt[0] + extra[0], tilt[1] + extra[1])
            diff = moved * xp.conj(reference)
            piston = float(np.angle(complex(xp.sum(weight * diff))))
            moved = moved * np.exp(-1j * piston)
            res = backend.angle(moved * xp.conj(reference))[common]
            residuals.append(float(xp.sqrt(xp.mean(res**2))))
            acc += xp.where(moved_valid, moved, 0)
            count += moved_valid
            shifts.append(shift)
            pistons.append(piston)
            tilts.append(tilt)
        fused = xp.where(count >= min_count, acc / xp.maximum(count, 1), xp.nan + 0j)
        result = FusionResult(
            field=fused,
            count=count,
            shifts_px=shifts,
            pistons_rad=pistons,
            tilts_rad_per_px=tilts,
            residuals_rad=residuals,
            reference_index=reference_index,
            iterations=iterations,
        )
        ref_valid = count >= min_count
        reference = xp.where(ref_valid, fused, 0)
    return result


def fuse_processors(processors: Sequence, **kwargs) -> FusionResult:
    """
    Speckle fusion of the reconstructed fields of several ``HologramProcessor``
    runs (one per sample position, same parameters and propagation distance).

    Parameters
    ----------
    processors : sequence
        Objects with the attribute ``field_reconstructed`` (after ``run()``).
    **kwargs
        Passed to :func:`fuse_fields`.

    Returns
    -------
    FusionResult
    """
    fields = []
    for i, proc in enumerate(processors):
        field_ = getattr(proc, "field_reconstructed", None)
        if field_ is None:
            raise ValueError(f"processor {i} has no reconstructed field (run() first)")
        fields.append(field_)
    return fuse_fields(fields, **kwargs)
