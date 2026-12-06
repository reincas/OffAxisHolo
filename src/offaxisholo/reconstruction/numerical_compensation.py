"""
Numerical aberration compensation without a background hologram (P17).

The phase aberrations of the reconstructed field (residual carrier tilt,
wavefront curvature of the microscope objective, astigmatism, ...) are fitted
with low-order Zernike polynomials on the *unwrapped* phase of the field and
removed by multiplication with the conjugated phase mask:

    E_comp = E_obj * exp(-i * phi_fit)

This is the polynomial variant of the numerical parametric lens (Colomb et al.,
"Numerical parametric lens for shifting, magnification, and complete
aberration compensation in digital holographic microscopy", J. Opt. Soc. Am. A
23, 3177-3190 (2006); see also ``docs/reconstruction_order.md`` §6). It works
in the hologram plane, like the background compensation of
``HologramProcessor.compensate``, so that the propagation stays unchanged.

The fit must only see the flat surroundings of the structure. ``mask`` (True =
flat background) can be given; otherwise the structure is excluded
iteratively: pixels whose fit residual deviates from the median by more than
``outlier_sigma`` robust standard deviations (1.4826 * MAD) are dropped and
the fit is repeated. Without a known flat region the fit cannot tell a smooth,
large structure (e.g. a lens) from an aberration: such structures are
partly removed. The intensity is not changed (no amplitude correction, unlike
the division by the background field).

Lengths in pixels, axis 0 = y, axis 1 = x (as the rest of the package).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import backend
from ..analysis.wavefront import zernike_decompose, zernike_map
from .phaseUnwrapping import phase_unwrapping_fast2d

#: Default number of Noll modes: piston, tilts, defocus, both astigmatisms.
DEFAULT_MODES = 6


@dataclass
class NumericalCompensation:
    """
    Result of :func:`fit_aberration`.

    Attributes
    ----------
    aberration : ndarray
        Fitted aberration phase in rad on every pixel (namespace of the input).
    coefficients : dict
        Mode name -> coefficient in rad (Noll normalisation, unit RMS on the disc).
    fit_mask : ndarray of bool
        Pixels used in the last fit (True = treated as flat background).
    residual_rms : float
        RMS of unwrapped phase minus fit over ``fit_mask`` in rad.
    iterations : int
        Fits performed.
    center, radius
        Disc of the Zernike basis in pixels (covers the whole image).
    """

    aberration: object
    coefficients: dict
    fit_mask: np.ndarray
    residual_rms: float
    iterations: int
    center: tuple
    radius: float


def fit_aberration(field, mask=None, *, n_modes: int = DEFAULT_MODES,
                   iterations: int = 3, outlier_sigma: float = 3.0,
                   unwrapped_phase=None) -> NumericalCompensation:
    """
    Fit the phase aberration of a complex field with Zernike polynomials.

    Parameters
    ----------
    field : array_like
        Complex field in the hologram plane (NumPy or CuPy).
    mask : array_like of bool, optional
        Flat background (True) to fit on; default: every pixel, structure
        excluded iteratively.
    n_modes : int
        Number of Noll modes (default 6: up to the astigmatisms; 15 includes
        coma, trefoil, spherical and the secondary terms).
    iterations : int
        Maximum number of fits with outlier exclusion (1 = single fit).
    outlier_sigma : float
        Exclusion threshold in robust standard deviations of the residual.
    unwrapped_phase : array_like, optional
        Unwrapped phase of ``field`` if already known (default: Fast 2D).

    Returns
    -------
    NumericalCompensation

    Raises
    ------
    ValueError
        If ``field`` is not 2D, or too few pixels remain for the fit.
    """
    xp = backend.get_namespace(field)
    if field.ndim != 2:
        raise ValueError(f"2D field required, got shape {field.shape}")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if unwrapped_phase is None:
        unwrapped_phase = phase_unwrapping_fast2d(backend.angle(field))
    phase = np.asarray(backend.to_numpy(unwrapped_phase), dtype=float)
    ny, nx = phase.shape
    center = ((ny - 1) / 2.0, (nx - 1) / 2.0)
    radius = math.hypot(ny - 1, nx - 1) / 2.0 + 1e-9  # every pixel on the disc

    base = np.isfinite(phase)
    if mask is not None:
        base &= np.asarray(backend.to_numpy(mask), dtype=bool)
    used = base.copy()
    fit = None
    done = 0
    for done in range(1, iterations + 1):
        fit = zernike_decompose(phase, used, n_modes=n_modes, center=center,
                                radius=radius)
        model = np.asarray(
            zernike_map(fit.coefficients, phase.shape, center=center, radius=radius),
            dtype=float,
        )
        residual = phase - model
        values = residual[used]
        median = float(np.median(values))
        sigma = 1.4826 * float(np.median(np.abs(values - median)))
        if sigma == 0.0:
            break
        new = base & (np.abs(residual - median) <= outlier_sigma * sigma)
        if new.sum() < n_modes:
            raise ValueError("too few background pixels left for the fit")
        if np.array_equal(new, used):
            break
        used = new
    aberration = zernike_map(fit.coefficients, phase.shape, center=center, radius=radius)
    return NumericalCompensation(
        aberration=xp.asarray(aberration),
        coefficients=dict(zip(fit.names, (float(c) for c in fit.coefficients),
                              strict=True)),
        fit_mask=used,
        residual_rms=float(fit.residual_rms),
        iterations=done,
        center=center,
        radius=radius,
    )


def compensate_numerically(field, mask=None, **options):
    """
    Remove the fitted phase aberration from ``field``.

    Parameters
    ----------
    field : array_like
        Complex field in the hologram plane.
    mask, **options
        See :func:`fit_aberration`.

    Returns
    -------
    (ndarray, NumericalCompensation)
        Compensated field ``field * exp(-i * aberration)`` (same dtype and
        namespace) and the fit.
    """
    result = fit_aberration(field, mask, **options)
    xp = backend.get_namespace(field)
    correction = xp.exp(-1j * xp.asarray(result.aberration, dtype=field.real.dtype))
    return (field * correction).astype(field.dtype, copy=False), result
