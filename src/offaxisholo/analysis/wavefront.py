"""
Zernike decomposition of a map on a (masked) circular aperture (P15).

Polynomials in Noll's ordering and normalisation (Noll 1976): ``Z_j`` has unit
RMS over the unit disc, ``j = 1`` is piston. Even ``j`` with ``m != 0`` use
``cos(m theta)``, odd ``j`` ``sin(m theta)``; ``theta`` is measured from the
+x axis (axis 1) towards +y (axis 0), so ``tilt_x`` grows with x.

The coefficients are least-squares fits over the valid pixels and carry the
unit of the input (rad for a phase, µm for a height or error map). On a
discrete or partly masked aperture the polynomials are not exactly
orthogonal; the least-squares fit is still exact for maps made of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import backend

#: Names of the first Noll modes (j = 1 … 15)
NOLL_NAMES = {
    1: "piston",
    2: "tilt_x",
    3: "tilt_y",
    4: "defocus",
    5: "astigmatism_45",
    6: "astigmatism_0",
    7: "coma_y",
    8: "coma_x",
    9: "trefoil_y",
    10: "trefoil_x",
    11: "spherical",
    12: "secondary_astigmatism_0",
    13: "secondary_astigmatism_45",
    14: "quadrafoil_0",
    15: "quadrafoil_45",
}


def noll_to_nm(j: int) -> tuple[int, int]:
    """Radial order ``n`` and signed azimuthal frequency ``m`` of Noll index ``j``.

    ``m > 0`` means ``cos(m theta)``, ``m < 0`` ``sin(|m| theta)``.
    """
    if j < 1:
        raise ValueError("Noll indices start at 1.")
    n, rest = 0, j - 1
    while rest > n:
        n += 1
        rest -= n
    m = (n % 2) + 2 * ((rest + ((n + 1) % 2)) // 2)
    return n, (-m if j % 2 else m) if m else 0


def _mode_name(j: int) -> str:
    return NOLL_NAMES.get(j, f"Z{j}")


def _radial(xp, n: int, m: int, rho):
    out = xp.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        coefficient = (
            (-1) ** k
            * math.factorial(n - k)
            / (
                math.factorial(k)
                * math.factorial((n + m) // 2 - k)
                * math.factorial((n - m) // 2 - k)
            )
        )
        out = out + coefficient * rho ** (n - 2 * k)
    return out


def _zernike(xp, j: int, rho, theta):
    n, m = noll_to_nm(j)
    radial = _radial(xp, n, abs(m), rho)
    if m == 0:
        return math.sqrt(n + 1) * radial
    factor = math.sqrt(2 * (n + 1))
    if m > 0:
        return factor * radial * xp.cos(m * theta)
    return factor * radial * xp.sin(-m * theta)


def _polar(xp, shape, center, radius, like):
    ny, nx = shape
    y = xp.arange(ny, dtype=like.dtype)[:, None]
    x = xp.arange(nx, dtype=like.dtype)[None, :]
    dy, dx = (y - center[0]) / radius, (x - center[1]) / radius
    return xp.sqrt(dy**2 + dx**2), xp.atan2(dy, dx)


def zernike_map(coefficients, shape, *, center=None, radius=None, xp=None):
    """Map ``sum_j c_j Z_j`` on a grid (NaN outside the unit disc).

    Parameters
    ----------
    coefficients : dict or sequence
        Noll index or mode name → coefficient, or a sequence for j = 1, 2, ….
    shape : tuple of int
        (ny, nx).
    center : tuple of float, optional
        Disc centre ``(y, x)`` in pixels; default the grid centre.
    radius : float, optional
        Disc radius in pixels; default ``min(ny, nx) / 2``.
    xp : module, optional
        Array namespace; default NumPy.
    """
    xp = xp if xp is not None else backend.namespace("numpy")
    ny, nx = shape
    center = ((ny - 1) / 2, (nx - 1) / 2) if center is None else center
    radius = min(ny, nx) / 2 if radius is None else float(radius)
    rho, theta = _polar(xp, shape, center, radius, xp.zeros(1, dtype=xp.float64))
    if not isinstance(coefficients, dict):
        coefficients = {j + 1: c for j, c in enumerate(coefficients)}
    by_name = {name: j for j, name in NOLL_NAMES.items()}
    out = xp.zeros(shape, dtype=xp.float64)
    for key, value in coefficients.items():
        j = by_name[key] if isinstance(key, str) else int(key)
        out = out + float(value) * _zernike(xp, j, rho, theta)
    return xp.where(rho <= 1.0, out, xp.nan)


@dataclass
class ZernikeFit:
    """Result of :func:`zernike_decompose`.

    Parameters
    ----------
    noll : list of int
        Noll indices of the fitted modes (1 … n_modes).
    names : list of str
        Mode names (``NOLL_NAMES``, else ``Z<j>``).
    coefficients : numpy.ndarray
        Fitted coefficients in the unit of the input.
    variance_share : numpy.ndarray
        ``c_j**2`` divided by the variance of the input over the valid pixels
        (piston excluded, 0 for j = 1); exact for an orthonormal sampling,
        approximate on a masked aperture.
    residual_rms : float
        RMS of input − fit over the valid pixels.
    fitted : array
        Fitted map, NaN outside the valid pixels (namespace of the input).
    center : tuple of float
        Disc centre ``(y, x)`` in pixels.
    radius : float
        Disc radius in pixels.
    n_valid : int
        Number of pixels used.
    """

    noll: list
    names: list
    coefficients: np.ndarray
    variance_share: np.ndarray
    residual_rms: float
    fitted: object
    center: tuple
    radius: float
    n_valid: int

    def as_dict(self) -> dict:
        """Mode name → coefficient."""
        return {
            name: float(c)
            for name, c in zip(self.names, self.coefficients, strict=True)
        }


def zernike_decompose(values, mask=None, *, n_modes=15, center=None, radius=None):
    """Least-squares Zernike decomposition of a map on a circular aperture (P15).

    Parameters
    ----------
    values : array_like
        Real 2D map (phase in rad, height or error in µm), NumPy or CuPy;
        NaN pixels are ignored.
    mask : array_like of bool, optional
        Aperture / valid pixels; default all finite pixels.
    n_modes : int, optional
        Number of Noll modes (default 15, up to the quadrafoils).
    center : tuple of float, optional
        Disc centre ``(y, x)`` in pixels; default the centroid of the valid
        pixels.
    radius : float, optional
        Disc radius in pixels; default the largest distance of a valid pixel
        from the centre (every valid pixel lies on the disc).

    Returns
    -------
    ZernikeFit

    Raises
    ------
    ValueError
        Fewer valid pixels than modes, or a non-positive radius.
    """
    xp = backend.get_namespace(values)
    data = xp.asarray(values, dtype=xp.float64)
    valid = xp.isfinite(data)
    if mask is not None:
        valid = valid & xp.asarray(mask, dtype=bool)
    ny, nx = data.shape
    y = xp.arange(ny, dtype=xp.float64)[:, None] + xp.zeros((1, nx), dtype=xp.float64)
    x = xp.arange(nx, dtype=xp.float64)[None, :] + xp.zeros((ny, 1), dtype=xp.float64)
    weight = xp.astype(valid, xp.float64)
    count = float(xp.sum(weight))
    if count < n_modes:
        raise ValueError(f"{int(count)} valid pixels for {n_modes} modes.")
    if center is None:
        center = (float(xp.sum(y * weight)) / count, float(xp.sum(x * weight)) / count)
    if radius is None:
        distance = xp.sqrt((y - center[0]) ** 2 + (x - center[1]) ** 2)
        radius = float(xp.max(xp.where(valid, distance, 0.0)))
    if not radius > 0:
        raise ValueError("The aperture radius must be positive.")
    rho, theta = _polar(xp, (ny, nx), center, radius, data)
    valid = valid & (rho <= 1.0 + 1e-12)
    weight = xp.astype(valid, xp.float64)
    target = xp.where(valid, data, 0.0)
    noll = list(range(1, n_modes + 1))
    basis = [xp.where(valid, _zernike(xp, j, rho, theta), 0.0) for j in noll]
    gram = xp.stack(
        [xp.stack([xp.sum(a * b) for b in basis]) for a in basis]
    )  # normal equations: small (n_modes²), solved on the device
    rhs = xp.stack([xp.sum(a * target) for a in basis])
    coefficients = xp.linalg.solve(gram, rhs)
    fitted = sum(c * z for c, z in zip(coefficients, basis, strict=True))
    n_valid = float(xp.sum(weight))
    residual = xp.where(valid, target - fitted, 0.0)
    residual_rms = math.sqrt(float(xp.sum(residual**2)) / n_valid)
    mean = float(xp.sum(target)) / n_valid
    variance = float(xp.sum(xp.where(valid, (target - mean) ** 2, 0.0))) / n_valid
    host = np.asarray(backend.to_numpy(coefficients), dtype=float)
    share = np.where(
        np.asarray(noll) == 1, 0.0, host**2 / variance if variance else 0.0
    )
    return ZernikeFit(
        noll=noll,
        names=[_mode_name(j) for j in noll],
        coefficients=host,
        variance_share=share,
        residual_rms=residual_rms,
        fitted=xp.where(valid, fitted, xp.nan),
        center=(float(center[0]), float(center[1])),
        radius=float(radius),
        n_valid=int(n_valid),
    )
