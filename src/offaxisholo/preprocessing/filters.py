"""
Built-in hologram filters (P21, maintainer decision 2026-12-06).

Three filters on the raw 2D hologram, registered in :mod:`offaxisholo.preprocessing`
under the names ``"median"``, ``"gaussian"`` and ``"hot_pixel"``. Each returns a
new floating-point array of the same shape (real dtype of the active precision)
and works with NumPy and CuPy.

A low-pass filter also attenuates the carrier fringes that hold the first
order: keep the kernel small against the fringe period. On a synthetic
hologram with a period of 2.8 px, ``gaussian`` with ``sigma`` 0.5 changes the
phase by 0.8 mrad RMS and ``sigma`` 1.0 by 13 mrad, while a 3 × 3 ``median``
destroys the fringes (1.3 rad); the median needs a period of several pixels.
Hot pixels are best taken from dark or flat frames (:func:`hot_pixel_map`),
because the fringes hide them in the hologram. The maintainer expects little
from the hot-pixel filter; it is evaluated on the golden base.
"""

from __future__ import annotations

from .. import backend

#: Scale factor from the median absolute deviation to the standard deviation
#: of a normal distribution.
MAD_TO_SIGMA = 1.4826


def _as_float(data):
    xp = backend._native(data)
    return xp.asarray(data, dtype=backend.real_dtype(xp))


def median(data, size: int = 3):
    """
    Median filter of the hologram.

    Parameters
    ----------
    data : array
        2D real hologram.
    size : int
        Edge length of the square window in pixels (odd, >= 1).

    Returns
    -------
    array
        Filtered hologram (floating point, same shape); edges reflected.
    """
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be an odd integer >= 1")
    return backend._ndimage(data).median_filter(_as_float(data), size=size, mode="reflect")


def gaussian(data, sigma: float = 1.0):
    """
    Gaussian low-pass filter of the hologram.

    Parameters
    ----------
    data : array
        2D real hologram.
    sigma : float
        Standard deviation of the kernel in pixels (> 0).

    Returns
    -------
    array
        Filtered hologram (floating point, same shape); edges reflected.
    """
    if not sigma > 0:
        raise ValueError("sigma must be > 0")
    return backend.gaussian_filter(_as_float(data), sigma, mode="reflect")


def hot_pixel_map(frames, threshold: float = 8.0, size: int = 5):
    """
    Map of hot (or dead) camera pixels from dark or flat frames.

    Take the frames with the laser off (dark) or on an empty, defocused field
    (flat): both are smooth, so a defective pixel stands out against the median
    of its neighbourhood. Carrier fringes would hide them, which is why the map
    is not taken from holograms.

    Parameters
    ----------
    frames : array
        One frame (2D) or a stack (N, rows, cols); the stack is averaged first.
    threshold : float
        Outlier threshold in robust standard deviations of the deviation from
        the local median (> 0).
    size : int
        Edge length of the median window (odd, >= 3).

    Returns
    -------
    array of bool
        True for defective pixels; store it with the camera (it does not change
        between captures) and pass it as ``mask`` to :func:`hot_pixel`.
    """
    if size < 3 or size % 2 == 0:
        raise ValueError("size must be an odd integer >= 3")
    if not threshold > 0:
        raise ValueError("threshold must be > 0")
    xp = backend._native(frames)
    values = _as_float(frames)
    if values.ndim == 3:
        values = values.mean(axis=0)
    elif values.ndim != 2:
        raise ValueError("frames must be 2D or a stack (N, rows, cols)")
    return _outliers(values, size, threshold, xp)[0]


def _outliers(values, size, threshold, xp):
    local = backend._ndimage(values).median_filter(values, size=size, mode="reflect")
    deviation = values - local
    centre = xp.median(deviation)
    sigma = MAD_TO_SIGMA * xp.median(xp.abs(deviation - centre))
    if float(sigma) == 0.0:
        # flat neighbourhoods: any deviation is an outlier
        return deviation != centre, local
    return xp.abs(deviation - centre) > threshold * sigma, local


def hot_pixel(data, mask=None, size: int = 3, threshold: float | None = None):
    """
    Replace hot or dead camera pixels by the median of their neighbourhood.

    Two ways to find them:

    - ``mask`` (recommended): a map from dark or flat frames
      (:func:`hot_pixel_map`); only these pixels change.
    - ``threshold``: detection on the hologram itself (deviation from the local
      median above ``threshold`` robust standard deviations). On holograms the
      carrier fringes make the deviations heavy-tailed, so only very strong
      outliers can be told apart; use a high threshold (≥ 10) and check how
      many pixels change.

    Parameters
    ----------
    data : array
        2D real hologram.
    mask : array of bool, optional
        Defective pixels (same shape as ``data``).
    size : int
        Edge length of the median window (odd, >= 3).
    threshold : float, optional
        Detection threshold in robust standard deviations (> 0); used only
        without ``mask``.

    Returns
    -------
    array
        Hologram with the defective pixels replaced (floating point, same shape).

    Raises
    ------
    ValueError
        Without ``mask`` and ``threshold``, or for invalid options.
    """
    if size < 3 or size % 2 == 0:
        raise ValueError("size must be an odd integer >= 3")
    xp = backend._native(data)
    values = _as_float(data)
    if mask is not None:
        mask = xp.asarray(mask, dtype=bool)
        if mask.shape != values.shape:
            raise ValueError(f"mask shape {mask.shape} does not match the hologram {values.shape}")
        local = backend._ndimage(values).median_filter(values, size=size, mode="reflect")
        return xp.where(mask, local, values)
    if threshold is None:
        raise ValueError("hot_pixel needs a mask (hot_pixel_map) or a detection threshold")
    if not threshold > 0:
        raise ValueError("threshold must be > 0")
    outlier, local = _outliers(values, size, threshold, xp)
    return xp.where(outlier, local, values)


#: Built-in filters registered by :mod:`offaxisholo.preprocessing` (name -> function).
BUILTIN_FILTERS = {"median": median, "gaussian": gaussian, "hot_pixel": hot_pixel}

__all__ = ["BUILTIN_FILTERS", "MAD_TO_SIGMA", "gaussian", "hot_pixel", "hot_pixel_map", "median"]
