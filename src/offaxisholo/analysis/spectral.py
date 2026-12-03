"""
Radially averaged power spectral density of a real map (P15).

Same normalisation as ``mira.noise.radial_psd`` (MI-31): the integral of the
2-D PSD over frequency equals the variance of the (detrended, masked) map
(Parseval); pixels outside the mask are set to zero after detrending and the
power is rescaled by the masked fraction. The FFT runs in the namespace of
the input (NumPy or CuPy); the radial binning on the host.
"""

from __future__ import annotations

import numpy as np

from .. import backend

DETREND = ("none", "piston", "plane")


def _detrended(xp, data, valid, detrend):
    if detrend == "none":
        return xp.where(valid, data, 0.0)
    weight = xp.astype(valid, xp.float64)
    count = float(xp.sum(weight))
    target = xp.where(valid, data, 0.0)
    if detrend == "piston":
        return xp.where(valid, data - float(xp.sum(target)) / count, 0.0)
    ny, nx = data.shape
    y = xp.arange(ny, dtype=xp.float64)[:, None] + xp.zeros((1, nx), dtype=xp.float64)
    x = xp.arange(nx, dtype=xp.float64)[None, :] + xp.zeros((ny, 1), dtype=xp.float64)
    columns = [weight, y * weight, x * weight]
    gram = xp.stack([xp.stack([xp.sum(a * b) for b in columns]) for a in columns])
    rhs = xp.stack([xp.sum(a * target) for a in columns])
    c = xp.linalg.solve(gram, rhs)
    return xp.where(valid, data - (c[0] + c[1] * y + c[2] * x), 0.0)


def radial_psd(values, pixel_um, mask=None, *, n_bins=32, detrend="plane"):
    """Radially averaged power spectral density of a real map (P15).

    Parameters
    ----------
    values : array_like
        Real 2D map (phase in rad, height in µm), NumPy or CuPy; NaN pixels are
        left out.
    pixel_um : sequence of float
        Pixel size ``(dy, dx)`` in µm.
    mask : array_like of bool, optional
        Region used; default all finite pixels.
    n_bins : int, optional
        Radial bins from 0 to the Nyquist frequency of the coarser axis.
    detrend : {"none", "piston", "plane"}, optional
        Removed (least squares over the region) before the FFT.

    Returns
    -------
    freq_per_um : numpy.ndarray
        Bin centres in 1/µm.
    psd : numpy.ndarray
        Mean PSD per bin in (unit of the input)² · µm²; NaN for empty bins.
    """
    if detrend not in DETREND:
        raise ValueError(f"detrend must be one of {DETREND}; got {detrend!r}.")
    xp = backend.get_namespace(values)
    data = xp.asarray(values, dtype=xp.float64)
    valid = xp.isfinite(data)
    if mask is not None:
        valid = valid & xp.asarray(mask, dtype=bool)
    patch = _detrended(xp, xp.where(valid, data, 0.0), valid, detrend)
    py, px = (float(v) for v in pixel_um)
    ny, nx = patch.shape
    fraction = max(float(xp.mean(xp.astype(valid, xp.float64))), 1e-12)
    spectrum = xp.abs(xp.fft.fft2(patch)) ** 2 * (py * px) / (ny * nx) / fraction
    spec = np.asarray(backend.to_numpy(spectrum))
    fy = np.fft.fftfreq(ny, py)[:, None]
    fx = np.fft.fftfreq(nx, px)[None, :]
    fr = np.hypot(fy, fx)
    edges = np.linspace(0.0, 0.5 / max(py, px), n_bins + 1)
    index = np.digitize(fr.ravel(), edges) - 1
    inside = (index >= 0) & (index < n_bins)
    sums = np.bincount(index[inside], spec.ravel()[inside], minlength=n_bins)
    counts = np.bincount(index[inside], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        psd = np.where(counts > 0, sums / counts, np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), psd
