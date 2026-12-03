"""
Point probes: phase time series at chosen points with circular statistics (K25).

A diagnostic for drift and vibrations (the live plot of a measuring station),
after the colleague's ``point_stability`` (``60_Physik_Vergleich.md`` P4).
Binding rules:

* the complex field is interpolated (bilinear), never the wrapped phase;
* statistics are circular: mean angle and resultant length
  ``R = |<exp(i phi)>|``, circular standard deviation ``sqrt(-2 ln R)``;
* cancellation test: a sample whose interpolated magnitude is below
  ``cancel_ratio`` times the weighted mean magnitude of its four corner pixels
  is rejected (the corners cancel, the phase is not defined there); the
  statistics use the accepted samples only.

Inputs are complex fields of frames (piston-corrected ``U``) or of results;
NumPy or CuPy (copied to the host once per call; not for the hot path).
Points are ``(y, x)`` in pixels of the field grid (axis 0 = y).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import backend

#: Default ratio |interpolated| / mean |corner pixels| below which a sample is cancelled
CANCEL_RATIO = 0.1


def sample_complex(field, points_yx, *, with_corner_magnitude=False):
    """Bilinear interpolation of a complex field at sub-pixel points.

    Parameters
    ----------
    field : array_like
        Complex 2D field (NumPy or CuPy).
    points_yx : array_like
        (k, 2) points ``(y, x)`` in pixels; ``0 <= y <= ny - 1``,
        ``0 <= x <= nx - 1``.

    with_corner_magnitude : bool, optional
        Also return the bilinearly weighted mean |field| of the four corner
        pixels (for the cancellation test).

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray
        (k,) complex samples; with ``with_corner_magnitude`` also the (k,)
        corner magnitudes.

    Raises
    ------
    ValueError
        For a point outside the field.
    """
    data = np.asarray(backend.to_numpy(field))
    points = np.atleast_2d(np.asarray(points_yx, dtype=float))
    ny, nx = data.shape
    y, x = points[:, 0], points[:, 1]
    if np.any((y < 0) | (y > ny - 1) | (x < 0) | (x > nx - 1)):
        raise ValueError(
            f"Probe points must lie inside the field (0..{ny - 1}, 0..{nx - 1})."
        )
    y0 = (
        np.minimum(np.floor(y).astype(int), ny - 2) if ny > 1 else np.zeros(len(y), int)
    )
    x0 = (
        np.minimum(np.floor(x).astype(int), nx - 2) if nx > 1 else np.zeros(len(x), int)
    )
    fy, fx = y - y0, x - x0
    y1, x1 = np.minimum(y0 + 1, ny - 1), np.minimum(x0 + 1, nx - 1)
    weights = ((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx)
    corners = (data[y0, x0], data[y0, x1], data[y1, x0], data[y1, x1])
    value = sum(w * c for w, c in zip(weights, corners, strict=True))
    if not with_corner_magnitude:
        return value
    magnitude = sum(w * np.abs(c) for w, c in zip(weights, corners, strict=True))
    return value, magnitude


def circular_stats(phases) -> tuple[float, float, float]:
    """Mean angle, resultant length and circular standard deviation (rad).

    Parameters
    ----------
    phases : array_like
        Angles in rad.

    Returns
    -------
    mean_rad, resultant_length, circular_std_rad : float
        ``circular_std_rad`` is ``inf`` for ``R = 0``.
    """
    vector = np.mean(np.exp(1j * np.asarray(phases, dtype=float)))
    r = float(abs(vector))
    std = math.sqrt(-2.0 * math.log(r)) if r > 0 else math.inf
    return float(np.angle(vector)), r, std


def sliding_circular_mean(phases, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Circular mean and resultant length over a sliding window (O(n), cumulative sums).

    Parameters
    ----------
    phases : array_like
        (n,) angles in rad.
    window : int
        Samples per window (>= 1); the first ``window - 1`` entries use the
        samples available so far.

    Returns
    -------
    mean_rad, resultant_length : numpy.ndarray
        (n,) each.
    """
    if window < 1:
        raise ValueError("window must be >= 1.")
    unit = np.exp(1j * np.asarray(phases, dtype=float))
    cumulative = np.concatenate([[0.0], np.cumsum(unit)])
    index = np.arange(1, len(unit) + 1)
    start = np.maximum(index - window, 0)
    vector = (cumulative[index] - cumulative[start]) / (index - start)
    return np.angle(vector), np.abs(vector)


@dataclass
class ProbeStats:
    """Phase series and circular statistics of one probe point.

    Parameters
    ----------
    position_px : tuple of float
        ``(y, x)`` in pixels.
    position_um : tuple of float or None
        ``(y, x)`` in µm (with ``pixel_um``), else None.
    phase_rad : numpy.ndarray
        Wrapped phase per sample.
    phase_unwrapped_rad : numpy.ndarray
        Phase unwrapped along the accepted samples (``numpy.unwrap``); NaN at
        cancelled samples.
    amplitude : numpy.ndarray
        |sample| per sample.
    circular_mean_rad, resultant_length, circular_std_rad : float
        Circular statistics of the series.
    drift_rad_per_frame : float
        Slope of the unwrapped phase per sample (least squares; 0 for one sample).
    drift_rad_per_s : float or None
        Slope per second when sample times are given.
    cancelled : numpy.ndarray
        Per sample: rejected by the cancellation test (the corner pixels
        cancel). The statistics and the drift use the other samples only.
    """

    position_px: tuple[float, float]
    position_um: tuple[float, float] | None
    phase_rad: np.ndarray
    phase_unwrapped_rad: np.ndarray
    amplitude: np.ndarray
    circular_mean_rad: float
    resultant_length: float
    circular_std_rad: float
    drift_rad_per_frame: float
    drift_rad_per_s: float | None
    cancelled: np.ndarray

    def summary(self) -> dict:
        """Statistics as plain JSON values (without the series)."""
        return {
            "position_px": list(self.position_px),
            "position_um": None if self.position_um is None else list(self.position_um),
            "n_samples": int(len(self.phase_rad)),
            "n_cancelled": int(np.count_nonzero(self.cancelled)),
            "circular_mean_rad": self.circular_mean_rad,
            "resultant_length": self.resultant_length,
            "circular_std_rad": self.circular_std_rad,
            "drift_rad_per_frame": self.drift_rad_per_frame,
            "drift_rad_per_s": self.drift_rad_per_s,
        }


def _slope(x, y) -> float:
    if len(y) < 2:
        return 0.0
    return float(np.polyfit(np.asarray(x, dtype=float), y, 1)[0])


def probe_series(
    fields,
    points_yx,
    *,
    times_s=None,
    pixel_um=None,
    cancel_ratio: float = CANCEL_RATIO,
) -> list[ProbeStats]:
    """Sample a sequence of complex fields at probe points (K25).

    Parameters
    ----------
    fields : iterable of array
        Complex 2D fields of one scene in time order (frames or results), all
        of the same shape.
    points_yx : array_like
        (k, 2) probe points ``(y, x)`` in pixels.
    times_s : array_like, optional
        Time of every field in seconds (for ``drift_rad_per_s``).
    pixel_um : tuple of float, optional
        ``(dy, dx)`` of the grid in µm (for ``position_um``).
    cancel_ratio : float, optional
        Cancellation limit (default :data:`CANCEL_RATIO`).

    Returns
    -------
    list of ProbeStats
        One per point, in the order given.

    Raises
    ------
    ValueError
        No field, fields of different shapes, a point outside, or a wrong
        number of times.
    """
    points = np.atleast_2d(np.asarray(points_yx, dtype=float))
    samples, shape = [], None
    for field in fields:
        if shape is None:
            shape = tuple(field.shape)
        elif tuple(field.shape) != shape:
            raise ValueError(f"Field shape {tuple(field.shape)} != {shape}.")
        samples.append(sample_complex(field, points, with_corner_magnitude=True))
    if not samples:
        raise ValueError("At least one field is required.")
    series = np.stack([value for value, _ in samples], axis=1)  # (k, n)
    corner = np.stack([magnitude for _, magnitude in samples], axis=1)
    n = series.shape[1]
    times = None
    if times_s is not None:
        times = np.asarray(times_s, dtype=float)
        if times.shape != (n,):
            raise ValueError(f"{times.size} times for {n} fields.")
    frames = np.arange(n)
    out = []
    for point, values, corners in zip(points, series, corner, strict=True):
        phase = np.angle(values)
        amplitude = np.abs(values)
        cancelled = (amplitude < cancel_ratio * corners) | (corners == 0)
        kept = ~cancelled
        unwrapped = np.full(n, np.nan)
        if kept.any():
            unwrapped[kept] = np.unwrap(phase[kept])
            mean_rad, r, std = circular_stats(phase[kept])
        else:
            mean_rad, r, std = math.nan, 0.0, math.inf
        position_um = None
        if pixel_um is not None:
            position_um = (float(point[0] * pixel_um[0]), float(point[1] * pixel_um[1]))
        out.append(
            ProbeStats(
                position_px=(float(point[0]), float(point[1])),
                position_um=position_um,
                phase_rad=phase,
                phase_unwrapped_rad=unwrapped,
                amplitude=amplitude,
                circular_mean_rad=mean_rad,
                resultant_length=r,
                circular_std_rad=std,
                drift_rad_per_frame=_slope(frames[kept], unwrapped[kept]),
                drift_rad_per_s=(
                    None if times is None else _slope(times[kept], unwrapped[kept])
                ),
                cancelled=cancelled,
            )
        )
    return out
