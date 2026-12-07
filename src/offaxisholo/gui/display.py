"""Turn core results into what the views show (no Qt; L2, L11).

Only presentation: picking stages of a ``DemodPreview``, units, pixel sizes, statistics
of a displayed region, and the bookkeeping of the sideband editor. The physics stays in
the core (``demod_preview``, ``unwrap``, ``mask_radius``); this module never transforms
a field.

Coordinates: arrays keep axis 0 = y, axis 1 = x. The spectrum view uses spectrum pixels
with the DC term at ``(N // 2, N // 2)``; the first order ``(fx, fy)`` of
``DemodConfig.order`` sits at column ``N // 2 + fx`` and row ``N // 2 + fy`` (as
``DemodPreview.order_px``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "ViewImage",
    "PreviewDisplay",
    "build_display",
    "build_live_display",
    "region_stats",
    "order_from_point",
    "subpixel_peak",
    "SidebandInfo",
    "sideband_info",
    "derive_parameter_set",
    "next_version_id",
]


@dataclass(frozen=True)
class ViewImage:
    """One image for a view: data, pixel size ``(y, x)`` in µm (or px), value unit,
    colour map."""

    data: np.ndarray
    pixel: tuple[float, float]
    unit: str
    axis_unit: str = "µm"
    cmap: str = "gray"
    symmetric: bool = False
    title: str = ""


@dataclass(frozen=True)
class PreviewDisplay:
    """The four central images plus the overlays of the spectrum view."""

    hologram: ViewImage
    spectrum: ViewImage
    phase: ViewImage
    intensity: ViewImage
    mask: np.ndarray
    order_px: tuple[int, int]  # (row, col) in the centred spectrum
    radius_px: float
    meta: Mapping[str, Any] = field(default_factory=dict)


def build_display(
    preview: Any,
    config: Any,
    *,
    unwrapped_phase: np.ndarray | None = None,
    phase_mode: str = "unwrapped",
    delta_n: float | None = None,
    wavelength_m: float | None = None,
) -> PreviewDisplay:
    """Assemble the views from a ``DemodPreview``.

    Parameters
    ----------
    preview : DemodPreview
    config : RealtimeConfig
        Gives the camera pixel pitch, the crop pitch and the mask radius.
    unwrapped_phase : ndarray, optional
        Result of ``unwrap`` (default view, decision G4); without it the wrapped phase
        is shown.
    phase_mode : {"unwrapped", "wrapped", "height"}
        ``"height"`` needs ``delta_n`` (explicit refractive-index difference, no
        default, G7).
    delta_n, wavelength_m : float, optional
        For the height view: ``h = λ φ / (2π Δn)``.
    """
    pitch = config.dhm.pixel_pitch_m  # (dx, dy) in metres
    crop = config.crop_pitch
    camera_px = (pitch[1] * 1e6, pitch[0] * 1e6)
    crop_px = (crop[1] * 1e6, crop[0] * 1e6)
    remote_pixel = (getattr(preview, "meta", {}) or {}).get("pixel_um")
    if (
        remote_pixel
    ):  # a remote preview may be reduced (downsample): use the service's pixel
        crop_px = (float(remote_pixel[0]), float(remote_pixel[1]))

    phase = np.asarray(preview.phase)
    title, unit = "Phase (wrapped)", "rad"
    if phase_mode in ("unwrapped", "height") and unwrapped_phase is not None:
        phase, title = np.asarray(unwrapped_phase), "Phase (unwrapped)"
    if phase_mode == "height":
        if delta_n is None or not delta_n:
            raise ValueError(
                "the height view needs an explicit refractive-index difference Δn "
                "(no default, G7)"
            )
        wavelength = (
            wavelength_m if wavelength_m is not None else config.dhm.wavelength_m
        )
        phase = wavelength * phase / (2 * math.pi * delta_n) * 1e6
        title, unit = "Height", "µm"
    radius = float(config.radius) if config.demod.order is not None else float("nan")
    return PreviewDisplay(
        hologram=ViewImage(
            np.asarray(preview.hologram), camera_px, "counts", title="Hologram"
        ),
        spectrum=ViewImage(
            np.asarray(preview.log_spectrum),
            (1.0, 1.0),
            "log10 |FFT|",
            "px",
            cmap="viridis",
            title="Spectrum",
        ),
        phase=ViewImage(
            phase,
            crop_px,
            unit,
            cmap="twilight" if title.endswith("(wrapped)") else "viridis",
            title=title,
        ),
        intensity=ViewImage(
            np.asarray(preview.intensity), crop_px, "rel.", title="Intensity"
        ),
        mask=np.asarray(preview.mask),
        order_px=tuple(int(v) for v in preview.order_px),
        radius_px=radius,
        meta={
            "z_m": float(preview.z),
            "propagation_index": float(preview.propagation_index),
            **dict(getattr(preview, "meta", {}) or {}),
        },
    )


def build_live_display(
    hologram: np.ndarray,
    spectrum: np.ndarray,
    products: Mapping[str, Any],
    *,
    config: Any = None,
    unwrapped_phase: np.ndarray | None = None,
) -> PreviewDisplay:
    """Views of a live frame whose phase and intensity were computed by the DHM service.

    Without a configuration the axes are in pixels; the phase is the service's wrapped
    phase, or ``unwrapped_phase`` when given.
    """
    if config is not None:
        pitch = config.dhm.pixel_pitch_m
        camera_px, axis = (pitch[1] * 1e6, pitch[0] * 1e6), "µm"
    else:
        camera_px, axis = (1.0, 1.0), "px"
    hologram = np.asarray(hologram)
    phase = products.get("phase_rad")
    intensity = products.get("intensity_rel")
    blank = np.full((2, 2), np.nan, dtype=np.float32)
    if phase is not None:
        scale = hologram.shape[0] / np.asarray(phase).shape[0]
        crop_px = (camera_px[0] * scale, camera_px[1] * scale)
    else:
        crop_px = camera_px
    title = (
        "Phase (unwrapped)"
        if unwrapped_phase is not None
        else "Phase (wrapped, service)"
    )
    return PreviewDisplay(
        hologram=ViewImage(
            hologram, camera_px, "counts", axis, title="Hologram (live)"
        ),
        spectrum=ViewImage(
            np.asarray(spectrum),
            (1.0, 1.0),
            "log10 |FFT|",
            "px",
            cmap="viridis",
            title="Spectrum",
        ),
        phase=ViewImage(
            np.asarray(
                unwrapped_phase
                if unwrapped_phase is not None
                else (phase if phase is not None else blank)
            ),
            crop_px,
            "rad",
            axis,
            cmap="viridis" if unwrapped_phase is not None else "twilight",
            title=title if phase is not None else "Phase (not sent by the service)",
        ),
        intensity=ViewImage(
            np.asarray(intensity if intensity is not None else blank),
            crop_px,
            "rel.",
            axis,
            title="Intensity (service)",
        ),
        mask=np.zeros(np.asarray(spectrum).shape, dtype=bool),
        order_px=(0, 0),
        radius_px=float("nan"),
        meta={"live": True},
    )


def region_stats(
    data: np.ndarray, mask: np.ndarray | None = None, *, wrapped: bool = False
) -> dict[str, float]:
    """Mean, standard deviation, min, max and count of the finite values in a region.

    With ``wrapped=True`` (wrapped phase in rad) the mean and the deviation are
    circular: ``mean = arg ⟨e^{iφ}⟩``, ``std = sqrt(-2 ln R)``.
    """
    values = np.asarray(data, dtype=float)
    if mask is not None:
        values = values[np.asarray(mask, dtype=bool)]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "n": 0,
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "max": math.nan,
        }
    if wrapped:
        resultant = np.mean(np.exp(1j * values))
        r = float(np.abs(resultant))
        mean = float(np.angle(resultant))
        std = math.sqrt(-2.0 * math.log(r)) if r > 0 else math.inf
    else:
        mean, std = float(values.mean()), float(values.std())
    return {
        "n": int(values.size),
        "mean": mean,
        "std": std,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def order_from_point(x: float, y: float, size: int) -> tuple[int, int]:
    """``(fx, fy)`` of a point ``(x, y)`` of the spectrum view (nearest spectrum
    pixel)."""
    center = size // 2
    return int(round(x)) - center, int(round(y)) - center


def subpixel_peak(
    log_spectrum: np.ndarray, order_px: tuple[int, int]
) -> tuple[float, float]:
    """Sub-pixel peak ``(row, col)`` near ``order_px`` by a 3-point parabola per axis.

    Diagnosis only (GUI-E7, P20): the kernel keeps the integer order.
    """
    spectrum = np.asarray(log_spectrum, dtype=float)
    r, c = (int(v) for v in order_px)
    ny, nx = spectrum.shape
    window = spectrum[max(r - 2, 0) : r + 3, max(c - 2, 0) : c + 3]
    dr, dc = np.unravel_index(int(np.argmax(window)), window.shape)
    r, c = max(r - 2, 0) + int(dr), max(c - 2, 0) + int(dc)

    def vertex(a: float, b: float, d: float) -> float:
        denom = a - 2 * b + d
        return 0.0 if denom == 0 else 0.5 * (a - d) / denom

    row = r + (
        vertex(spectrum[r - 1, c], spectrum[r, c], spectrum[r + 1, c])
        if 0 < r < ny - 1
        else 0.0
    )
    col = c + (
        vertex(spectrum[r, c - 1], spectrum[r, c], spectrum[r, c + 1])
        if 0 < c < nx - 1
        else 0.0
    )
    return float(row), float(col)


@dataclass(frozen=True)
class SidebandInfo:
    """What the sideband editor shows next to the spectrum (L11)."""

    order: tuple[int, int]
    order_px: tuple[int, int]
    subpixel_px: tuple[float, float]
    distance_to_dc_px: float
    max_radius_px: float | None
    radius_px: float | None
    problem: str = ""


def sideband_info(
    log_spectrum: np.ndarray,
    order: tuple[int, int],
    size: int,
    dc_radius: float,
    radius: float | None = None,
) -> SidebandInfo:
    """Integer order, sub-pixel diagnosis, distance to DC and the largest radius without
    overlap."""
    from ..realtime.config import mask_radius

    fx, fy = (int(v) for v in order)
    center = size // 2
    order_px = (center + fy, center + fx)
    problem = ""
    try:
        max_radius = float(mask_radius((fx, fy), size, dc_radius))
    except ValueError as exc:
        max_radius, problem = None, str(exc)
    if radius is not None and max_radius is not None and radius > max_radius:
        problem = (
            f"Mask radius {radius:.1f} px exceeds the largest radius without overlap "
            f"({max_radius:.1f} px): reduce the radius or move the order away from DC."
        )
    return SidebandInfo(
        (fx, fy),
        order_px,
        subpixel_peak(log_spectrum, order_px),
        float(math.hypot(fx, fy)),
        max_radius,
        radius,
        problem,
    )


_VERSION = re.compile(r"^(.*?)-v(\d+)$")


def next_version_id(parameter_set_id: str) -> str:
    """``zeiss63x-v1`` → ``zeiss63x-v2``; an id without ``-vN`` gets ``-v2``."""
    match = _VERSION.match(parameter_set_id)
    if match:
        return f"{match.group(1)}-v{int(match.group(2)) + 1}"
    return f"{parameter_set_id}-v2"


def derive_parameter_set(
    parameter_set: Mapping[str, Any],
    *,
    order: tuple[int, int],
    calibrated_utc: str | None = None,
    note: str = "",
) -> dict:
    """A new parameter-set version with a new order calibration (decision G3: never
    overwrite).

    The id gets the next ``-vN``, ``created_utc`` is cleared (set on saving), the
    description names the set it was derived from; ``save_parameter_set`` computes the
    new ``config_hash``.
    """
    from ..config.parameter_set import order_calibration_entry
    from ..realtime.calibration import OrderCalibration

    new = {
        k: (dict(v) if isinstance(v, Mapping) else v) for k, v in parameter_set.items()
    }
    new["reconstruction"] = dict(parameter_set["reconstruction"])
    new["reconstruction"]["order_calibration"] = order_calibration_entry(
        OrderCalibration(
            order=(int(order[0]), int(order[1])),
            radius=float("nan"),
            weight=float("nan"),
        ),
        calibrated_utc,
    )
    new["parameter_set_id"] = next_version_id(str(parameter_set["parameter_set_id"]))
    new.pop("created_utc", None)
    new.pop("config_hash", None)
    origin = (
        f"Derived from {parameter_set['parameter_set_id']} "
        f"({str(parameter_set.get('config_hash', ''))[:12]}) in the OffAxisHolo GUI"
    )
    new["description"] = "; ".join(
        p for p in (origin, note, parameter_set.get("description", "")) if p
    )
    return new
