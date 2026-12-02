"""
Typed configuration of the realtime kernel (single source of all parameters).

All lengths in metres (as in the offline library); field names carry their
unit (``z_m``, ``wavelength_m``, ``pixel_pitch_m``; K26, the old names still
work with a DeprecationWarning). Every field has form metadata for the GUI
(``offaxisholo.ui_meta``, ``field_ui(cls)``). The position of the first
diffraction order ``order = (fx, fy)`` is given in pixels relative to the
centre of the centred spectrum, exactly as returned by Hologram.locate_order;
it is determined once by calibration (realtime.calibration) and never searched
in the hot path.

Open physical choices (plane / z, propagation medium, sign convention) are
explicit configuration values and not hard-wired (see docs/realtime).
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from ..ui_meta import renamed_fields, ui_field

PRECISIONS = ("single", "double")
BACKENDS = ("numpy", "cupy")
MASKS = ("circle", "tukey")
AVERAGING_MODES = ("block", "sliding", "ema")


def mask_radius(order, size, dc_radius) -> float:
    """
    Maximum radius of the sideband mask, identical to
    Hologram._calc_radius_mask: the circle must neither touch the DC term
    (radius dc_radius) nor the spectrum border.
    """
    fx, fy = order
    rmax = math.sqrt(fx**2 + fy**2) - dc_radius
    rmax = min(rmax, abs(fx), size // 2 - abs(fx), abs(fy), size // 2 - abs(fy))
    if rmax <= 0:
        raise ValueError(
            f"Invalid mask radius {rmax}: first diffraction order at ({fx}, {fy}) "
            f"is too close to the DC term (dcRadius={dc_radius}) or to the "
            f"spectrum border."
        )
    return rmax


@renamed_fields(wavelength="wavelength_m", pixel_pitch="pixel_pitch_m")
@dataclass
class DHMConfig:
    """Microscope: vacuum wavelength, pixel pitch in the object plane."""

    wavelength_m: float = ui_field(
        label="Wavelength",
        unit="m",
        min=0.0,
        decimals=12,
        section="DHM",
        help="Vacuum wavelength of the DHM laser.",
    )
    pixel_pitch_m: tuple[float, float] = ui_field(
        label="Pixel pitch (dx, dy)",
        unit="m",
        min=0.0,
        decimals=12,
        section="DHM",
        help="Pixel size in the object plane, (dx along columns, dy along rows); "
        "from the parameter set, never from Koala.",
    )
    dc_radius: float = ui_field(
        label="DC radius",
        unit="px",
        min=0.0,
        step=1.0,
        decimals=1,
        section="DHM",
        help="Radius of the zero order in spectrum pixels (automatic mask radius).",
    )
    name: str = ui_field("", label="Name", section="DHM")

    @classmethod
    def from_preset(cls, preset) -> DHMConfig:
        """
        From a DHM preset name (config/DHM_preset) or a DHM parameter dict.
        Uses 'wavelength' and 'pixelPitch' (metres); the duplicated keys
        'wavelengthUm', 'xPixelSizeUm', 'yPixelSizeUm' are only cross-checked.
        """
        if isinstance(preset, str):
            from ..config.presets import load_dhm_preset

            preset = load_dhm_preset(preset)
        wavelength = float(preset["wavelength"])
        pitch = preset["pixelPitch"]
        if isinstance(pitch, (int, float)):
            pitch = (pitch, pitch)
        pitch = (float(pitch[0]), float(pitch[1]))
        checks = (
            ("wavelengthUm", wavelength),
            ("xPixelSizeUm", pitch[0]),
            ("yPixelSizeUm", pitch[1]),
        )
        for key, value in checks:
            if key in preset and not math.isclose(
                float(preset[key]) * 1e-6, value, rel_tol=1e-6
            ):
                warnings.warn(
                    f"Preset value {key}={preset[key]} um differs from the value "
                    f"in metres ({value}); the value in metres is used.",
                    stacklevel=2,
                )
        return cls(
            wavelength_m=wavelength,
            pixel_pitch_m=pitch,
            dc_radius=float(preset["dcRadius"]),
            name=str(preset.get("name", "")),
        )


@dataclass
class DemodConfig:
    """Sideband demodulation (spatial filtering)."""

    size: int = ui_field(
        label="Image size N",
        unit="px",
        min=2,
        step=2,
        section="Demodulation",
        help="N of the square camera image (N x N), even.",
    )
    order: tuple[int, int] | None = ui_field(
        None,
        label="First order (fx, fy)",
        unit="px",
        section="Demodulation",
        help="Position of the first order relative to the spectrum centre, from "
        "the calibration (calibrate_order).",
    )
    crop: int | None = ui_field(
        None,
        label="Crop size n",
        unit="px",
        min=2,
        step=2,
        section="Demodulation",
        help="Size of the cropped sideband; empty = N (parity mode).",
    )
    radius: float | None = ui_field(
        None,
        label="Mask radius",
        unit="px",
        min=0.0,
        step=1.0,
        decimals=1,
        section="Demodulation",
        help="Radius of the circular mask; empty = largest radius that touches "
        "neither the DC term nor the spectrum border.",
    )
    mask: str = ui_field(
        "circle",
        label="Mask",
        choices=MASKS,
        section="Demodulation",
        help="'circle' (offline parity) or 'tukey' (whole crop weighted with a "
        "Tukey window, radius not used; reference skeleton).",
    )
    sideband_alpha: float = ui_field(
        0.5,
        label="Sideband Tukey alpha",
        min=0.0,
        max=1.0,
        step=0.05,
        decimals=2,
        section="Demodulation",
        advanced=True,
        help="Tukey parameter of the sideband window (mask 'tukey').",
    )
    edge_alpha: float = ui_field(
        0.0,
        label="Edge Tukey alpha",
        min=0.0,
        max=1.0,
        step=0.05,
        decimals=2,
        section="Demodulation",
        advanced=True,
        help="Tukey window on the hologram; 0 = no window.",
    )

    @property
    def n(self) -> int:
        return self.size if self.crop is None else self.crop


@dataclass
class CompensationConfig:
    """Background compensation K = conj(Ub) / (|Ub|^2 + eps_rel * max|Ub|^2)."""

    eps_rel: float | str = ui_field(
        1e-3,
        label="Regularisation eps_rel",
        min=0.0,
        decimals=6,
        section="Compensation",
        advanced=True,
        help="Relative regularisation of K; 'machine' = finfo(dtype).eps "
        "(offline parity).",
    )
    piston: bool = ui_field(
        True,
        label="Piston correction",
        section="Compensation",
        help="Correct the global phase of every frame against the background.",
    )
    ref_border: int | None = ui_field(
        None,
        label="Reference border",
        unit="px",
        min=1,
        step=1,
        section="Compensation",
        help="Border width (crop pixels) of the reference region for the piston "
        "phase; empty = whole field.",
    )


@dataclass
class AveragingConfig:
    """Averaging of the complex (piston corrected) object fields."""

    mode: str = ui_field(
        "block",
        label="Mode",
        choices=AVERAGING_MODES,
        section="Averaging",
        help="'block' (one measurement), 'sliding' (window) or 'ema' (live).",
    )
    n_obj: int = ui_field(
        16,
        label="Object frames",
        unit="frames",
        min=1,
        step=1,
        section="Averaging",
        help="Frames per measurement (block mode).",
    )
    n_bg: int = ui_field(
        64,
        label="Background frames",
        unit="frames",
        min=1,
        step=1,
        section="Averaging",
    )
    window: int = ui_field(
        16,
        label="Sliding window",
        unit="frames",
        min=1,
        step=1,
        section="Averaging",
        help="Number of frames of the sliding mode.",
    )
    ema_alpha: float = ui_field(
        0.05,
        label="EMA alpha",
        min=0.0,
        max=1.0,
        step=0.01,
        decimals=3,
        section="Averaging",
        help="N_eff = (2 - alpha) / alpha.",
    )
    renorm_every: int = ui_field(
        1000,
        label="Re-sum every",
        unit="frames",
        min=1,
        step=100,
        section="Averaging",
        advanced=True,
        help="Sliding mode: re-sum the ring buffer against drift.",
    )
    gate: dict[str, tuple[float | None, float | None]] = ui_field(
        default_factory=dict,
        label="Frame gate",
        section="Averaging",
        advanced=True,
        help="Sliding / EMA frame gating (K17): metric name -> (lower, upper), "
        "empty = open bound; evaluated per frame on the device; NaN rejects the "
        "frame. Block mode uses the frame selection instead.",
    )

    def __post_init__(self):
        # JSON gives lists; keep the bounds as tuples (equality, hashing)
        self.gate = {str(k): tuple(v) for k, v in dict(self.gate).items()}


@renamed_fields(z="z_m")
@dataclass
class PropagationConfig:
    """Angular spectrum propagation of the compensated field."""

    z_m: tuple[float, ...] = ui_field(
        (),
        label="Distances z",
        unit="m",
        decimals=9,
        section="Propagation",
        help="Propagation distances; empty = hologram plane.",
    )
    padding: bool = ui_field(
        False,
        label="Padding",
        section="Propagation",
        advanced=True,
        help="Border mean + zero padding before the propagation.",
    )
    band_limit: bool = ui_field(
        True,
        label="Band limit",
        section="Propagation",
        advanced=True,
        help="Band-limited angular spectrum method.",
    )
    n_medium: float = ui_field(
        1.0,
        label="Propagation index",
        min=1.0,
        step=0.001,
        decimals=4,
        section="Propagation",
        help="Refractive index of the propagation medium that belongs to z.",
    )


@dataclass
class MetricsConfig:
    """Per-frame metrics (realtime.metrics, K2).

    Off by default: the kernel then does exactly the work of the parity and
    benchmark runs. The levels are in camera counts (8-bit camera: 255).
    """

    enabled: bool = ui_field(False, label="Frame metrics", section="Metrics")
    saturation_level: float = ui_field(
        255.0,
        label="Saturation level",
        unit="counts",
        min=0.0,
        step=1.0,
        decimals=0,
        section="Metrics",
        help="Pixels >= level count as saturated.",
    )
    black_level: float = ui_field(
        0.0,
        label="Black level",
        unit="counts",
        min=0.0,
        step=1.0,
        decimals=0,
        section="Metrics",
        help="Pixels <= level count as black.",
    )
    capacity: int | None = ui_field(
        None,
        label="Frames kept",
        unit="frames",
        min=1,
        step=1,
        section="Metrics",
        advanced=True,
        help="Empty = max(n_obj, window).",
    )


@dataclass
class RealtimeConfig:
    """Complete configuration of the realtime kernel (sections as fields)."""

    dhm: DHMConfig = ui_field(label="DHM", section="DHM")
    demod: DemodConfig = ui_field(label="Demodulation", section="Demodulation")
    compensation: CompensationConfig = ui_field(
        default_factory=CompensationConfig,
        label="Compensation",
        section="Compensation",
    )
    averaging: AveragingConfig = ui_field(
        default_factory=AveragingConfig, label="Averaging", section="Averaging"
    )
    propagation: PropagationConfig = ui_field(
        default_factory=PropagationConfig, label="Propagation", section="Propagation"
    )
    metrics: MetricsConfig = ui_field(
        default_factory=MetricsConfig, label="Metrics", section="Metrics"
    )
    precision: str = ui_field(
        "single",
        label="Precision",
        choices=PRECISIONS,
        section="Compute",
        help="'double' reproduces the CPU results; 'single' is faster on the GPU.",
    )
    backend: str = ui_field(
        "numpy",
        label="Backend",
        choices=BACKENDS,
        section="Compute",
        help="'numpy' (CPU) or 'cupy' (GPU).",
    )

    # ------------------------------------------------------------ derived
    @property
    def radius(self) -> float:
        d = self.demod
        if d.radius is not None:
            return float(d.radius)
        return mask_radius(d.order, d.size, self.dhm.dc_radius)

    @property
    def crop_pitch(self) -> tuple[float, float]:
        """Pixel pitch dx' = dx * N / n of the demodulated field."""
        factor = self.demod.size / self.demod.n
        pitch = self.dhm.pixel_pitch_m
        return (pitch[0] * factor, pitch[1] * factor)

    # --------------------------------------------------------- validation
    def validate(self) -> RealtimeConfig:
        """Check consistency; raises ValueError with a clear message."""
        d, c, a, p = self.demod, self.compensation, self.averaging, self.propagation
        if d.size <= 0 or d.size % 2:
            raise ValueError(f"Image size N={d.size} must be positive and even.")
        if d.n <= 0 or d.n % 2 or d.n > d.size:
            raise ValueError(f"Crop n={d.n} must be even and 0 < n <= N={d.size}.")
        if d.order is None:
            raise ValueError("Position of the first order missing (calibrate first).")
        fx, fy = d.order
        if not (abs(fx) < d.size // 2 and abs(fy) < d.size // 2):
            raise ValueError(f"Order ({fx}, {fy}) outside of the spectrum.")
        if d.mask not in MASKS:
            raise ValueError(f"Unknown mask '{d.mask}'. Possible: {MASKS}.")
        if d.mask == "circle":
            radius = self.radius  # raises for invalid automatic radius
            # the circle must lie completely inside the crop (offsets -n/2..n/2-1)
            if not 0 < radius < d.n / 2:
                raise ValueError(
                    f"Mask radius {radius} must be in (0, n/2) with n={d.n}; "
                    f"increase the crop size or reduce the radius."
                )
        for name in ("sideband_alpha", "edge_alpha"):
            if not 0.0 <= getattr(d, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
        if c.eps_rel != "machine" and not float(c.eps_rel) > 0:
            raise ValueError("eps_rel must be positive or 'machine'.")
        if c.ref_border is not None and not 0 < c.ref_border < d.n // 2:
            raise ValueError("ref_border must be in (0, n/2).")
        if a.mode not in AVERAGING_MODES:
            raise ValueError(f"Unknown mode '{a.mode}'. Possible: {AVERAGING_MODES}.")
        if min(a.n_obj, a.n_bg, a.window, a.renorm_every) < 1:
            raise ValueError("n_obj, n_bg, window and renorm_every must be >= 1.")
        if not 0.0 < a.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1].")
        if not all(math.isfinite(z) for z in p.z_m):
            raise ValueError("Propagation distances must be finite.")
        m = self.metrics
        if a.gate:
            self._validate_gate()
        if m.capacity is not None and m.capacity < 1:
            raise ValueError("metrics.capacity must be >= 1.")
        if not m.black_level < m.saturation_level:
            raise ValueError("metrics.black_level must be below saturation_level.")
        if self.precision not in PRECISIONS:
            raise ValueError(f"Unknown precision. Possible: {PRECISIONS}.")
        if self.backend not in BACKENDS:
            raise ValueError(f"Unknown backend. Possible: {BACKENDS}.")
        return self

    def _validate_gate(self):
        """Check ``averaging.gate`` (K17); raises ValueError."""
        from .metrics import METRIC_NAMES

        a = self.averaging
        if a.mode == "block":
            raise ValueError(
                "averaging.gate is for the sliding and EMA modes; block mode "
                "uses the frame selection (SelectionPolicy 'threshold')."
            )
        if not self.metrics.enabled:
            raise ValueError("averaging.gate needs metrics.enabled.")
        for name, bounds in a.gate.items():
            if name not in METRIC_NAMES:
                raise ValueError(
                    f"Unknown gate metric '{name}'. Possible: {METRIC_NAMES}."
                )
            if len(bounds) != 2:
                raise ValueError(f"Gate of {name} must be (lower, upper).")
            lower, upper = bounds
            if lower is None and upper is None:
                raise ValueError(f"Gate of {name} has no bound.")
            if lower is not None and upper is not None and not lower <= upper:
                raise ValueError(f"Gate of {name}: lower {lower} > upper {upper}.")

    # ------------------------------------------------- (de)serialisation
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> RealtimeConfig:
        def build(klass, values):
            values = dict(values)
            for old, new in getattr(klass, "_renamed_fields", {}).items():
                if old in values:
                    warnings.warn(
                        f"Key '{old}' of {klass.__name__} is deprecated; use "
                        f"'{new}' (K26).",
                        DeprecationWarning,
                        stacklevel=3,
                    )
                    values.setdefault(new, values.pop(old))
            kwargs = {}
            for f in fields(klass):
                if f.name not in values:
                    continue
                value = values[f.name]
                sub = _SUBCONFIGS.get((klass, f.name))
                if sub is not None:
                    value = build(sub, value)
                elif isinstance(value, list):
                    value = tuple(value)
                kwargs[f.name] = value
            unknown = set(values) - {f.name for f in fields(klass)}
            if unknown:
                raise ValueError(f"Unknown keys for {klass.__name__}: {unknown}")
            return klass(**kwargs)

        return build(cls, data)

    def to_json(self, path=None) -> str:
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, path_or_text) -> RealtimeConfig:
        text = str(path_or_text)
        if not text.lstrip().startswith("{"):
            text = Path(path_or_text).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))

    def config_hash(self) -> str:
        """sha256 of the canonical JSON (identical configurations -> same hash)."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def background_hash(self) -> str:
        """sha256 of the parts that determine a background (K7).

        Covers ``dhm``, ``demod``, ``compensation.eps_rel``,
        ``compensation.piston`` and ``precision``. Changing z, averaging,
        metrics, the reference border of the object piston or the backend
        keeps a background valid.
        """
        data = self.to_dict()
        relevant = {
            "dhm": data["dhm"],
            "demod": data["demod"],
            "eps_rel": data["compensation"]["eps_rel"],
            "piston": data["compensation"]["piston"],
            "precision": data["precision"],
        }
        canonical = json.dumps(relevant, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def with_order(self, order, radius=None) -> RealtimeConfig:
        """Copy with the calibrated order (and optionally mask radius)."""
        demod = replace(self.demod, order=(int(order[0]), int(order[1])))
        if radius is not None:
            demod = replace(demod, radius=float(radius))
        return replace(self, demod=demod)


_SUBCONFIGS = {
    (RealtimeConfig, "dhm"): DHMConfig,
    (RealtimeConfig, "demod"): DemodConfig,
    (RealtimeConfig, "compensation"): CompensationConfig,
    (RealtimeConfig, "averaging"): AveragingConfig,
    (RealtimeConfig, "propagation"): PropagationConfig,
    (RealtimeConfig, "metrics"): MetricsConfig,
}
