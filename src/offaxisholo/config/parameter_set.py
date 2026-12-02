"""Parameter sets (contract ``ParameterSet`` of DHMConnect, K9 / O11).

A parameter set is a named, saveable JSON configuration of camera, objective and
reconstruction. The contract and its schema live in ``dhmconnect/schemas`` (DL-A3);
this module reads and writes such files, computes their ``config_hash`` exactly as
``dhmconnect.schemas.parameter_set_hash`` does, and turns a set into the
:class:`~offaxisholo.realtime.config.RealtimeConfig` of a reconstruction session.

Axis order: the contract writes pairs as ``[y, x]`` (image axis 0 = y); the
realtime configuration keeps its own order (``DHMConfig.pixel_pitch = (dx, dy)``,
``DemodConfig.order = (fx, fy)``). Only the order of the pair changes, never a sign
or an origin.

No silent defaults (G7): every value the reconstruction needs comes from the set
or from an explicit argument.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "HASHED_FIELDS",
    "MASK_SHAPES",
    "load_parameter_set",
    "order_calibration_entry",
    "order_from_parameter_set",
    "parameter_set_hash",
    "save_parameter_set",
    "to_realtime_config",
]

#: Fields that enter ``config_hash`` (same tuple as
#: ``dhmconnect.schemas.PARAMETER_SET_HASHED_FIELDS``).
HASHED_FIELDS = (
    "camera",
    "objective",
    "reconstruction",
    "phase_sign",
    "wavelength_um",
    "n_surround",
    "optical_margin_um",
    "min_reference_fraction",
)

#: contract mask shape -> realtime ``DemodConfig.mask`` (others are not supported yet)
MASK_SHAPES = {"circle": "circle"}

_REQUIRED = (
    "message_type",
    "schema_version",
    "parameter_set_id",
    "name",
    "config_hash",
    *HASHED_FIELDS,
)


def _canonical_json(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def parameter_set_hash(parameter_set: Mapping) -> str:
    """``config_hash`` of a parameter set.

    SHA-256 of the canonical JSON (sorted keys, no whitespace, UTF-8) of the
    :data:`HASHED_FIELDS`; id, name, description and times do not count.

    Raises
    ------
    KeyError
        A hashed field is missing.
    """
    return hashlib.sha256(
        _canonical_json({k: parameter_set[k] for k in HASHED_FIELDS})
    ).hexdigest()


def _check(parameter_set: Mapping, source: str) -> None:
    missing = [key for key in _REQUIRED if key not in parameter_set]
    if missing:
        raise ValueError(f"{source}: parameter set lacks {', '.join(missing)}")
    if parameter_set["message_type"] != "ParameterSet":
        raise ValueError(f"{source}: message_type is {parameter_set['message_type']!r}")
    major = str(parameter_set["schema_version"]).split(".")[0]
    if major != "0":
        raise ValueError(
            f"{source}: ParameterSet schema_version {parameter_set['schema_version']} "
            "is not supported (0.x)"
        )


def load_parameter_set(path: str | Path, *, verify_hash: bool = True) -> dict:
    """Read a parameter set from a JSON file.

    Parameters
    ----------
    path : str or Path
    verify_hash : bool
        Raise if the stored ``config_hash`` does not match the content.

    Returns
    -------
    dict
    """
    path = Path(path)
    parameter_set = json.loads(path.read_text("utf-8"))
    _check(parameter_set, str(path))
    if verify_hash and parameter_set["config_hash"] != parameter_set_hash(
        parameter_set
    ):
        raise ValueError(
            f"{path}: config_hash does not match the content "
            "(edited by hand? save it with save_parameter_set)"
        )
    return parameter_set


def save_parameter_set(parameter_set: Mapping, path: str | Path) -> dict:
    """Write a parameter set as JSON with a fresh ``config_hash``.

    Returns
    -------
    dict
        The written set (``config_hash`` updated; ``created_utc`` added if missing).
    """
    value = dict(parameter_set)
    value.setdefault("created_utc", datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    value["config_hash"] = parameter_set_hash(value)
    _check(value, str(path))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return value


def order_calibration_entry(calibration, calibrated_utc: str | None = None) -> dict:
    """The ``reconstruction.order_calibration`` entry of an ``OrderCalibration``.

    ``peak_px`` is ``[y, x]`` = ``[fy, fx]`` of ``OrderCalibration.order``.
    """
    fx, fy = calibration.order
    return {
        "peak_px": [int(fy), int(fx)],
        "calibrated_utc": calibrated_utc
        or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def order_from_parameter_set(parameter_set: Mapping) -> tuple[int, int] | None:
    """``(fx, fy)`` of the stored order calibration, or ``None`` if not calibrated."""
    stored = parameter_set["reconstruction"].get("order_calibration")
    if not stored:
        return None
    fy, fx = stored["peak_px"]
    return (int(fx), int(fy))


def to_realtime_config(
    parameter_set: Mapping,
    *,
    size: int | None = None,
    order: tuple[int, int] | None = None,
    dc_radius: float | None = None,
    backend: str = "numpy",
    **sections: Any,
):
    """Build the :class:`RealtimeConfig` of a parameter set.

    Parameters
    ----------
    parameter_set : mapping
        A ``ParameterSet``.
    size : int, optional
        Side length N of the (square) hologram; default the camera ROI.
    order : (int, int), optional
        ``(fx, fy)`` of the first order; default the stored calibration.
    dc_radius : float, optional
        Radius of the zero order in spectrum pixels. Only needed to locate the
        order (``calibrate_order``); without it ``dhm.dc_radius`` is NaN.
    backend : str
        ``"numpy"`` or ``"cupy"``.
    **sections
        ``averaging``, ``metrics`` or ``compensation`` objects that replace the
        defaults (the service sets ``averaging`` per recipe).

    Raises
    ------
    ValueError
        No order (calibrate first), a non-square ROI, an unsupported mask shape
        or an invalid result.
    """
    from ..realtime.config import (
        CompensationConfig,
        DemodConfig,
        DHMConfig,
        PropagationConfig,
        RealtimeConfig,
    )

    rec = parameter_set["reconstruction"]
    pixel_y, pixel_x = parameter_set["objective"]["pixel_um"]
    if size is None:
        roi_y, roi_x = parameter_set["camera"]["roi_shape_px"]
        if roi_y != roi_x:
            raise ValueError(f"square hologram needed, camera ROI is {roi_y} x {roi_x}")
        size = int(roi_y)
    if order is None:
        order = order_from_parameter_set(parameter_set)
    if order is None:
        raise ValueError(
            f"parameter set {parameter_set.get('parameter_set_id')!r} has no order "
            "calibration: run calibrate_order and store it (order_calibration_entry)"
        )
    mask = rec["mask"]
    if mask["shape"] not in MASK_SHAPES:
        raise ValueError(
            f"mask shape {mask['shape']!r} is not supported by the realtime "
            f"reconstruction (supported: {', '.join(MASK_SHAPES)})"
        )
    radius = mask["size_px"]
    if not isinstance(radius, (int, float)):
        raise ValueError("a circle mask needs one radius in size_px")

    compensation = sections.pop("compensation", None) or CompensationConfig(
        eps_rel=float(rec["eps_rel"])
    )
    config = RealtimeConfig(
        dhm=DHMConfig(
            wavelength_m=float(parameter_set["wavelength_um"]) * 1e-6,
            pixel_pitch_m=(float(pixel_x) * 1e-6, float(pixel_y) * 1e-6),
            dc_radius=math.nan if dc_radius is None else float(dc_radius),
            name=str(parameter_set.get("name", "")),
        ),
        demod=DemodConfig(
            size=int(size),
            order=(int(order[0]), int(order[1])),
            crop=int(rec["crop_px"]),
            radius=float(radius),
            mask=MASK_SHAPES[mask["shape"]],
        ),
        compensation=compensation,
        propagation=PropagationConfig(
            z_m=(float(rec["z_um"]) * 1e-6,),
            n_medium=float(rec["propagation_index"]),
        ),
        precision=str(rec.get("precision", "single")),
        backend=backend,
        **sections,
    )
    return config.validate()
