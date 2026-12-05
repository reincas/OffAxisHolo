"""Export of phase, height or intensity maps as image *data* without matplotlib (P6).

The files are data points like a captured hologram, not pictures:

- ``.tif`` / ``.tiff``: float32 values unchanged (NaN kept) — exact;
- ``.png``: 16-bit grey values with a linear scale ``value = offset + count · scale`` written to a
  JSON sidecar (``<file>.json``: offset, scale, unit, NaN count; count 0 is reserved for NaN when
  the map has invalid pixels), so the values are recovered within half a count;
- ``uint8`` / ``uint16`` arrays (holograms) are written unchanged to either format.

Rows are written as stored (row 0 = first image row); nothing is flipped for display (axis rule of the
four repositories). OpenCV (a core dependency) is imported on first use, so importing this module stays
light. PROCESSING-free IO layer (repository rule 10).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["export_data_image", "read_data_image"]

_MAX_COUNT = 65535


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def export_data_image(values, path, *, unit: str = "") -> Path:
    """Write a 2-D map as image data.

    Parameters
    ----------
    values : array_like
        2-D map (float: phase in rad, height in µm, intensity ratio, …; or uint8 / uint16 holograms).
    path : path-like
        Target ``.tif``, ``.tiff`` or ``.png``.
    unit : str
        Unit of the values, stored in the PNG sidecar (e.g. ``"rad"``, ``"µm"``).

    Returns
    -------
    pathlib.Path
        The written image file.

    Raises
    ------
    ValueError
        For a non-2-D array, an unknown suffix, or a map without finite values (PNG).
    OSError
        If OpenCV cannot write the file.
    """
    import cv2

    path = Path(path)
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"need a 2-D map, got shape {array.shape}")
    suffix = path.suffix.lower()
    if suffix not in (".tif", ".tiff", ".png"):
        raise ValueError(f"unknown image format {suffix!r}; use .tif, .tiff or .png")
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.dtype in (np.uint8, np.uint16):
        data = np.ascontiguousarray(array)
    elif suffix in (".tif", ".tiff"):
        data = np.ascontiguousarray(array, dtype=np.float32)
    else:
        finite = np.isfinite(array)
        if not finite.any():
            raise ValueError("the map has no finite value")
        reserve = int(not finite.all())  # count 0 marks NaN
        low, high = float(array[finite].min()), float(array[finite].max())
        scale = (high - low) / (_MAX_COUNT - reserve) if high > low else 1.0
        counts = np.zeros(array.shape, np.uint16)
        counts[finite] = np.round((array[finite] - low) / scale).astype(np.uint16) + reserve
        data = counts
        meta = {"offset": low - reserve * scale, "scale": scale, "unit": unit,
                "nan_count": int((~finite).sum()), "nan_value": 0 if reserve else None,
                "shape": list(array.shape), "format": "offaxisholo data image 1"}
        _sidecar(path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not cv2.imwrite(str(path), data):
        raise OSError(f"OpenCV could not write {path}")
    return path


def read_data_image(path) -> np.ndarray:
    """Read a file written by :func:`export_data_image` (PNG with its sidecar → float64 values)."""
    import cv2

    path = Path(path)
    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise OSError(f"cannot read {path}")
    sidecar = _sidecar(path)
    if path.suffix.lower() != ".png" or not sidecar.is_file():
        return data
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    values = meta["offset"] + data.astype(np.float64) * meta["scale"]
    if meta.get("nan_value") is not None:
        values[data == meta["nan_value"]] = np.nan
    return values
