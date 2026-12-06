"""Load a ``.zdc`` capture container with the information needed for reconstruction (P1).

Maintainer note of 2026-12-06: the old docker script took the data out of a ``.zdc`` container together with
everything else it holds (pixel pitch, hologram size, …), i.e. it was a load function. :func:`read_zdc` does
that for the container types written by nanofactorysystem (``HologramImage`` of the DHM, ``CameraImage`` of the
camera; also ``ExperimentStore.export_capture``) and for any container with ``meas/image.png``:

- the frames ``meas/image.png``, ``meas/image_1.png``, … as one stack ``(n, rows, columns)``;
- ``meta``: container type, shape, bit depth, wavelength, sensor pixel pitch, magnification, the sample pixel
  pitch derived from both, numerical aperture, objective name, stage location, capture times.

Pixel pitch (finding B17 of nanofactorysystem): the Koala objective pixel size of configuration 180 is wrong
for 63x. ``sample_pixel_um`` is therefore ``sensor pixel / magnification`` from the camera and the objective;
the Koala value is reported as ``koala_pixel_um`` only, with a note. Missing values are None (no silent
defaults, G7). Rows are returned as stored (axis rule). PROCESSING-free IO layer (repository rule 10).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

__all__ = ["ZdcCapture", "read_zdc"]

_FRAME = re.compile(r"^meas/image(?:_(\d+))?\.png$")


@dataclass
class ZdcCapture:
    """Frames and reconstruction-relevant metadata of one ``.zdc`` container."""

    frames: np.ndarray
    meta: dict = field(default_factory=dict)
    items: dict = field(default_factory=dict)  # every JSON item, unchanged

    @property
    def hologram(self) -> np.ndarray:
        """The first frame (``meas/image.png``)."""
        return self.frames[0]


def _get(mapping: Any, *keys) -> Any:
    for key in keys:
        if not isinstance(mapping, dict) or key not in mapping:
            return None
        mapping = mapping[key]
    return mapping


def _number(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number > 0 else None


def read_zdc(path) -> ZdcCapture:
    """Read the frames and metadata of a ``.zdc`` container.

    Parameters
    ----------
    path : path-like
        The ``.zdc`` file.

    Returns
    -------
    ZdcCapture

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the container has no ``meas/image.png`` or its frames differ in shape.
    """
    from scidatacontainer import Container

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no container at {path}")
    container = Container(file=str(path))
    names = list(container._items)
    frames = sorted(((int(m.group(1) or 0), n) for n in names if (m := _FRAME.match(n))))
    if not frames or frames[0][0] != 0:
        raise ValueError(f"{path.name}: no hologram (meas/image.png) in the container")
    stack = [np.asarray(container[name]) for _, name in frames]
    if len({frame.shape for frame in stack}) != 1:
        raise ValueError(f"{path.name}: frames of different shape {[f.shape for f in stack]}")
    frames_array = np.stack(stack)
    items = {n: container[n] for n in names if n.endswith(".json")}

    content = items.get("content.json", {})
    hologram = items.get("data/hologram.json", {})  # DHM parameters (protocol v6 client)
    camera = items.get("data/camera.json", {})
    objective = items.get("data/objective.json", {})
    sensor_um = _number(_get(hologram, "camera", "pixelSizeUm")) or _number(camera.get("pixelSizeUm")
                                                                             if isinstance(camera, dict) else None)
    magnification = _number(objective.get("magnification") if isinstance(objective, dict) else None) or \
        _number(_get(hologram, "objective", "magnification"))
    wavelength = _number(_get(hologram, "laser", "wavelengthUm"))
    koala = _number(_get(hologram, "objective", "xPixelSizeUm"))
    notes = []
    sample_um = sensor_um / magnification if sensor_um and magnification else None
    if koala is not None:
        notes.append("koala_pixel_um is the Koala objective pixel size; it is wrong for configuration 180 (63x, "
                     "finding B17) and is not used for sample_pixel_um")
    if sample_um is None:
        notes.append("sample pixel pitch unknown: the container lacks the sensor pixel size or the magnification")
    times = items.get("meas/image_capture_times.json") or items.get("meas/image_capture_time.json")
    dtype = frames_array.dtype
    meta = {
        "source": str(path),
        "container_type": _get(content, "containerType", "name"),
        "n_frames": int(frames_array.shape[0]),
        "shape": [int(v) for v in frames_array.shape[1:3]],
        "dtype": str(dtype),
        "bit_depth": int(_get(hologram, "camera", "bitPerPixel") or (dtype.itemsize * 8)),
        "wavelength_um": wavelength,
        "sensor_pixel_um": sensor_um,
        "magnification": magnification,
        "sample_pixel_um": sample_um,
        "koala_pixel_um": koala,
        "numerical_aperture": _number(objective.get("numericalAperture") if isinstance(objective, dict) else None)
        or _number(_get(hologram, "objective", "numericalAperture")),
        "objective": (objective.get("name") if isinstance(objective, dict) else None)
        or _get(hologram, "objective", "name"),
        "location_um": items.get("data/location.json"),
        "capture_times": times,
        "notes": notes,
    }
    return ZdcCapture(frames_array, meta, items)
