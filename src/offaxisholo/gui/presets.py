"""DHM presets in the GUI (L18): configuration from a library preset, no Qt.

A parameter set (``config/parameter_set.py``, DHMConnect contract) describes one
camera ROI with its order calibration. For a quick look at a hologram the library DHM
presets (``config/DHM_preset``: Zeiss 20x, Zeiss 63x) are enough; this module builds the
realtime configuration from them the same way the offline library reconstructs
(``HologramProcessor``):

- wavelength, pixel pitch and DC radius from the preset;
- the first order is located on the open frames (``calibrate_order``);
- circular mask with the largest radius that does not touch the DC term (radius
  ``None``), no crop (parity with the offline library);
- propagation distance ``propagationDistance`` of the preset, propagation index
  ``propagationMediumIndex`` of the preset or 1.0 (air), as in ``HologramProcessor``;
- compensation and precision: the realtime defaults, precision ``double``.

Every value is shown in the parameter panel and can be changed there (rule 6: nothing
hidden). :func:`detect_preset` proposes a preset from the objective stored in a ``.zdc``
container.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["preset_names", "load_preset", "detect_preset", "config_from_preset"]

#: Relative tolerance when the magnification of a container is matched to a preset.
_MAGNIFICATION_RTOL = 0.02


def preset_names() -> list[str]:
    """Names of the library DHM presets (e.g. ``"Zeiss 63x"``)."""
    from ..config.presets import DHM_PRESETS

    return list(DHM_PRESETS)


def load_preset(name: str) -> dict:
    """The DHM parameter dictionary of the preset ``name``."""
    from ..config.presets import load_dhm_preset

    return load_dhm_preset(name)


def detect_preset(path: str | Path) -> str | None:
    """Preset whose magnification matches the objective of a ``.zdc`` container.

    Parameters
    ----------
    path : path-like
        A hologram file; only ``.zdc`` containers carry the objective.

    Returns
    -------
    str or None
        The preset name, or None for other file types, a container without
        magnification or no matching preset.
    """
    path = Path(path)
    if path.suffix.lower() != ".zdc":
        return None
    from ..io.zdc import read_zdc

    try:
        magnification = read_zdc(path).meta.get("magnification")
    except (OSError, ValueError, KeyError):
        return None
    if not magnification:
        return None
    for name in preset_names():
        preset_mag = load_preset(name).get("magnification")
        if (
            preset_mag
            and abs(preset_mag - magnification) <= _MAGNIFICATION_RTOL * preset_mag
        ):
            return name
    return None


def config_from_preset(
    name_or_preset: str | dict,
    size: int,
    order: tuple[int, int],
    *,
    backend: str = "numpy",
) -> Any:
    """Build the ``RealtimeConfig`` of a DHM preset for an ``size`` x ``size`` hologram.

    Parameters
    ----------
    name_or_preset : str or dict
        Preset name (see :func:`preset_names`) or a DHM parameter dictionary.
    size : int
        Side length N of the square hologram.
    order : (int, int)
        ``(fx, fy)`` of the first order (``calibrate_order`` on the open frames).
    backend : str
        ``"numpy"`` or ``"cupy"``.

    Returns
    -------
    RealtimeConfig

    Raises
    ------
    ValueError
        If the preset has no ``propagationDistance`` or the result is invalid.
    """
    from ..realtime.config import (
        CompensationConfig,
        DemodConfig,
        DHMConfig,
        PropagationConfig,
        RealtimeConfig,
    )

    preset = (
        load_preset(name_or_preset)
        if isinstance(name_or_preset, str)
        else name_or_preset
    )
    if preset.get("propagationDistance") is None:
        raise ValueError(f"preset {preset.get('name')!r} has no propagationDistance")
    config = RealtimeConfig(
        dhm=DHMConfig.from_preset(preset),
        demod=DemodConfig(
            size=int(size),
            order=(int(order[0]), int(order[1])),
            crop=None,
            radius=None,
            mask="circle",
        ),
        compensation=CompensationConfig(),
        propagation=PropagationConfig(
            z_m=(float(preset["propagationDistance"]),),
            n_medium=float(preset.get("propagationMediumIndex", 1.0)),
        ),
        precision="double",
        backend=backend,
    )
    config.validate()
    return config
