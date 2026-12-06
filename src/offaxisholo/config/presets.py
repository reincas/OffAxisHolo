"""
Loading of the packaged DHM and material presets (JSON files in config/).

Single place for the preset names; used by the offline API
(single_functions, ReconstructionPipeline) and the realtime configuration.
The JSON files are returned unchanged.

Material presets are generated from the nanofactorysystem material registry
export (P3, G7; ``config.material_registry``, ``tools/generate_material_presets.py``);
every ``<name>.json`` in ``config/Background_preset`` is a preset. A hand-written
(old) material preset still loads, with a warning. The refractive index is a
material property: it is not part of the DHM presets.
"""

import json
import warnings
from importlib.resources import files

from .material_registry import is_generated

DHM_PRESETS = {"Zeiss 63x": "Zeiss_63x.json", "Zeiss 20x": "Zeiss_20x.json"}

_DHM_PACKAGE = "offaxisholo.config.DHM_preset"
_MATERIAL_PACKAGE = "offaxisholo.config.Background_preset"


def _material_presets() -> dict:
    """Preset name -> file for every JSON file of the material preset folder."""
    folder = files(_MATERIAL_PACKAGE)
    return {
        entry.name[: -len(".json")]: entry.name
        for entry in sorted(folder.iterdir(), key=lambda e: e.name)
        if entry.name.endswith(".json")
    }


MATERIAL_PRESETS = _material_presets()


def _load(package, preset_map, preset):
    if preset not in preset_map:
        raise NotImplementedError(f"No preset {preset} implemented.")
    with (files(package) / preset_map[preset]).open("r") as f:
        return json.load(f)


def load_dhm_preset(name: str) -> dict:
    """DHM parameter dictionary of the preset ``name`` (e.g. 'Zeiss 63x')."""
    return _load(_DHM_PACKAGE, DHM_PRESETS, name)


def load_material_preset(name: str) -> dict:
    """
    Material dictionary of the preset ``name`` (e.g. 'SZ2080').

    A preset that was not generated from the registry export (old,
    hand-written) is returned with a ``UserWarning``.
    """
    preset = _load(_MATERIAL_PACKAGE, MATERIAL_PRESETS, name)
    if not is_generated(preset):
        warnings.warn(
            f"material preset {name!r} was not generated from the nanofactorysystem "
            "material registry (G7); regenerate it with "
            "tools/generate_material_presets.py",
            stacklevel=2,
        )
    return preset
