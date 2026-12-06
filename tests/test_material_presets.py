"""Material presets from the nanofactorysystem registry export (P3, G7)."""

import copy
import json
import logging
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from offaxisholo.config import presets
from offaxisholo.config.material_registry import (
    is_generated,
    load_registry_export,
    material_preset,
    write_material_presets,
)

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "tests" / "contracts" / "material_registry.example.json"


@pytest.fixture
def document():
    return load_registry_export(EXPORT)


def test_mapping_of_the_registry_states(document):
    preset = material_preset(document, "SZ2080")
    assert preset["refractiveIndex"] == 1.52  # cured_developed
    assert preset["refractiveIndexCuredInResin"] == 1.52
    assert preset["refractiveIndexLiquid"] == 1.508  # uncured
    assert preset["wavelengthNm"] == 674.994
    sources = preset["_registry"]["sources"]
    assert sources["refractiveIndexLiquid"]["state"] == "uncured"
    assert "measurement" in sources["refractiveIndex"]["source"]
    assert is_generated(preset)


def test_no_silent_defaults(document):
    with pytest.raises(KeyError):
        material_preset(document, "unknown")
    with pytest.raises(ValueError, match="no refractive index at 532"):
        material_preset(document, "SZ2080", wavelength_nm=532.0)
    reduced = copy.deepcopy(document)
    props = reduced["materials"][0]["properties"]
    reduced["materials"][0]["properties"] = [p for p in props if p["state"] == "uncured"]
    with pytest.warns(UserWarning, match="cured_developed"):
        preset = material_preset(reduced, "SZ2080")
    assert "refractiveIndex" not in preset and preset["refractiveIndexLiquid"] == 1.508


def test_wrong_schema_is_refused(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"schema": "other/1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_registry_export(path)


def test_packaged_preset_is_generated_from_the_export(document, tmp_path):
    written = write_material_presets(document, tmp_path)
    assert [p.name for p in written] == ["SZ2080.json"]
    expected = json.loads(written[0].read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a generated preset loads without warning
        packaged = presets.load_material_preset("SZ2080")
    assert packaged == expected  # the packaged file is up to date with the export
    assert "SZ2080" in presets.MATERIAL_PRESETS
    for name in presets.DHM_PRESETS:  # the refractive index left the DHM presets
        assert "refractiveIndex" not in presets.load_dhm_preset(name)


def test_old_presets_load_with_a_warning(tmp_path, monkeypatch):
    old = {"name": "SZ 2080 transparent", "refractiveIndex": 1.52}
    monkeypatch.setattr(presets, "_load", lambda *args: dict(old))
    with pytest.warns(UserWarning, match="not generated"):
        assert presets.load_material_preset("SZ2080")["refractiveIndex"] == 1.52


def test_refractive_index_in_dhm_parameters_is_deprecated():
    sys.path.insert(0, str(ROOT / "tests" / "golden"))
    from make_golden_offline import DHM, MATERIAL, synthetic_inputs

    from offaxisholo.reconstruction.hologram_class import Hologram
    from offaxisholo.reconstruction.processor_class import HologramProcessor

    logging.disable(logging.INFO)
    try:
        hologram = Hologram(synthetic_inputs()[0], DHM)
        old_dhm = dict(DHM, refractiveIndex=1.6)
        with pytest.warns(DeprecationWarning, match="material property"):
            processor = HologramProcessor(hologram, None, old_dhm, None)
        assert processor.refractiveIndex == 1.6
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the material dictionary wins, no warning
            processor = HologramProcessor(hologram, None, old_dhm, MATERIAL)
        assert processor.refractiveIndex == MATERIAL["refractiveIndex"]
        assert np.isfinite(processor.refractiveIndex)
    finally:
        logging.disable(logging.NOTSET)


def test_generator_tool(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "generate_material_presets.py"), str(EXPORT),
         "--out", str(tmp_path), "--names", "SZ2080"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "SZ2080.json").exists()
