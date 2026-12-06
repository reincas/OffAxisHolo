"""Hologram preprocessing module and the HologramProcessor setters (P4)."""

import logging
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "golden"))
from make_golden_offline import DHM, MATERIAL, synthetic_inputs  # noqa: E402

from offaxisholo import preprocessing  # noqa: E402
from offaxisholo.reconstruction.hologram_class import (  # noqa: E402
    Hologram,
    ReferenceHologram,
)
from offaxisholo.reconstruction.processor_class import HologramProcessor  # noqa: E402


def _scale(data, factor=1.0):
    return data * factor


def _crop(data):
    return data[1:, 1:]


@pytest.fixture
def scale_filter():
    preprocessing.register_filter("test_scale", _scale)
    preprocessing.register_filter("test_crop", _crop)
    yield
    preprocessing.unregister_filter("test_scale")
    preprocessing.unregister_filter("test_crop")


@pytest.fixture
def processor():
    logging.disable(logging.INFO)
    holo, bg = synthetic_inputs()
    hologram = Hologram(holo, DHM)
    background = ReferenceHologram(bg, hologram.first_diffraction_order_pos, DHM)
    yield HologramProcessor(hologram, background, DHM, MATERIAL)
    logging.disable(logging.NOTSET)


def test_import_without_matplotlib():
    import subprocess

    code = (
        "import sys, offaxisholo.preprocessing; "
        "sys.exit('matplotlib' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_registry_and_apply(scale_filter):
    assert "test_scale" in preprocessing.available_filters()
    data = np.ones((4, 4))
    assert preprocessing.apply_filters(data, None) is data  # no copy, no change
    assert preprocessing.apply_filters(data, []) is data
    out = preprocessing.apply_filters(data, ["test_scale", ("test_scale", {"factor": 3})])
    np.testing.assert_array_equal(out, 3 * data)
    np.testing.assert_array_equal(data, 1)  # input untouched
    assert preprocessing.describe_filters([("test_scale", {"factor": 3})]) == [
        {"name": "test_scale", "options": {"factor": 3}}
    ]
    with pytest.raises(ValueError, match="already registered"):
        preprocessing.register_filter("test_scale", _scale)
    with pytest.raises(NotImplementedError, match="unknown_filter"):
        preprocessing.apply_filters(data, ["test_scale", "unknown_filter"])
    with pytest.raises(ValueError, match="shape"):
        preprocessing.apply_filters(data, ["test_crop"])
    with pytest.raises(TypeError, match="name or"):
        preprocessing.apply_filters(data, [42])


def test_run_without_filter_is_default(processor):
    processor.run()
    reference = processor.phase_map.copy()
    processor.run(filtering=True, filter_applied=[])
    np.testing.assert_array_equal(processor.phase_map, reference)
    assert processor.hologram_preprocessed is None
    assert processor.reconstruction_dict["usedFilter"] == "None"
    with pytest.warns(UserWarning, match="No filter selected"):
        processor.run(filtering=True)


def test_run_applies_filters_to_both_holograms(processor, scale_filter):
    original = processor.hologram.data.copy()
    processor.run()
    reference = processor.phase_map.copy()
    # a common scale factor cancels in E_obj * conj(E_ref) / |E_ref|^2
    processor.run(filtering=True, filter_applied=[("test_scale", {"factor": 2.0})])
    np.testing.assert_allclose(processor.phase_map, reference, atol=1e-9)
    np.testing.assert_array_equal(processor.hologram_preprocessed, 2.0 * original)
    np.testing.assert_array_equal(processor.hologram.data, original)  # untouched
    assert processor.reconstruction_dict["usedFilter"] == [
        {"name": "test_scale", "options": {"factor": 2.0}}
    ]
    with pytest.raises(NotImplementedError):
        processor.run(filtering=True, filter_applied=["unknown_filter"])


def test_setters(processor):
    assert processor.available_filters == preprocessing.available_filters()
    processor.set_material_dict({"refractiveIndex": 1.6, "refractiveIndexLiquid": 1.4})
    assert processor.refractiveIndex == 1.6
    assert processor.params["MaterialDictionary"]["refractiveIndexLiquid"] == 1.4
    assert processor.medium_refractive_index("print") == 1.4
    processor.set_material_dict(None)
    assert processor.refractiveIndex == processor.refractive_index_default
    assert "MaterialDictionary" not in processor.params

    processor.set_material_dict(MATERIAL)
    new_dhm = dict(DHM, propagationDistance=2e-7)
    processor.set_dhm_dict(new_dhm)
    assert processor.params["propagationDistance"] == 2e-7
    assert processor.params["MaterialDictionary"] == MATERIAL
    assert "MaterialDictionary" not in new_dhm  # caller's dict not modified
    with pytest.raises(AssertionError, match="wavelength"):
        processor.set_dhm_dict({k: v for k, v in DHM.items() if k != "wavelength"})
    assert processor.params["propagationDistance"] == 2e-7  # old parameters kept
