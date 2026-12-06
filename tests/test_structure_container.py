"""StructureContainer: creation, DHM parameters, use in the pipeline (P2)."""

import logging
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "golden"))
from make_golden_offline import synthetic_inputs  # noqa: E402

from offaxisholo.io.loader import DataLoader  # noqa: E402
from offaxisholo.io.structure import StructureContainer  # noqa: E402

AUTHOR = {"author": "test", "email": "test@example.org"}
NO_CONFIG = {"author": "", "email": "", "orcid": "", "organization": "",
             "server": "", "key": ""}


def _items(holo, bg, *, camera=True, distance=None, objective=None):
    hologram = {
        "device": {"laser": {"wavelengthUm": 0.675}, "dhm": {}},
        "objective": {"xPixelSizeUm": 0.29, "yPixelSizeUm": 0.30},
    }
    if camera:
        hologram["camera"] = {"pixelSizeUm": 5.86}
    if distance is not None:
        hologram["device"]["dhm"]["propagationDistance"] = distance
    return {
        "data/objective.json": objective
        or {"key": "golden", "dc_radius": 10, "magnification": 20.0,
            "numerical_aperture": 0.8},
        "data/hologram.json": hologram,
        "meas/dhm/finished.png": holo,
        "meas/dhm/background.png": bg,
    }


def _write(tmp_path, **kwargs):
    holo, bg = (np.clip(h / h.max() * 255, 0, 255).astype(np.uint8)
                for h in synthetic_inputs())
    path = tmp_path / "structure.zdc"
    StructureContainer(items=_items(holo, bg, **kwargs), **AUTHOR).write(str(path))
    return path


def test_creation_without_author_explains_what_is_missing():
    with pytest.raises(RuntimeError, match="author name missing"):
        StructureContainer(items={}, config=NO_CONFIG)
    container = StructureContainer(items={}, config=NO_CONFIG, **AUTHOR)
    assert container["meta.json"]["author"] == "test"


def test_dhm_params_use_library_keys(tmp_path):
    params = StructureContainer(file=str(_write(tmp_path, distance=1.1e-7))).dhm_params
    assert params["name"] == "golden" and params["dcRadius"] == 10
    assert params["numericalAperture"] == 0.8 and params["magnification"] == 20.0
    assert params["wavelength"] == pytest.approx(0.675e-6)
    assert params["pixelPitch"] == pytest.approx([5.86e-6 / 20, 5.86e-6 / 20])
    assert params["pixelPitchSource"] == "sensor pixel / magnification"
    assert params["propagationDistance"] == pytest.approx(1.1e-7)


def test_dhm_params_koala_fallback_and_old_keys(tmp_path):
    old = {"key": "golden", "dcRadius": 12, "magnification": 20.0,
           "numericalAperture": 0.8}
    path = _write(tmp_path, camera=False, objective=old)
    with pytest.warns(UserWarning, match="B17"):
        params = StructureContainer(file=str(path)).dhm_params
    assert params["dcRadius"] == 12
    assert params["pixelPitch"] == pytest.approx([0.29e-6, 0.30e-6])
    assert "propagationDistance" not in params  # not stored -> preset fills it


def test_loader_returns_container_parameters(tmp_path):
    path = _write(tmp_path)
    loader = DataLoader(str(path), "zdc", structure_container=True,
                        loading_background=True)
    data, background = loader.get_data()
    assert data.shape == background.shape == (128, 128)
    assert loader.get_dhm_params()["dcRadius"] == 10


def test_pipeline_uses_container_parameters(tmp_path):
    from offaxisholo.pipeline.reconstruction_pipeline import ReconstructionPipeline

    path = _write(tmp_path)
    logger = logging.getLogger("test_p2")
    pipeline = ReconstructionPipeline(str(path), None, logger=logger)
    assert pipeline.structure_zdc_container
    dhm = pipeline.dhm_dictionary
    assert dhm["name"] == "golden" and dhm["dcRadius"] == 10
    assert dhm["pixelPitch"] == pytest.approx([2.93e-7, 2.93e-7])
    assert "propagationDistance" in dhm  # from the preset (not in the container)

    given = {"name": "given", "dcRadius": 7, "pixelPitch": [1e-7, 1e-7],
             "wavelength": 6.75e-7, "propagationDistance": 0.0}
    explicit = ReconstructionPipeline(str(path), None, logger=logger,
                                      dhm_dictionary=given)
    assert explicit.dhm_dictionary == given  # an explicit dictionary wins


def test_pipeline_reconstructs_from_container(tmp_path):
    from offaxisholo.pipeline.reconstruction_pipeline import ReconstructionPipeline

    path = _write(tmp_path, distance=0.0)
    pipeline = ReconstructionPipeline(str(path), None,
                                      logger=logging.getLogger("test_p2"))
    pipeline.run_reconstruction()
    processor = pipeline.processor
    assert processor.background_available
    assert processor.params["dcRadius"] == 10
    assert np.isfinite(processor.height_profile).all()
