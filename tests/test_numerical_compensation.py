"""Numerical aberration compensation without a background hologram (P17)."""

import logging
import sys
from pathlib import Path

import numpy as np
import pytest

from offaxisholo.reconstruction.numerical_compensation import (
    compensate_numerically,
    fit_aberration,
)

ROOT = Path(__file__).resolve().parents[1]
N = 128


def _scene():
    y, x = np.indices((N, N), dtype=float)
    u, v = (x - N / 2) / (N / 2), (y - N / 2) / (N / 2)
    aberration = 2.0 * u - 1.5 * v + 12.0 * (u**2 + v**2) + 3.0 * (u**2 - v**2) + 2.0 * u * v
    r2 = (x - N / 2) ** 2 + (y - N / 2) ** 2
    bump = 3.0 * np.exp(-r2 / (2 * 8.0**2))
    flat = r2 > 24.0**2
    return aberration, bump, flat


def _plane_free(phase, flat):
    y, x = np.indices(phase.shape, dtype=float)
    a = np.column_stack([np.ones(flat.sum()), x[flat], y[flat]])
    coef, *_ = np.linalg.lstsq(a, phase[flat], rcond=None)
    return phase - (coef[0] + coef[1] * x + coef[2] * y)


@pytest.mark.parametrize("use_mask", [True, False])
def test_recovers_the_object_phase(use_mask):
    aberration, bump, flat = _scene()
    field = (2.0 * np.exp(1j * (aberration + bump))).astype(np.complex128)
    compensated, fit = compensate_numerically(field, flat if use_mask else None)
    assert compensated.dtype == field.dtype
    np.testing.assert_allclose(np.abs(compensated), 2.0)  # intensity unchanged
    phase = np.angle(compensated * np.exp(-1j * np.angle(compensated[0, 0])))
    error = _plane_free(phase - bump, flat)
    tolerance = 1e-3 if use_mask else 0.05  # the bump tail reaches the flat region
    assert np.sqrt(np.mean(error**2)) < tolerance
    if not use_mask:
        assert fit.fit_mask[N // 2, N // 2] == False  # noqa: E712 (structure excluded)
        assert fit.iterations > 1
    assert fit.coefficients["defocus"] != 0.0


def test_input_checks():
    with pytest.raises(ValueError, match="2D"):
        fit_aberration(np.ones((2, 3, 4), complex))
    with pytest.raises(ValueError, match="iterations"):
        fit_aberration(np.ones((8, 8), complex), iterations=0)


def test_processor_without_background_hologram():
    sys.path.insert(0, str(ROOT / "tools"))
    import numerical_compensation_study as study

    from offaxisholo.reconstruction.hologram_class import Hologram, ReferenceHologram
    from offaxisholo.reconstruction.processor_class import HologramProcessor

    logging.disable(logging.INFO)
    try:
        rng = np.random.default_rng(1)
        truth, flat = study.objects()["bump"]
        aberration = study.aberration()
        holo = Hologram(study.hologram(truth + aberration, rng), study.DHM)
        processor = HologramProcessor(holo, None, study.DHM, {"refractiveIndex": 1.5})
        processor.run(propagate=False, compensation_mode="ZernikePolynomial",
                      compensation_options={"n_modes": 15})
        assert processor.numerical_compensation is not None
        assert processor.reconstruction_dict["Compensation method"].startswith("Numerical")
        _, structure_rms = study.detrended_error(np.asarray(processor.phase_map), truth, flat)
        assert structure_rms < 0.1

        background = ReferenceHologram(study.hologram(aberration, rng),
                                       holo.first_diffraction_order_pos, study.DHM)
        processor = HologramProcessor(holo, background, study.DHM, {"refractiveIndex": 1.5})
        processor.run(propagate=False)  # default: background compensation, unchanged
        assert processor.numerical_compensation is None
        assert processor.reconstruction_dict["Compensation method"].startswith("Reference")
    finally:
        logging.disable(logging.NOTSET)


def test_reconstruction_pipeline_with_numerical_compensation(tmp_path):
    """P17: ReconstructionPipeline(compensation_method="ZernikePolynomial") needs no background file."""
    cv2 = pytest.importorskip("cv2")
    sys.path.insert(0, str(ROOT / "tools"))
    import numerical_compensation_study as study

    from offaxisholo import ReconstructionPipeline
    from offaxisholo.reconstruction.hologram_class import Hologram
    from offaxisholo.reconstruction.processor_class import HologramProcessor

    logging.disable(logging.INFO)
    try:
        rng = np.random.default_rng(1)
        truth, flat = study.objects()["bump"]
        image = study.hologram(truth + study.aberration(), rng)
        stored = np.round(image / image.max() * 65535).astype(np.uint16)
        cv2.imwrite(str(tmp_path / "object.png"), stored)
        pipe = ReconstructionPipeline(str(tmp_path / "object.png"), str(tmp_path / "out"),
                                      dhm_dictionary=study.DHM,
                                      material_dictionary={"refractiveIndex": 1.5},
                                      compensation_method="ZernikePolynomial",
                                      logger=logging.getLogger("p17"))
        assert pipe.compensation and not pipe.background_data_available
        pipe.run_reconstruction(propagation_distance=0.0, compensation_options={"n_modes": 15})
        assert pipe.processor.numerical_compensation is not None
        assert pipe.processor.reconstruction_dict["Compensation method"].startswith("Numerical")
        # the same as the processor on the stored image
        direct = HologramProcessor(Hologram(stored.astype(float), study.DHM), None, study.DHM,
                                   {"refractiveIndex": 1.5})
        direct.run(propagate=False, compensation_mode="ZernikePolynomial",
                   compensation_options={"n_modes": 15})
        np.testing.assert_allclose(np.asarray(pipe.processor.phase_map),
                                   np.asarray(direct.phase_map), atol=1e-9)
    finally:
        logging.disable(logging.NOTSET)
