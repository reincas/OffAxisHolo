"""The formula twins of tools/latex_formulas.py equal the package code (P14)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from offaxisholo.reconstruction import fieldops
from offaxisholo.reconstruction.numericalPropagation import transfer_function

TOOL = Path(__file__).resolve().parents[1] / "tools" / "latex_formulas.py"
spec = importlib.util.spec_from_file_location("latex_formulas", TOOL)
twins = importlib.util.module_from_spec(spec)
spec.loader.exec_module(twins)

LAM, N_S, N_M = 0.674994, 1.52, 1.508


def test_height_and_phase_twins():
    optics = dict(wavelength_um=LAM, n_structure=N_S, n_surround=N_M, phase_sign=1)
    assert twins.h(3.0, LAM, N_S, N_M) == pytest.approx(
        fieldops.phase_to_height_um(3.0, **optics)
    )
    assert twins.phi(2.0, LAM, N_S, N_M) == pytest.approx(
        fieldops.height_to_phase_rad(2.0, **optics)
    )


def test_propagation_twins():
    z, lam, dx, n = 2.6e-6, LAM * 1e-6, 0.2e-6, 64
    H = np.asarray(transfer_function((n, n), dx, dx, lam, z, n_medium=N_M))
    fx = np.fft.fftfreq(n, d=dx)
    for i in (0, 3, 7):  # propagating frequencies inside the band limit
        assert H[0, i] == pytest.approx(twins.H(fx[i], 0.0, lam, N_M, z))
        assert H[0, i] == pytest.approx(
            np.exp(1j * twins.k_z(fx[i], 0.0, lam, N_M) * z)
        )
    limit = twins.f_limit(lam, N_M, 1 / (n * dx), z)
    assert np.all(H[0, np.abs(fx) >= limit] == 0)


def test_symbols_are_cleaned():
    text = twins._clean(r"\frac{\mathrm{lam\_0} \phi}{\mathrm{n\_s} - \mathrm{n\_m}}")
    assert text == r"\frac{\lambda_{0} \phi}{n_{s} - n_{m}}"


def test_latex_output():
    pytest.importorskip("latexify")
    assert r"\lambda_{0}" in twins.latex(twins.h)
