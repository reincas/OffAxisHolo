r"""LaTeX of the core formulas for papers (P14), with a check that they equal the code.

Evaluation of latexify-py (0.4.4, 2026-12-04): it turns a Python function into LaTeX,
but only a function that is one expression (assignments allowed). The package
functions have guards (``if``), backend calls and long identifiers; latexify refuses
them ("only Assign nodes in multiline functions") or renders ``\mathrm{math}.\pi`` and
``\mathrm{n\_structure}``. So this tool keeps **formula twins**: one plain expression
per core formula with short symbols (``from math import pi, sqrt, exp``), renders them
with ``use_math_symbols`` and turns ``\mathrm{n\_s}`` into ``n_{s}`` and ``lam`` into
``\lambda`` afterwards. ``tests/test_latex_formulas.py`` checks every twin numerically
against the package function it mirrors, so a formula in a paper cannot drift from
the code.

    python tools/latex_formulas.py            # prints the LaTeX (needs latexify-py)

latexify-py is not a dependency of the package and does not install on Python 3.14
yet; run the tool in an environment with Python <= 3.12 and latexify-py.
"""

from __future__ import annotations

import re
from cmath import exp
from math import pi, sqrt

# --------------------------------------------------------------------- formula twins
# lam_0 = vacuum wavelength, n_s / n_m = index of structure / medium, phi = unwrapped
# phase, h = height, z = distance, f_x / f_y = spatial frequencies, Delta_f = frequency
# sampling interval.


def h(phi, lam_0, n_s, n_m):
    """Height from phase: fieldops.phase_to_height_um (phase_sign 1)."""
    return lam_0 * phi / (2 * pi * (n_s - n_m))


def phi(h, lam_0, n_s, n_m):
    """Phase from height: fieldops.height_to_phase_rad (phase_sign 1)."""
    return 2 * pi * (n_s - n_m) * h / lam_0


def k_z(f_x, f_y, lam_0, n_m):
    """Longitudinal wave number of the angular spectrum method (propagating part)."""
    return 2 * pi * sqrt((n_m / lam_0) ** 2 - f_x**2 - f_y**2)


def H(f_x, f_y, lam_0, n_m, z):
    """Transfer function of free space: numericalPropagation.transfer_function."""
    return exp(1j * 2 * pi * z * sqrt((n_m / lam_0) ** 2 - f_x**2 - f_y**2))


def f_limit(lam_0, n_m, Delta_f, z):
    """Band limit (Matsushima, Shimobaba): numericalPropagation.transfer_function."""
    return 1 / ((lam_0 / n_m) * sqrt((2 * Delta_f * z) ** 2 + 1))


TWINS = (h, phi, k_z, H, f_limit)

BACKSLASH = "\\"
_GREEK = {"lam": r"\lambda", "Delta": r"\Delta", "phi": r"\phi"}
_SUBSCRIPTED = re.compile(r"\\mathrm\{([A-Za-z]+)\\_([A-Za-z0-9]+)\}")


def _clean(text: str) -> str:
    r"""``\mathrm{n\_s}`` -> ``n_{s}``, ``\mathrm{lam\_0}`` -> ``\lambda_{0}``."""
    text = _SUBSCRIPTED.sub(
        lambda m: f"{_GREEK.get(m.group(1), m.group(1))}_{{{m.group(2)}}}", text
    )
    return text.replace("1j " + BACKSLASH + "cdot ", "i ")


def latex(function) -> str:
    """Cleaned LaTeX of one formula twin (needs latexify-py)."""
    import latexify

    return _clean(str(latexify.get_latex(function, use_math_symbols=True)))


def main() -> None:
    try:
        import latexify  # noqa: F401
    except ImportError:
        raise SystemExit(
            "latexify-py is not installed (pip install latexify-py)."
        ) from None
    for function in TWINS:
        print(f"% {function.__doc__.splitlines()[0]}")
        print(latex(function))
        print()


if __name__ == "__main__":
    main()
