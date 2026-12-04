# LaTeX export of the core formulas (P14)

Evaluation of the maintainer's idea "latexify_py for LaTeX export of Python functions" (latexify-py 0.4.4,
2026-12-04).

**Result.** latexify renders a function only when its body is one expression (assignments allowed). The package
functions have guards (`if`), backend calls (`xp.sqrt`) and long identifiers: latexify refuses them ("only Assign
nodes in multiline functions": `intensity`, `phase_to_height`, `transfer_function`) or renders unusable LaTeX
(`\mathrm{math}.\pi`, `\mathrm{n\_structure}`). It does not install on Python 3.14 yet.

**What works.** `tools/latex_formulas.py` keeps one **formula twin** per core formula: a plain expression with
paper symbols (`from math import pi, sqrt`, `from cmath import exp`), rendered with `use_math_symbols` and cleaned
(`\mathrm{n\_s}` → `n_{s}`, `lam` → `\lambda`, `1j` → `i`). `tests/test_latex_formulas.py` checks every twin
numerically against the package function it mirrors (`phase_to_height_um`, `height_to_phase_rad`,
`transfer_function` incl. the band limit), so a formula in a paper cannot drift from the code. latexify stays out of
the package dependencies; run the tool where it installs (Python ≤ 3.12):

```
python tools/latex_formulas.py
```

Output of 2026-12-04:

```latex
% Height from phase: fieldops.phase_to_height_um (phase_sign 1).
h(\phi, \lambda_{0}, n_{s}, n_{m}) = \frac{\lambda_{0} \cdot \phi}{2 \pi \cdot \mathopen{}\left( n_{s} - n_{m} \mathclose{}\right)}

% Phase from height: fieldops.height_to_phase_rad (phase_sign 1).
\phi(h, \lambda_{0}, n_{s}, n_{m}) = \frac{2 \pi \cdot \mathopen{}\left( n_{s} - n_{m} \mathclose{}\right) h}{\lambda_{0}}

% Longitudinal wave number of the angular spectrum method (propagating part).
k_{z}(f_{x}, f_{y}, \lambda_{0}, n_{m}) = 2 \pi \cdot \sqrt{ \mathopen{}\left( \frac{n_{m}}{\lambda_{0}} \mathclose{}\right)^{2} - f_{x}^{2} - f_{y}^{2} }

% Transfer function of free space: numericalPropagation.transfer_function.
H(f_{x}, f_{y}, \lambda_{0}, n_{m}, z) = \exp \mathopen{}\left( i 2 \pi z \cdot \sqrt{ \mathopen{}\left( \frac{n_{m}}{\lambda_{0}} \mathclose{}\right)^{2} - f_{x}^{2} - f_{y}^{2} } \mathclose{}\right)

% Band limit (Matsushima, Shimobaba): numericalPropagation.transfer_function.
f_{limit}(\lambda_{0}, n_{m}, \Delta_{f}, z) = \frac{1}{\frac{\lambda_{0}}{n_{m}} \cdot \sqrt{ \mathopen{}\left( 2 \Delta_{f} z \mathclose{}\right)^{2} + 1 }}
```
