# Phase unwrapping: Fast 2D vs. Least Squares (G1.8)

Generated 2026-11-13 with `tools/compare_unwrapping.py` (CPU, NumPy, double precision).

## Synthetic phases (RMS error vs. truth in rad, offset removed)

| case | noise (rad) | Fast 2D | Least Squares | Least Squares (congruent) |
|---|---|---|---|---|
| smooth bump 25 rad | 0.0 | 0.000 | 0.000 | 0.000 |
| smooth bump 25 rad | 0.3 | 0.301 | 0.301 | 0.301 |
| smooth bump 25 rad | 0.6 | 0.613 | 0.607 | 0.618 |
| step 2 rad (< pi) | 0.0 | 0.000 | 0.000 | 0.000 |
| step 2 rad (< pi) | 0.3 | 0.301 | 0.302 | 0.301 |
| step 2 rad (< pi) | 0.6 | 0.601 | 0.627 | 0.601 |
| step 5 rad (> pi, aliased) | 0.0 | 2.314 | 2.314 | 2.314 |
| step 5 rad (> pi, aliased) | 0.3 | 2.334 | 2.334 | 2.334 |
| step 5 rad (> pi, aliased) | 0.6 | 2.391 | 2.366 | 2.391 |
| bump + step 2 rad | 0.0 | 0.000 | 0.000 | 0.000 |
| bump + step 2 rad | 0.3 | 0.300 | 0.307 | 0.378 |
| bump + step 2 rad | 0.6 | 0.600 | 0.742 | 2.359 |

## Real holograms (no ground truth; preset Zeiss 63x, default propagation)

| hologram | size | 2pi jumps in wrapped phase | unwrapped range (rad) | RMS(LS - Fast2D) | max abs diff | pixels > pi | LS congruent RMS diff | t Fast2D (s) | t LS (s) |
|---|---|---|---|---|---|---|---|---|---|
| developed/DOE1.tif | 1024x1024 | 6159 | 22.77 | 1.802 | 10.68 | 7.81 % | 3.062 | 0.81 | 0.25 |
| developed/rect1.tif | 1024x1024 | 752 | 11.11 | 0.654 | 4.93 | 0.05 % | 0.345 | 0.90 | 0.14 |
| developed/stair1.tif | 1024x1024 | 3151 | 17.24 | 2.327 | 8.49 | 21.92 % | 2.992 | 0.89 | 0.16 |
| print/DOE1.png | 1024x1024 | 0 | 2.34 | 0.000 | 0.00 | 0.00 % | 0.000 | 0.84 | 0.25 |
| print/rect1.png | 1024x1024 | 260 | 2.03 | 0.000 | 0.00 | 0.00 % | 0.000 | 0.62 | 0.12 |
| print/stair1.png | 1024x1024 | 0 | 1.69 | 0.000 | 0.00 | 0.00 % | 0.000 | 0.80 | 0.24 |

## Notes

- 'Least Squares' distributes phase residues (noise, discontinuities) over the image instead of isolating them: smoother result, step heights can be underestimated.
- 'congruent' adds W(psi - phi) to the LS result, so that it differs from the wrapped phase only by multiples of 2 pi.
- Steps larger than pi between neighbouring pixels violate the sampling condition; no unwrapping method can recover them.
- Real holograms without 2 pi jumps (wrapped phase already continuous) are trivially identical for both methods and do not discriminate them.
- Decision on the default method: user (see ToDos.txt). Until then 'Fast 2D' stays the default.

## K11-T — test plan: temporal vs. spatial unwrapping

Added 2026-11-18 from the decision session of 2026-11-17/18 (O5, work package 7). Executed by K11.

**Rationale.** Spatial unwrapping fails first at steep walls and at steps > π between neighbouring
pixels. Between two layers the phase changes little, so unwrapping the difference to the previous layer
avoids the ambiguity: φₙ = φₙ₋₁ + wrap(φₙ − φₙ₋₁) (`TemporalUnwrapper`). Printed structures are ≤ 15 µm
high; with SZ2080 in-situ (Δn = 0.012 at 674.994 nm) the phase stays ≤ ≈ 1.7 rad < π, so **no 2π
ambiguity is expected in-situ**. Jumps appear in-situ only for Δn > λ/(2h) ≈ 0.0225 (h = 15 µm). The
question matters for materials with a higher Δn, for the general choice of method, and for developed
structures in air (Δn ≈ 0.52 → ≈ 72 rad at 15 µm).

**Preconditions.** A fixed mosaic grid per structure, registration between layers (MIRA), and the
previous-layer state per structure on the DHM-PC.

**Data.**
- Synthetic layer sequences: stairs, pillars, a DOE profile, steep walls; final height ≤ 15 µm;
  Δn 0.01–0.05; noise 0.05–0.6 rad; coherent pattern noise; one missing layer and one mis-registered
  layer.
- Real in-situ series with `keep_raw = all`, plus an ex-situ reference (Sensofar / AFM) of the developed
  structure.
- Developed structures in air for `fast2d` vs. least squares.

**Methods.** `fast2d` per layer; least squares (`congruent=True` and `False`); `temporal`; `temporal`
with re-anchoring (spatial re-anchor every N layers or when the consistency check fails).

**Metrics.** RMS error against the truth, step-height error, error at walls, drift over the layer count,
recovery after a bad layer, residues, runtime per tile; real data: agreement of the final layer with the
ex-situ reference and layer-to-layer smoothness.

**Risk.** Errors propagate in `temporal` → re-anchoring and consistency checks; during the study store
the spatial **and** the temporal result per layer.

**Criterion.** `temporal` becomes the in-situ default only if it is never worse than `fast2d`, is clearly
better at walls / tall structures, shows no drift above the noise over the full layer count, and recovers
from a bad layer by re-anchoring. Least squares becomes a default only if the same comparison shows it
better than `fast2d` on developed structures.

<!-- K11-T results -->

### K11-T results, synthetic part (2026-12-04, `tools/unwrapping_k11t.py`, 128 × 128 px, 30 layers of 0.5 µm, CPU)

RMS error of the last layer against the truth in rad (offset removed); walls = pixels with a height gradient > 1 µm/px; step = error of the top-to-base height in µm; drift = slope of the error per layer × layers (rad); tail = worst error in the second half of the sequence.

| structure | Δn | noise | special | residues | fast2d | LS | LS congr. | temporal | temp. re-anchor | walls fast2d | walls temporal | step fast2d | step temporal | drift temporal | tail temporal | tail re-anchor | temp. guarded | tail guarded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stairs | 0.012 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | -0.00 | -0.00 | -0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| stairs | 0.012 | 0.3 | - | 0 | 0.308 | 0.308 | 0.308 | 0.308 | 0.308 | 0.318 | 0.318 | -0.05 | -0.05 | +0.000 | 0.310 | 0.310 | 0.308 | 0.310 |
| stairs | 0.012 | 0.6 | - | 13 | 0.601 | 0.607 | 0.601 | 0.786 | 0.603 | 0.599 | 0.793 | -0.06 | -0.05 | +0.178 | 0.786 | 0.675 | 0.603 | 0.675 |
| stairs | 0.03 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.088 | 0.088 | -0.00 | -0.00 | +0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| stairs | 0.03 | 0.3 | - | 0 | 0.311 | 0.311 | 0.311 | 0.311 | 0.311 | 0.311 | 0.311 | -0.04 | -0.04 | -0.000 | 0.311 | 0.311 | 0.311 | 0.311 |
| stairs | 0.03 | 0.6 | - | 18 | 0.609 | 0.617 | 0.609 | 0.782 | 0.612 | 0.595 | 0.859 | +0.07 | +0.01 | +0.175 | 0.782 | 0.660 | 0.612 | 0.660 |
| stairs | 0.05 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.088 | 0.088 | -0.00 | -0.00 | -0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| stairs | 0.05 | 0.3 | - | 12 | 0.307 | 0.453 | 0.387 | 0.307 | 0.307 | 0.315 | 0.315 | +0.04 | +0.04 | -0.000 | 0.311 | 0.311 | 0.307 | 0.311 |
| stairs | 0.05 | 0.6 | - | 48 | 0.604 | 0.989 | 0.744 | 0.763 | 0.619 | 0.644 | 0.741 | +0.01 | -0.12 | +0.168 | 0.763 | 0.677 | 0.619 | 0.677 |
| pillars | 0.012 | 0.05 | - | 0 | 0.086 | 0.086 | 0.086 | 0.086 | 0.086 | 0.085 | 0.085 | -0.08 | -0.08 | -0.000 | 0.087 | 0.087 | 0.086 | 0.087 |
| pillars | 0.012 | 0.3 | - | 0 | 0.309 | 0.309 | 0.309 | 0.309 | 0.309 | 0.308 | 0.308 | -0.07 | -0.07 | -0.002 | 0.311 | 0.311 | 0.309 | 0.311 |
| pillars | 0.012 | 0.6 | - | 13 | 0.603 | 0.608 | 0.603 | 0.769 | 0.612 | 0.615 | 0.690 | -0.12 | -0.37 | +0.188 | 0.769 | 0.671 | 0.612 | 0.671 |
| pillars | 0.03 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.086 | 0.086 | -0.04 | -0.04 | +0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| pillars | 0.03 | 0.3 | - | 0 | 0.308 | 0.308 | 0.308 | 0.308 | 0.308 | 0.300 | 0.300 | -0.08 | -0.08 | +0.000 | 0.311 | 0.311 | 0.308 | 0.311 |
| pillars | 0.03 | 0.6 | - | 30 | 0.606 | 0.628 | 0.605 | 0.776 | 0.604 | 0.608 | 0.866 | -0.04 | -0.15 | +0.182 | 0.776 | 0.669 | 0.604 | 0.669 |
| pillars | 0.05 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.086 | 0.086 | -0.02 | -0.02 | -0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| pillars | 0.05 | 0.3 | - | 25 | 0.309 | 0.392 | 0.309 | 0.309 | 0.309 | 0.309 | 0.309 | +0.01 | +0.01 | +0.003 | 0.311 | 0.311 | 0.309 | 0.311 |
| pillars | 0.05 | 0.6 | - | 118 | 0.628 | 0.927 | 0.964 | 0.796 | 0.642 | 0.768 | 0.849 | -0.03 | -0.15 | +0.192 | 0.796 | 0.697 | 0.642 | 0.697 |
| doe | 0.012 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | +0.10 | +0.10 | +0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| doe | 0.012 | 0.3 | - | 0 | 0.307 | 0.307 | 0.307 | 0.307 | 0.307 | 0.304 | 0.304 | +0.17 | +0.17 | -0.001 | 0.310 | 0.310 | 0.307 | 0.310 |
| doe | 0.012 | 0.6 | - | 13 | 0.598 | 0.601 | 0.599 | 0.770 | 0.609 | 0.605 | 0.817 | +0.20 | +0.09 | +0.168 | 0.770 | 0.662 | 0.609 | 0.662 |
| doe | 0.03 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.086 | 0.086 | +0.03 | +0.03 | +0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| doe | 0.03 | 0.3 | - | 0 | 0.308 | 0.308 | 0.308 | 0.308 | 0.308 | 0.309 | 0.309 | +0.09 | +0.09 | +0.001 | 0.312 | 0.312 | 0.308 | 0.312 |
| doe | 0.03 | 0.6 | - | 27 | 0.602 | 0.665 | 0.602 | 0.755 | 0.614 | 0.600 | 0.739 | -0.08 | -0.13 | +0.152 | 0.755 | 0.650 | 0.614 | 0.650 |
| doe | 0.05 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | +0.01 | +0.01 | -0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| doe | 0.05 | 0.3 | - | 34 | 0.309 | 1.405 | 0.881 | 0.309 | 0.309 | 0.310 | 0.310 | -0.00 | -0.00 | +0.000 | 0.312 | 0.312 | 0.309 | 0.312 |
| doe | 0.05 | 0.6 | - | 107 | 0.619 | 2.442 | 2.909 | 0.790 | 0.665 | 0.658 | 0.782 | -0.01 | -0.11 | +0.201 | 0.790 | 0.673 | 0.665 | 0.673 |
| wall | 0.012 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.089 | 0.089 | +0.03 | +0.03 | +0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| wall | 0.012 | 0.3 | - | 0 | 0.307 | 0.307 | 0.307 | 0.307 | 0.307 | 0.316 | 0.316 | +0.01 | +0.01 | +0.001 | 0.310 | 0.310 | 0.307 | 0.310 |
| wall | 0.012 | 0.6 | - | 14 | 0.603 | 0.606 | 0.603 | 0.781 | 0.608 | 0.612 | 0.668 | +0.17 | +0.02 | +0.195 | 0.785 | 0.675 | 0.608 | 0.675 |
| wall | 0.03 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.088 | 0.088 | +0.01 | +0.01 | -0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| wall | 0.03 | 0.3 | - | 0 | 0.308 | 0.308 | 0.308 | 0.308 | 0.308 | 0.301 | 0.301 | -0.00 | -0.00 | -0.001 | 0.311 | 0.311 | 0.308 | 0.311 |
| wall | 0.03 | 0.6 | - | 25 | 0.606 | 0.642 | 0.614 | 0.784 | 0.608 | 0.611 | 0.827 | +0.00 | -0.10 | +0.181 | 0.784 | 0.665 | 0.608 | 0.665 |
| wall | 0.05 | 0.05 | - | 0 | 0.086 | 0.086 | 0.086 | 0.086 | 0.086 | 0.088 | 0.088 | +0.00 | +0.00 | +0.000 | 0.087 | 0.087 | 0.086 | 0.087 |
| wall | 0.05 | 0.3 | - | 34 | 0.309 | 0.728 | 2.983 | 0.309 | 0.309 | 0.307 | 0.307 | +0.01 | +0.01 | +0.001 | 0.311 | 0.311 | 0.309 | 0.311 |
| wall | 0.05 | 0.6 | - | 90 | 0.611 | 1.373 | 3.063 | 0.808 | 0.621 | 0.680 | 0.771 | +0.03 | -0.09 | +0.215 | 0.808 | 0.680 | 0.621 | 0.680 |
| wall_sharp | 0.012 | 0.05 | - | 0 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 | 0.089 | 0.089 | +0.02 | +0.02 | -0.000 | 0.087 | 0.087 | 0.087 | 0.087 |
| wall_sharp | 0.012 | 0.3 | - | 0 | 0.307 | 0.307 | 0.307 | 0.307 | 0.307 | 0.310 | 0.310 | -0.03 | -0.03 | +0.000 | 0.312 | 0.312 | 0.307 | 0.312 |
| wall_sharp | 0.012 | 0.6 | - | 17 | 0.607 | 0.620 | 0.607 | 0.821 | 0.607 | 0.589 | 0.746 | -0.01 | -0.23 | +0.219 | 0.821 | 0.673 | 0.607 | 0.673 |
| wall_sharp | 0.03 | 0.05 | - | 4 | 3.020 | 3.020 | 3.020 | 0.087 | 3.020 | 3.142 | 0.088 | -22.50 | +0.00 | +0.001 | 0.087 | 3.020 | 0.087 | 0.087 |
| wall_sharp | 0.03 | 0.3 | - | 34 | 3.033 | 2.744 | 3.033 | 0.306 | 3.033 | 3.155 | 0.299 | -22.49 | +0.01 | -0.001 | 0.310 | 3.033 | 0.306 | 0.310 |
| wall_sharp | 0.03 | 0.6 | - | 72 | 3.084 | 2.258 | 3.079 | 0.794 | 3.088 | 3.143 | 0.621 | -22.47 | -0.16 | +0.183 | 0.794 | 3.088 | 0.662 | 0.684 |
| wall_sharp | 0.05 | 0.05 | - | 2 | 3.019 | 3.019 | 3.019 | 0.087 | 3.019 | 3.141 | 0.086 | -13.49 | +0.01 | -0.000 | 0.087 | 3.020 | 0.087 | 0.087 |
| wall_sharp | 0.05 | 0.3 | - | 20 | 3.033 | 3.033 | 3.033 | 0.311 | 3.033 | 3.154 | 0.310 | -13.49 | +0.01 | +0.003 | 0.311 | 3.037 | 0.311 | 0.311 |
| wall_sharp | 0.05 | 0.6 | - | 54 | 3.071 | 3.104 | 3.072 | 0.829 | 3.073 | 3.208 | 0.754 | -13.46 | -0.07 | +0.234 | 0.829 | 3.303 | 0.720 | 0.796 |
| stairs | 0.03 | 0.3 | missing | 0 | 0.309 | 0.309 | 0.309 | 0.309 | 0.309 | 0.314 | 0.314 | +0.02 | +0.02 | +0.000 | 0.312 | 0.312 | 0.309 | 0.312 |
| pillars | 0.03 | 0.3 | missing | 0 | 0.307 | 0.307 | 0.307 | 0.307 | 0.307 | 0.311 | 0.311 | -0.09 | -0.09 | -0.000 | 0.311 | 0.311 | 0.307 | 0.311 |
| doe | 0.03 | 0.3 | missing | 0 | 0.311 | 0.311 | 0.311 | 0.311 | 0.311 | 0.308 | 0.308 | -0.03 | -0.03 | +0.001 | 0.312 | 0.312 | 0.311 | 0.312 |
| wall | 0.03 | 0.3 | missing | 0 | 0.304 | 0.304 | 0.304 | 0.304 | 0.304 | 0.311 | 0.311 | -0.02 | -0.02 | -0.002 | 0.313 | 0.313 | 0.304 | 0.313 |
| wall_sharp | 0.03 | 0.3 | missing | 36 | 3.029 | 2.698 | 3.029 | 0.307 | 3.029 | 3.148 | 0.307 | -22.45 | +0.05 | +0.001 | 0.310 | 3.029 | 0.311 | 0.314 |
| stairs | 0.03 | 0.3 | shifted | 0 | 0.310 | 0.310 | 0.310 | 0.314 | 0.310 | 0.315 | 0.315 | +0.00 | +0.00 | +0.005 | 0.315 | 0.314 | 0.310 | 0.314 |
| pillars | 0.03 | 0.3 | shifted | 0 | 0.306 | 0.306 | 0.306 | 0.314 | 0.306 | 0.311 | 0.365 | -0.06 | -0.07 | +0.012 | 0.318 | 0.318 | 0.306 | 0.318 |
| doe | 0.03 | 0.3 | shifted | 0 | 0.307 | 0.307 | 0.307 | 0.325 | 0.307 | 0.304 | 0.322 | +0.04 | +0.05 | +0.030 | 0.331 | 0.331 | 0.307 | 0.331 |
| wall | 0.03 | 0.3 | shifted | 0 | 0.307 | 0.307 | 0.307 | 0.315 | 0.307 | 0.297 | 0.393 | +0.02 | +0.02 | +0.011 | 0.318 | 0.317 | 0.307 | 0.317 |
| wall_sharp | 0.03 | 0.3 | shifted | 35 | 3.034 | 2.794 | 3.034 | 0.322 | 3.034 | 3.133 | 0.294 | -22.49 | +0.01 | +0.022 | 0.326 | 3.034 | 0.306 | 0.324 |

Runtime per tile (mean, ms): fast2d 7.4, ls 4.8, ls_congruent 4.8, temporal 0.7, temporal_reanchor 1.1, temporal_guarded 1.2.

Criterion of K11-T on the synthetic data (the real-data part — in-situ series with `keep_raw = all` and an ex-situ reference, developed structures in air — is still open):

- temporal never worse than fast2d: **no**
- temporal clearly better at walls (dn >= 0.03): **yes**
- temporal without drift above the noise: **yes**
- re-anchored temporal recovers from a bad layer: **no**
- least squares (congruent) better than fast2d: **no**
- guarded re-anchor (K29) keeps aliased walls at the temporal error: **yes**
- guarded re-anchor (K29) at the fast2d error for noise 0.6 rad: **yes**

The defaults stay unchanged (`fast2d`; a single result stays wrapped) until the real-data part is done and the maintainer decides O5.

<!-- /K11-T results -->

### K11-T findings, synthetic part (2026-12-03)

- **In-situ with SZ2080 (Δn = 0.012) all methods agree** up to noise 0.3 rad: no 2π ambiguity, as expected (§"K11-T"
  rationale). Spatial unwrapping (`fast2d`) is sufficient there.
- **Sharp walls (`wall_sharp`, Δn ≥ 0.03):** the edge exceeds π per pixel; `fast2d` and least squares lose the step
  (13–22 µm height error, ≈ 3 rad RMS), `temporal` keeps it (error at the noise level). This is the case the temporal
  method is for.
- **High noise (0.6 rad):** `temporal` is worse than `fast2d` (≈ 0.78 vs. 0.60 rad): noisy increments near ±π add
  2π errors that accumulate (drift ≈ 0.2 rad over 31 layers). So "never worse than `fast2d`" does not hold.
- **Missing or mis-registered layer:** with 0.5 µm layers one missing capture changes the phase by ≤ 0.3 rad, so
  `temporal` loses nothing; a 3 px shift adds a small transient error that does not persist.
- **Re-anchoring on `fast2d` is not safe:** every N layers it copies the spatial result, so at an aliased wall it
  brings the spatial error back (`temporal re-anchor` ≈ `fast2d` for `wall_sharp`). A re-anchor needs a guard (only
  where spatial and temporal agree, or per region) — follow-up K29.
- **Least squares** is never better than `fast2d` on these sequences; congruent LS fails badly at steps with noise.
- **Verdict on the criterion (synthetic only):** `temporal` may not become the general default (fails at high noise
  and needs a guarded re-anchor); it is the method of choice for tall / steep structures with a higher Δn. Least
  squares does not become a default. The real-data part and the decision O5 stay open.

### K29 — guarded re-anchoring (2026-12-04)

`TemporalUnwrapper(reanchor_every=N, guard="regions")`: the temporal sum and the aligned spatial unwrap are
congruent, so they differ only by multiples of 2π in connected regions. Small regions (at most
`max_region_fraction`, default 0.2 % of the pixels, 8-connected) are 2π slips of the temporal sum at noisy pixels and
take the spatial value; large coherent regions are steps the spatial unwrap lost at a wall steeper than π per pixel
and keep the temporal value. Column "temp. guarded" of the table above (every 10 layers, same sequences):

- aliased walls (`wall_sharp`, Δn ≥ 0.03): the guarded tracker stays at the temporal error (0.087 / 0.306 rad at
  noise 0.05 / 0.3) where the plain re-anchor copies the spatial loss back (≈ 3.0 rad); at noise 0.6 it is better than
  `temporal` (0.66 / 0.72 against 0.79 / 0.83 rad);
- noise 0.6 rad on every other structure: at the `fast2d` error (within 10 % + 0.02 rad), where `temporal` drifts to
  ≈ 0.78 rad;
- runtime per tile 1.2 ms (temporal 0.7 ms, plain re-anchor 1.1 ms) on the CPU.

It does not change the default (`guard=None`), and the decision O5 (default method in-situ) still waits for the
real-data part of K11-T.

