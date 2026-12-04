"""
Test plan K11-T on synthetic layer sequences: temporal vs. spatial unwrapping.

    python tools/unwrapping_k11t.py [--n 128] [--layers 30] [--out FILE] [--quick]

Implements the synthetic part of ``docs/realtime/unwrapping_comparison.md``
§"K11-T": layer sequences of stairs, pillars, a 4-level DOE and a steep wall
(final height 15 µm, layer 0.5 µm, optical blur 1 px; a sharp wall with
0.3 px whose edge exceeds pi per pixel), Δn 0.012 / 0.03 / 0.05
at 674.994 nm, white phase noise 0.05 / 0.3 / 0.6 rad plus a fixed coherent
pattern (0.1 rad); special sequences with one missing layer and one
mis-registered layer (3 px). Methods: ``fast2d`` and least squares
(plain / congruent) per layer, ``temporal`` and ``temporal`` re-anchored every
10 layers (``fast2d``). Metrics: RMS error of the last layer against the truth
(offset removed), error at walls, step height error, drift of the error over
the layers, worst error after a bad layer, residues, runtime per tile.

Writes the result section between the markers ``<!-- K11-T results -->`` and
``<!-- /K11-T results -->`` of the report (default
``docs/realtime/unwrapping_comparison.md``; appended if missing).
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import numpy as np

from offaxisholo.realtime import TemporalUnwrapper, residue_count, unwrap_tile

ROOT = Path(__file__).resolve().parents[1]
WAVELENGTH_UM = 0.674994
FINAL_UM = 15.0
LAYER_UM = 0.5
START, END = "<!-- K11-T results -->", "<!-- /K11-T results -->"
STRUCTURES = ("stairs", "pillars", "doe", "wall", "wall_sharp")
#: Optical blur per structure (px); the sharp wall exceeds pi per pixel for Δn ≥ 0.03
BLUR_PX = {"wall_sharp": 0.3}
DELTA_N = (0.012, 0.03, 0.05)
NOISE_RAD = (0.05, 0.3, 0.6)
METHODS = (
    "fast2d",
    "ls",
    "ls_congruent",
    "temporal",
    "temporal_reanchor",
    "temporal_guarded",  # K29: re-anchor only small disagreement regions
)
#: Wall error of fast2d above which a wall counts as aliased (rad)
ALIASED_RAD = 1.5


def blur(image, sigma=1.0):
    """Gaussian blur by FFT (periodic; the structures keep away from the border)."""
    n0, n1 = image.shape
    f0 = np.fft.fftfreq(n0)[:, None]
    f1 = np.fft.fftfreq(n1)[None, :]
    kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (f0**2 + f1**2))
    return np.real(np.fft.ifft2(np.fft.fft2(image) * kernel))


def final_height(structure: str, n: int) -> np.ndarray:
    """Final height map in µm (blurred by 1 px)."""
    y, x = np.indices((n, n), dtype=float)
    inside = (abs(x - n / 2) < n * 0.3) & (abs(y - n / 2) < n * 0.3)
    if structure == "stairs":
        level = np.clip(np.floor((x - n * 0.2) / (n * 0.15)) + 1, 1, 4)
        h = inside * level * FINAL_UM / 4
    elif structure == "pillars":
        h = np.zeros((n, n))
        for cy in (0.3, 0.5, 0.7):
            for cx in (0.3, 0.5, 0.7):
                h[(x - cx * n) ** 2 + (y - cy * n) ** 2 < (0.07 * n) ** 2] = FINAL_UM
    elif structure == "doe":
        period = n * 0.15
        level = np.floor((x % period) / period * 4)
        h = inside * level * FINAL_UM / 3
    elif structure in ("wall", "wall_sharp"):
        h = inside * FINAL_UM
    else:
        raise ValueError(structure)
    return blur(h, BLUR_PX.get(structure, 1.0))


def layer_heights(final: np.ndarray, n_layers: int) -> list[np.ndarray]:
    """Height after each layer: printed up to k · layer height."""
    return [np.minimum(final, k * LAYER_UM) for k in range(n_layers + 1)]


def to_phase(height_um, delta_n):
    return 2 * np.pi * delta_n * height_um / WAVELENGTH_UM


def wrap(phase):
    return np.angle(np.exp(1j * phase))


def rms(error, mask=None):
    e = error if mask is None else error[mask]
    e = e - e.mean()
    return float(np.sqrt(np.mean(e**2)))


def sequence(structure, delta_n, noise, *, n, n_layers, seed, special=None):
    """Truth and measured wrapped phases per layer (``special``: missing / shifted)."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((n, n), dtype=float)
    pattern = 0.1 * np.sin(2 * np.pi * (x + 0.5 * y) / 23.0)  # coherent, fixed
    final = final_height(structure, n)
    truths, measured = [], []
    bad = n_layers // 2
    for k, h in enumerate(layer_heights(final, n_layers)):
        truth = to_phase(h, delta_n)
        observed = truth
        if special == "shifted" and k == bad:
            observed = np.roll(truth, 3, axis=1)
        if special == "missing" and k == bad:
            continue  # no capture of this layer
        truths.append(truth)
        measured.append(wrap(observed + pattern + noise * rng.standard_normal((n, n))))
    return final, truths, measured


def run(final, truths, measured, delta_n):
    """Unwrap every layer with every method; errors against the truth."""
    walls = np.hypot(*np.gradient(final)) > 1.0  # µm per pixel
    errors = {m: [] for m in METHODS}
    times = {m: 0.0 for m in METHODS}
    temporal = TemporalUnwrapper()
    anchored = TemporalUnwrapper(reanchor_every=10)
    guarded = TemporalUnwrapper(reanchor_every=10, guard="regions")
    last = {}
    residues = []
    for truth, psi in zip(truths, measured, strict=True):
        residues.append(residue_count(psi))
        for method in METHODS:
            t0 = time.perf_counter()
            if method == "fast2d":
                phase = unwrap_tile(psi, "fast2d").phase_rad
            elif method == "ls":
                phase = unwrap_tile(psi, "least_squares").phase_rad
            elif method == "ls_congruent":
                phase = unwrap_tile(psi, "least_squares", congruent=True).phase_rad
            elif method == "temporal":
                phase = temporal.update(np.exp(1j * psi))
            elif method == "temporal_guarded":
                phase = guarded.update(np.exp(1j * psi))
            else:
                phase = anchored.update(np.exp(1j * psi))
            times[method] += time.perf_counter() - t0
            errors[method].append(rms(phase - truth))
            last[method] = phase
    truth = truths[-1]
    top = final > 0.9 * final.max()
    base = final < 0.05 * final.max()
    result = {"residues": int(np.mean(residues))}
    for method in METHODS:
        e = np.asarray(errors[method])
        phase = last[method]
        step = (phase[top].mean() - phase[base].mean()) - (
            truth[top].mean() - truth[base].mean()
        )
        height_err = step * WAVELENGTH_UM / (2 * np.pi * delta_n)
        result[method] = {
            "rms_last": float(e[-1]),
            "rms_walls": rms(phase - truth, walls),
            "step_um": float(height_err),
            "drift": (
                float(np.polyfit(np.arange(len(e)), e, 1)[0]) if len(e) > 2 else 0.0
            ),
            "worst_tail": (
                float(e[len(e) // 2 + 1 :].max()) if len(e) > 3 else float(e.max())
            ),
            "ms": 1e3 * times[method] / len(truths),
        }
    return result


def cases(quick=False):
    """(structure, Δn, noise, special) of the plan; ``quick`` for tests."""
    if quick:
        return [("wall", 0.05, 0.05, None), ("stairs", 0.03, 0.3, "missing")]
    out = [(s, dn, nz, None) for s in STRUCTURES for dn in DELTA_N for nz in NOISE_RAD]
    for special in ("missing", "shifted"):
        out += [(s, 0.03, 0.3, special) for s in STRUCTURES]
    return out


def evaluate(rows) -> dict:
    """Criterion of K11-T on the synthetic rows (real-data part not covered)."""
    plain = [r for r in rows if r["special"] is None]
    never_worse = all(
        r["temporal"]["rms_last"] <= 1.05 * r["fast2d"]["rms_last"] + 0.01
        for r in plain
    )
    tall = [r for r in plain if r["delta_n"] >= 0.03]
    aliased = [r for r in tall if r["fast2d"]["rms_walls"] > ALIASED_RAD]
    better_walls = bool(aliased) and all(
        r["temporal"]["rms_walls"] < 0.5 * r["fast2d"]["rms_walls"] for r in aliased
    )
    no_drift = all(
        r["temporal"]["drift"] * len_layers(r) < max(r["noise"], 0.05) for r in plain
    )
    bad = [r for r in rows if r["special"] is not None]
    recovers = all(
        r["temporal_reanchor"]["worst_tail"] <= 1.2 * r["noise"] + 0.15 for r in bad
    )
    ls_better = all(
        r["ls_congruent"]["rms_last"] < r["fast2d"]["rms_last"] for r in plain
    )
    # K29: the guarded re-anchor keeps the temporal result where fast2d loses a
    # step, and comes back to the fast2d level where temporal slips at high noise
    walls_kept = all(
        r["temporal_guarded"]["rms_last"] <= 1.1 * r["temporal"]["rms_last"] + 0.02
        for r in aliased
    )
    noisy = [r for r in plain if r["noise"] >= 0.6 and r not in aliased]
    noise_fixed = all(
        r["temporal_guarded"]["rms_last"] <= 1.1 * r["fast2d"]["rms_last"] + 0.02
        for r in noisy
    )
    return {
        "temporal never worse than fast2d": never_worse,
        "temporal clearly better at walls (dn >= 0.03)": better_walls,
        "temporal without drift above the noise": no_drift,
        "re-anchored temporal recovers from a bad layer": recovers,
        "least squares (congruent) better than fast2d": ls_better,
        "guarded re-anchor (K29) keeps aliased walls at the temporal error": walls_kept,
        "guarded re-anchor (K29) at the fast2d error for noise 0.6 rad": noise_fixed,
    }


def len_layers(row):
    return row["n_layers"]


def report(rows, verdict, *, n, n_layers) -> str:
    lines = [
        START,
        "",
        f"### K11-T results, synthetic part ({date.today().isoformat()}, "
        f"`tools/unwrapping_k11t.py`, {n} × {n} px, {n_layers} layers of "
        f"{LAYER_UM} µm, CPU)",
        "",
        "RMS error of the last layer against the truth in rad (offset removed); "
        "walls = pixels with a height gradient > 1 µm/px; step = error of the "
        "top-to-base height in µm; drift = slope of the error per layer × "
        "layers (rad); tail = worst error in the second half of the sequence.",
        "",
        "| structure | Δn | noise | special | residues | fast2d | LS | LS congr. | "
        "temporal | temp. re-anchor | walls fast2d | walls temporal | step fast2d | "
        "step temporal | drift temporal | tail temporal | tail re-anchor | "
        "temp. guarded | tail guarded |",
        "|" + "---|" * 19,
    ]
    for r in rows:
        f, t, a = r["fast2d"], r["temporal"], r["temporal_reanchor"]
        g = r["temporal_guarded"]
        lines.append(
            f"| {r['structure']} | {r['delta_n']} | {r['noise']} | "
            f"{r['special'] or '-'} "
            f"| {r['residues']} | {f['rms_last']:.3f} | {r['ls']['rms_last']:.3f} | "
            f"{r['ls_congruent']['rms_last']:.3f} | {t['rms_last']:.3f} | "
            f"{a['rms_last']:.3f} | {f['rms_walls']:.3f} | {t['rms_walls']:.3f} | "
            f"{f['step_um']:+.2f} | {t['step_um']:+.2f} | "
            f"{t['drift'] * r['n_layers']:+.3f} | {t['worst_tail']:.3f} | "
            f"{a['worst_tail']:.3f} | {g['rms_last']:.3f} | {g['worst_tail']:.3f} |"
        )
    times = {m: np.mean([r[m]["ms"] for r in rows]) for m in METHODS}
    lines += [
        "",
        "Runtime per tile (mean, ms): "
        + ", ".join(f"{m} {v:.1f}" for m, v in times.items())
        + ".",
        "",
        "Criterion of K11-T on the synthetic data (the real-data part — in-situ series "
        "with `keep_raw = all` and an ex-situ reference, developed structures in air — "
        "is still open):",
        "",
    ]
    lines += [f"- {name}: **{'yes' if ok else 'no'}**" for name, ok in verdict.items()]
    lines += [
        "",
        "The defaults stay unchanged (`fast2d`; a single result stays wrapped) "
        "until the real-data part is done and the maintainer decides O5.",
        "",
        END,
    ]
    return "\n".join(lines)


def run_plan(*, n=128, n_layers=30, quick=False, seed=0):
    rows = []
    for i, (structure, dn, noise, special) in enumerate(cases(quick)):
        final, truths, measured = sequence(
            structure, dn, noise, n=n, n_layers=n_layers, seed=seed + i, special=special
        )
        row = run(final, truths, measured, dn)
        row.update(
            structure=structure,
            delta_n=dn,
            noise=noise,
            special=special,
            n_layers=len(truths),
        )
        rows.append(row)
    return rows


def write_report(text: str, path: Path) -> None:
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if START in old and END in old:
        new = old[: old.index(START)] + text + old[old.index(END) + len(END) :]
    else:
        new = old.rstrip("\n") + "\n\n" + text + "\n"
    path.write_text(new, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="K11-T on synthetic layer sequences")
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--layers", type=int, default=30)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "realtime" / "unwrapping_comparison.md",
    )
    args = parser.parse_args(argv)
    rows = run_plan(n=args.n, n_layers=args.layers, quick=args.quick)
    verdict = evaluate(rows)
    text = report(rows, verdict, n=args.n, n_layers=args.layers)
    write_report(text, args.out)
    for name, ok in verdict.items():
        print(f"{name}: {'yes' if ok else 'no'}")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
