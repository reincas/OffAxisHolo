"""
Phase noise vs. number of averaged object / background frames (C14, G1.4, K13).

    python tools/noise_vs_n.py                          # synthetic frames
    python tools/noise_vs_n.py --background DIR --objects DIR --order FX FY
                               --dc-radius R [--crop n] [--region r0 r1 c0 c1]
    python tools/noise_vs_n.py --experiment EXPERIMENT --capture ID
                               --background-capture ID --config CONFIG.json
                               [--raw-root DIR] [--thresholds JSON] [--z-um Z]

Replay mode (K13): the frames of one capture of a nanofactorysystem experiment
file (or of its raw archive, K12) are reconstructed for the subsets of the first
1, 2, 4, ... N frames with every selection policy (``all``, ``robust``,
``best_half`` = ``best_k`` with k = ceil(n / 2), and ``threshold`` when
``--thresholds`` is given). The table lists the frames used and the phase noise
in the reference region (``quality["phase_noise_rad"]``, plane removed); when
MIRA is installed, also ``mira.noise.reference_noise`` on the same region (the
shared definition of MI-31), so fusion, comparison and this study give the same
number. The result is the input for decision O3 (default selection policy).

The phase noise is the standard deviation of the phase difference between
two fully independent results (object AND background frames split into two
halves; with a common background its error would cancel), divided by sqrt(2),
in an object free region. Expected:

    sigma^2 ~ sigma_obj^2 / N_obj + sigma_bg^2 / N_bg

-> more object frames only help down to the background floor; the table gives
the numbers for sensible defaults of n_obj and n_bg (to be measured on the
measurement PC with a static scene, frames as tif/png files in two folders).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from offaxisholo.realtime import (
    DemodConfig,
    DHMConfig,
    OffAxisPipeline,
    RealtimeConfig,
    SelectionPolicy,
    reconstruct_frames,
)


def synthetic_frames(count, obj, n=256, noise=0.5, seed=0):
    rng = np.random.default_rng(seed + int(obj) * 1000)
    y, x = np.indices((n, n), dtype=float)
    reference = np.exp(2j * np.pi * (x + y) / 4)
    phase = 2 * np.exp(-((x - n / 2) ** 2 + (y - n / 2) ** 2) / (n / 10) ** 2) * obj
    field = np.exp(1j * (phase + rng.normal(0, 0.3)))
    for _ in range(count):
        field = field * np.exp(1j * rng.normal(0, 0.3))  # piston drift
        holo = np.abs(field + reference) ** 2 + noise * rng.standard_normal((n, n))
        yield np.clip(holo, 0, None)  # camera: no negative values


def folder_frames(folder, count):
    import cv2

    files = sorted(
        p for p in Path(folder).iterdir() if p.suffix.lower() in (".tif", ".png")
    )
    if len(files) < count:
        raise ValueError(f"{folder}: {len(files)} frames < {count} requested.")
    for path in files[:count]:
        frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        yield frame


def phase_noise(config, backgrounds, objects, n_bg, n_obj, region):
    """Noise of one result from n_obj object and n_bg background frames
    (two independent results, each from its own frames)."""
    results = []
    for half in (0, 1):
        pipe = OffAxisPipeline(config)
        pipe.set_background(backgrounds[half * n_bg : (half + 1) * n_bg])
        for frame in objects[half * n_obj : (half + 1) * n_obj]:
            pipe.push(frame)
        results.append(pipe.compensated_field())
    first, second = results
    r0, r1, c0, c1 = region
    d = np.angle(first * np.conj(second))[r0:r1, c0:c1]
    return float(np.std(d) / np.sqrt(2))


def subset_sizes(n_frames: int) -> list[int]:
    """1, 2, 4, ... up to ``n_frames``, and ``n_frames`` itself."""
    sizes, n = [], 1
    while n < n_frames:
        sizes.append(n)
        n *= 2
    return sizes + [n_frames]


def selection_policies(n: int, thresholds: dict | None = None) -> dict:
    """Selection policies compared for a subset of ``n`` frames (name -> policy)."""
    policies = {
        "all": SelectionPolicy(),
        "robust": SelectionPolicy(policy="robust"),
        "best_half": SelectionPolicy(policy="best_k", k=max(1, math.ceil(n / 2))),
    }
    if thresholds:
        policies["threshold"] = SelectionPolicy(
            policy="threshold", thresholds=dict(thresholds)
        )
    return policies


def reference_region(config: RealtimeConfig, shape, reference_mask=None):
    """Reference region of a result: the a-priori mask or the border ring."""
    if reference_mask is not None:
        return np.asarray(reference_mask, dtype=bool)
    border = config.compensation.ref_border
    if border is None:
        return None
    ring = np.zeros(shape, dtype=bool)
    ring[:border, :] = ring[-border:, :] = True
    ring[:, :border] = ring[:, -border:] = True
    return ring


def _mira_noise(phase, region):
    """``mira.noise.reference_noise`` (plane removed), None without MIRA."""
    try:
        from mira.noise import reference_noise
    except ImportError:
        return None
    if region is None:
        return None
    return float(reference_noise(phase, region, detrend="plane").sigma_rad)


def noise_table(
    frames,
    background,
    config: RealtimeConfig,
    *,
    sizes=None,
    thresholds: dict | None = None,
    reference_mask=None,
    z_um: float | None = None,
) -> list[dict]:
    """Phase noise of the result against the number of frames and the policy (K13).

    Parameters
    ----------
    frames : sequence of array
        Object frames of one capture, in acquisition order.
    background : sequence of array or BackgroundModel
        Background frames (or a stored model), the same for every row.
    config : RealtimeConfig
        Kernel configuration with the calibrated order.
    sizes : sequence of int, optional
        Subset sizes (first n frames); default :func:`subset_sizes`.
    thresholds : dict, optional
        Limits for the ``threshold`` policy (metric -> (lower, upper)).
    reference_mask : array_like of bool, optional
        A-priori reference region; default the border ring of the config.
    z_um : float, optional
        Propagation distance in µm; default from the configuration.

    Returns
    -------
    list of dict
        One row per subset size and policy: ``n_frames``, ``policy``,
        ``n_used``, ``phase_noise_rad`` (kernel quality),
        ``phase_noise_mira_rad`` (None without MIRA) and ``reference_source``.
    """
    frames = list(frames)
    if not isinstance(background, (list, tuple)) and hasattr(background, "__iter__"):
        background = list(background)
    rows = []
    for n in sizes or subset_sizes(len(frames)):
        if not 1 <= n <= len(frames):
            raise ValueError(f"subset size {n} outside 1..{len(frames)}")
        for name, policy in selection_policies(n, thresholds).items():
            result = reconstruct_frames(
                frames[:n],
                background,
                config,
                selection=policy,
                reference_mask=reference_mask,
                z=None if z_um is None else z_um * 1e-6,
            )
            region = reference_region(config, result.phase_rad.shape, reference_mask)
            rows.append(
                {
                    "n_frames": n,
                    "policy": name,
                    "n_used": sum(1 for record in result.frames if record.used),
                    "phase_noise_rad": result.quality["phase_noise_rad"],
                    "phase_noise_mira_rad": _mira_noise(result.phase_rad, region),
                    "reference_source": result.quality["reference_source"],
                }
            )
    return rows


def format_noise_table(rows: list[dict]) -> str:
    """Text table of :func:`noise_table` (noise in mrad)."""

    def mrad(value):
        return "-" if value is None else f"{value * 1e3:.2f}"

    lines = [f"{'n_frames':>8} {'policy':>10} {'used':>5} {'noise':>9} {'mira':>9}"]
    for row in rows:
        lines.append(
            f"{row['n_frames']:>8d} {row['policy']:>10} {row['n_used']:>5d} "
            f"{mrad(row['phase_noise_rad']):>9} {mrad(row['phase_noise_mira_rad']):>9}"
        )
    return "\n".join(lines)


def replay_main(args) -> None:
    """Replay mode: noise table of one capture of an experiment file."""
    from offaxisholo.io.experiment import capture_frames

    config = RealtimeConfig.from_json(args.config)
    frames, _ = capture_frames(args.experiment, args.capture, raw_root=args.raw_root)
    background, _ = capture_frames(
        args.experiment, args.background_capture, raw_root=args.raw_root
    )
    thresholds = json.loads(args.thresholds) if args.thresholds else None
    rows = noise_table(
        list(frames), list(background), config, thresholds=thresholds, z_um=args.z_um
    )
    print(
        f"capture {args.capture} of {args.experiment}, background "
        f"{args.background_capture}; phase noise (mrad), reference "
        f"{rows[0]['reference_source']}"
    )
    print(format_noise_table(rows))


def main(argv=None):
    """Command line; ``argv`` for tests (default ``sys.argv``)."""
    parser = argparse.ArgumentParser(description="Phase noise vs. N")
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--capture")
    parser.add_argument("--background-capture")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--z-um", type=float, default=None)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--objects", type=Path)
    parser.add_argument("--order", type=int, nargs=2)
    parser.add_argument("--dc-radius", type=float, default=10)
    parser.add_argument("--crop", type=int, default=None)
    parser.add_argument("--region", type=int, nargs=4, default=None)
    parser.add_argument("--n-obj", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--n-bg", type=int, nargs="*", default=[1, 4, 16, 64])
    args = parser.parse_args(argv)

    if args.experiment is not None:
        if not (args.capture and args.background_capture and args.config):
            raise SystemExit("--capture, --background-capture and --config required")
        replay_main(args)
        return

    synthetic = args.background is None
    max_obj, max_bg = 2 * max(args.n_obj), 2 * max(args.n_bg)
    if synthetic:
        n = 256
        objects = list(synthetic_frames(max_obj, obj=True))
        backgrounds = list(synthetic_frames(max_bg, obj=False))
        order = (-n // 4, -n // 4)
        crop = args.crop or n // 2
        region = args.region or (2, 14, 2, crop - 2)  # top border band
    else:
        objects = list(folder_frames(args.objects, max_obj))
        backgrounds = list(folder_frames(args.background, max_bg))
        n = objects[0].shape[0]
        order, crop, region = tuple(args.order), args.crop, args.region
        if region is None:
            raise SystemExit("--region r0 r1 c0 c1 (object free, crop pixels) required")

    config = RealtimeConfig(
        dhm=DHMConfig(
            wavelength_m=0.675e-6, pixel_pitch_m=(1e-7, 1e-7), dc_radius=args.dc_radius
        ),
        demod=DemodConfig(
            size=n,
            order=order,
            crop=crop,
            radius=None if crop is None else crop / 2 - 1,
        ),
    )
    print(
        f"{'synthetic' if synthetic else 'measured'} frames, N={n}, crop={crop}, "
        f"region={region}"
    )
    print("phase noise (mrad); rows: n_bg, columns: n_obj")
    print("n_bg \\ n_obj" + "".join(f"{k:>9d}" for k in args.n_obj))
    for n_bg in args.n_bg:
        row = [
            phase_noise(config, backgrounds, objects, n_bg, k, region) * 1e3
            for k in args.n_obj
        ]
        print(f"{n_bg:>12d}" + "".join(f"{v:9.2f}" for v in row))


if __name__ == "__main__":
    main()
