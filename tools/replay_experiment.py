"""
Replay the DHM captures of a nanofactorysystem experiment file (K12).

    python tools/replay_experiment.py EXPERIMENT --config CONFIG.json
        (--background CAPTURE_ID | --background-model MODEL.npz)
        [--capture ID ...] [--raw-root DIR] [--z-um Z] [--out DIR]

Frames come from the experiment file (legacy captures with ``holograms``) or,
for service captures, from the DHMConnect raw archive named by ``raw_ref``
(``--raw-root`` is the local copy of the archive root). Every capture is
reconstructed with ``reconstruct_frames`` and the configuration of
``CONFIG.json`` (``RealtimeConfig.to_dict()``); the background is another
capture of the same file or a stored background model (``.npz``, K7).

Prints one line per capture (frames used, phase noise, sideband SNR) and, with
``--out``, writes ``<capture_id>.npz`` (``phase_rad``, ``intensity_rel``) and
``<capture_id>.json`` (the result header) per capture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from offaxisholo.io.background import load_background
from offaxisholo.io.experiment import capture_frames, list_captures
from offaxisholo.progress import Progress
from offaxisholo.realtime import RealtimeConfig, reconstruct_frames


def replay(
    path,
    config: RealtimeConfig,
    *,
    background_capture: str | None = None,
    background_model=None,
    captures=None,
    raw_root=None,
    z_um: float | None = None,
    progress=None,
    cancel=None,
) -> dict:
    """Reconstruct DHM captures of an experiment file.

    Parameters
    ----------
    path : str or Path
        ``experiment.h5`` or its folder.
    config : RealtimeConfig
        Kernel configuration with the calibrated order.
    background_capture : str, optional
        Capture id whose frames are the background.
    background_model : BackgroundModel, optional
        Stored background model instead of a background capture.
    captures : sequence of str, optional
        Capture ids; default every DHM capture with frames except the background.
    raw_root : str or Path, optional
        Local archive root for frames that stayed on the DHM-PC.
    z_um : float, optional
        Propagation distance in µm; default from the configuration.
    progress : callable, optional
        ``progress(fraction, message)`` per capture (K27).
    cancel : CancelToken, threading.Event or callable, optional
        Checked between captures and frames; raises ``OperationCancelled``.

    Returns
    -------
    dict
        Capture id → ``ReconstructionResult``.
    """
    if (background_capture is None) == (background_model is None):
        raise ValueError("Give exactly one of background_capture and background_model.")
    if background_model is None:
        background, _ = capture_frames(path, background_capture, raw_root=raw_root)
        background = list(background)
    else:
        background = background_model
    if captures is None:
        captures = [
            row["capture_id"]
            for row in list_captures(path, kind="dhm")
            if (row["has_holograms"] or row["has_raw_ref"])
            and row["capture_id"] != background_capture
        ]
    report = Progress(progress, cancel)
    captures = list(captures)
    results = {}
    for number, capture_id in enumerate(captures):
        part = report.sub(number / len(captures), (number + 1) / len(captures))
        part.report(0.0, f"capture {capture_id}")
        frames, info = capture_frames(path, capture_id, raw_root=raw_root)
        results[capture_id] = reconstruct_frames(
            list(frames),
            background,
            config,
            frame_info=[{"replay_index": i["index"]} for i in info],
            z=None if z_um is None else z_um * 1e-6,
            progress=part.callback
            and (lambda f, m, p=part, c=capture_id: p.report(f, f"capture {c}: {m}")),
            cancel=cancel,
        )
    report.report(1.0, "done", check=False)
    return results


def main(argv=None) -> int:
    """Command line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--background")
    group.add_argument("--background-model", type=Path)
    parser.add_argument("--capture", nargs="*")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--z-um", type=float)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    config = RealtimeConfig.from_dict(
        json.loads(args.config.read_text(encoding="utf-8"))
    )
    model = load_background(args.background_model) if args.background_model else None
    results = replay(
        args.experiment,
        config,
        background_capture=args.background,
        background_model=model,
        captures=args.capture,
        raw_root=args.raw_root,
        z_um=args.z_um,
    )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for capture_id, result in results.items():
        quality = result.quality
        print(
            f"{capture_id}: {result.n_frames_used} frames, "
            f"phase noise {quality.get('phase_noise_rad')} rad, "
            f"sideband SNR {quality.get('sideband_snr')}"
        )
        if args.out:
            header, buffers = result.to_message()
            np.savez(args.out / f"{capture_id}.npz", **dict(buffers))
            (args.out / f"{capture_id}.json").write_text(
                json.dumps(header, indent=1), encoding="utf-8"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
