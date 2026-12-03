"""
N-study tool (K13): noise against the number of frames for every selection policy.

The tool is loaded from ``tools/noise_vs_n.py`` like the replay tool (K12).
"""

import importlib.util
from pathlib import Path

import pytest
from synthetic_dhm import SyntheticDHM, make_config

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    spec = importlib.util.spec_from_file_location(
        "noise_vs_n", ROOT / "tools" / "noise_vs_n.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config():
    return make_config(demod={"crop": 64, "radius": 20}, compensation={"ref_border": 8})


def test_subset_sizes():
    tool = _tool()
    assert tool.subset_sizes(1) == [1]
    assert tool.subset_sizes(8) == [1, 2, 4, 8]
    assert tool.subset_sizes(10) == [1, 2, 4, 8, 10]


def test_noise_falls_with_the_number_of_frames_for_every_policy():
    tool = _tool()
    dhm = SyntheticDHM(seed=3)
    frames = list(dhm.frames(16, obj=True, noise=2.0))
    background = list(dhm.frames(32, obj=False, noise=0.0))  # noise-free floor

    rows = tool.noise_table(frames, background, _config(), sizes=[1, 4, 16])

    assert {r["policy"] for r in rows} == {"all", "robust", "best_half"}
    noise = {(r["n_frames"], r["policy"]): r["phase_noise_rad"] for r in rows}
    used = {(r["n_frames"], r["policy"]): r["n_used"] for r in rows}
    assert all(r["reference_source"] == "border_ring" for r in rows)
    assert used[(16, "all")] == 16 and used[(16, "best_half")] == 8
    for policy in ("all", "robust"):
        # independent camera noise: sigma ~ 1 / sqrt(N) (factor 4 from 1 to 16 frames)
        ratio = noise[(1, policy)] / noise[(16, policy)]
        assert 2.5 < ratio < 6.0, (policy, ratio)
    assert noise[(16, "best_half")] < noise[(1, "best_half")]
    text = tool.format_noise_table(rows)
    assert text.splitlines()[0].split() == [
        "n_frames",
        "policy",
        "used",
        "noise",
        "mira",
    ]
    assert len(text.splitlines()) == 1 + len(rows)


def test_threshold_policy_and_mira_column():
    tool = _tool()
    dhm = SyntheticDHM(seed=4)
    frames = list(dhm.frames(4, obj=True, noise=1.0))
    background = list(dhm.frames(8, obj=False))
    rows = tool.noise_table(
        frames,
        background,
        _config(),
        sizes=[4],
        thresholds={"saturated_count": (None, 1e9)},
    )
    threshold = [r for r in rows if r["policy"] == "threshold"]
    assert len(threshold) == 1 and threshold[0]["n_used"] == 4
    try:
        import mira.noise  # noqa: F401
    except ImportError:
        assert all(r["phase_noise_mira_rad"] is None for r in rows)
    else:  # the shared definition (MI-31) gives the kernel number
        for r in rows:
            assert r["phase_noise_mira_rad"] == pytest.approx(
                r["phase_noise_rad"], rel=1e-6
            )


def test_subset_larger_than_the_capture_is_refused():
    tool = _tool()
    dhm = SyntheticDHM(seed=5)
    with pytest.raises(ValueError, match="subset size 5"):
        tool.noise_table(
            list(dhm.frames(4)), list(dhm.frames(4, obj=False)), _config(), sizes=[5]
        )
