"""
Tool of the test plan K11-T (``tools/unwrapping_k11t.py``) on a tiny run.
"""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    spec = importlib.util.spec_from_file_location(
        "unwrapping_k11t", ROOT / "tools" / "unwrapping_k11t.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sharp_wall_is_kept_by_temporal_only():
    tool = _tool()
    final, truths, measured = tool.sequence(
        "wall_sharp", 0.05, 0.05, n=48, n_layers=30, seed=1
    )
    assert final.max() > 14.0 and len(truths) == len(measured) == 31
    row = tool.run(final, truths, measured, 0.05)
    assert row["fast2d"]["rms_walls"] > 1.5  # aliased edge (> pi per pixel)
    assert row["temporal"]["rms_walls"] < 0.2 and abs(row["temporal"]["step_um"]) < 0.1


def test_missing_layer_is_dropped():
    tool = _tool()
    _, truths, _ = tool.sequence("stairs", 0.03, 0.3, n=32, n_layers=6, seed=0)
    _, missing, _ = tool.sequence(
        "stairs", 0.03, 0.3, n=32, n_layers=6, seed=0, special="missing"
    )
    assert len(missing) == len(truths) - 1
    np.testing.assert_array_equal(missing[-1], truths[-1])


def test_report_replaces_its_own_section(tmp_path):
    tool = _tool()
    out = tmp_path / "report.md"
    out.write_text("# Report\n\nkept\n", encoding="utf-8")
    for _ in range(2):  # the second run replaces the section
        tool.main(["--quick", "--n", "32", "--layers", "4", "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Report\n\nkept\n")
    assert text.count(tool.START) == 1 and text.count(tool.END) == 1
    assert "| wall | 0.05 | 0.05 | - |" in text and "Criterion of K11-T" in text
