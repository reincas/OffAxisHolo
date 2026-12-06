"""The python examples of docs/library/USAGE.md run (P13)."""

import logging
import re
from pathlib import Path

import pytest

USAGE = Path(__file__).resolve().parents[1] / "docs" / "library" / "USAGE.md"
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)  # "```python skip" blocks are not run


def test_usage_guide_examples_run(tmp_path, monkeypatch, capsys):
    blocks = BLOCK.findall(USAGE.read_text(encoding="utf-8"))
    assert len(blocks) >= 10
    monkeypatch.chdir(tmp_path)
    logging.disable(logging.INFO)
    namespace = {}
    try:
        for number, code in enumerate(blocks, 1):
            try:
                exec(compile(code, f"USAGE.md block {number}", "exec"), namespace)
            except Exception as err:  # pragma: no cover - report which block failed
                pytest.fail(f"block {number} failed: {err!r}\n{code}")
    finally:
        logging.disable(logging.NOTSET)
        import matplotlib.pyplot as plt

        plt.close("all")
    assert (tmp_path / "results" / "debug.png").exists()
    assert "bump height" in capsys.readouterr().out
