"""GUI tests run offscreen and are skipped without PySide6, pytest-qt or nfqt (L7)."""

import os
import sys
from pathlib import Path

import pytest

# synthetic holograms of the realtime tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realtime"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

for _module in ("PySide6", "pyqtgraph", "pytestqt", "nfqt"):
    try:
        __import__(_module)
    except ImportError:
        collect_ignore_glob = [
            "test_*qt*.py",
            "test_app*.py",
            "test_panel*.py",
            "test_views*.py",
        ]
        break


@pytest.fixture
def window(qtbot, tmp_path):
    """A main window with session and settings in tmp_path."""
    from PySide6.QtCore import QSettings

    from offaxisholo.gui.app import MainWindow

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(session_path=tmp_path / "session.json", settings=settings)
    qtbot.addWidget(win)
    return win


@pytest.fixture
def synthetic_source():
    """A 128 x 128 synthetic hologram stack (4 frames) with 4 background frames."""
    import numpy as np
    from synthetic_dhm import SyntheticDHM

    from offaxisholo.gui.sources import ArraySource

    dhm = SyntheticDHM(n=128, carrier=(32, 32), seed=1)
    frames = np.stack(list(dhm.frames(4, noise=0.01)))
    background = np.stack(list(dhm.frames(4, obj=False, noise=0.01)))
    return ArraySource(frames, background, source="synthetic")


@pytest.fixture
def synthetic_config():
    """Realtime configuration matching ``synthetic_source`` (order (-32, -32), no
    crop)."""
    from synthetic_dhm import make_config

    return make_config(order=(-32, -32), size=128)
