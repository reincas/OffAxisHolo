"""GUI tests run offscreen and are skipped without PySide6, pytest-qt or nfqt (L7)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

for _module in ("PySide6", "pyqtgraph", "pytestqt", "nfqt"):
    try:
        __import__(_module)
    except ImportError:
        collect_ignore_glob = ["test_*qt*.py", "test_app*.py", "test_panel*.py"]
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
