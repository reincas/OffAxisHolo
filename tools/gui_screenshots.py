"""Render the screenshots of the GUI user guide offscreen with synthetic holograms (L8).

    python tools/gui_screenshots.py [output folder]     # default docs/gui/img

Needs the extra [gui] and nfqt. Uses the synthetic hologram model of the realtime tests, so the
pictures can be regenerated on any PC without data.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":  # offscreen Qt ships no fonts; use the system fonts
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "realtime"))


def main(out: Path) -> list[Path]:
    import numpy as np
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from synthetic_dhm import SyntheticDHM, make_config

    from offaxisholo.gui.app import MainWindow
    from offaxisholo.gui.sources import ArraySource
    from offaxisholo.gui.workspace import build_workspace

    app = QApplication.instance() or QApplication([])
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    window = MainWindow(session_path=tmp / "session.json",
                        settings=QSettings(str(tmp / "s.ini"), QSettings.IniFormat))
    window.resize(1600, 1000)
    ws = build_workspace(window)
    dhm = SyntheticDHM(n=128, carrier=(32, 32), seed=1)
    source = ArraySource(np.stack(list(dhm.frames(6, noise=0.01))),
                         np.stack(list(dhm.frames(4, obj=False, noise=0.01))), source="synthetic")
    window.set_operator("operator")
    window.show()
    done = []
    ws.controller.display_ready.connect(lambda *_: done.append(True))
    ws.controller.set_config(make_config(order=(-32, -32), size=128))
    ws.controller.set_source(source)
    while not done:
        app.processEvents()
    app.processEvents()
    shots = []

    def shot(widget, name):
        path = out / name
        widget.grab().save(str(path))
        shots.append(path)

    shot(window, "main_window.png")
    shot(ws.demod, "sideband_editor.png")
    shot(ws.parameters, "parameters.png")
    ws.analysis.compute_stability()
    for _ in range(200):
        app.processEvents()
        if ws.analysis.stability_result is not None:
            break
        import time

        time.sleep(0.02)
    ws.analysis.setCurrentIndex(2)
    shot(ws.analysis, "analysis_stability.png")
    ws.shutdown()
    window.close()
    return shots


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "gui" / "img"
    for p in main(target):
        print(p, flush=True)
    os._exit(0)  # skip Qt teardown at interpreter exit (offscreen platform may crash there)
