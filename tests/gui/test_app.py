"""Main window skeleton (L1): docks, log, operator, session, jobs (offscreen)."""

import json
import logging
import time

from offaxisholo.gui.app import MainWindow


def test_window_starts_with_log_dock_menus_and_operator(window):
    assert window.docks["log"].objectName() == "log_dock"
    titles = [a.text() for a in window.menuBar().actions()]
    assert titles == ["&File", "&View", "&Source", "&Tools", "&Help"]
    assert window.operator_edit.text() == window.operator
    logging.getLogger("offaxisholo.test").info("hello from the core")
    assert any("hello from the core" in line for line in window.log_dock.lines())


def test_operator_edit_and_session_round_trip(window, tmp_path, qtbot):
    from PySide6.QtCore import QSettings

    seen = []
    window.operator_changed.connect(seen.append)
    window.operator_edit.setText("HR")
    window.operator_edit.editingFinished.emit()
    assert window.operator == "HR" and seen == ["HR"]
    window.operator_edit.setText("   ")
    window.operator_edit.editingFinished.emit()
    assert window.operator == "HR" and window.operator_edit.text() == "HR"
    window.add_recent(tmp_path / "holo.tif")
    window.close()
    stored = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert stored["state"]["operator"] == "HR"
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    again = MainWindow(session_path=tmp_path / "session.json", settings=settings)
    qtbot.addWidget(again)
    assert again.operator == "HR"
    assert [a.text() for a in again.recent_menu.actions()] == [
        str(tmp_path / "holo.tif")
    ]


def test_corrupt_session_is_set_aside(tmp_path, qtbot):
    from PySide6.QtCore import QSettings

    (tmp_path / "session.json").write_text("{broken", encoding="utf-8")
    win = MainWindow(
        session_path=tmp_path / "session.json",
        settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat),
    )
    qtbot.addWidget(win)
    assert (tmp_path / "session.json.corrupt").exists()
    assert any("corrupt" in line for line in win.log_dock.lines())


def test_run_job_one_per_area_progress_and_cancel(window, qtbot):
    results = []

    def op(cancel, progress):
        progress(0.5, "half")
        return 7

    with qtbot.waitSignal(
        window.run_job("io", op, on_success=results.append).finished, timeout=3000
    ):
        pass
    assert results == [7]

    def endless(cancel, progress):
        while True:
            progress(0.1)
            time.sleep(0.005)

    job = window.run_job("io", endless)
    assert window.run_job("io", endless) is None  # one job per area
    assert "Busy" in window.status_text.text()
    with qtbot.waitSignal(job.cancelled, timeout=3000):
        window.cancel_jobs()
    job.wait()
    qtbot.waitUntil(lambda: window.progress.isHidden(), timeout=2000)


def test_add_dock_registers_view_toggle(window):
    from PySide6.QtWidgets import QLabel

    dock = window.add_dock(QLabel("x"), "Parameters", "params")
    assert dock.objectName() == "params_dock"
    assert dock.toggleViewAction() in window.view_menu.actions()
