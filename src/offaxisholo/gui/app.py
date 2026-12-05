"""Main window of the OffAxisHolo GUI (L1, design ``docs/gui/DESIGN.md`` §4–§5).

The window provides the frame the panels of L2–L14 plug into: a central area, named docks whose
layout is stored in ``QSettings``, a log dock attached to ``logging``, a status bar with the
editable operator name (G8), a session file for the domain state and the worker infrastructure
(``nfqt.jobs.Job``: one job per area at a time, with progress and cancel).

All visible text goes through ``tr()`` (GUI-E9). The window never computes and never connects to
hardware; restoring a session only offers the last source again (B7).
"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings, QStandardPaths, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QDockWidget, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QWidget)

from nfqt.docks import LogDock, make_dock
from nfqt.jobs import Job
from nfqt.session import Session, restore_window_state, save_window_state

from .models import SESSION_VERSION, AppState

__all__ = ["APP_NAME", "ORG_NAME", "MainWindow", "default_session_path", "main"]

log = logging.getLogger(__name__)

APP_NAME = "offaxisholo-gui"
ORG_NAME = "nanofactory"


def default_session_path() -> Path:
    """``<user config dir>/offaxisholo-gui/session.json``."""
    base = QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation) or str(Path.home())
    return Path(base) / APP_NAME / "session.json"


class MainWindow(QMainWindow):
    """Main window: central area, docks, log, status bar, session, jobs.

    Parameters
    ----------
    session_path : path-like, optional
        Session file (default :func:`default_session_path`).
    settings : QSettings, optional
        Where geometry and dock state live (default: the application's settings).

    Signals
    -------
    operator_changed(str)
    """

    operator_changed = Signal(str)

    def __init__(self, *, session_path: str | Path | None = None,
                 settings: QSettings | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("offaxisholo_main_window")
        self.settings = settings or QSettings(ORG_NAME, APP_NAME)
        self.session = Session(session_path or default_session_path(), version=SESSION_VERSION)
        self.state = AppState.from_json(self.session.load())
        self.jobs: dict[str, Job] = {}
        self.docks: dict[str, QDockWidget] = {}

        self.setWindowTitle(self.tr("OffAxisHolo"))
        self._central = QLabel(self.tr("Open a hologram or a replay source (File ▸ Open…)."), self)
        self._central.setAlignment(Qt.AlignCenter)
        self.setCentralWidget(self._central)

        self.log_dock = LogDock(self, logger=logging.getLogger("offaxisholo"), title=self.tr("Log"))
        self.addDockWidget(Qt.BottomDockWidgetArea, self.log_dock)
        self.docks["log"] = self.log_dock

        self._build_status_bar()
        self._build_menus()
        restore_window_state(self.settings, self)
        if self.session.last_problem:
            log.warning(self.session.last_problem)

    # -- construction ------------------------------------------------------------------------
    def _build_menus(self) -> None:
        bar = self.menuBar()
        self.file_menu = bar.addMenu(self.tr("&File"))
        self.view_menu = bar.addMenu(self.tr("&View"))
        self.source_menu = bar.addMenu(self.tr("&Source"))
        self.tools_menu = bar.addMenu(self.tr("&Tools"))
        self.help_menu = bar.addMenu(self.tr("&Help"))

        self.recent_menu = self.file_menu.addMenu(self.tr("Recent files"))
        self._fill_recent_menu()
        self.file_menu.addSeparator()
        quit_action = QAction(self.tr("&Quit"), self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(self.close)
        self.file_menu.addAction(quit_action)

        self.view_menu.addAction(self.log_dock.toggleViewAction())

        about = QAction(self.tr("About"), self)
        about.triggered.connect(self._about)
        self.help_menu.addAction(about)

    def _build_status_bar(self) -> None:
        status = self.statusBar()
        self.status_text = QLabel(self)
        status.addWidget(self.status_text, 1)
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 1000)
        self.progress.setMaximumWidth(160)
        self.progress.hide()
        status.addPermanentWidget(self.progress)
        self.cancel_button = QPushButton(self.tr("Cancel"), self)
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self.cancel_jobs)
        status.addPermanentWidget(self.cancel_button)
        status.addPermanentWidget(QLabel(self.tr("Operator:"), self))
        self.operator_edit = QLineEdit(self.state.operator, self)
        self.operator_edit.setMaximumWidth(140)
        self.operator_edit.setToolTip(self.tr("Stored in every export"))
        self.operator_edit.editingFinished.connect(self._on_operator_edited)
        status.addPermanentWidget(self.operator_edit)

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        for path in self.state.recent_files:
            action = QAction(path, self)
            action.setData(path)
            action.triggered.connect(lambda _=False, p=path: self.open_recent(p))
            self.recent_menu.addAction(action)
        self.recent_menu.setEnabled(bool(self.state.recent_files))

    # -- public API for panels ---------------------------------------------------------------
    @property
    def operator(self) -> str:
        """The operator name (status bar)."""
        return self.state.operator

    def set_operator(self, name: str) -> None:
        """Change the operator name (empty input keeps the old name)."""
        name = name.strip()
        if name and name != self.state.operator:
            self.state.operator = name
            self.operator_edit.setText(name)
            self.operator_changed.emit(name)

    def _on_operator_edited(self) -> None:
        text = self.operator_edit.text()
        if not text.strip():
            self.operator_edit.setText(self.state.operator)
            return
        self.set_operator(text)

    def set_central(self, widget: QWidget) -> None:
        """Replace the central placeholder by a panel (L2)."""
        self.setCentralWidget(widget)

    def add_dock(self, widget: QWidget, title: str, name: str,
                 area: Qt.DockWidgetArea = Qt.RightDockWidgetArea) -> QDockWidget:
        """Add a named, floatable dock and its toggle to the View menu."""
        dock = make_dock(self, widget, title, f"{name}_dock", area)
        self.docks[name] = dock
        self.view_menu.addAction(dock.toggleViewAction())
        return dock

    def show_status(self, text: str) -> None:
        """Show a status message (also logged at INFO level)."""
        self.status_text.setText(text)
        log.info(text)

    def add_recent(self, path: str | Path) -> None:
        """Record an opened file."""
        self.state.add_recent(str(path))
        self._fill_recent_menu()

    def open_recent(self, path: str) -> None:
        """Called when a recent file is chosen; the source dock (L9) connects to this."""
        self.recent_requested.emit(path)

    recent_requested = Signal(str)

    def run_job(self, area: str, operation: Callable[[threading.Event, Any], Any], *,
                on_success: Callable[[Any], None] | None = None,
                description: str = "") -> Job | None:
        """Run ``operation(cancel, progress)`` in a background job.

        One job per ``area`` at a time: a second request while the first runs is refused (returns
        None and shows a status message). Progress goes to the status bar; failures show their
        short text in the status bar and the traceback in the log.
        """
        running = self.jobs.get(area)
        if running is not None and running.isRunning():
            self.show_status(self.tr("Busy: wait for the running job or cancel it."))
            return None
        job = Job(operation, self)
        self.jobs[area] = job
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.show()
        if description:
            self.show_status(description)
        job.progress.connect(lambda f, m: (self.progress.setValue(int(f * 1000)),
                                           m and self.status_text.setText(m)))
        if on_success is not None:
            job.succeeded.connect(on_success)
        job.failed.connect(lambda msg: self.show_status(self.tr("Failed: ") + msg))
        job.cancelled.connect(lambda: self.show_status(self.tr("Cancelled.")))
        job.finished.connect(lambda a=area: self._job_finished(a))
        job.start()
        return job

    def _job_finished(self, area: str) -> None:
        if not any(j.isRunning() for j in self.jobs.values()):
            self.progress.hide()
            self.cancel_button.hide()

    def cancel_jobs(self) -> None:
        """Ask every running job to stop."""
        for job in self.jobs.values():
            if job.isRunning():
                job.cancel()

    def save_session(self) -> None:
        """Store the domain state and the window layout."""
        self.session.save(self.state.to_json())
        save_window_state(self.settings, self)

    # -- events ------------------------------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Cancel jobs, wait briefly, save the session."""
        self.cancel_jobs()
        workspace = getattr(self, "workspace", None)
        if workspace is not None:
            workspace.shutdown()
        for job in self.jobs.values():
            job.wait(3000)
        try:
            self.save_session()
        except OSError as exc:
            log.error("Session not saved: %s", exc)
        self.log_dock.detach()
        super().closeEvent(event)

    def _about(self) -> None:
        from .. import __version__

        QMessageBox.about(self, self.tr("About OffAxisHolo"),
                          self.tr("OffAxisHolo GUI — observer for off-axis holograms.\n"
                                  "offaxisholo ") + __version__)


def parse_args(argv: list[str]) -> Any:
    """Command line of ``offaxisholo-gui`` (Qt options are left to Qt)."""
    import argparse

    parser = argparse.ArgumentParser(prog=APP_NAME, description="OffAxisHolo GUI")
    parser.add_argument("--compute", choices=("local", "remote", "remote_only"), default="local",
                        help="where computations run (default local; remote = DHM service, "
                             "remote_only refuses every local computation, GUI-E2)")
    parser.add_argument("--host", default="192.168.22.2", help="DHM service host for remote")
    parser.add_argument("--port", type=int, default=27183, help="DHM service command port")
    args, _qt = parser.parse_known_args(argv[1:])
    return args


def main(argv: list[str] | None = None) -> int:
    """Entry point ``offaxisholo-gui``."""
    argv = list(sys.argv if argv is None else argv)
    args = parse_args(argv)
    app = QApplication.instance() or QApplication(argv)
    app.setOrganizationName(ORG_NAME)
    app.setApplicationName(APP_NAME)
    logging.basicConfig(level=logging.INFO)
    window = MainWindow()
    from .compute import make_compute
    from .workspace import build_workspace

    compute = None
    if args.compute != "local":
        from .live import connect

        connection = connect(args.host, args.port)
        compute = make_compute(args.compute, connection.client.previews)
        window.remote_connection = connection
    build_workspace(window, compute)
    window.show()
    return app.exec()
