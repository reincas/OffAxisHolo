"""Main window of the OffAxisHolo GUI (L1, design ``docs/gui/DESIGN.md`` §4–§5).

The frame (central area, named docks with their layout in ``QSettings``, log dock,
status bar with the editable operator name (G8), session file, one ``nfqt.jobs.Job`` per
area with progress and cancel, recent files) is ``nfqt.app.AppWindow`` (nfqt Q4: one
implementation for the three GUIs). This class adds the OffAxisHolo parts: the typed
session state ``AppState``, the Source menu, the About box, status messages that are
also logged, and the workspace shutdown on close.

All visible text goes through ``tr()`` (GUI-E9). The window never computes and never
connects to hardware; restoring a session only offers the last source again (B7).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from nfqt.app import AppWindow
from PySide6.QtCore import QSettings, QStandardPaths
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QWidget

from .models import SESSION_VERSION, AppState

__all__ = ["APP_NAME", "ORG_NAME", "MainWindow", "default_session_path", "main"]

log = logging.getLogger(__name__)

APP_NAME = "offaxisholo-gui"
ORG_NAME = "nanofactory"


def default_session_path() -> Path:
    """``<user config dir>/offaxisholo-gui/session.json``."""
    base = QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation) or str(
        Path.home()
    )
    return Path(base) / APP_NAME / "session.json"


class MainWindow(AppWindow):
    """Main window: central area, docks, log, status bar, session, jobs.

    Parameters
    ----------
    session_path : path-like, optional
        Session file (default :func:`default_session_path`).
    settings : QSettings, optional
        Where geometry and dock state live (default: the application's settings).

    Signals
    -------
    operator_changed(str), recent_requested(str)
        Inherited from ``nfqt.app.AppWindow``.
    """

    def __init__(
        self,
        *,
        session_path: str | Path | None = None,
        settings: QSettings | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(
            APP_NAME,
            "OffAxisHolo",
            logger="offaxisholo",
            session_version=SESSION_VERSION,
            session_path=session_path or default_session_path(),
            settings=settings or QSettings(ORG_NAME, APP_NAME),
            placeholder=self.tr("Open a hologram or a replay source (File ▸ Open…)."),
            object_name="offaxisholo_main_window",
            parent=parent,
        )
        self.setWindowTitle(self.tr("OffAxisHolo"))
        self._central = self.centralWidget()
        self.source_menu = QMenu(self.tr("&Source"), self)
        self.menuBar().insertMenu(self.tools_menu.menuAction(), self.source_menu)
        about = QAction(self.tr("About"), self)
        about.triggered.connect(self._about)
        self.help_menu.addAction(about)
        self.operator_edit.setToolTip(self.tr("Stored in every export"))

    # -- typed session state -----------------------------------------------------------
    def state_from_session(self, data: dict) -> AppState:
        return AppState.from_json(data)

    def state_to_session(self, state: AppState) -> dict:
        return state.to_json()

    def state_value(self, name: str) -> Any:
        return getattr(self.state, name)

    def set_state_value(self, name: str, value: Any) -> None:
        setattr(self.state, name, value)

    # -- OffAxisHolo additions ---------------------------------------------------------
    def show_status(self, text: str) -> None:
        """Show a status message (also logged at INFO level)."""
        super().show_status(text)
        log.info(text)

    @property
    def shutdown_hooks(self) -> list:
        """Stop the workspace (live source, compute worker) before the session is
        saved."""
        workspace = getattr(self, "workspace", None)
        return [workspace.shutdown] if workspace is not None else []

    def _about(self) -> None:
        from .. import __version__

        QMessageBox.about(
            self,
            self.tr("About OffAxisHolo"),
            self.tr(
                "OffAxisHolo GUI — observer for off-axis holograms.\n" "offaxisholo "
            )
            + __version__,
        )


def parse_args(argv: list[str]) -> Any:
    """Command line of ``offaxisholo-gui`` (Qt options are left to Qt)."""
    import argparse

    parser = argparse.ArgumentParser(prog=APP_NAME, description="OffAxisHolo GUI")
    parser.add_argument(
        "--compute",
        choices=("local", "remote", "remote_only"),
        default="local",
        help="where computations run (default local; remote = DHM service, "
        "remote_only refuses every local computation, GUI-E2)",
    )
    parser.add_argument(
        "--host", default="192.168.22.2", help="DHM service host for remote"
    )
    parser.add_argument(
        "--port", type=int, default=27183, help="DHM service command port"
    )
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
