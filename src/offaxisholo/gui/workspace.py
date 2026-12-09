"""Assemble the version-0 workspace in the main window (design §4).

Every panel dock scrolls (nfqt Q5), so the window fits small screens (L17).

Central 2 × 2 views; docks: source (left), parameters and sideband editor (right), log
(bottom); menu actions for opening files, backgrounds and parameter sets,
auto-calibration and export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QFileDialog, QMessageBox

from .compute import LocalCompute
from .controller import ReconstructionController
from .panels.analysis import AnalysisPanel
from .panels.browser import BrowserPanel
from .panels.demod import DemodEditor
from .panels.parameters import ParametersPanel
from .panels.source import SourcePanel
from .panels.views import ReconstructionViews

__all__ = ["Workspace", "build_workspace"]

_FILE_FILTER = (
    "Holograms (*.tif *.tiff *.png *.npy *.zdc);;Videos (*.mp4 *.avi *.mov *.mkv)"
)


class Workspace:
    """The panels of the main window and their wiring."""

    def __init__(self, window: Any, compute: Any = None):
        self.window = window
        self.controller = ReconstructionController(compute or LocalCompute(), window)
        self.views = ReconstructionViews(window)
        self.source = SourcePanel(self.controller, window)
        self.parameters = ParametersPanel(self.controller, window)
        self.demod = DemodEditor(self.controller, self.views, run_job=window.run_job)
        window.set_central(self.views)
        source_dock = window.add_dock(
            self.source,
            window.tr("Source"),
            "source",
            Qt.LeftDockWidgetArea,
            scroll=True,
        )
        self.browser = BrowserPanel(
            self.controller, run_job=window.run_job, operator=lambda: window.operator
        )
        browser_dock = window.add_dock(
            self.browser,
            window.tr("Experiment"),
            "experiment",
            Qt.LeftDockWidgetArea,
            scroll=True,
        )
        window.tabifyDockWidget(source_dock, browser_dock)
        source_dock.raise_()
        window.add_dock(
            self.parameters, window.tr("Parameters"), "parameters", scroll=True
        )
        window.add_dock(self.demod, window.tr("Sideband"), "sideband", scroll=True)
        self.analysis = AnalysisPanel(
            self.controller,
            self.views,
            run_job=window.run_job,
            operator=lambda: window.operator,
        )
        window.add_dock(
            self.analysis,
            window.tr("Analysis"),
            "analysis",
            Qt.BottomDockWidgetArea,
            scroll=True,
        )
        self.analysis.exported.connect(
            lambda path: window.show_status(window.tr("Exported to ") + path)
        )
        self.controller.display_ready.connect(self.views.show_display)
        self._failure_message = ""
        self.controller.failed.connect(self._on_failed)
        self.controller.display_ready.connect(self._clear_failure)
        self.parameters.parameter_set_loaded.connect(self._on_parameter_set)
        self.source.opened.connect(window.add_recent)
        self.source.opened.connect(self._detect_preset)
        self.parameters.preset_selected.connect(self._on_preset)
        self.demod.saved.connect(
            lambda path: window.show_status(
                window.tr("New parameter-set version written: ") + path
            )
        )
        window.recent_requested.connect(self.source.open_file)
        self._add_actions()
        window.destroyed.connect(lambda *_: self.shutdown())
        self._restore_preset()

    def _add_actions(self) -> None:
        w = self.window
        first = w.file_menu.actions()[0] if w.file_menu.actions() else None

        def action(text, slot, shortcut=None, menu=None):
            act = QAction(text, w)
            if shortcut:
                act.setShortcut(shortcut)
            act.triggered.connect(slot)
            (
                (menu or w.file_menu).insertAction(first, act)
                if menu is None
                else menu.addAction(act)
            )
            return act

        self.open_action = action(
            w.tr("&Open hologram…"), self.ask_open, QKeySequence.Open
        )
        self.background_action = action(w.tr("Open &background…"), self.ask_background)
        self.experiment_action = action(
            w.tr("Open e&xperiment file…"), self.ask_experiment
        )
        self.export_action = action(
            w.tr("&Export reconstruction…"), self.ask_export, "Ctrl+E"
        )
        self.parameter_action = action(
            w.tr("&Parameter set…"), self.ask_parameter_set, menu=w.source_menu
        )
        self.simulate_action = action(
            w.tr("Use &simulated live service"),
            self.source.start_simulated,
            menu=w.source_menu,
        )
        self.calibrate_action = action(
            w.tr("Auto-calibrate first order"),
            self.demod.auto_calibrate,
            menu=w.tools_menu,
        )
        # the panel buttons open the same dialogs as the menu entries
        self.source.open_button.clicked.connect(self.ask_open)
        self.source.background_button.clicked.connect(self.ask_background)
        self.parameters.load_button.clicked.connect(self.ask_parameter_set)
        self.demod.save_button.clicked.connect(self.ask_save_version)

    # -- dialogs -----------------------------------------------------------------------
    def ask_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self.window, self.window.tr("Open hologram"), "", _FILE_FILTER
        )
        if path:
            self._guard(self.source.open_file, path)

    def ask_background(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self.window, self.window.tr("Open background"), "", _FILE_FILTER
        )
        if path:
            self._guard(self.source.open_background, path)

    def ask_experiment(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self.window,
            self.window.tr("Open experiment file"),
            "",
            "Experiment files (experiment.h5 *.h5)",
        )
        if path:
            self._guard(self.browser.open_experiment, path)
            self.window.docks["experiment"].raise_()

    def ask_parameter_set(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self.window,
            self.window.tr("Load parameter set"),
            "",
            "Parameter sets (*.json)",
        )
        if path:
            self._guard(self.parameters.load_parameter_set, path)

    def ask_save_version(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self.window, self.window.tr("Save the new parameter-set version into")
        )
        if folder:
            self._guard(self.demod.save_new_version, folder)

    def ask_export(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self.window, self.window.tr("Export into")
        )
        if folder:
            self._guard(self.export, folder)

    def _guard(self, fn, *args):
        try:
            return fn(*args)
        except (
            Exception
        ) as exc:  # noqa: BLE001 - shown to the user, traceback in the log
            import logging

            logging.getLogger("offaxisholo.gui").exception("action failed")
            QMessageBox.warning(self.window, self.window.tr("OffAxisHolo"), str(exc))
            return None

    # -- status bar ------------------------------------------------------------------
    def _on_failed(self, message: str) -> None:
        """Show why nothing could be computed (remembered until a result arrives)."""
        self._failure_message = message
        self.window.show_status(message)

    def _clear_failure(self, _display: Any = None) -> None:
        """A result arrived: remove the earlier failure message, keep any other."""
        if (
            self._failure_message
            and self.window.status_text.text() == self._failure_message
        ):
            self.window.status_text.setText("")  # no empty log line
        self._failure_message = ""

    # -- actions -----------------------------------------------------------------------
    def export(self, folder: str | Path) -> Path:
        """Export the shown reconstruction into a new bundle below ``folder``."""
        from .export import export_reconstruction

        path = export_reconstruction(
            folder,
            self.controller,
            operator=self.window.operator,
            parameter_set_id=self.parameters.source_id,
        )
        self.window.show_status(self.window.tr("Exported to ") + str(path))
        return path

    # -- DHM presets (L18) -----------------------------------------------------------
    def _restore_preset(self) -> None:
        """Choose the preset of the last session again (applied to the next
        hologram)."""
        from .presets import preset_names

        name = getattr(self.window.state, "preset", "")
        if name in preset_names():
            self.parameters.select_preset(name)

    def _detect_preset(self, path: str) -> None:
        """A ``.zdc`` container names its objective: choose the matching preset unless a
        parameter set is loaded."""
        from .presets import detect_preset

        if self.parameters.parameter_set is not None:
            return
        name = detect_preset(path)
        if name and name != self.parameters.preset_name:
            self.parameters.select_preset(name)
            self.window.show_status(
                self.window.tr(
                    "Preset {name} chosen from the objective of the file."
                ).format(name=name)
            )

    def _on_preset(self, name: str) -> None:
        self.window.state.preset = name
        if name:
            self.demod.set_parameter_set(None)

    def _on_parameter_set(self, parameter_set: dict, path: str) -> None:
        self.demod.set_parameter_set(parameter_set)
        self.window.state.parameter_set_path = path

    def shutdown(self) -> None:
        """Stop live view and compute worker."""
        self.source.disconnect()
        self.controller.shutdown()


def build_workspace(window: Any, compute: Any = None) -> Workspace:
    """Create the workspace in ``window`` and stop it when the window closes."""
    workspace = Workspace(window, compute)
    window.workspace = workspace
    return workspace
