"""Source panel (L3, L5, L9): open files, background, frame choice, live connection.

Files and backgrounds become a ``FileSource`` / ``VideoSource``; a live connection
becomes a ``LiveSource`` polled by ``nfqt.live.FramePump`` (latest frame only, stale
rule). The status line shows the service state, queue, dropped frames and background age
(observer, O9), the frame rate and the latency. When the simulated service is used a
warning stays visible.
"""

from __future__ import annotations

import datetime as dt
import time
from collections import deque
from pathlib import Path
from typing import Any

from nfqt.live import FramePump
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..sources import FileSource, open_source

__all__ = ["SourcePanel", "latency_s"]


def latency_s(frame: Any, now: dt.datetime | None = None) -> float | None:
    """Seconds between the frame's ``time_utc`` (service host time) and now; None if
    unknown."""
    if not frame.time_utc:
        return None
    try:
        sent = dt.datetime.fromisoformat(str(frame.time_utc).replace("Z", "+00:00"))
    except ValueError:
        return None
    now = now or dt.datetime.now(dt.timezone.utc)
    return (now - sent).total_seconds()


class SourcePanel(QWidget):
    """Source controls bound to the controller.

    Signals
    -------
    opened(str)
        Path of an opened hologram file.
    live_status(dict)
        The latest service status summary.
    """

    opened = Signal(str)
    live_status = Signal(dict)

    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        self.controller = controller
        self.connection: Any = None
        self.pump: FramePump | None = None
        self._times: deque[float] = deque(maxlen=30)
        self.fps = 0.0
        self.latency: float | None = None

        steps = QGroupBox(self.tr("Reconstruction"), self)
        steps_layout = QVBoxLayout(steps)
        self.checklist_label = QLabel("", steps)
        self.checklist_label.setTextFormat(Qt.RichText)
        self.checklist_label.setWordWrap(True)
        self.checklist_label.setToolTip(
            self.tr(
                "The views update by themselves once every step is done; "
                "Reconstruct computes again at once."
            )
        )
        self.reconstruct_button = QPushButton(self.tr("Reconstruct"), steps)
        steps_layout.addWidget(self.checklist_label)
        steps_layout.addWidget(self.reconstruct_button)

        files = QGroupBox(self.tr("Files"), self)
        files_layout = QVBoxLayout(files)
        self.open_button = QPushButton(self.tr("Open hologram…"), files)
        self.background_button = QPushButton(self.tr("Open background…"), files)
        self.source_label = QLabel(self.tr("no source"), files)
        self.source_label.setWordWrap(True)
        self.background_label = QLabel(self.tr("no background"), files)
        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel(self.tr("Frame"), files))
        self.frame_box = QSpinBox(files)
        self.frame_box.setEnabled(False)
        frame_row.addWidget(self.frame_box, 1)
        for widget in (
            self.open_button,
            self.background_button,
            self.source_label,
            self.background_label,
        ):
            files_layout.addWidget(widget)
        files_layout.addLayout(frame_row)

        live = QGroupBox(self.tr("Live (DHM service, observer)"), self)
        live_form = QFormLayout(live)
        self.host_edit = QLineEdit("192.168.22.2", live)
        self.port_box = QSpinBox(live)
        self.port_box.setRange(1, 65535)
        self.port_box.setValue(27183)
        self.connect_button = QPushButton(self.tr("Connect"), live)
        self.simulate_button = QPushButton(self.tr("Use simulated service"), live)
        self.disconnect_button = QPushButton(self.tr("Disconnect"), live)
        self.disconnect_button.setEnabled(False)
        self.live_label = QLabel(self.tr("not connected"), live)
        self.live_label.setWordWrap(True)
        self.warning_label = QLabel("", live)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #c0392b; font-weight: bold")
        live_form.addRow(self.tr("Host"), self.host_edit)
        live_form.addRow(self.tr("Port"), self.port_box)
        buttons = QHBoxLayout()
        for button in (
            self.connect_button,
            self.simulate_button,
            self.disconnect_button,
        ):
            buttons.addWidget(button)
        live_form.addRow(buttons)
        live_form.addRow(self.live_label)
        live_form.addRow(self.warning_label)

        layout = QVBoxLayout(self)
        layout.addWidget(steps)
        layout.addWidget(files)
        layout.addWidget(live)
        layout.addStretch(1)

        self.frame_box.valueChanged.connect(controller.set_frame_index)
        self.connect_button.clicked.connect(self._connect_clicked)
        self.simulate_button.clicked.connect(self.start_simulated)
        self.disconnect_button.clicked.connect(self.disconnect)
        controller.frames_changed.connect(self._on_frames)
        controller.state_changed.connect(self.update_checklist)
        controller.config_changed.connect(lambda _c: self.update_checklist())
        self.reconstruct_button.clicked.connect(controller.recompute_now)
        self.update_checklist()
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(1000)
        self._status_timer.timeout.connect(self.poll_status)

    # -- readiness (L19) -------------------------------------------------------------
    def update_checklist(self) -> list[tuple[str, bool]]:
        """Show which steps of a reconstruction are done (✓) and which are missing."""
        items = self.controller.checklist()
        self.checklist_label.setText(
            " · ".join(
                f'<span style="color:{"#1e8449" if ok else "#c0392b"}">'
                f'{"✓" if ok else "✗"} {name}</span>'
                for name, ok in items
            )
        )
        ready = all(ok for _name, ok in items)
        self.reconstruct_button.setEnabled(ready)
        self.reconstruct_button.setToolTip("" if ready else self.controller.problem())
        return items

    # -- files -----------------------------------------------------------------------
    def open_file(self, path: str | Path) -> Any:
        """Open a hologram file (or video) as the current source."""
        self.disconnect()
        source = open_source(path)
        self.controller.set_source(source)
        description = source.describe()
        self.source_label.setText(
            f"{Path(path).name}: {description.get('frames')} frame(s)"
        )
        self.opened.emit(str(path))
        return source

    def open_background(self, path: str | Path) -> None:
        """Use the frames of a file as background."""
        frames = list(FileSource(path).frames())
        self.controller.set_background(frames)
        self.background_label.setText(
            self.tr("background: {n} frame(s) from {name}").format(
                n=len(frames), name=Path(path).name
            )
        )

    def _on_frames(self, count: int) -> None:
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(0, max(count - 1, 0))
        self.frame_box.setValue(0)
        self.frame_box.setEnabled(count > 1)
        self.frame_box.blockSignals(False)
        if self.controller.background:
            self.background_label.setText(
                self.tr("background: {n} frame(s)").format(
                    n=len(self.controller.background)
                )
            )

    # -- live --------------------------------------------------------------------------
    def _connect_clicked(self) -> None:
        from .. import live

        try:
            connection = live.connect(
                self.host_edit.text().strip(), self.port_box.value()
            )
        except ImportError:
            self._explain_missing_live()
            return
        except Exception as exc:  # noqa: BLE001 - DhmUnavailable and network errors
            self.live_label.setText(
                self.tr(
                    "No service reachable ({error}). You can use the "
                    "simulated service instead."
                ).format(error=exc)
            )
            return
        self.attach(connection)

    def start_simulated(self) -> None:
        """Start the simulated service (development, decision G1) and attach to it."""
        from .. import live

        try:
            connection = live.start_simulated()
        except ImportError:
            self._explain_missing_live()
            return
        self.attach(connection)

    def _explain_missing_live(self) -> None:
        self.live_label.setText(
            self.tr(
                "Live mode needs the packages dhmconnect and pyzmq (extra [live]: "
                "install DHMConnect with its extra [client])."
            )
        )

    def attach(self, connection: Any) -> None:
        """Show the frames of a :class:`~offaxisholo.gui.live.LiveConnection`."""
        self.disconnect()
        self.connection = connection
        self.pump = FramePump(connection.source, max_fps=20, parent=self)
        self.pump.frame.connect(self._on_live_frame)
        self.pump.stale.connect(
            lambda age: self.live_label.setText(
                self.tr("live image is stale ({age:.1f} s)").format(age=age)
            )
        )
        self.pump.start()
        self._status_timer.start()
        self.warning_label.setText(
            self.tr("SIMULATED DATA — not the real microscope")
            if connection.simulated
            else ""
        )
        self.disconnect_button.setEnabled(True)
        self.source_label.setText(self.tr("live source"))
        self.poll_status()

    def _on_live_frame(self, frame: Any) -> None:
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) > 1:
            span = self._times[-1] - self._times[0]
            self.fps = (len(self._times) - 1) / span if span > 0 else 0.0
        self.latency = latency_s(frame)
        self.controller.set_live_frame(frame)

    def poll_status(self) -> dict | None:
        """Ask the service for its status and show it with frame rate and latency."""
        if self.connection is None:
            return None
        try:
            status = self.connection.status()
        except Exception as exc:  # noqa: BLE001 - lost service
            self.live_label.setText(self.tr("status failed: {e}").format(e=exc))
            return None
        age = status["background_age_s"]
        latency = "–" if self.latency is None else f"{self.latency * 1000:.0f} ms"
        self.live_label.setText(
            self.tr(
                "service {state} · queue {queue} · dropped {dropped} · "
                "background age {age} · "
                "{fps:.1f} fps · latency {latency}"
            ).format(
                state=status["state"],
                queue=status["queue"],
                dropped=status["dropped_frames"],
                age="–" if age is None else f"{age:.0f} s",
                fps=self.fps,
                latency=latency,
            )
        )
        self.live_status.emit(status)
        return status

    def disconnect(self) -> None:
        """Stop the live view and close the connection (and a simulated service)."""
        self._status_timer.stop()
        if self.pump is not None:
            self.pump.stop()
            self.pump = None
        if self.connection is not None:
            connection, self.connection = self.connection, None
            connection.close()
            self.live_label.setText(self.tr("not connected"))
            self.warning_label.setText("")
        self.disconnect_button.setEnabled(False)
