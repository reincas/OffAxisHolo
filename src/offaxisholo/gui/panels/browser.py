"""Experiment browser (L4): ``experiment.h5`` as a tree, stored products, reconstruction
again.

The file is opened read-only through K12 (``offaxisholo.io.experiment``): substrate /
experiment → structure → capture (with phase and layer). Selecting a capture shows its
stored product (service ``ProductSet`` buffers or legacy products) and, when frames are
available (in the file or in the local raw archive), loads them into the central views.
"Reconstruct" averages the capture again with a chosen frame count and selection policy;
"Batch export" writes one bundle per selected capture (stored product, or the new
reconstruction).

Template: the project tab of the colleague's Alba Studio (object → captures, parameters,
preview).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from nfqt.export import export_bundle
from nfqt.image import ImageView
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

__all__ = ["BrowserPanel", "capture_tree"]

ROLE_CAPTURE = Qt.UserRole + 1


def capture_tree(path: str | Path) -> dict:
    """``{"experiment": label, "substrate": label, "structures": {name: [capture
    rows]}}``."""
    from ...io.experiment import list_captures, open_experiment

    with open_experiment(path) as f:
        experiment = str(
            f.attrs.get("experiment_label") or f.attrs.get("experiment_uuid", "")
        )
        substrate = str(f.attrs.get("substrate_label") or "")
    structures: dict[str, list[dict]] = {}
    for row in list_captures(path, kind="dhm"):
        structures.setdefault(str(row["structure"]), []).append(row)
    return {"experiment": experiment, "substrate": substrate, "structures": structures}


def _run_now(area, operation, *, on_success=None, description=""):
    result = operation(None, lambda *_a: None)
    if on_success is not None:
        on_success(result)
    return result


class BrowserPanel(QWidget):
    """Tree of captures with product preview, re-reconstruction and batch export.

    Signals
    -------
    capture_selected(str)
    exported(list)
        Bundle folders of a batch export.
    """

    capture_selected = Signal(str)
    exported = Signal(list)

    def __init__(
        self,
        controller,
        *,
        run_job: Callable | None = None,
        operator: Callable[[], str] = lambda: "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.controller = controller
        self.run_job = run_job or _run_now
        self.operator = operator
        self.path: Path | None = None
        self.raw_root: str | None = None
        self.tree_data: dict | None = None
        self.product: tuple[dict | None, dict] | None = None
        self.reconstructions: dict[str, Any] = {}

        self.tree = QTreeWidget(self)
        self.tree.setHeaderLabels(
            [self.tr("Item"), self.tr("Phase"), self.tr("Layer"), self.tr("State")]
        )
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.background_box = QComboBox(self)
        self.background_box.addItem(self.tr("(none)"), None)
        self.frames_box = QSpinBox(self)
        self.frames_box.setRange(1, 10000)
        self.frames_box.setValue(16)
        self.policy_box = QComboBox(self)
        from ...realtime.selection import POLICIES

        self.policy_box.addItems(list(POLICIES))
        self.reconstruct_button = QPushButton(self.tr("Reconstruct again"), self)
        self.export_button = QPushButton(self.tr("Batch export selected…"), self)
        self.info = QLabel("", self)
        self.info.setWordWrap(True)
        self.product_view = ImageView(self, title=self.tr("Stored product"))
        form = QFormLayout()
        form.addRow(self.tr("Background capture"), self.background_box)
        form.addRow(self.tr("Frames"), self.frames_box)
        form.addRow(self.tr("Selection policy"), self.policy_box)
        buttons = QHBoxLayout()
        buttons.addWidget(self.reconstruct_button)
        buttons.addWidget(self.export_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tree, 2)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.info)
        layout.addWidget(self.product_view, 2)

        self.tree.itemSelectionChanged.connect(self._on_selection)
        self.reconstruct_button.clicked.connect(self.reconstruct_selected)
        self.export_button.clicked.connect(self._ask_batch_export)

    # -- tree --------------------------------------------------------------------------
    def open_experiment(self, path: str | Path, *, raw_root: str | None = None) -> dict:
        """Read the capture list of an experiment file and fill the tree."""
        self.path = Path(path)
        self.raw_root = raw_root
        self.tree_data = capture_tree(self.path)
        self.tree.clear()
        root = QTreeWidgetItem(
            [f"{self.tree_data['substrate']} / {self.tree_data['experiment']}"]
        )
        self.tree.addTopLevelItem(root)
        self.background_box.clear()
        self.background_box.addItem(self.tr("(none)"), None)
        for structure, rows in self.tree_data["structures"].items():
            node = QTreeWidgetItem([structure])
            root.addChild(node)
            for row in rows:
                state = row.get("job_state") or ""
                marks = "".join(
                    m
                    for m, flag in (
                        ("P", row["has_products"]),
                        ("H", row["has_holograms"]),
                        ("R", row["has_raw_ref"]),
                    )
                    if flag
                )
                item = QTreeWidgetItem(
                    [
                        row["capture_id"],
                        str(row["phase"]),
                        str(row["layer_id"]),
                        f"{state} [{marks}]",
                    ]
                )
                item.setData(0, ROLE_CAPTURE, row)
                node.addChild(item)
                if row["phase"] == "background":
                    self.background_box.addItem(
                        f"{row['capture_id']} ({structure})", row["capture_id"]
                    )
        self.tree.expandAll()
        self.info.setText(
            self.tr("{n} DHM captures").format(
                n=sum(len(r) for r in self.tree_data["structures"].values())
            )
        )
        return self.tree_data

    def selected_captures(self) -> list[dict]:
        """Rows of the selected capture items."""
        return [
            item.data(0, ROLE_CAPTURE)
            for item in self.tree.selectedItems()
            if item.data(0, ROLE_CAPTURE) is not None
        ]

    def select_capture(self, capture_id: str) -> None:
        """Select one capture (for tests and the recent list)."""
        self.tree.clearSelection()
        for item in self.tree.findItems(
            capture_id, Qt.MatchExactly | Qt.MatchRecursive, 0
        ):
            item.setSelected(True)

    def _on_selection(self) -> None:
        rows = self.selected_captures()
        if len(rows) != 1:
            return
        self.show_capture(rows[0]["capture_id"])

    def show_capture(self, capture_id: str) -> None:
        """Show the stored product and load the frames (if any) into the views."""
        from ...io.experiment import read_products
        from ..sources import ReplaySource

        header, buffers = read_products(self.path, capture_id)
        self.product = (header, buffers)
        phase = buffers.get("phase_rad", buffers.get("phase"))
        if phase is not None:
            pixel = None
            recon = (header or {}).get("reconstruction") or {}
            if recon.get("pixel_um"):
                pixel = tuple(float(v) for v in recon["pixel_um"])
            self.product_view.set_image(
                np.asarray(phase), pixel_um=pixel, unit="rad", cmap="twilight"
            )
            text = self.tr("stored product: {names}").format(
                names=", ".join(sorted(buffers))
            )
        else:
            self.product_view.set_image(np.zeros((2, 2), np.float32))
            text = self.tr("no stored product")
        try:
            source = ReplaySource(
                self.path,
                capture_id,
                background_capture_id=self.background_box.currentData(),
                raw_root=self.raw_root,
            )
        except (LookupError, OSError, ValueError) as exc:
            text += self.tr(" · frames not available ({e})").format(e=exc)
        else:
            self.controller.set_source(source)
            text += self.tr(" · {n} frame(s) loaded").format(n=len(source))
        self.info.setText(text)
        self.capture_selected.emit(capture_id)

    # -- reconstruction again ----------------------------------------------------------
    def reconstruct_selected(self) -> None:
        """Average every selected capture again with the chosen frames and policy
        (job)."""
        rows = self.selected_captures()
        c = self.controller
        if not rows or c.config is None:
            self.info.setText(
                self.tr("Select captures and load a parameter set first.")
            )
            return
        from ...io.experiment import capture_frames
        from ...realtime.selection import SelectionPolicy

        path, raw_root, config = self.path, self.raw_root, c.config
        background_id = self.background_box.currentData()
        n_frames, policy = self.frames_box.value(), self.policy_box.currentText()
        background = list(c.background or [])

        def operation(cancel, progress):
            results = {}
            bg = background
            if background_id is not None:
                bg = list(capture_frames(path, background_id, raw_root=raw_root)[0])
            if not bg:
                raise ValueError(
                    "no background: choose a background capture or open one"
                )
            for i, row in enumerate(rows):
                frames, _ = capture_frames(path, row["capture_id"], raw_root=raw_root)
                from ...realtime import reconstruct_frames

                results[row["capture_id"]] = reconstruct_frames(
                    list(frames[:n_frames]),
                    bg,
                    config,
                    selection=(
                        SelectionPolicy(policy=policy) if policy != "all" else None
                    ),
                )
                if progress is not None:
                    progress((i + 1) / len(rows), row["capture_id"])
            return results

        def done(results):
            self.reconstructions.update(results)
            last = next(reversed(results.values()))
            self.product_view.set_image(
                np.asarray(last.phase_rad),
                pixel_um=tuple(last.pixel_um),
                unit="rad",
                cmap="twilight",
            )
            self.info.setText(
                self.tr(
                    "reconstructed {n} capture(s) with {k} frame(s), policy " "'{p}'"
                ).format(n=len(results), k=n_frames, p=policy)
            )

        self.run_job(
            "browser",
            operation,
            on_success=done,
            description=self.tr("Reconstructing captures…"),
        )

    # -- batch export ------------------------------------------------------------------
    def batch_export(self, folder: str | Path) -> list[Path]:
        """One bundle per selected capture: its new reconstruction if any, else its
        product."""
        from ... import __version__
        from ...io.experiment import read_products

        written = []
        for row in self.selected_captures():
            capture_id = row["capture_id"]
            meta = {
                "source": str(self.path),
                "capture_id": capture_id,
                "structure": row["structure"],
                "phase": row["phase"],
                "layer_id": row["layer_id"],
                "operator": self.operator(),
                "versions": {"offaxisholo": __version__},
            }
            result = self.reconstructions.get(capture_id)
            if result is not None:
                arrays = {
                    "phase_rad": np.asarray(result.phase_rad),
                    "intensity_rel": np.asarray(result.intensity_rel),
                }
                meta.update(
                    method=(
                        f"reconstruct_frames again with {self.frames_box.value()} "
                        f"frame(s), selection '{self.policy_box.currentText()}'"
                    ),
                    limitations="Wrapped phase; background as chosen in the browser.",
                    config_hash=result.config_hash,
                )
            else:
                header, buffers = read_products(self.path, capture_id)
                if not buffers:
                    continue
                arrays = {k: np.asarray(v) for k, v in buffers.items()}
                meta.update(
                    method="Stored product of the experiment file (unchanged)",
                    limitations="As produced by the DHM service or the legacy path.",
                    config_hash=(header or {}).get("config_hash", ""),
                    parameter_set_id=(header or {}).get("parameter_set_id", ""),
                )
            written.append(export_bundle(folder, "CAPTURE", arrays, meta))
        self.exported.emit([str(p) for p in written])
        return written

    def _ask_batch_export(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        folder = QFileDialog.getExistingDirectory(self, self.tr("Export into"))
        if folder:
            self.batch_export(folder)
