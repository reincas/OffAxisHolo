"""Experiment browser (L4): tree, stored products, frames into the views, reconstruction
again,
batch export."""

import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from offaxisholo.gui.controller import ReconstructionController  # noqa: E402
from offaxisholo.gui.panels.browser import BrowserPanel, capture_tree  # noqa: E402


def _capture(f, capture_id, structure, phase, layer):
    group = f.require_group(f"structures/{structure}/captures").create_group(capture_id)
    group.attrs.update(
        {
            "kind": "dhm",
            "structure": structure,
            "phase": phase,
            "layer_id": layer,
            "image_index": 0,
            "actual_um": np.zeros(5),
        }
    )
    group.create_group("products")
    f.require_group("capture_index").attrs[capture_id] = group.name
    return group


@pytest.fixture
def experiment(tmp_path):
    from synthetic_dhm import SyntheticDHM

    background = np.stack(list(SyntheticDHM(n=128, seed=2).frames(4, obj=False)))
    objects = np.stack(list(SyntheticDHM(n=128, seed=3).frames(6, noise=0.01)))
    path = tmp_path / "exp" / "experiment.h5"
    path.parent.mkdir()
    with h5py.File(path, "w") as f:
        f.attrs.update(
            {
                "file_type": "nanofactory.experiment",
                "schema_version": "1.3",
                "experiment_label": "HR26-001-B",
                "substrate_label": "HR26-001",
            }
        )
        _capture(f, "0000", "pillar", "background", 0).create_dataset(
            "holograms", data=background
        )
        _capture(f, "0001", "pillar", "layer", 3).create_dataset(
            "holograms", data=objects
        )
        product = _capture(f, "0002", "lens", "layer", 1)["products"]
        product.create_dataset("phase", data=np.ones((8, 8), np.float32))
    return path


@pytest.fixture
def browser(qtbot, synthetic_config):
    controller = ReconstructionController(delay_ms=1)
    controller.set_config(synthetic_config)
    panel = BrowserPanel(controller, operator=lambda: "HR")
    qtbot.addWidget(panel)
    yield panel
    controller.shutdown()


def test_capture_tree(experiment):
    tree = capture_tree(experiment)
    assert tree["experiment"] == "HR26-001-B" and tree["substrate"] == "HR26-001"
    assert [r["capture_id"] for r in tree["structures"]["pillar"]] == ["0000", "0001"]


def test_tree_products_and_frames(qtbot, browser, experiment):
    browser.open_experiment(experiment)
    assert browser.tree.topLevelItem(0).text(0) == "HR26-001 / HR26-001-B"
    assert browser.background_box.findData("0000") >= 0
    browser.select_capture("0002")
    assert "stored product: phase" in browser.info.text()
    assert "frames not available" in browser.info.text()
    assert browser.product_view.data.shape == (8, 8)
    browser.background_box.setCurrentIndex(browser.background_box.findData("0000"))
    with qtbot.waitSignal(browser.controller.display_ready, timeout=10000):
        browser.select_capture("0001")
    assert (
        len(browser.controller.frames) == 6 and len(browser.controller.background) == 4
    )
    assert "6 frame(s) loaded" in browser.info.text()


def test_reconstruct_again_and_batch_export(qtbot, browser, experiment, tmp_path):
    browser.open_experiment(experiment)
    browser.background_box.setCurrentIndex(browser.background_box.findData("0000"))
    browser.frames_box.setValue(3)
    browser.policy_box.setCurrentText("all")
    browser.select_capture("0001")
    browser.reconstruct_selected()
    result = browser.reconstructions["0001"]
    assert result.phase_rad.shape == (128, 128)
    assert "3 frame(s)" in browser.info.text()
    from PySide6.QtCore import Qt

    for item in browser.tree.findItems("0002", Qt.MatchExactly | Qt.MatchRecursive, 0):
        item.setSelected(True)
    bundles = browser.batch_export(tmp_path / "out")
    kinds = sorted(
        json.loads((b / "meta.json").read_text(encoding="utf-8"))["capture_id"]
        for b in bundles
    )
    assert kinds == ["0001", "0002"]
    meta = {
        json.loads((b / "meta.json").read_text(encoding="utf-8"))[
            "capture_id"
        ]: json.loads((b / "meta.json").read_text(encoding="utf-8"))
        for b in bundles
    }
    assert "again with 3 frame(s)" in meta["0001"]["method"]
    assert meta["0002"]["method"].startswith("Stored product")


def test_reconstruct_needs_parameter_set(qtbot, experiment):
    controller = ReconstructionController(delay_ms=1)
    panel = BrowserPanel(controller)
    qtbot.addWidget(panel)
    panel.open_experiment(experiment)
    panel.select_capture("0001")
    panel.reconstruct_selected()
    assert "parameter set" in panel.info.text()
    controller.shutdown()
