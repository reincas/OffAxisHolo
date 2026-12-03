"""
Reader for experiment files and raw archives, and the replay tool (K12).

``tests/fixtures/nanofactorysystem_dhm_example.h5`` is a copy of
NanoFactorySystem_automated ``test/storage/data/dhm_example/experiment.h5``
(schema 1.3, commit ``c4f768d`` there; layout ``EXPERIMENT_STORAGE.md`` §15).
The replay tests build a small file with the documented layout from synthetic
holograms (one background, one legacy object capture, one service capture
whose frames are in a raw archive file of the DHMConnect layout).
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from synthetic_dhm import SyntheticDHM, make_config

h5py = pytest.importorskip("h5py")

from offaxisholo.io import experiment as ex  # noqa: E402
from offaxisholo.realtime import reconstruct_frames  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "tests" / "fixtures" / "nanofactorysystem_dhm_example.h5"
UUID = "0f0e0d0c-0000-4000-8000-0000000000aa"


def _tool():
    spec = importlib.util.spec_from_file_location(
        "replay_experiment", ROOT / "tools" / "replay_experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config():
    return make_config(
        demod={"crop": 64, "radius": 20},
        compensation={"ref_border": 8},
        propagation={"z_m": (-2.6e-6,)},
    )


# ------------------------------------------------------------- example file
def test_example_captures_and_service_attributes():
    rows = {r["capture_id"]: r for r in ex.list_captures(EXAMPLE)}
    assert rows["0000"]["job_state"] == "acknowledged" and rows["0000"]["has_raw_ref"]
    assert rows["0002"]["job_state"] == "reserved" and not rows["0002"]["has_products"]
    assert rows["0004"]["has_holograms"] and rows["0004"]["job_state"] == "stored"
    capture = ex.read_capture(EXAMPLE, "0000")
    assert capture.holograms is None and capture.job["adapter"] == "service"
    assert capture.job["raw_ref"]["n_frames"] == 2
    assert [f["used"] for f in capture.frames] == [True, False]
    assert capture.frames[1]["reject_reason"] == "gated: sideband_fraction"
    assert capture.frames[0]["metrics"]["phase_noise_rad"] is None


def test_example_products_and_groups():
    header, buffers = ex.read_products(EXAMPLE, "0000")
    assert header["message_type"] == "ProductSet"
    assert header["reconstruction"]["propagation_index"] == pytest.approx(1.508)
    assert set(buffers) == {"phase_rad", "intensity_rel", "valid"}
    groups = ex.list_groups(EXAMPLE)
    assert groups == [
        {
            "group_id": "grp-0001",
            "kind": "layer",
            "structure": "pillar_03",
            "layer_id": 4,
            "members": ["0000", "0001"],
        }
    ]
    layer, layer_buffers = ex.read_layer_product(EXAMPLE, "grp-0001")
    assert layer["message_type"] == "LayerProduct" and len(layer["tiles"]) == 2
    assert layer_buffers["field"].dtype == np.complex64


def test_example_legacy_capture_holds_holograms():
    capture = ex.read_capture(EXAMPLE, "0004")
    assert capture.holograms.shape == (2, 16, 16) and capture.job["adapter"] == "legacy"
    assert capture.device == {"dhm": "legacy"}
    frames, info = ex.capture_frames(EXAMPLE, "0004")
    assert frames.shape == (2, 16, 16) and info[0]["camera_time_s"] == pytest.approx(
        0.1
    )


def test_capture_without_frames_or_reference_is_refused():
    with pytest.raises(LookupError):
        ex.capture_frames(EXAMPLE, "0002")


def test_not_an_experiment_file(tmp_path):
    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as f:
        f.attrs["file_type"] = "something else"
    with pytest.raises(ValueError, match="not a nanofactorysystem experiment"):
        ex.list_captures(path)


# ------------------------------------------------------------ synthetic file
def _capture(f, capture_id, kind="dhm"):
    group = f.require_group("structures/s/captures").create_group(capture_id)
    group.attrs.update(
        {
            "kind": kind,
            "structure": "s",
            "phase": "layer",
            "layer_id": 0,
            "image_index": 0,
            "actual_um": np.array([1.0, 2.0, 3.0, 0.0, 0.0]),
        }
    )
    group.create_group("products")
    f.require_group("capture_index").attrs[capture_id] = group.name
    return group


def _write_raw(path, frames, used):
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {"index": i, "used": u, "reject_reason": None, "metrics": {}}
        for i, u in enumerate(used)
    ]
    with h5py.File(path, "w") as f:
        f.attrs.update(
            {
                "file_type": "dhmconnect.raw_capture",
                "schema_version": "1.0",
                "keep_raw": "all",
                "context_json": "{}",
                "request_json": "{}",
                "frame_records_json": json.dumps(records),
            }
        )
        f.create_dataset("frames", data=frames, chunks=(1,) + frames.shape[1:])
        f.create_dataset("frame_index", data=np.arange(len(frames), dtype=np.int32))
        f.create_dataset("camera_time_s", data=np.full(len(frames), np.nan))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def synthetic(tmp_path):
    background = np.stack(list(SyntheticDHM().frames(4, obj=False)))
    objects = np.stack(list(SyntheticDHM(seed=7).frames(3, piston_std=0.3, noise=0.02)))
    archive = tmp_path / "archive"
    raw = archive / UUID / "captures" / "0002_job-1.h5"
    digest = _write_raw(raw, objects, [True, True, True])
    path = tmp_path / "exp" / "experiment.h5"
    path.parent.mkdir()
    with h5py.File(path, "w") as f:
        f.attrs.update({"file_type": "nanofactory.experiment", "schema_version": "1.3"})
        _capture(f, "0000").create_dataset("holograms", data=background)
        legacy = _capture(f, "0001")
        legacy.create_dataset("holograms", data=objects)
        legacy.create_dataset("capture_times_s", data=np.full(3, 0.05))
        legacy.attrs["device_json"] = json.dumps({"exposure_us": 100})
        service = _capture(f, "0002")
        ref = {
            "host": "dhm-pc",
            "path": f"D:/raw/{UUID}/captures/0002_job-1.h5",
            "sha256": digest,
            "n_frames": 3,
        }
        service.attrs.update(
            {
                "adapter": "service",
                "job_state": "stored",
                "raw_ref_json": json.dumps(ref),
            }
        )
        _capture(f, "0003", kind="camera").create_dataset(
            "image", data=np.zeros((4, 4), np.uint8)
        )
    return path, archive, background, objects


def test_raw_reference_resolves_into_a_local_archive(synthetic):
    path, archive, _, objects = synthetic
    frames, info = ex.capture_frames(path, "0002", raw_root=archive)
    assert np.array_equal(frames, objects) and [i["used"] for i in info] == [True] * 3
    raw_ref = ex.read_capture(path, "0002").job["raw_ref"]
    with pytest.raises(ValueError, match="SHA-256"):
        ex.read_raw_archive(
            ex.resolve_raw_path(raw_ref, archive), verify_sha256="0" * 64
        )


def test_replay_reconstructs_legacy_and_archived_captures(synthetic):
    path, archive, background, objects = synthetic
    config = _config()
    results = _tool().replay(
        path.parent, config, background_capture="0000", raw_root=archive
    )
    assert sorted(results) == ["0001", "0002"]
    direct = reconstruct_frames(list(objects), list(background), config)
    for result in results.values():
        np.testing.assert_allclose(result.phase_rad, direct.phase_rad, atol=1e-6)
        assert result.n_frames_used == 3


def test_replay_command_line(synthetic, tmp_path, capsys):
    path, archive, _, _ = synthetic
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(_config().to_dict()), encoding="utf-8")
    out = tmp_path / "out"
    code = _tool().main(
        [
            str(path),
            "--config",
            str(config_file),
            "--background",
            "0000",
            "--capture",
            "0001",
            "--raw-root",
            str(archive),
            "--out",
            str(out),
        ]
    )
    assert code == 0 and "0001: 3 frames" in capsys.readouterr().out
    assert np.load(out / "0001.npz")["phase_rad"].shape == (64, 64)
    assert json.loads((out / "0001.json").read_text())["message_type"] == (
        "ReconstructionResult"
    )


def test_noise_study_replays_a_capture(synthetic, tmp_path, capsys):
    """K13: the N-study reads the frames of a capture through the replay reader."""
    path, archive, _, _ = synthetic
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(_config().to_dict()), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "noise_vs_n", ROOT / "tools" / "noise_vs_n.py"
    )
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    tool.main(
        [
            "--experiment",
            str(path),
            "--capture",
            "0002",
            "--background-capture",
            "0000",
            "--config",
            str(config_file),
            "--raw-root",
            str(archive),
        ]
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("capture 0002") and "border_ring" in lines[0]
    rows = [line.split() for line in lines[2:]]
    assert [(r[0], r[1]) for r in rows] == [
        (n, policy)
        for n in ("1", "2", "3")
        for policy in ("all", "robust", "best_half")
    ]


def test_replay_reports_progress_and_cancels(synthetic):
    """K27: progress per capture, cancel between captures and frames."""
    from offaxisholo.progress import CancelToken, OperationCancelled

    path, archive, _, _ = synthetic
    seen = []
    _tool().replay(
        path.parent,
        _config(),
        background_capture="0000",
        raw_root=archive,
        progress=lambda f, m: seen.append((f, m)),
    )
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert any(m.startswith("capture 0002") for _, m in seen)
    token = CancelToken()
    token.cancel()
    with pytest.raises(OperationCancelled):
        _tool().replay(
            path.parent,
            _config(),
            background_capture="0000",
            raw_root=archive,
            cancel=token,
        )
