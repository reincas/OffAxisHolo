"""
Progress and cancel in long offline calls (K27); injectable dialogs of the
batch pipeline.
"""

import threading

import numpy as np
import pytest

from offaxisholo.progress import CancelToken, OperationCancelled, Progress


def test_progress_reports_and_cancels():
    seen = []
    token = CancelToken()
    p = Progress(lambda f, m: seen.append((round(f, 2), m)), token)
    assert list(p.sub(0.5, 1.0).items([1, 2], 2, "x")) == [1, 2]
    assert seen == [(0.5, "x"), (0.75, "x"), (1.0, "x")]
    token.cancel()
    with pytest.raises(OperationCancelled):
        p.report(0.1)
    with pytest.raises(TypeError):
        Progress(None, 5)
    assert Progress(None, threading.Event()).active and not Progress().active


def test_failing_callback_is_ignored():
    def broken(fraction, message):
        raise RuntimeError("GUI gone")

    Progress(broken).report(0.5, "still runs")


def _realtime():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent / "realtime"))
    from synthetic_dhm import SyntheticDHM, make_config

    config = make_config(
        demod={"crop": 64, "radius": 20}, compensation={"ref_border": 8}
    )
    dhm = SyntheticDHM(seed=2)
    return config, list(dhm.frames(5)), list(dhm.frames(3, obj=False))


def test_reconstruct_frames_reports_per_frame_and_cancels():
    from offaxisholo.realtime import reconstruct_frames

    config, frames, background = _realtime()
    seen = []
    plain = reconstruct_frames(frames, background, config)
    result = reconstruct_frames(
        frames, background, config, progress=lambda f, m: seen.append(f)
    )
    np.testing.assert_array_equal(result.phase_rad, plain.phase_rad)
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)
    assert len(seen) == 5 + 2  # every frame, end of frames, result
    calls = []

    def cancel_after_two():
        calls.append(1)
        return len(calls) > 2

    with pytest.raises(OperationCancelled):
        reconstruct_frames(frames, background, config, cancel=cancel_after_two)


def test_propagation_stack_and_focus_sweep():
    from offaxisholo.realtime import OffAxisPipeline

    config, frames, background = _realtime()
    pipe = OffAxisPipeline(config)
    pipe.set_background(background)
    for frame in frames:
        pipe.push(frame)
    seen = []
    results = pipe.results([0.0, -1e-6, -2e-6], progress=lambda f, m: seen.append(m))
    assert [r.z for r in results] == [0.0, -1e-6, -2e-6] and seen[-1] == "propagation"
    token = CancelToken()
    token.cancel()
    with pytest.raises(OperationCancelled):
        pipe.results([0.0, -1e-6], cancel=token)
    with pytest.raises(OperationCancelled):
        pipe.focus_sweep([-1.0, 0.0, 1.0], cancel=token)
    sweep = pipe.focus_sweep([-1.0, 0.0, 1.0], progress=lambda f, m: None)
    assert len(sweep.sharpness) == 3


class FakeDialogs:
    def __init__(self, answers, file=None):
        self.answers = list(answers)
        self.file = file
        self.asked = []

    def ask_yes_no(self, title, message):
        self.asked.append(title)
        return self.answers.pop(0)

    def ask_open_file(self, filetypes):
        self.asked.append("file")
        return self.file


def test_pipeline_uses_injected_dialogs(tmp_path, monkeypatch):
    import sys

    from offaxisholo.pipeline.reconstruction_pipeline import ReconstructionPipeline

    image = tmp_path / "object.png"
    image.write_bytes(b"")  # the dialogs run before any data is read
    monkeypatch.setitem(sys.modules, "tkinter", None)  # a Tk import would fail
    dialogs = FakeDialogs([True], file=str(tmp_path / "background.png"))
    pipe = ReconstructionPipeline(str(image), None, dialogs=dialogs)
    assert dialogs.asked == ["Background data", "file"]
    assert pipe.background_data_path == str(tmp_path / "background.png")
    none = FakeDialogs([False, False])  # no background, no Zernike
    pipe = ReconstructionPipeline(str(image), None, dialogs=none)
    assert pipe.compensation is False and pipe.compensation_method == "None"
    zernike = FakeDialogs([False, True])  # no background, numerical compensation (P17)
    pipe = ReconstructionPipeline(str(image), None, dialogs=zernike)
    assert pipe.compensation is True and pipe.compensation_method == "ZernikePolynomial"
