"""Image sources without Qt (L9)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from offaxisholo.gui.sources import (
    ArraySource,
    FileSource,
    Frame,
    ImageSource,
    LiveSource,
    ReplaySource,
    VideoSource,
    open_source,
)

EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "nanofactorysystem_dhm_example.h5"
)


def test_array_source_frames_are_read_only_copies():
    stack = np.arange(2 * 4 * 5, dtype=np.uint16).reshape(2, 4, 5)
    source = ArraySource(stack, background=stack[0], pixel_pitch_m=1e-7)
    assert isinstance(source, ImageSource)
    frames = list(source.frames())
    assert [f.index for f in frames] == [0, 1]
    assert frames[1].image.dtype == np.uint16 and not frames[1].image.flags.writeable
    assert frames[0].meta["pixel_pitch_m"] == 1e-7
    stack[0, 0, 0] = 999
    assert frames[0].image[0, 0] == 0
    assert [f.meta["role"] for f in source.background()] == ["background"]
    assert source.describe()["frames"] == 2 and source.describe()["shape"] == [4, 5]
    assert [f.index for f in source.frames(start=1, count=5)] == [1]


def test_array_source_refuses_bad_shapes():
    with pytest.raises(ValueError):
        ArraySource(np.zeros((2, 3, 4, 5)))
    with pytest.raises(ValueError):
        ArraySource(np.zeros((0, 3, 3)))


def test_file_source_reads_tif_stack_png16_and_npy(tmp_path):
    cv2 = pytest.importorskip("cv2")
    a = np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000
    b = a[::-1].copy()
    cv2.imwritemulti(str(tmp_path / "stack.tif"), [a, b])
    cv2.imwrite(str(tmp_path / "one.png"), a)
    np.save(tmp_path / "bg.npy", np.ones((8, 8), np.float32))
    stack = FileSource(tmp_path / "stack.tif", tmp_path / "bg.npy")
    assert len(stack) == 2 and stack.frame(1).image.dtype == np.uint16
    assert np.array_equal(stack.frame(1).image, b)
    assert stack.background()[0].image.dtype == np.float32
    png = open_source(tmp_path / "one.png")
    assert png.kind == "file" and np.array_equal(png.frame(0).image, a)
    with pytest.raises(ValueError):
        FileSource(tmp_path / "x.jpg")
    with pytest.raises(OSError):
        FileSource(tmp_path / "missing.png")
    with pytest.raises(ValueError, match="capture id"):
        open_source(tmp_path / "experiment.h5")


def test_video_source_reads_grey_frames(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (16, 12))
    if not writer.isOpened():
        pytest.skip("no video writer available")
    for value in (10, 120, 240):
        writer.write(np.full((12, 16, 3), value, np.uint8))
    writer.release()
    source = VideoSource(path)
    frames = list(source.frames())
    assert len(frames) == 3 and frames[0].image.shape == (12, 16)
    assert frames[2].image.mean() > frames[0].image.mean()
    assert [f.index for f in source.frames(start=1, count=1)] == [1]
    assert source.background() is None


def test_replay_source_reads_a_capture_of_the_example_file():
    pytest.importorskip("h5py")
    source = ReplaySource(EXAMPLE, "0004")
    assert len(source) == 2 and source.shape == (16, 16)
    frame = source.frame(0)
    assert frame.meta["capture_id"] == "0004" and frame.meta["source"].endswith(".h5")
    assert source.describe()["kind"] == "replay"


class FakeSub:
    def __init__(self, messages):
        self.messages = list(messages)
        self.closed = False
        self.dropped = 3

    def get(self, timeout=None):
        return self.messages.pop(0) if self.messages else None

    def close(self):
        self.closed = True


def _message(i, image):
    return SimpleNamespace(
        payload={
            "live_frame_id": i,
            "host_time_utc": "2026-12-05T10:00:00Z",
            "exposure_us": 16800.0,
        },
        buffers={"hologram": image},
    )


def test_live_source_keeps_newest_and_never_controls_the_service():
    sub = FakeSub(
        [
            _message(1, np.zeros((4, 4), np.uint8)),
            _message(2, np.ones((4, 4), np.uint8)),
            SimpleNamespace(payload={"live_frame_id": 3}, buffers={}),
        ]
    )
    source = LiveSource(subscription=sub)
    frame = source.latest()
    assert frame.index == 2 and frame.image.max() == 1 and frame.exposure_us == 16800.0
    assert frame.time_utc == "2026-12-05T10:00:00Z"
    assert source.latest() is frame  # nothing new: the last frame stays
    assert source.describe()["dropped"] == 3
    source.close()
    assert sub.closed
    with pytest.raises(ValueError):
        LiveSource()


def test_live_source_subscribes_through_the_client_only():
    calls = []

    class Client:
        def subscribe_live(self):
            calls.append("subscribe_live")
            return FakeSub([])

        def live_start(self, **kw):  # must never be called by the GUI source
            raise AssertionError("observer must not start the live mode")

    LiveSource(Client()).latest()
    assert calls == ["subscribe_live"]


def test_frame_exposure_property():
    assert Frame(np.zeros((1, 1)), 0).exposure_us is None
