"""Image sources of the OffAxisHolo GUI (L9, O8; design ``docs/gui/DESIGN.md`` §5.3).

The GUI reads images **only** through an :class:`ImageSource`: frames plus metadata,
never control commands (observer rule O9). This module has no Qt, so sources are tested
without a display.

Adapters
--------
:class:`ArraySource`
    Frames already in memory (synthetic data, tests, other programs).
:class:`FileSource`
    ``.tif`` / ``.tiff`` (also multi-page), ``.png``, ``.npy`` (2-D or stack), ``.zdc``
    (scidatacontainer); original bit depth.
:class:`VideoSource`
    Video files through OpenCV, grey values (template: the colleague's
    ``fourier_video``).
:class:`ReplaySource`
    One DHM capture of a nanofactorysystem ``experiment.h5`` (frames in the file or in
    the DHMConnect raw archive, K12), optionally with a background capture.
:class:`RawArchiveSource`
    One DHMConnect raw-archive file (``.h5``).
:class:`LiveSource`
    The DHMConnect live socket (extra ``[live]``): holograms published by the service;
    observer only (it never calls ``live_start`` / ``live_stop``).

Pattern for other devices of the same architecture: write a class with the attributes
and methods of :class:`ImageSource` (``kind``, ``compute``, ``frames``, ``background``,
``describe``, ``close``; live sources add ``latest``) that turns the device's data into
:class:`Frame` objects. Nothing else in the GUI changes.
"""

from __future__ import annotations

import datetime as _dt
import itertools
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "Frame",
    "ImageSource",
    "ArraySource",
    "FileSource",
    "VideoSource",
    "ReplaySource",
    "RawArchiveSource",
    "LiveSource",
    "open_source",
    "FILE_SUFFIXES",
]

FILE_SUFFIXES = (".tif", ".tiff", ".png", ".npy", ".zdc")
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")


@dataclass(frozen=True)
class Frame:
    """One image with metadata.

    Attributes
    ----------
    image : ndarray (H, W)
        Read-only, original dtype.
    index : int
        Increasing within the source.
    time_utc : str or None
    meta : mapping
        ``source``, ``capture_id``, ``pixel_pitch_m``, ``exposure_us``,
        ``camera_time_s``, stage position, … (whatever the source knows).
    monotonic_s : float
        Arrival time (``time.monotonic()``); used by the live view's stale rule.
    """

    image: np.ndarray
    index: int
    time_utc: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)
    monotonic_s: float = field(default_factory=time.monotonic)

    @property
    def exposure_us(self) -> float | None:
        """Exposure time from the metadata, if known."""
        value = self.meta.get("exposure_us")
        return None if value is None else float(value)


def _frame(image: np.ndarray, index: int, **meta: Any) -> Frame:
    array = np.array(image, copy=True)
    if array.ndim == 3 and array.shape[-1] in (3, 4):  # colour file: use the luminance
        array = array[..., :3].mean(axis=-1).astype(np.float32)
    if array.ndim != 2:
        raise ValueError(f"a frame must be 2-D, got shape {array.shape}")
    array.setflags(write=False)
    time_utc = meta.pop("time_utc", None)
    return Frame(array, int(index), time_utc, meta)


@runtime_checkable
class ImageSource(Protocol):
    """What the GUI needs from a source."""

    #: "array" | "file" | "video" | "replay" | "raw_archive" | "live" | "remote"
    kind: str
    compute: str  #: "local" | "remote" | "none" (L14)

    def frames(
        self, *, start: int = 0, count: int | None = None
    ) -> Iterator[Frame]: ...

    def background(self) -> Sequence[Frame] | None: ...

    def describe(self) -> Mapping[str, Any]: ...

    def close(self) -> None: ...


class _StackSource:
    """Common code of sources that hold a finite stack in memory."""

    kind = "array"
    compute = "local"

    def __init__(
        self, stack: np.ndarray, background: np.ndarray | None, meta: Mapping[str, Any]
    ):
        stack = np.asarray(stack)
        if stack.ndim == 2:
            stack = stack[None]
        if stack.ndim != 3 or stack.shape[0] == 0:
            raise ValueError("expected an image or a non-empty stack (n, H, W)")
        self._stack = stack
        self._background = None if background is None else np.asarray(background)
        if self._background is not None and self._background.ndim == 2:
            self._background = self._background[None]
        self._meta = dict(meta)

    def __len__(self) -> int:
        return int(self._stack.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        """Image shape (H, W)."""
        return tuple(self._stack.shape[1:])

    def frames(self, *, start: int = 0, count: int | None = None) -> Iterator[Frame]:
        """Frames ``start`` … ``start + count - 1`` (all by default)."""
        stop = len(self) if count is None else min(len(self), start + count)
        for i in range(start, stop):
            yield _frame(self._stack[i], i, **self._meta, **self._frame_meta(i))

    def _frame_meta(self, i: int) -> dict:
        return {}

    def frame(self, i: int) -> Frame:
        """One frame."""
        return next(self.frames(start=i, count=1))

    def background(self) -> list[Frame] | None:
        """Background frames, if the source has them."""
        if self._background is None:
            return None
        return [
            _frame(img, i, **self._meta, role="background")
            for i, img in enumerate(self._background)
        ]

    def describe(self) -> dict:
        """Kind, size and source metadata for the title and the source dock."""
        return {
            "kind": self.kind,
            "frames": len(self),
            "shape": list(self.shape),
            "background_frames": (
                0 if self._background is None else len(self._background)
            ),
            **self._meta,
        }

    def close(self) -> None:
        """Nothing to release."""


class ArraySource(_StackSource):
    """Frames from arrays in memory.

    Parameters
    ----------
    frames : ndarray (H, W) or (n, H, W)
    background : ndarray, optional
    **meta
        Stored in every frame's metadata (e.g. ``pixel_pitch_m``).
    """

    kind = "array"

    def __init__(
        self, frames: np.ndarray, background: np.ndarray | None = None, **meta: Any
    ):
        super().__init__(
            frames, background, {"source": meta.pop("source", "array"), **meta}
        )


def _read_image_file(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".zdc":
        from ..utils import get_hologram

        return np.asarray(get_hologram(str(path)))
    import cv2

    if suffix in (".tif", ".tiff"):
        ok, pages = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
        if ok and pages:
            pages = [_grey(page) for page in pages]
            return np.stack(pages) if len(pages) > 1 else pages[0]
    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise OSError(f"could not read {path} (missing file or unsupported format)")
    return _grey(data)


def _grey(page: np.ndarray) -> np.ndarray:
    """One image page as a 2-D grey image.

    A colour page (H, W, 3 or 4) would otherwise be taken for a stack of H frames of
    W x 3. The conversion is the one of the offline ``io.loader.DataLoader``
    (``cv2.COLOR_BGR2GRAY`` / ``COLOR_BGRA2GRAY``), so GUI and library see the same
    hologram.
    """
    if page.ndim == 3 and page.shape[-1] in (3, 4):
        import cv2

        code = cv2.COLOR_BGRA2GRAY if page.shape[-1] == 4 else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(page, code)
    return page


class FileSource(_StackSource):
    """Hologram (stack) from a file, optionally with a background file.

    Parameters
    ----------
    path : path-like
        ``.tif`` / ``.tiff`` / ``.png`` / ``.npy`` / ``.zdc``.
    background_path : path-like, optional
    **meta
        Extra metadata (e.g. ``pixel_pitch_m`` from the parameter set).
    """

    kind = "file"

    def __init__(
        self, path: str | Path, background_path: str | Path | None = None, **meta: Any
    ):
        self.path = Path(path)
        if self.path.suffix.lower() not in FILE_SUFFIXES:
            raise ValueError(
                f"unsupported file type {self.path.suffix!r}; use one of "
                f"{', '.join(FILE_SUFFIXES)}"
            )
        self.background_path = (
            None if background_path is None else Path(background_path)
        )
        stack = _read_image_file(self.path)
        background = (
            None
            if self.background_path is None
            else _read_image_file(self.background_path)
        )
        super().__init__(stack, background, {"source": str(self.path), **meta})


class RawArchiveSource(_StackSource):
    """Frames of one DHMConnect raw-archive file (``read_raw_archive``, needs
    ``h5py``)."""

    kind = "raw_archive"

    def __init__(
        self, path: str | Path, *, verify_sha256: str | None = None, **meta: Any
    ):
        from ..io.experiment import read_raw_archive

        self.path = Path(path)
        raw = read_raw_archive(self.path, verify_sha256=verify_sha256)
        frames = getattr(raw, "frames", raw)
        self._records = list(getattr(raw, "records", []) or [])
        super().__init__(np.asarray(frames), None, {"source": str(self.path), **meta})

    def _frame_meta(self, i: int) -> dict:
        return {"record": self._records[i]} if i < len(self._records) else {}


class ReplaySource(_StackSource):
    """One DHM capture of an ``experiment.h5`` (frames in the file or in the raw
    archive).

    Parameters
    ----------
    path : path-like
        Experiment file or folder.
    capture_id : str
    background_capture_id : str, optional
        A capture whose frames are the background.
    raw_root : path-like, optional
        Local copy of the DHMConnect raw archive for captures whose frames stayed on the
        DHM-PC.
    """

    kind = "replay"

    def __init__(
        self,
        path: str | Path,
        capture_id: str,
        *,
        background_capture_id: str | None = None,
        raw_root: str | Path | None = None,
        **meta: Any,
    ):
        from ..io.experiment import capture_frames, read_capture

        self.path = Path(path)
        self.capture_id = capture_id
        frames, info = capture_frames(self.path, capture_id, raw_root=raw_root)
        capture = read_capture(self.path, capture_id, holograms=False)
        background = None
        if background_capture_id is not None:
            background, _ = capture_frames(
                self.path, background_capture_id, raw_root=raw_root
            )
        self._info = list(info)
        super().__init__(
            np.asarray(frames),
            background,
            {
                "source": str(self.path),
                "capture_id": capture_id,
                "structure": capture.structure,
                "phase": capture.phase,
                "layer_id": capture.layer_id,
                "actual_um": capture.actual_um,
                "config_hash": capture.job.get("config_hash"),
                "parameter_set_id": capture.job.get("parameter_set_id"),
                **meta,
            },
        )

    def _frame_meta(self, i: int) -> dict:
        info = self._info[i] if i < len(self._info) else {}
        return {"camera_time_s": info.get("camera_time_s")}


class VideoSource:
    """Grey-value frames of a video file (OpenCV), read on demand.

    Parameters
    ----------
    path : path-like
    **meta
    """

    kind = "video"
    compute = "local"

    def __init__(self, path: str | Path, **meta: Any):
        import cv2

        self.path = Path(path)
        self._cv2 = cv2
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            raise OSError(f"could not open the video {self.path}")
        self._count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._fps = float(capture.get(cv2.CAP_PROP_FPS)) or None
        capture.release()
        self._meta = {"source": str(self.path), **meta}

    def __len__(self) -> int:
        return self._count

    def frames(self, *, start: int = 0, count: int | None = None) -> Iterator[Frame]:
        """Frames from ``start``; grey values (colour frames are converted)."""
        cv2 = self._cv2
        capture = cv2.VideoCapture(str(self.path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            for i in itertools.count(start):
                if count is not None and i >= start + count:
                    return
                ok, image = capture.read()
                if not ok:
                    return
                if image.ndim == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                time_s = i / self._fps if self._fps else None
                yield _frame(image, i, **self._meta, video_time_s=time_s)
        finally:
            capture.release()

    def background(self) -> None:
        """Videos carry no background."""
        return None

    def describe(self) -> dict:
        """Kind, frame count and rate."""
        return {
            "kind": self.kind,
            "frames": self._count,
            "fps": self._fps,
            **self._meta,
        }

    def close(self) -> None:
        """Nothing to release (the capture is opened per read)."""


class LiveSource:
    """Holograms from the DHMConnect live socket (observer; extra ``[live]``).

    Parameters
    ----------
    client : dhmconnect.client.DhmServiceClient
        A connected client (observer role is enough). The source only subscribes; it
        never sends ``live_start`` / ``live_stop`` (those belong to the DHM operation
        panel, nanofactorysystem T198, or to the service operator).
    buffer : str
        Buffer of the ``live_frame`` event that becomes the frame image
        (``"hologram"``); the other buffers (``"phase_rad"``, ``"intensity_rel"``
        computed by the service) are kept in ``frame.meta["products"]``.
    subscription : object, optional
        For tests: anything with ``get(timeout)`` returning messages (``payload``,
        ``buffers``).
    """

    kind = "live"
    compute = "remote"

    def __init__(
        self, client: Any = None, *, buffer: str = "hologram", subscription: Any = None
    ):
        if subscription is None:
            if client is None:
                raise ValueError("LiveSource needs a client or a subscription")
            subscription = client.subscribe_live()
        self._sub = subscription
        self.buffer = buffer
        self._latest: Frame | None = None
        self.received = 0

    def latest(self) -> Frame | None:
        """Drain the subscription and return the newest frame (or the last one seen)."""
        while True:
            message = self._sub.get(timeout=0)
            if message is None:
                return self._latest
            buffers = dict(getattr(message, "buffers", {}) or {})
            image = buffers.pop(self.buffer, None)
            if image is None:
                continue
            data = dict(getattr(message, "payload", {}) or {})
            index = int(data.get("live_frame_id", self.received))
            self.received += 1
            products = {k: np.array(v, copy=True) for k, v in buffers.items()}
            self._latest = _frame(
                image,
                index,
                source="live",
                time_utc=data.get("host_time_utc"),
                products=products,
                **{k: v for k, v in data.items() if k != "host_time_utc"},
            )

    def frames(self, *, start: int = 0, count: int | None = None) -> Iterator[Frame]:
        """New frames as they arrive (blocking iteration; ``count`` limits it)."""
        seen = 0
        last = None
        while count is None or seen < count:
            frame = self.latest()
            if frame is not None and frame.index != last:
                last = frame.index
                seen += 1
                yield frame
            else:
                time.sleep(0.01)

    def background(self) -> None:
        """The live socket carries no background frames."""
        return None

    def describe(self) -> dict:
        """Kind, buffer and counters."""
        return {
            "kind": self.kind,
            "buffer": self.buffer,
            "received": self.received,
            "dropped": getattr(self._sub, "dropped", 0),
        }

    def close(self) -> None:
        """Close the subscription."""
        close = getattr(self._sub, "close", None)
        if callable(close):
            close()


def open_source(path: str | Path, **kwargs: Any) -> ImageSource:
    """Open a file or video by its suffix (``experiment.h5`` needs
    :class:`ReplaySource`)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in FILE_SUFFIXES:
        return FileSource(path, **kwargs)
    if suffix in VIDEO_SUFFIXES:
        return VideoSource(path, **kwargs)
    if suffix == ".h5":
        raise ValueError(
            "an .h5 file needs a capture id: use ReplaySource(path, capture_id) or "
            "RawArchiveSource(path)"
        )
    raise ValueError(f"unsupported file type {suffix!r}")


def utc_now() -> str:
    """Current UTC time as ISO 8601 with ``Z``."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
