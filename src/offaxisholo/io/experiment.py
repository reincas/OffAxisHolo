"""
Reader for nanofactorysystem experiment files and DHMConnect raw archives (K12).

Layouts:

* ``experiment.h5``: ``docs/design/EXPERIMENT_STORAGE.md`` §5.6 and §15 of
  NanoFactorySystem_automated (schema 1.x; DHM service results since 1.3).
  Captures live in ``/structures/<name>/captures/<id>``; ``/capture_index``
  maps a capture id to its group. A legacy DHM capture holds ``holograms``
  (n, H, W) and ``capture_times_s``; a service capture holds its ``ProductSet``
  as ``products`` (attribute ``header_json`` + one dataset per buffer), a
  ``frames`` table and a ``raw_ref_json`` that points into the raw archive.
  Groups (``/dhm_groups/<id>``) hold the stitched ``LayerProduct`` in
  ``product`` in the same layout.
* Raw archive file of DHMConnect: ``docs/RAW_ARCHIVE.md`` there (``frames``
  (n, H, W) in the original bit depth, ``frame_index``, ``camera_time_s``,
  ``frame_records_json``).

Only ``h5py`` is used (imported on first use), always with HDF5 file locking
off, so a file that the printing process keeps open can be read. Nothing here
writes a file. nanofactorysystem and dhmconnect are not imported.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

__all__ = [
    "ExperimentCapture",
    "RawFrames",
    "capture_frames",
    "iter_dhm_captures",
    "list_captures",
    "list_groups",
    "open_experiment",
    "read_capture",
    "read_layer_product",
    "read_products",
    "read_raw_archive",
    "resolve_raw_path",
]

RAW_FILE_TYPE = "dhmconnect.raw_capture"
EXPERIMENT_FILE_TYPE = "nanofactory.experiment"


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Reading experiment files needs h5py (pip install offaxisholo[io])."
        ) from exc
    return h5py


def _text(value):
    if isinstance(value, bytes | np.bytes_):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _attr(obj, name, default=None):
    return _text(obj.attrs[name]) if name in obj.attrs else default


def _json_attr(obj, name, default):
    value = _attr(obj, name)
    return default if value in (None, "") else json.loads(value)


def open_experiment(path):
    """Open ``experiment.h5`` read-only without HDF5 file locking.

    Parameters
    ----------
    path : str or Path
        The file or the experiment folder that contains it.

    Returns
    -------
    h5py.File
        Use it as a context manager.

    Raises
    ------
    ValueError
        If the file is not a nanofactorysystem experiment file of schema 1.x.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "experiment.h5"
    f = _h5py().File(path, "r", locking=False)
    if _attr(f, "file_type") != EXPERIMENT_FILE_TYPE or not str(
        _attr(f, "schema_version", "")
    ).startswith("1."):
        f.close()
        raise ValueError(f"{path} is not a nanofactorysystem experiment file (1.x).")
    return f


@dataclass
class ExperimentCapture:
    """One capture of an experiment file.

    Attributes
    ----------
    capture_id, structure, kind, phase : str
    layer_id, image_index : int
    actual_um : dict
        Axis positions (X, Y, Z, A, B) read after the move.
    device : dict
        Device parameters (legacy ``device_json``); empty for service captures.
    holograms : numpy.ndarray or None
        Raw holograms (n, H, W) when stored in the file.
    capture_times_s : numpy.ndarray or None
    job : dict
        Service attributes (§15.1) with the defaults of legacy captures:
        ``adapter``, ``job_id``, ``job_state``, ``error``, ``group_id``,
        ``config_hash``, ``parameter_set_id``, ``recipe``, ``context``,
        ``raw_ref``.
    frames : list of dict
        ``FrameRecord`` dicts rebuilt from the ``frames`` table (service).
    """

    capture_id: str
    structure: str
    kind: str
    phase: str
    layer_id: int
    image_index: int
    actual_um: dict
    device: dict
    holograms: np.ndarray | None
    capture_times_s: np.ndarray | None
    job: dict = field(default_factory=dict)
    frames: list = field(default_factory=list)


def _capture_group(f, capture_id):
    if "capture_index" not in f or capture_id not in f["capture_index"].attrs:
        raise KeyError(f"No capture {capture_id!r} in the experiment file.")
    return f[_text(f["capture_index"].attrs[capture_id])]


def _frames_from_table(table, acquisition):
    names = [n for n in table.dtype.names if n.startswith("metric_")]
    records = []
    for i, row in enumerate(table):
        record = {
            "index": int(row["index"]),
            "used": bool(row["used"]),
            "reject_reason": _text(row["reject_reason"]) or None,
            "metrics": {
                n[7:]: None if np.isnan(row[n]) else float(row[n]) for n in names
            },
        }
        if i < len(acquisition) and acquisition[i] is not None:
            record["acquisition"] = acquisition[i]
        records.append(record)
    return records


def list_captures(path, kind: str | None = "dhm") -> list[dict]:
    """Summaries of the captures of an experiment file.

    Parameters
    ----------
    path : str or Path
    kind : {"dhm", "camera", None}
        Only captures of this kind; None lists all.

    Returns
    -------
    list of dict
        ``capture_id``, ``structure``, ``kind``, ``phase``, ``layer_id``,
        ``image_index``, ``job_state``, ``has_holograms``, ``has_raw_ref``,
        ``has_products``.
    """
    with open_experiment(path) as f:
        if "capture_index" not in f:
            return []
        rows = []
        for capture_id in sorted(f["capture_index"].attrs):
            group = _capture_group(f, capture_id)
            capture_kind = _attr(group, "kind")
            if kind is not None and capture_kind != kind:
                continue
            rows.append(
                {
                    "capture_id": capture_id,
                    "structure": _attr(group, "structure"),
                    "kind": capture_kind,
                    "phase": _attr(group, "phase"),
                    "layer_id": int(_attr(group, "layer_id")),
                    "image_index": int(_attr(group, "image_index", 0)),
                    "job_state": _attr(
                        group, "job_state", "stored" if capture_kind == "dhm" else ""
                    ),
                    "has_holograms": "holograms" in group,
                    "has_raw_ref": bool(_json_attr(group, "raw_ref_json", {})),
                    "has_products": "products" in group and len(group["products"]) > 0,
                }
            )
        return rows


def read_capture(path, capture_id: str, *, holograms: bool = True) -> ExperimentCapture:
    """Read one capture with its holograms (if stored) and service attributes.

    Parameters
    ----------
    path : str or Path
    capture_id : str
    holograms : bool
        Load the hologram stack (False reads the metadata only).

    Returns
    -------
    ExperimentCapture
    """
    with open_experiment(path) as f:
        group = _capture_group(f, capture_id)
        kind = _attr(group, "kind")
        actual = np.asarray(_attr(group, "actual_um", [np.nan] * 5), dtype=float)
        job = {
            "adapter": _attr(group, "adapter", "legacy"),
            "job_id": _attr(group, "job_id", ""),
            "job_state": _attr(group, "job_state", "stored" if kind == "dhm" else ""),
            "error": _attr(group, "error", ""),
            "group_id": _attr(group, "group_id", ""),
            "config_hash": _attr(group, "config_hash", ""),
            "parameter_set_id": _attr(group, "parameter_set_id", ""),
            "recipe": _json_attr(group, "recipe_json", {}),
            "context": _json_attr(group, "context_json", {}),
            "raw_ref": _json_attr(group, "raw_ref_json", {}),
        }
        frames = []
        if "frames" in group:
            table = group["frames"]
            frames = _frames_from_table(
                table[()], _json_attr(table, "acquisition_json", [])
            )
        stack = group["holograms"][()] if holograms and "holograms" in group else None
        times = group["capture_times_s"][()] if "capture_times_s" in group else None
        return ExperimentCapture(
            capture_id=capture_id,
            structure=_attr(group, "structure"),
            kind=kind,
            phase=_attr(group, "phase"),
            layer_id=int(_attr(group, "layer_id")),
            image_index=int(_attr(group, "image_index", 0)),
            actual_um=dict(zip("XYZAB", (float(v) for v in actual), strict=False)),
            device=_json_attr(group, "device_json", {}),
            holograms=stack,
            capture_times_s=times,
            job=job,
            frames=frames,
        )


def _read_product(group):
    header = json.loads(_attr(group, "header_json"))
    descriptors = (
        header.get("buffers")
        or (header.get("reconstruction") or {}).get("buffers")
        or []
    )
    names = [d["name"] for d in descriptors] or list(group)
    return header, {n: group[n][()] for n in names if n in group}


def read_products(path, capture_id: str) -> tuple[dict | None, dict]:
    """Products of a capture.

    Returns
    -------
    header : dict or None
        The ``ProductSet`` header of a service capture, None for legacy products.
    buffers : dict
        Arrays by name (contract names for service products, e.g.
        ``phase_rad``; free names such as ``phase`` for legacy products).
    """
    with open_experiment(path) as f:
        products = _capture_group(f, capture_id).get("products")
        if products is None:
            return None, {}
        if "header_json" in products.attrs:
            return _read_product(products)
        return None, {name: products[name][()] for name in products}


def list_groups(path) -> list[dict]:
    """Groups under ``/dhm_groups``.

    Returns
    -------
    list of dict
        ``group_id``, ``kind``, ``structure``, ``layer_id``, ``members``.
    """
    with open_experiment(path) as f:
        if "dhm_groups" not in f:
            return []
        return [
            {
                "group_id": gid,
                "kind": _attr(g, "kind"),
                "structure": _attr(g, "structure"),
                "layer_id": int(_attr(g, "layer_id", -1)),
                "members": [_text(m) for m in g["members"][()]],
            }
            for gid, g in sorted(f["dhm_groups"].items())
        ]


def read_layer_product(path, group_id: str) -> tuple[dict, dict]:
    """``LayerProduct`` header and buffers of a group (``/dhm_groups/<id>/product``)."""
    with open_experiment(path) as f:
        return _read_product(f[f"dhm_groups/{group_id}/product"])


@dataclass
class RawFrames:
    """Content of one raw archive file of DHMConnect."""

    frames: np.ndarray
    frame_index: np.ndarray
    camera_time_s: np.ndarray
    records: list
    context: dict
    request: dict
    attrs: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_raw_archive(path, *, verify_sha256: str | None = None) -> RawFrames:
    """Read one raw archive file (``docs/RAW_ARCHIVE.md`` of DHMConnect).

    Parameters
    ----------
    path : str or Path
    verify_sha256 : str, optional
        Expected digest from ``raw_ref``; a mismatch raises ``ValueError``.

    Returns
    -------
    RawFrames
    """
    path = Path(path)
    if verify_sha256 is not None and _sha256(path) != verify_sha256:
        raise ValueError(f"SHA-256 of {path} does not match the raw reference.")
    with _h5py().File(path, "r", locking=False) as f:
        if _attr(f, "file_type") != RAW_FILE_TYPE:
            raise ValueError(f"{path} is not a DHMConnect raw archive file.")
        attrs = {k: _text(v) for k, v in f.attrs.items() if not k.endswith("_json")}
        return RawFrames(
            frames=f["frames"][()],
            frame_index=f["frame_index"][()],
            camera_time_s=f["camera_time_s"][()],
            records=_json_attr(f, "frame_records_json", []),
            context=_json_attr(f, "context_json", {}),
            request=_json_attr(f, "request_json", {}),
            attrs=attrs,
        )


def resolve_raw_path(raw_ref: dict, raw_root=None) -> Path:
    """Local path of the raw archive file named by a ``raw_ref``.

    Parameters
    ----------
    raw_ref : dict
        ``host``, ``path`` (on the DHM-PC), ``sha256``, ``n_frames``.
    raw_root : str or Path, optional
        Local copy or mount of the archive root. The part of ``raw_ref["path"]``
        from the experiment UUID folder on (``<uuid>/captures/<file>``) is
        appended to it. None uses the path as it is.

    Returns
    -------
    Path
    """
    remote = PurePosixPath(str(raw_ref["path"]).replace("\\", "/"))
    if raw_root is None:
        return Path(remote.as_posix())
    parts = remote.parts
    if len(parts) < 3 or parts[-2] != "captures":
        raise ValueError(f"raw_ref path {remote} does not follow the archive layout.")
    return Path(raw_root).joinpath(*parts[-3:])


def capture_frames(
    path, capture_id: str, *, raw_root=None, verify: bool = True
) -> tuple[np.ndarray, list[dict]]:
    """Raw frames of a DHM capture, from the experiment file or from the raw archive.

    Parameters
    ----------
    path : str or Path
        Experiment file or folder.
    capture_id : str
    raw_root : str or Path, optional
        Local archive root for captures whose frames stayed on the DHM-PC
        (see :func:`resolve_raw_path`).
    verify : bool
        Check the SHA-256 of an archive file against ``raw_ref``.

    Returns
    -------
    frames : numpy.ndarray
        (n, H, W) raw frames.
    frame_info : list of dict
        Per frame: ``index``, ``camera_time_s`` and, from an archive, the
        ``FrameRecord`` (``used``, ``reject_reason``, ``acquisition``).

    Raises
    ------
    LookupError
        If the capture holds no frames and has no raw reference.
    """
    capture = read_capture(path, capture_id)
    if capture.holograms is not None:
        times = capture.capture_times_s
        info = [
            {"index": i, "camera_time_s": None if times is None else float(times[i])}
            for i in range(len(capture.holograms))
        ]
        return capture.holograms, info
    raw_ref = capture.job.get("raw_ref") or {}
    if not raw_ref:
        raise LookupError(f"Capture {capture_id} holds no frames and no raw reference.")
    raw = read_raw_archive(
        resolve_raw_path(raw_ref, raw_root),
        verify_sha256=raw_ref.get("sha256") if verify else None,
    )
    info = []
    for k, index in enumerate(raw.frame_index):
        record = raw.records[k] if k < len(raw.records) else {}
        time = float(raw.camera_time_s[k])
        info.append(
            {
                **record,
                "index": int(index),
                "camera_time_s": None if np.isnan(time) else time,
            }
        )
    return raw.frames, info


def iter_dhm_captures(path, **kwargs) -> Iterator[tuple[str, np.ndarray, list[dict]]]:
    """Yield ``(capture_id, frames, frame_info)`` of every DHM capture with frames.

    Captures without frames and without a raw reference are skipped;
    ``kwargs`` go to :func:`capture_frames`.
    """
    for row in list_captures(path, kind="dhm"):
        if row["has_holograms"] or row["has_raw_ref"]:
            frames, info = capture_frames(path, row["capture_id"], **kwargs)
            yield row["capture_id"], frames, info
