"""State of the OffAxisHolo GUI without Qt (L1, design ``docs/gui/DESIGN.md`` §5.1).

The models hold what the panels show and edit; they are plain Python objects, testable
without a display. The session file stores :meth:`AppState.to_json` (``nfqt.session``);
restoring it never opens a source or connects to a service on its own (design §5.6,
blueprint B7).
"""

from __future__ import annotations

import getpass
import os
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["SESSION_VERSION", "default_operator", "AppState"]

#: Version of the session file format of this GUI.
SESSION_VERSION = 1

_MAX_RECENT = 10


def default_operator() -> str:
    """The operator name by default: the Windows / OS account (decision G8), else
    ``"unknown"``."""
    for getter in (getpass.getuser, os.getlogin):
        try:
            name = getter()
        except Exception:  # noqa: BLE001 - no login information (services, containers)
            continue
        if name:
            return name
    return "unknown"


@dataclass
class AppState:
    """Domain state of the main window that survives a restart.

    Attributes
    ----------
    operator : str
        Shown in the status bar, stored in every export (G8).
    recent_files : list of str
        Most recent first, at most 10.
    last_source : dict
        Description of the last source (kind and path); only offered again, never
        reopened automatically.
    parameter_set_path : str
        Last parameter set file loaded (empty: none).
    preset : str
        Last DHM preset used (empty: none); chosen again on the next start, applied to
        the next opened hologram (L18).
    """

    operator: str = field(default_factory=default_operator)
    recent_files: list[str] = field(default_factory=list)
    last_source: dict[str, Any] = field(default_factory=dict)
    parameter_set_path: str = ""
    preset: str = ""

    def add_recent(self, path: str) -> None:
        """Put ``path`` first in the recent-file list (no duplicates, at most 10)."""
        path = str(path)
        self.recent_files = [path] + [p for p in self.recent_files if p != path]
        del self.recent_files[_MAX_RECENT:]

    def to_json(self) -> dict:
        """JSON-serialisable form for the session file."""
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "AppState":
        """Rebuild from :meth:`to_json`; unknown keys are ignored, missing ones get
        defaults."""
        known = {
            k: data[k]
            for k in (
                "operator",
                "recent_files",
                "last_source",
                "parameter_set_path",
                "preset",
            )
            if k in data
        }
        state = cls(**known)
        if not isinstance(state.recent_files, list):
            state.recent_files = []
        state.recent_files = [str(p) for p in state.recent_files][:_MAX_RECENT]
        if not state.operator:
            state.operator = default_operator()
        if not isinstance(state.preset, str):
            state.preset = ""
        return state
