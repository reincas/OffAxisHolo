"""OffAxisHolo GUI (group L; design ``docs/gui/DESIGN.md``, approved 2026-12-05).

Optional: needs the extra ``[gui]`` (PySide6, pyqtgraph) and the shared blocks ``nfqt``
(repository ``Code/nfqt``, install with ``pip install -e ../nfqt``). The core never
imports this package (``tests/test_import_hygiene.py``). Start with ``offaxisholo-gui``
or ``python -m offaxisholo.gui``.

Layers: ``models`` / ``sources`` / ``compute`` without Qt; ``app`` and ``panels`` with
Qt.
"""

__all__ = ["main"]


def main(argv=None) -> int:
    """Start the GUI (imports Qt only when called)."""
    from .app import main as _main

    return _main(argv)
