"""
Lightweight imports: the package and the modules needed by the realtime kernel
must not load GUI, plotting, image IO or container libraries. Each check runs in
a fresh interpreter, because sys.modules of the test process is polluted.
"""

import subprocess
import sys
import textwrap

import pytest

HEAVY = ("tkinter", "matplotlib", "skimage", "cv2", "scidatacontainer")

LIGHT_MODULES = [
    "offaxisholo",
    "offaxisholo.backend",
    "offaxisholo.reconstruction",
    "offaxisholo.reconstruction.numericalPropagation",
    "offaxisholo.reconstruction.phaseUnwrapping",
    "offaxisholo.realtime",
    "offaxisholo.realtime.config",
    "offaxisholo.realtime.core",
    "offaxisholo.realtime.accumulators",
    "offaxisholo.realtime.calibration",
    "offaxisholo.realtime.unwrapping",
    "offaxisholo.realtime.result",
    "offaxisholo.realtime.timing",
    "offaxisholo.realtime.metrics",
    "offaxisholo.realtime.selection",
    "offaxisholo.realtime.api",
    "offaxisholo.realtime.background",
    "offaxisholo.realtime.probes",
    "offaxisholo.analysis",
    "offaxisholo.io.background",
    "offaxisholo.io.experiment",
]


def _loaded_heavy_modules(statement):
    code = textwrap.dedent(
        f"""
        import sys
        {statement}
        heavy = {HEAVY!r}
        print(",".join(m for m in heavy if m in sys.modules))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return [m for m in out.stdout.strip().split(",") if m]


@pytest.mark.parametrize("module", LIGHT_MODULES)
def test_light_import(module):
    assert _loaded_heavy_modules(f"import {module}") == []


def test_pipeline_import_without_tkinter():
    """tkinter is only needed for the interactive background dialogs."""
    loaded = _loaded_heavy_modules(
        "import offaxisholo.pipeline.reconstruction_pipeline"
    )
    assert "tkinter" not in loaded


def test_public_api_still_available():
    """The lazy imports must keep the old public API working."""
    statement = (
        "from offaxisholo import DataLoader, Hologram, HologramProcessor, "
        "ReconstructionPipeline; "
        "from offaxisholo.reconstruction import ReferenceHologram; "
        "import offaxisholo; assert set(offaxisholo.__all__) <= set(dir(offaxisholo))"
    )
    # heavy modules are expected here, the import itself must succeed
    _loaded_heavy_modules(statement)


def test_core_never_imports_the_gui():
    """Only offaxisholo.gui itself may import offaxisholo.gui, PySide6, pyqtgraph or nfqt (L1)."""
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "offaxisholo"
    gui_only = ("offaxisholo.gui", "PySide6", "pyqtgraph", "nfqt", "PyQt5", "PyQt6")
    for path in src.rglob("*.py"):
        if "gui" in path.relative_to(src).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = path.relative_to(src).parent.parts
                    base = ["offaxisholo", *parts[: len(parts) - (node.level - 1)]]
                    names = [".".join(base + ([node.module] if node.module else []))]
                elif node.module:
                    names = [node.module]
            for name in names:
                assert not name.startswith(gui_only), f"{path.relative_to(src)} imports {name}"


def test_gui_package_import_is_light():
    """``import offaxisholo.gui`` loads no Qt until the GUI is started."""
    code = ("import sys, offaxisholo.gui; "
            "print(any(m.startswith(('PySide6', 'pyqtgraph', 'nfqt')) for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
