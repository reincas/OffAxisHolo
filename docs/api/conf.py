"""Sphinx configuration of the offaxisholo API reference (P13).

Build: ``python -m pip install sphinx`` then ``python -m sphinx -b html docs/api docs/api/_build/html``
(from the repository root; ``src/`` is put on the path, so an installation is not needed).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import offaxisholo  # noqa: E402

project = "offaxisholo"
author = "Institute of Photonics / PhoenixD"
release = offaxisholo.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",  # NumPy-style docstrings
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = True  # dataclass attributes once, not twice
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# optional heavy dependencies are mocked, so the reference builds without a GPU or Qt
autodoc_mock_imports = ["cupy", "cupyx", "PySide6", "pyqtgraph", "h5py", "dhmconnect"]

exclude_patterns = ["_build"]
html_theme = "alabaster"
