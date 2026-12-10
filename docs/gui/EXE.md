# Optional EXE of the offline viewer (L15, GUI-E8)

Status: **built 2026-12-06** on the development PC (smoke test passed, see below); the test protocol on a PC
without Python is still open. The standard delivery stays the uv environment (GUI-E8); the EXE is only for PCs
without Python and only for the hardware-free offline viewer (no live mode, no remote computation).

## Build

Run from the folder that holds the repositories (`Code/`); the build environment and the output stay outside the
repository:

```bash
py -3.14 -m venv _exe_build/venv-offaxisholo
_exe_build/venv-offaxisholo/Scripts/python -m pip install ./nfqt "./OffAxisHolo[gui,io]" pyinstaller
_exe_build/venv-offaxisholo/Scripts/pyinstaller --noconfirm --windowed --name offaxisholo-viewer \
    --distpath _exe_build/dist --workpath _exe_build/work --specpath _exe_build/spec \
    --collect-submodules offaxisholo.gui --collect-data offaxisholo \
    --exclude-module dhmconnect --exclude-module zmq --exclude-module cupy \
    OffAxisHolo/tools/exe/offaxisholo_viewer.py
```

- The entry is `tools/exe/offaxisholo_viewer.py` (absolute import). `src/offaxisholo/gui/__main__.py` cannot be the
  entry: it imports relatively (`from . import main`), which fails in a frozen script.
- pip needs Windows paths (`C:/…`), not Git-Bash paths (`/c/…`), for local packages with extras.
- `--exclude-module dhmconnect zmq` keeps the live mode out; the source panel then says "Live mode needs the extra
  [live]".
- `--collect-data offaxisholo` brings the presets (`config/DHM_preset/*.json`).
- Harmless build warnings: `pyqtgraph.opengl` (no PyOpenGL, 3-D views are not used) and the hidden import
  `scipy.special._cdflib`.

## Build of 2026-12-06

| Item | Value |
|---|---|
| PC / OS | development PC, Windows 11 Home 10.0.26300 |
| Python / PyInstaller | 3.14.10 / 6.22.3 |
| PySide6 / NumPy / SciPy | 6.12.1 / 2.5.5 / 1.18.1 |
| Output | `Code/_exe_build/dist/offaxisholo-viewer/` (412 MB), archive `offaxisholo-viewer.zip` (177 MB) |
| SHA-256 of `offaxisholo-viewer.zip` | `e368d4efe55807ad77b082555e7d5a87cb03d477a7087bfc10c59611af4af7c1` |
| SHA-256 of `offaxisholo-viewer.exe` (launcher only) | `317908ce86d2d4c60e7d6ec104e44c2e35c01ba3708f568895a44aaddea81fba` |
| Smoke test | started on the build PC, main window "OffAxisHolo" open after 25 s, no error dialog |

The archive is the deliverable (the launcher needs the `_internal` folder next to it); the folder is not versioned.

## Test protocol (to fill in on the target PC)

| # | Step | Expected | Result |
|---|---|---|---|
| 1 | Start `offaxisholo-viewer.exe` on a PC without Python | main window, log dock, operator = Windows account | |
| 2 | File ▸ Open hologram: a 16-bit tif stack | frames counted, *Frame* box enabled | |
| 3 | Open background…, DHM preset (or Load parameter set…) | four views filled, sideband circle on the order | |
| 4 | Drag the circle; change z | views update; z re-propagates | |
| 5 | Analysis ▸ Stability, Probes | map and series appear | |
| 6 | File ▸ Export reconstruction | new folder with `.npy` and `meta.json` (method, limitations, config_hash) | |
| 7 | File ▸ Open experiment file (copy of an `experiment.h5`) | tree, stored product, frames | |
| 8 | Source ▸ *Use simulated service* / Connect | refused with the [live] message (no live in the EXE) | |
| 9 | Close and restart | window layout and recent files restored, nothing opened automatically | |

Record date, PC, Windows version, EXE size and the results in `WORKLOG.md`.
