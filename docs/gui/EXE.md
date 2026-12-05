# Optional EXE of the offline viewer (L15, GUI-E8)

Status: procedure documented 2026-12-05; **the build has not been run yet** (PyInstaller is not part of the
development environment). The standard delivery stays the uv environment (GUI-E8); the EXE is only for PCs without
Python and only for the hardware-free offline viewer (no live mode, no remote computation).

## Build

```bash
python -m venv .venv-exe && .venv-exe/Scripts/python -m pip install -e ../nfqt -e ".[gui,io]" pyinstaller
.venv-exe/Scripts/pyinstaller --noconfirm --windowed --name offaxisholo-viewer ^
    --collect-submodules offaxisholo.gui --collect-data offaxisholo ^
    --exclude-module dhmconnect --exclude-module zmq --exclude-module cupy ^
    src/offaxisholo/gui/__main__.py
```

- `--exclude-module dhmconnect zmq` keeps the live mode out; the source panel then says "Live mode needs the extra
  [live]".
- `--collect-data offaxisholo` brings the presets (`config/DHM_preset/*.json`).
- Expected size: several hundred MB (PySide6, SciPy, scikit-image, OpenCV).

## Test protocol (to fill in on the target PC)

| # | Step | Expected | Result |
|---|---|---|---|
| 1 | Start `offaxisholo-viewer.exe` on a PC without Python | main window, log dock, operator = Windows account | |
| 2 | File ▸ Open hologram: a 16-bit tif stack | frames counted, *Frame* box enabled | |
| 3 | File ▸ Open background, Source ▸ Parameter set | four views filled, sideband circle on the order | |
| 4 | Drag the circle; change z | views update; z re-propagates | |
| 5 | Analysis ▸ Stability, Probes | map and series appear | |
| 6 | File ▸ Export reconstruction | new folder with `.npy` and `meta.json` (method, limitations, config_hash) | |
| 7 | File ▸ Open experiment file (copy of an `experiment.h5`) | tree, stored product, frames | |
| 8 | Source ▸ *Use simulated service* / Connect | refused with the [live] message (no live in the EXE) | |
| 9 | Close and restart | window layout and recent files restored, nothing opened automatically | |

Record date, PC, Windows version, EXE size and the results in `WORKLOG.md`.
