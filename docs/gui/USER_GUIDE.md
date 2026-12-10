# OffAxisHolo GUI — user guide

The GUI shows off-axis holograms and their reconstruction: open or replay holograms, set the sideband, look at
phase, intensity, profiles, spectra, stability and probes, and export results with their metadata. It is an
**observer**: it never moves a stage, never switches the DHM laser and never changes exposure or OPL (that is the DHM
panel of the system GUI). Design: `docs/gui/DESIGN.md`.

![Main window](img/main_window.png)

Screenshots: `python tools/gui_screenshots.py` (synthetic holograms, rendered offscreen).

## 1. Install and start

```bash
python -m pip install -e "../nfqt"                 # shared Qt blocks (repository Code/nfqt)
python -m pip install -e ".[gui,io]"               # PySide6, pyqtgraph, h5py
python -m pip install -e "../DHMConnect[client]"   # only for live mode and remote computation
offaxisholo-gui                                    # or: python -m offaxisholo.gui
```

Options: `--compute local|remote|remote_only` (default `local`: the GUI computes on the PC that starts it),
`--host`, `--port` (DHM service for `remote`).

## 2. A reconstruction in three steps

1. **Open hologram…** (button in the *Source* dock or **File ▸ Open…**): `.tif` (also multi-page), `.png`, `.npy`,
   `.zdc` or a video. With several frames the *Frame* box chooses the one shown. A `.zdc` container whose objective
   magnification matches a preset selects that preset by itself.
2. **Open background…**: background frames of the empty substrate (the reconstruction divides by the background
   field).
3. **DHM preset** (top of the *Parameters* dock): *Zeiss 63x* or *Zeiss 20x*. The preset gives wavelength, pixel pitch,
   DC radius and the start value of z (63x: −2 µm); the first order is located automatically on every opened hologram,
   the mask gets the largest radius that does not touch the DC term, as in the offline library. The GUI remembers the
   preset for the next start, so after the first time only steps 1 and 2 remain.

The checklist at the top of the *Source* dock shows what is still missing (✓ / ✗ for hologram, background, preset or
parameter set, first order). As soon as everything is there, phase and intensity appear by themselves; changes of the
sideband, z or the display recompute automatically after a short delay (while a computation runs only the newest
request waits). **Reconstruct** computes again at once.

Instead of a preset, **Load parameter set…** loads a DHMConnect parameter set (camera, objective and reconstruction
settings). A set without an order calibration is calibrated on the open frames (the *DC radius for the order search*
excludes the zero order from the search); the file itself is never changed.

Check the **Sideband** dock when the order looks wrong: drag or resize the yellow circle on the spectrum, double-click a
peak, or press **Auto-calibrate order**. The panel shows the integer order, a sub-pixel estimate (diagnosis only), the
distance to the DC term and the largest radius without overlap; a red message explains a radius that does not fit.

![Sideband editor](img/sideband_editor.png)

Save a calibration with **Save as new parameter-set version…**: the GUI writes a *new* file with the next `-vN` id and
a new `config_hash`; an existing parameter set is never overwritten.
(Only for parameter sets; a preset is not stored as a parameter set.)

Every dock scrolls when it is smaller than its content, so the window fits any screen; dock sizes and positions are
kept for the next start.

## 3. Parameters and views

![Parameters](img/parameters.png)

- *Demodulation* and *Compensation* forms come from the configuration classes (units in the labels).
- *Regularisation eps_rel*: 0 means machine epsilon.
- *Propagation*: the z slider (−50 … +50 µm) re-propagates the cached compensated field — no new demodulation.
- *Phase view*: unwrapped phase in rad (default), wrapped phase, or height in µm. **Height needs Δn** (refractive
  index of the structure minus the medium); there is no default.
- Phase and intensity share zoom and pan. Every view has a histogram / LUT; right-click a view for pyqtgraph's
  export and range menu.
- The yellow rectangle on the phase view gives region statistics (circular for wrapped phase); the cyan line gives
  the profile below the views.

## 4. Analysis dock

| Tab | What it does |
|---|---|
| Profile | the cyan line sampled on phase / height or intensity, with band width |
| PSD | radial PSD of the phase / height view; three limits `f_min < f_c < f_max` that cannot cross |
| Stability | averages the stack and shows the stability map |⟨U⟩| / ⟨|U|⟩ (1 = stable, 0 = random) with a threshold overlay |
| Probes | tick *Click on the phase view to add probes*, then *Series over the stack* or *Append every new frame*; circular mean, std and drift per probe |

![Stability](img/analysis_stability.png)

Each tab has **Export…**.

## 5. Experiment files

**File ▸ Open experiment file…** opens a nanofactorysystem `experiment.h5` read-only in the *Experiment* dock: substrate
/ experiment → structure → capture with phase, layer and state (`P` product stored, `H` holograms in the file, `R` raw
reference). Selecting a capture shows its stored product and loads its frames (from the file or, with a raw-archive
copy, from the archive). Choose a *Background capture*, a frame count and a selection policy and press **Reconstruct
again**; **Batch export selected…** writes one bundle per capture.

## 6. Live mode

In the *Source* dock enter host and port of the DHM service and press **Connect**. The GUI is an observer: it shows the
live holograms and the phase / intensity the service computes, and a status line with service state, queue, dropped
frames, background age, frame rate and latency. The live mode itself is started on the DHM side (system GUI).

Without a reachable service, **Use simulated service** starts the simulated service of `dhmconnect.testing` in the GUI
process. A red line *SIMULATED DATA* stays visible until you disconnect.

## 7. Exports

Every export is a **new** folder `<KIND>_<date>_<time>_<id>/` with `.npy` arrays (no pickle), PNG/SVG figures where
available and `meta.json`. `meta.json` always states `method` (what was computed, with which settings) and
`limitations` (where the result is not valid, e.g. the limits of the unwrapping), plus `config_hash`, parameter-set id,
operator, source and software versions. The operator name is the Windows account by default; change it in the status
bar.

## 8. What it is not

- Not a device control: no stage, laser, exposure, OPL or background acquisition.
- Not a registration or stitching tool (MIRA GUI).
- Not a hidden calculator: every number comes from the `offaxisholo` core (or the DHM service), and every export says
  how it was made.
