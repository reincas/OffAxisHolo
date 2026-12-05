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

## 2. A reconstruction in five steps

1. **File ▸ Open hologram…** — `.tif` (also multi-page), `.png`, `.npy`, `.zdc` or a video. With several frames the
   *Frame* box chooses the one shown.
2. **File ▸ Open background…** — background frames of the empty substrate (the reconstruction divides by the
   background field).
3. **Source ▸ Parameter set…** — camera, objective and reconstruction settings. A set without an order calibration is
   calibrated on the open frames (the *DC radius for the order search* excludes the zero order from the search). The
   file itself is never changed.
4. Check the **Sideband** dock: drag or resize the yellow circle on the spectrum, double-click a peak, or press
   **Auto-calibrate order**. The panel shows the integer order, a sub-pixel estimate (diagnosis only), the distance
   to the DC term and the largest radius without overlap; a red message explains a radius that does not fit.
5. Read phase and intensity. Cheap changes (sideband, z, display) recompute automatically after a short delay;
   while a computation runs only the newest request waits.

![Sideband editor](img/sideband_editor.png)

Save a calibration with **Save as new parameter-set version…**: the GUI writes a *new* file with the next `-vN` id and
a new `config_hash`; an existing parameter set is never overwritten.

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
