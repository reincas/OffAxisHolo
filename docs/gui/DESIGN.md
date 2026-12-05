# OffAxisHolo GUI — design (L0)

Status: approved 2026-12-05 (maintainer; decisions G1–G8 in §15, they win over the text where they differ)

Todo: L0. Follow-ups: L10 (`nfqt`), L1, L9, L7, L2, L3, L4, L5, L11–L15; MIRA MI-90 and nanofactorysystem T191 build
on this document. Inputs: decisions G3, O7–O9, GUI-E1–E11 (table "Decided" in `TODO.md`) and the review of the
colleague's GUI software (`Code/Output_Software/` files 21, 50, 60, 70, 80). The maintainer's GUI sketch is lost
(2026-12-05); the screens below follow the review blueprints instead.

## 1. Purpose and scope

A desktop program `offaxisholo-gui` (package `offaxisholo.gui`, extra `[gui]`, live mode extra `[live]`) to look at
off-axis holograms and their reconstruction: open or replay holograms, set and check the demodulation (sideband,
mask, crop), compensation, averaging and propagation, inspect phase, intensity and derived quantities, and export
results with their metadata. The same views can be embedded into the nanofactorysystem system GUI (T199), where they
only display and never compute (GUI-E2).

Not in scope:
- **No device control** (observer rule O9): no stage, no DHM laser, exposure, OPL or background acquisition. That is
  the DHM operation panel of the system GUI (nanofactorysystem T198) through DHMConnect.
- No registration, mosaics or target comparison (MIRA, `mira.gui`, MI-90).
- No physics of its own: every computation calls the `offaxisholo` core; the GUI holds no FFT, mask or unwrap code
  (colleague weakness W1 is not repeated).

## 2. Users and use cases

| # | User | Use case | Mode |
|---|---|---|---|
| U1 | maintainer, offline | open a hologram (+ background) file, set the sideband, look at phase / intensity, export | Offline |
| U2 | maintainer, offline | calibrate the demodulation for a new objective and save it into a parameter set (L11) | Offline |
| U3 | maintainer, offline | browse an `experiment.h5`: substrate → experiment → structure → capture, re-reconstruct a capture with other parameters (L4) | Replay |
| U4 | maintainer, offline | check noise / stability of a stack: averaging, stability map, point probes (L12) | Offline / Replay |
| U5 | maintainer, offline | line profiles and spectra (radial PSD, Zernike) of phase / height (L13) | all |
| U6 | operator at the DHM-PC or Work-PC | watch the live phase of the running DHM service (observer, L5) | Live |
| U7 | system GUI (embedded) | show DHM live and products inside the run view; computations go to the DHM service (L14, T199) | Embedded |

## 3. Target PCs

| PC | Started as | Computes where | Sources |
|---|---|---|---|
| Office PC / laptop | standalone | locally (CPU; GPU if CuPy) | files, replay |
| DHM-PC | standalone | locally (GPU) | files, replay, live (local service) |
| Work-PC | standalone | locally (decided 2026-12-02: a standalone GUI computes on the PC that starts it) | files, replay, live |
| Work-PC | embedded in the system GUI | **DHM service** (GUI-E2) | remote products, live |

## 4. Main window (version 0)

One main window: a central 2 × 2 grid of linked image views, docks around it. All docks can float (second monitor)
and the layout is stored in `QSettings`.

```
┌ OffAxisHolo · Source: replay experiment.h5 › S12/E3/rect1/capture 7 · Parameter set: Zeiss 63x v3 ───────┐
├ File  View  Source  Tools  Help ──────────────────────────────────────────────────────────────────────────┤
│┌Dock: Source─────┐┌──────── Central: 2×2 linked image views ─────────────────┐┌Dock: Parameters──────┐│
││○ File  ○ Replay ││ Hologram (µm axes)          │ Spectrum log|FFT|           ││Parameter set ▼ [Load]││
││○ Live (service) ││ + mask / ROI overlay        │ + order marker, DC radius,  ││▸ DHM                 ││
││[Open…] [Freeze] ││                             │   sideband circle (drag)    ││▸ Demodulation        ││
││Frames ▮▮▮ 16/16 ││─────────────────────────────┼─────────────────────────────││▸ Compensation        ││
││Background ✓ 64  ││ Phase [rad] / Height [µm]   │ Intensity rel. / Complex    ││▸ Averaging           ││
││ age 12 min      ││ + line profile ROI          │ + ROI statistics            ││▸ Propagation z ━●━ µm││
│└─────────────────┘└───────────────────────────────────────────────────────────┘│▸ Unwrapping          ││
│┌Dock: Analysis (tabs: Profile │ PSD │ Zernike │ Stability │ Probes │ Metrics)──┐│[Auto-calibrate order]││
││                                                                               ││[Recompute]           ││
│└───────────────────────────────────────────────────────────────────────────────┘└──────────────────────┘│
├ Status: reconstructed 16 frames · 38 ms · config_hash 3fa9… · compute: local GPU · dropped 0 · operator HR ┤
└ Dock: Log (collapsible) ───────────────────────────────────────────────────────────────────────────────┘
```

| Area | Content | Todo | Template (colleague) |
|---|---|---|---|
| Source dock | source choice (file, replay, live), open, freeze, frame count, background state and age | L9, L3, L4, L5 | Albameasure source switch Live / Freeze / File / Video |
| Hologram view | raw frame in µm, mask and ROI overlay | L2 | Albameasure `fourier_panel` |
| Spectrum view | log magnitude, order marker, DC radius, sideband circle (`CircleROI`, drag / resize, double click = auto-calibrate) | L2, L11 | `fourier_panel.SpectrumLabel` |
| Phase view | wrapped phase [rad] or height [µm] (only with a known refractive index, G7), line profile ROI | L2, L13 | ConfocalStudio `profile_line` |
| Intensity view | `intensity_rel` or complex display (hue = phase, brightness = amplitude) | L2 | Albameasure `complex_pixels` |
| Parameter dock | form generated from the config metadata (K26) grouped by config class; parameter-set selector | L3, L11 | Deggsign `FieldSpec`, Albameasure `ParameterSections` |
| Analysis dock | tabs: line profile, radial PSD with movable limits (P15), Zernike, stability map (K24), point probes (K25), frame metrics | L12, L13 | ConfocalStudio spectrum window, Albameasure `point_stability_panel` |
| Experiment browser | dock (replaces the source dock in replay mode): tree substrate → experiment → structure → capture from `offaxisholo.io.experiment` | L4 | Alba Studio project tab |
| Status bar | last computation, time, `config_hash`, compute location, dropped frames, service state (live), operator | L1, L5 | Albameasure status line |

The four central views share zoom and pan (`ImageView.link`). Each view can be undocked or shown full screen.

## 5. Architecture

### 5.1 Layers

```
offaxisholo.gui.app          QApplication, main window, menus (thin)
offaxisholo.gui.panels.*     one panel per file (≤ ~300 lines): views + controllers, no physics
offaxisholo.gui.models       state without Qt: current source, frames, parameter state, last result, selection
offaxisholo.gui.compute      ComputeBackend: LocalCompute (owns the ReconstructionSession) | RemoteCompute (DHMConnect)
offaxisholo.gui.sources      ImageSource adapters (file, replay, video, live); no Qt
nfqt                         domain-free blocks: ImageView, ParamForm, Job, LatestOnly, FramePump, LogDock, Session,
                             export_bundle (L10, GUI-E1)
offaxisholo (core)           realtime, io, analysis, config — unchanged by the GUI
```

Rules:
- `models`, `sources` and `compute` import no Qt; they are tested without a display (L7).
- `import offaxisholo` stays free of Qt (`test_import_hygiene.py` extended to `offaxisholo.gui` being optional).
- Panels only read models and send requests; they never call the core directly.

### 5.2 Threading

- **UI thread:** widgets only. No FFT, no file reading of more than a header.
- **One compute worker** (a `QThread`) owns the `ReconstructionSession` and the GPU (the session's docstring rule:
  exactly one thread per session). All local computations go through it.
- **`LatestOnly`** for interactive recomputation (sideband drag, z slider): while busy only the newest request is
  kept; the older one is dropped, never queued (B2).
- **`Job`** for long operations with progress and cancel (open a stack, averaging over N frames, focus sweep,
  export); the core's `progress` / `cancel` callbacks (K27) are passed through.
- **`FramePump`** polls a live subscription at most at 20 Hz and marks old frames "stale" (age > max(2 s, exposure +
  1 s)) (B3).

### 5.3 Image source (L9)

```python
@dataclass(frozen=True)
class Frame:
    image: np.ndarray            # read-only (setflags(write=False)), original bit depth
    index: int
    time_utc: str | None
    meta: Mapping[str, Any]      # pixel_pitch_m, exposure_us, capture_id, stage position, …

class ImageSource(Protocol):
    kind: str                    # "file" | "replay" | "video" | "live" | "remote"
    compute: str                 # "local" | "remote" | "none" (L14)
    def frames(self, *, start: int = 0, count: int | None = None) -> Iterator[Frame]: ...
    def background(self) -> Sequence[Frame] | None: ...
    def describe(self) -> Mapping[str, Any]: ...   # shown in the title / source dock
    def close(self) -> None: ...
```

Adapters: `FileSource` (tif, png, zdc; stacks), `ReplaySource` (`experiment.h5` captures and the DHMConnect raw
archive through `offaxisholo.io.experiment`), `VideoSource` (optional, template `fourier_video`), `LiveSource`
(`[live]`, `dhmconnect.client` live socket, observer role), `RemoteSource` (products and previews from the DHM
service, L14). The GUI never reads images any other way.

### 5.4 Compute location (GUI-E2, L14)

```python
class ComputeBackend(Protocol):
    def demod(self, frame_ref, config) -> DemodPreview: ...          # K23 / preview.demod
    def reconstruct(self, frames_ref, config) -> ReconstructionResult: ...
    def repropagate(self, result_ref, z_um: float) -> ReconstructionResult: ...
    def unwrap(self, result_ref, method: str) -> np.ndarray: ...
    def stability(self, frames_ref, config) -> np.ndarray: ...       # K24
    def probe_series(self, frames_ref, points_um) -> ProbeStats: ... # K25
```

`LocalCompute` calls `offaxisholo.realtime` (`demod_preview`, `ReconstructionSession`, `probe_series`, …) in the
compute worker. `RemoteCompute` sends the same requests as DHMConnect preview jobs (`DhmServiceClient.previews`:
`demod`, `repropagate`, `unwrap`, `stability`, `probe_series`, DL-B14 / DL-C4) and shows the returned (reduced)
images. A source declares which backends it supports; the embedded GUI on the Work-PC uses only `RemoteCompute`.

### 5.5 Parameters and parameter sets

- The parameter dock is generated from the field metadata of `DHMConfig`, `DemodConfig`, `CompensationConfig`,
  `AveragingConfig`, `PropagationConfig` (K26, `ui_meta.field_ui`) through `nfqt.ParamForm`; units in the labels
  (`z_m` is shown in µm with conversion in the form).
- A parameter set (K9, `config/parameter_set.py`) is loaded with `load_parameter_set` and mapped with
  `to_realtime_config`; the window title shows its id and version.
- Edits are a local working copy. "Save as parameter set…" writes a **new** file / version with a new hash; an
  existing parameter set is never overwritten silently (G3).
- "Auto-calibrate order" calls `realtime.calibration.calibrate_order`; the subpixel position is shown as diagnosis
  only (GUI-E7, P20).

### 5.6 Results, metadata and export

- Every displayed result carries `config_hash`, parameter-set id, source ids, versions and `method` / `limitations`
  (colleague practice C1).
- Export through `nfqt.export_bundle`: new folder `<KIND>_<YYYYmmdd_HHMMSS>_<uuid8>/` with `.npy` (no pickle),
  `meta.json` and PNG / SVG figures rendered with Agg; never overwrites (C8, L3).
- Session (`nfqt.session`): window layout in `QSettings`; domain state (last files, parameter working copy) in an
  atomic `session.json`; a session never reconnects to a service on its own (B7).

## 6. Embedding into the system GUI (T199)

Each panel is a widget with a constructor `(model, compute: ComputeBackend)`. The system GUI creates the hologram,
phase and intensity views and the analysis tabs with a `RemoteSource` and `RemoteCompute`; menus, the source dock
and the experiment browser of the standalone program are not embedded. The panels have no global state (no
singletons), so several instances can live in one process.

## 7. Templates from the colleague (GUI-E10)

| Template | Target | Computation from | Change |
|---|---|---|---|
| Albameasure `fourier_panel` (2 × 2 camera / log spectrum / crop / reconstruction, drag sideband, feather) | central views + demodulation editor (L2, L11) | `demod_preview` (K23), `calibrate_order` | result → `RealtimeConfig`; no FFT in the GUI |
| `FourierAverage` (consistency, stability) | averaging / stability tab (L12) | `accumulators`, stability map (K24) | consistency check lives in the DHM service (DL-B15), not in the panel |
| `point_stability_panel` | probes tab (L12) | `realtime.probes` (K25, circular statistics) | — |
| `fourier_video` | `VideoSource` (L9) | — | adapter, no Qt Multimedia in the core |
| ConfocalStudio profile / PSD views | profile and PSD tabs (L13) | `analysis.spectral.radial_psd`, `analysis.wavefront` | movable limits that cannot cross |
| `session.py`, `export_*`, workers | `nfqt` (L10) | — | B1–B8 of the blueprint |

Every adapted section carries "Adapted from <project>/<module>.<function> (colleague, used with permission)" in its
docstring and commit body; never a 1:1 copy (rules: `Output_Software/70_Programmierung_Design.md` §3).

## 8. Legacy PyQt5 GUI (`DHM_User_Interface`)

The legacy repository (`Reconstruction/front_end.py`, `panels.py`; `DHM_GUI/` with stage control; wish list in its
`todo.txt`) is not on this PC (searched 2026-12-05). Its capture and stage part is out of scope anyway (O9). For the
reconstruction part this design covers the same functions through the colleague's templates. Whether its `todo.txt`
holds wishes not covered here is open point G6.

## 9. napari

Evaluated for the offline part: napari is strong for many layers (phase, height, masks, mosaics), but the tasks here
need task-specific controls (drag the sideband, z slider, live) and a small dependency set for the DHM-PC and an EXE.
Decision proposal: **pyqtgraph only**; napari is not a dependency. An optional "Open in napari" export (if napari is
installed) can follow later; layered mosaics belong to MIRA (G5).

## 10. Text, delivery, tests

- English UI, every visible string through `tr()` (GUI-E9).
- uv environment with extras `[gui]` (PySide6, pyqtgraph; done in B3) and `[live]` (`dhmconnect` client); entry point
  `offaxisholo-gui`. EXE only for the offline viewer without live mode (L15, GUI-E8).
- Tests (L7): models, sources and compute without Qt; panels with `pytest-qt` offscreen (skipped without PySide6);
  synthetic holograms from `tests/realtime/synthetic_dhm.py`; checks on metadata and model state, no pixel snapshots.

## 11. `nfqt` blocks needed (scope of L10)

`jobs.Job`, `jobs.LatestOnly`, `live.FramePump`, `image.ImageView` (µm axes, LUT / histogram, colour bar with unit,
cursor readout, link, ROIs, line profile with band width), `forms.ParamForm` (reads `field(metadata=…)` — the same
keys in all three packages: `label`, `unit`, `min`, `max`, `step`, `decimals`, `help`, `section`, `advanced`,
`choices`), `docks` (float / full screen), `log.LogDock`, `session`, `export.export_bundle`, `plots.BoundedLines`.
Signatures: `Output_Software/50_Blaupause_Bausteine.md` B1–B8. `nfqt` imports none of the four repositories.

## 12. Order of version 0

L10 (`nfqt`) → L1 (skeleton) → L9 (sources: file, replay, live against the simulated service) → L2 (views) → L11
(demodulation editor) → L5 (live, G1) → L3 (offline analysis, export) → L13 (profiles, PSD) → L12 (stability,
probes) → L4 (browser) → L14 (remote) → L8, L15. Tests (L7) grow with each step.

## 13. Risks

| Risk | Measure |
|---|---|
| GPU session shared between threads | one compute worker owns it (§5.2) |
| UI blocked by large stacks | `Job` with progress / cancel; only headers read in the UI thread |
| Parameter set changed by accident | working copy; save only as a new version (§5.5) |
| Embedded GUI computes on the Work-PC | embedded panels get only `RemoteCompute` (§6); a test checks that no core computation is called |

## 14. What changes in the core

Nothing for this design. The core APIs it uses exist (K23, K24, K25, K26, K27, K12, P15, B3 extra). Still open and
needed later: K9 rest (presets, for L3 / L11), L14 adapter (DHMConnect side exists).

## 15. Decisions for the maintainer

| ID | Question | Proposal | Decision |
|---|---|---|---|
| G1 | Scope of version 0 | offline and replay first (U1–U5); live mode (L5) and embedding (L14) after | live mode belongs to version 0: developed and tested against the simulated DHM service (`dhmconnect.testing`); the real live source follows DL-H1 / DL-H2 |
| G2 | Window structure | one main window, central 2 × 2 linked views, floating docks (§4); no separate windows per task | as proposed |
| G3 | Saving a calibrated sideband / changed parameters | only "save as new parameter-set version" (new hash), never overwrite; the working copy lives in the session | as proposed |
| G4 | Default of the phase view | wrapped phase in rad; height in µm only when a refractive-index difference is given explicitly (no silent default, G7) | **unwrapped** phase in rad (multiples of 2π) by default; height in µm only with an explicit Δn |
| G5 | napari | not a dependency; optional "Open in napari" later | as proposed |
| G6 | Legacy `DHM_User_Interface` | not available on this PC; skip the review unless you name its location or wishes from its `todo.txt` | skipped for now; reviewed later when the maintainer revises the design |
| G7 | Recomputation | automatic for cheap steps (sideband drag, z slider: `LatestOnly`, ~150 ms debounce), explicit "Recompute" for averaging over N frames and stability maps | as proposed |
| G8 | Operator name | from the OS user by default, editable in the status bar, stored in exports | as proposed |
