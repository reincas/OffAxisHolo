# TODO

<!--
Format rules (for humans and Claude):
- IDs are never reused. Groups: B/C/H carried over from docs/realtime/todo_realtime.txt,
  K product interface, L GUI, P package backlog (from src/offaxisholo/ToDos.txt).
  Follow-ups reference their origin: "(follow-up of K3)" or "(found during K3)".
- Phase: every open todo carries "[phase: <n>]" (see "Phase plan"). Backlog todos carry "[phase: B]".
- Priority: high | medium | low
- Size: S (hours) | M (about a day) | L (several days)
- Depends on: IDs or "–". IDs of the other repositories are allowed: T…/F… (NanoFactorySystem_automated),
  DL-… (DHMConnect), MI-… (MIRA); G… are the global decisions in docs/system/SOFTWARE_PLAN_OVERVIEW.md,
  O… the decisions of this repository (table below).
- Done when: one line or sub-bullets; every criterion must be verifiable.
- "Decision:" marks a question to the maintainer (working rule 3).
- Sort "Open" by phase, then by blockers/dependencies, then priority.
- "Done" is a staging area: the status review routine moves entries to ARCHIVE.md.
-->

## Phase plan

Target state: the realtime kernel delivers a complete `ReconstructionResult` (phase, intensity, optional
field, per-frame metrics and selection, quality numbers, timings, parameter set, versions) through two
entry points that the DHM service (DHMConnect) and the GUI use; it is validated on the GPU of the DHM-PC;
a GUI covers offline analysis, the experiment browser and live operation.

| Phase | Topic | Todos | Gate before the dependent todos start |
|---|---|---|---|
| 0 | Scope, repository hygiene, dependencies | K1, B5, B3, K21 | – |
| 1 | Product interface (no hardware) | K4, K16, K5, K2, K3, K6, K17, K7, K18 (done), K8, K19 | DHMConnect DL-A3 for the final schema (K16) |
| 2 | Replay, N-study, public API | K12, K13, K15 | – |
| 3 | Validation on the DHM-PC (hardware) | K14 | access to the DHM-PC |
| 4 | Physics parameters and parameter sets | K9, K10, K11, K20 | – (O1, O2, O5, O11, G4, G7 decided 2026-11-18) |
| 5 | Optimisation after profiling | C13 | K14 numbers exist |
| 6 | GUI (observer only, O8 / O9; GUI-E1–E11) | L0, L10, L1, L2, L3, L4, L5, L7, L8, L9, L11–L15; core support K23–K27 | L0 approved by the maintainer; L5 needs DHMConnect DL-C1, DL-B10; L14 needs DL-A12, DL-C4 |
| B | Package backlog (offline library) | P1–P17, P19–P24 | – |

Phase 6 can start in parallel to phases 2–5 once K6 exists. Target: Release V1.0 as defined by the
decision session of 2026-11-17/18 (master plan v0.4). Since G5-new this package runs inside the DHM
service on the DHM-PC (compute node) and offline / in the GUI on any PC; it reconstructs **one hologram
stack** and leaves registration, unwrapping across tiles, fusion, stitching and levelling to MIRA.

### Working rules for Claude Code (in addition to CLAUDE.md)
1. Pick the first open todo of the lowest unfinished phase whose dependencies are done. Take phase B
   todos only when nothing else is available or the maintainer names one. K14 and other `hardware`
   todos are done together with the maintainer on the DHM-PC.
2. Design todos (L0) end with a document in `docs/`. After writing it, move the todo to "Blocked" with
   "Blocked by: waiting for maintainer approval". Dependent work starts only when the document contains
   the line `Status: approved <date>` written by the maintainer.
3. If a todo leaves a decision open ("Decision:" or a reference to the table below), propose an answer
   and ask the maintainer before implementing the part that depends on it.
4. The offline library is the golden reference; `tests/test_offline_golden.py` and
   `tests/test_import_hygiene.py` must pass after every todo.
5. Network, protocol, camera, service and archive code belong to DHMConnect; registration, fusion,
   stitching and target comparison to MIRA. Add a todo there instead of building it here.
6. At the end of each phase run `python -m pytest` and append a WORKLOG.md entry
   "[Phase <n>] Phase summary" with the finished todos, open follow-ups and anything the maintainer has
   to check on the DHM-PC.

## Open decisions (maintainer)

All decisions O1–O11 and the global decisions that block todos here were taken in the decision session of
2026-11-17/18 (master plan v0.4 §6). Still deferred and relevant here:

| Point | When / by what | Blocks |
|---|---|---|
| Least squares or `temporal` as the default unwrapping method (O5) | after K11 and the test plan K11-T | default of K11 |
| Final default z per objective (G4) | focus study K10 | parameter-set default of K9 |
| Border band width discarded after propagation (G10 SA6) | study (depends on z, effective NA of the sideband filter) | default of `optical_margin_um` / border band in K9 |
| `single` precision as GPU default | K14 on the DHM-PC | K14 |

## Decided

| ID | Date | Result |
|---|---|---|
| G2 | 2026-11-16 | JSON Schema plus example messages in `dhmconnect/schemas/`, vendored here under `tests/contracts/`. |
| O3 | 2026-11-16 | Default frame selection `all` until the N-study K13; frame metrics on by default in the entry points (re-evaluate after K14). |
| O6 | 2026-11-16 | A background never expires; a configurable maximum age only warns (DHMConnect default 3600 s). |
| O1, O2 (G4) | 2026-11-18 | Separate parameters `propagation_index` and `n_surround`; z always given and stored with its `propagation_index`; `n_structure` from the material snapshot; in-situ only resin indices (surround = liquid resin, structure = cured in resin), developed: surround = air; z of an experiment from the corner-marker focus (nanofactorysystem T107, sweep K10), fallback per objective from the parameter set, provisional 63x **−2.6 µm at n = 1.0**; per-capture autofocus only reported in `quality`; sign: more optical path → positive phase, n_structure > n_surround → positive height, `phase_sign` (±1) in the parameter set, verified once against Sensofar / AFM. |
| O4 | 2026-11-18 | Superseded by G10 (SA7): "mask per objective" is dropped; a-priori mask per capture from `occupied_um` (K19). |
| O5 | 2026-11-18 | A single `ReconstructionResult` stays wrapped; unwrapping happens in the group step per tile (MIRA plug-in) with `fast2d`; methods `fast2d`, `least_squares`, `none`, `temporal`; quality data in the product; least squares only after K11; test plan K11-T. Printed structures are ≤ 15 µm high → in-situ with SZ2080 the phase stays ≤ ≈ 1.7 rad, no 2π ambiguity; `temporal` low priority. |
| O7 (G3) | 2026-11-18 | PySide6 + pyqtgraph; `offaxisholo.gui` with extra `[gui]`; napari evaluated in L0 as an option for the offline analysis GUI. |
| O8 | 2026-11-18 | Live view computed in the service (reduced hologram / phase / intensity, binning, rate limit, live socket 27185, below measurement jobs); local reconstruction only on the pre-release PC or for replay. The GUI runs on the Work-PC and the DHM-PC and takes **only images** as input (L9 "image source" adapters). |
| O9 | 2026-11-18 | No stage control and no DHM operation in this GUI: it is a pure observer. DHM + stage operation is part of the nanofactorysystem system GUI (F15). L6 is dropped. |
| O10 (G9) | 2026-11-18 | DHM-PC: Python 3.14 (Python install manager, `uv`), `cupy-cuda13x` (CuPy 14 has cp314 wheels); repositories `requires-python >= 3.12`, tests on 3.12 and 3.14 (K21). |
| O11 | 2026-11-18 | The modes "print" / "developed" are dropped. Explicit parameters (`n_structure`, `n_surround`, `propagation_index`) and named, saveable JSON configurations (`ParameterSet`) for camera, objective (pixel pitch in the object plane never from Koala) and reconstruction (default z, stored `OrderCalibration` of the first order, mask shape and size, crop, `eps`), loaded by DHMConnect `configure`. Removing `mode` from the offline API is a BREAKING CHANGE; the golden reference is kept by a parameter set with the old values (K9). P5 is obsolete. |
| G7 | 2026-11-18 | Material registry in nanofactorysystem = master; its versioned JSON export is the source of the material presets here (K9); no silent defaults (a missing index raises or warns with the source). One DHM wavelength 0.674994 µm. |
| G10 | 2026-11-18 | SA1 a-priori mask (default) from `occupied_um` + `pose_tolerance_um` (context) + `optical_margin_um` (parameter set), rasterised by a helper here (K19); SA3 no second pass; SA4 `reference_source` ladder; SA5 this package only aligns the frames of one measurement. |
| DL-A3 b | 2026-11-18 | `intensity` → `intensity_rel` = I_object / I_background (dimensionless, 1.0 = empty substrate), because compensation divides the fields (K16). |
| GUI-E1–E11 | 2026-12-02 | GUI decisions after the review of the colleague's GUI software (`Code/Output_Software/40_Offene_Entscheidungen.md`): shared Qt blocks in an own repository `nfqt` (E1 → L10); the nanofactorysystem system GUI may embed this GUI's views, but nothing is computed on the Work-PC: display operations that need computation go to the DHM service (E2 → L14, extends O8); UI metadata via `dataclasses.field(metadata=…)` (E4 → K26); subpixel carrier only as a study (E7 → P20); uv by default, EXE only for the offline viewer (E8 → L15); English UI with `tr()` (E9); the colleague allowed reuse of his code as template for version 0, never a 1:1 copy (E10); E11: a system-wide coordinate convention is only documented and checked (nanofactorysystem T183, F44); display axes are not taken into account for now and nothing fundamental is changed (maintainer, 2026-12-02). |
| K28 | 2026-12-05 | Only the new names are written (already so); the old JSON keys `z`, `wavelength`, `pixel_pitch` stay readable for old files; the Python aliases (`renamed_fields`, old keyword arguments) are removed after one release with the warning. **Superseded on 2026-12-06:** the Python aliases and the old JSON keys stay permanently; K28 closed without a release tag. |
| P22 | 2026-12-06 | Speckle fusion over several positions (reconstruct, remove piston, sub-pixel align, average complex fields) also in OffAxisHolo, where it is needed more than in MIRA (maintainer); exception to the scope rule for one structure on one pixel grid; stitching with stage positions stays in MIRA. |
| P20 | 2026-12-05 | Study wanted: synthetic part now, real part with K9 / real series; the default stays unchanged until a decision on the result. |

## Open

### Phase 0 — Scope, repository hygiene, dependencies

### Phase 1 — Product interface (no hardware)

### Phase 2 — Replay, N-study, public API

### Phase 3 — Validation on the DHM-PC (hardware)

- [ ] K14: GPU validation on the DHM-PC [phase: 3]
  - Priority: high
  - Size: S
  - Depends on: access to the DHM-PC (with the maintainer)
  - Done when:
    - `pytest tests/test_backend.py -v`, `pytest tests/realtime -m gpu`, `tests/benchmark_backend.py` and
      `tests/benchmark_realtime.py` (with and without `--metrics`) have run on the DHM-PC;
    - single against double precision is compared on real holograms (phase and height maps), and
      the maintainer decides from it whether `"single"` becomes the GPU default;
    - GPU, memory, CUDA version, driver, operating system, Python version (3.14, G9) and all numbers are
      recorded in `docs/realtime/benchmarks.md`; kernels stay short (the DHM-PC shows repeated GPU TDR
      events, LiveKernelEvent 141; checked together with DHMConnect DL-H1, TCC-mode test);
    - closes B6 (CUDA run of the existing tests) and H4 (validate single precision); gives the input
      for O10.

### Phase 4 — Physics parameters and parameter sets

- [ ] K22: Default z per objective from the focus study (follow-up of K10) [phase: 4]
  - Priority: medium
  - Size: S
  - Depends on: K10; 20x captures (object + background) from the lab; maintainer decision (G4)
  - Done when:
    - `tools/focus_study.py` has run on 20x and 63x captures, with the ROI rule fixed (whole field or the
      structure region; K10 showed differences of up to 1.5 µm between whole field and central half);
    - the maintainer has chosen the default z per objective; it is written into the parameter sets (K9),
      still marked `unverified` until checked against the corner-marker focus (nanofactorysystem T107).

### Phase 5 — Optimisation after profiling

- [ ] C13: Optimisations after profiling (carried over) [phase: 5]
  - Priority: low
  - Size: L
  - Depends on: K14
  - Done when:
    - only optimisations that the K14 profile justifies are implemented (fused kernels for window,
      shift, mask, piston and accumulation; CUDA graphs; streams to overlap upload, compute and download;
      pinned buffers; `rfft2`), each with before / after numbers in `docs/realtime/benchmarks.md` and
      parity tests unchanged.

### Phase 6 — GUI (package `offaxisholo.gui`, entry point `offaxisholo-gui`, extras `[gui]` and `[live]`)

Legacy to review, not to extend: repository `DHM_User_Interface` (PyQt5; `Reconstruction/` with
`front_end.py` and `panels.py` for offline reconstruction, `DHM_GUI/` for capture with stage control,
wish list in its `todo.txt`).

- [ ] L15: Optional EXE of the offline viewer (GUI-E8) [phase: 6]
  - Priority: low
  - Size: S
  - Depends on: L3
  - Done when: a PyInstaller build of the offline viewer (no live mode, no hardware) is documented with a test
    protocol (open a file, reconstruct, export) and the SHA-256 of the build; the uv environment stays the standard.
  - Status 2026-12-05: build procedure (PyInstaller, live and remote excluded) and test protocol in `docs/gui/EXE.md` (`bbbb5ef`); open: run the build and the protocol on a PC without Python (PyInstaller not installed here).
  - Status 2026-12-06 (maintainer: install PyInstaller and build): built with PyInstaller 6.22.3 / Python 3.14.10 in a build environment outside the repository (`Code/_exe_build/`), archive SHA-256 and smoke test (main window opens) in `docs/gui/EXE.md`; the documented entry was wrong (relative import of `gui/__main__.py`), now `tools/exe/offaxisholo_viewer.py`. Open: the test protocol on a PC without Python (maintainer).

### Phase B — Package backlog (offline library; from `src/offaxisholo/ToDos.txt`)

Each item keeps the offline behaviour unchanged unless the todo says otherwise; the golden test decides.

- [ ] P23: Speckle fusion on real data (protocol D of the golden base) (follow-up of P22) [phase: B]
  - Priority: medium | Size: M | Depends on: P22, golden base GP-01 protocol D (lab, `_system/DATENBEDARF_UND_GOLDEN_BASE_2026-12-06.md`)
  - Done when: `tools/speckle_fusion_study.py` reconstructs the 9 positions of protocol D, fuses them and reports the
    phase noise on the substrate against the number of positions (1, 3, 5, 9) and the registration residuals; result
    and recommended defaults (`upsample`, `border_px`, `fit_tilt`, `iterations`) in `docs/speckle_fusion_study.md`.

- [ ] P24: Hologram filters and hot-pixel map on real data (follow-up of P21) [phase: B]
  - Priority: low | Size: S | Depends on: P21, golden base (10 dark frames with the laser off and 10 flat frames
    per camera / objective, `_system/DATENBEDARF_UND_GOLDEN_BASE_2026-12-06.md`)
  - Done when: the hot-pixel map of the DHM camera is computed from the dark frames (count and positions stored with
    the camera parameter set); `gaussian` (sigma 0.5 / 1.0) and `median` (3) are compared with no filter on the
    GB-raw holograms (phase noise on the substrate, step heights of S1/S2); recommendation in the todo.

- [ ] P10: Further GPU vendors [phase: B]
  - Priority: low | Size: L | Depends on: K14
  - Done when: a PyTorch backend (AMD ROCm, Apple MPS; dispatch for pad, ndimage filters and DCT; MPS has
    no complex128) and optionally JAX are evaluated and, if worthwhile, implemented behind the backend
    interface.

- [ ] P11: GPU-capable exact unwrapping algorithms [phase: B]
  - Priority: low | Size: M | Depends on: O5
  - Done when: branch cut, graph cut or PUMA on the GPU are evaluated against "Fast 2D" with
    `tools/compare_unwrapping.py`; report in `docs/realtime/unwrapping_comparison.md`.

- [ ] P12: Batch processing on the GPU [phase: B]
  - Priority: low | Size: M | Depends on: K10
  - Done when: layer stacks and z-scans over many propagation distances run batched on the GPU with
    measured speed-up.

- [ ] P16: Compare compensation before propagation with propagating both fields (found during B5) [phase: B]
  - Priority: low | Size: M | Depends on: real data of a known reference structure at several z
  - Done when: `P_z{E_obj · conj(E_ref) / |E_ref|²}` (current order) and `P_z{E_obj} / P_z{E_ref}` are
    compared on a known reference structure (object and background at several z) with a tool in
    `tools/`; result appended to `docs/reconstruction_order.md`; the offline default stays unchanged.

- [ ] P17: Numerical aberration compensation (found during B5) [phase: B]
  - Priority: low | Size: M | Depends on: P15
  - Done when: a numerical parametric lens / Zernike fit for use without a background hologram
    (Colomb et al., J. Opt. Soc. Am. A 23, 3177 (2006)) is evaluated on synthetic and real data against
    background compensation; source: `docs/reconstruction_order.md` §6.
  - Status 2026-12-06: synthetic part done (`a5d13c2`, `1176ec5`): `compensation_mode="ZernikePolynomial"`
    (`reconstruction/numerical_compensation.py`), study in `docs/numerical_compensation_study.md`: with 15 modes the
    structure error equals the background compensation, background residual ≈ 0.04 rad, automatic structure
    exclusion works for compact structures. Open: real holograms (object + background of the same field; none on
    this PC) with `tools/numerical_compensation_study.py` extended to real pairs. Pipeline enabled 2026-12-06 (12d6132):
    `ReconstructionPipeline(compensation_method="ZernikePolynomial")` without background file. Real pairs: golden base
    protocol A / B (`_system/DATENBEDARF_UND_GOLDEN_BASE_2026-12-06.md`).

- [ ] P20: Study subpixel carrier and residual tilt (GUI-E7) [phase: B]
  - Decided 2026-12-05 (maintainer): Study wanted: synthetic part now, real part with K9 / real series; the default stays unchanged until a decision on the result.
  - Priority: low | Size: S | Depends on: K9
  - Done when: a tool in `tools/` compares the integer roll of the first order with a subpixel order estimate plus
    removal of the residual tilt (Deggsign's automatic sideband) on synthetic and real holograms, judged by the
    flatness of the background phase; the result is written to `docs/`; the default stays unchanged (a change needs a
    decision after the study).
  - Status 2026-12-05: synthetic part done (`2a98ce3`: `tools/subpixel_carrier_study.py`, `docs/realtime/subpixel_carrier_study.md`): with background compensation the residual tilt cancels, so the default stays; the sub-pixel parabola is biased. Open: real holograms with K9.

## Items of `docs/realtime/todo_realtime.txt` and where they went

| Old item | Status / new place |
|---|---|
| B0, B1, B2, B4 | done 2026-11-13 (see "Done") |
| B3 (partial) | B3 above |
| B5 (partial) | B5 above |
| B6 | part of K14 |
| C1–C12, C14 | done 2026-11-13 (see "Done") |
| C13 | C13 above |
| D1–D4 (camera) | DHMConnect DL-B1 (gateway incl. simulated and replay camera), DL-B2 (acquisition, ring buffer), DL-H2 (real driver) |
| E1 (protocol) | DHMConnect DL-A2, DL-A4 |
| E2 (state machine) | DHMConnect DL-B3 |
| E3 (GPU worker) | DHMConnect DL-B4 (uses K6) |
| E4 (network layer) | DHMConnect DL-B5 |
| E5 (live mode) | DHMConnect DL-B10 |
| E6 (archive) | DHMConnect DL-B7 |
| E7 (logging) | DHMConnect DL-B11 (service logs); P7 here (library logger) |
| E8 (service tests) | DHMConnect, part of every DL-B todo |
| F1, F2 (client, examples) | DHMConnect DL-C1, DL-C3 |
| F3 (integration with the control script) | NanoFactorySystem_automated T86 |
| F4 (reference measurement) | NanoFactorySystem_automated T87 (with K14) |
| G1, G3, G4 (autostart, runbook, long run) | DHMConnect DL-H4 |
| G2 (version in every result) | K15 here, DL-B11 in DHMConnect |
| G5 (bind address, firewall, authentication) | DHMConnect DL-H5 and decision D5 |
| G1.8 (unwrapping comparison) | first report done (`docs/realtime/unwrapping_comparison.md`); continues in O5, K11, P11 |
| H1, H3 | decision O1 (G4) |
| H2 | decision O2 (G4) |
| H4 | part of K14 |
| H5 | decision O5, K11 |
| H6 | decision O11, P5 |
| Q1 camera / SDK | known: Basler acA1920-155um, today reached through Koala; access decided in DHMConnect (DL-H1, D1) |
| Q2 GPU / CUDA | K14, O10 |
| Q3 N, n, frame rate, latency | DHMConnect DL-H3 (measurement) |
| Q4, Q5 plane, z, medium, sign | O1, O2 (G4) |
| Q6 unwrapping in the service | O5 |
| Q7 network, authentication, clients | DHMConnect D4, D5 |
| Q8 background lifetime | O6 |
| Q9 live stream for control | NanoFactorySystem_automated T72 (operating modes), O8 |

- [ ] L20: Flaky GUI test `test_run_job_one_per_area_progress_and_cancel` (found during L17) [phase: 6]
  - Priority: low
  - Size: S
  - Depends on: –
  - Done when: the test passes in 20 consecutive full runs of `tests/gui` (it failed once in four runs on 2026-12-07 and passes alone; probably a timing assumption about progress / cancel of the `nfqt` job).
- [ ] L21: GUI tests are skipped silently without pytest-qt (found during L16) [phase: 6]
  - Priority: medium
  - Size: S
  - Depends on: –
  - Done when: the install instructions for GUI development name `pytest-qt` (or an extra such as `[gui-test]` provides it) and the skip reason is visible in the pytest summary; the venv of the maintainer had no pytest-qt, so 33 of 51 GUI tests were never run (the dead buttons of L16 would also have needed a click test).
- [ ] L22: Maintainer check of the reworked GUI on the real screen [phase: 6]
  - Priority: high
  - Size: S
  - Depends on: L16–L19, nfqt Q5
  - Done when: the maintainer opened a hologram and background with a preset on the Work-PC screen, the window fits and the docks resize; remarks are added as new todos.

- [ ] L28: Minor findings of the GUI acceptance test of 2026-12-09 (found during L23–L27) [phase: 6]
  - Priority: low
  - Size: S
  - Depends on: –
  - Done when: (a) after a hologram of another size the spectrum view no longer shows the order circle and sideband values of the old configuration; (b) the log dock shows one line for a user file error (wrong format, missing file) and keeps the traceback in the log file only; (c) the extra `[live]` named in `docs/gui/DESIGN.md`, `docs/gui/EXE.md`, `gui/live.py` and `gui/sources.py` exists in `pyproject.toml` or the texts name the real install (DHMConnect with its extra `[client]`); (d) probe statistics are recomputed or cleared when a new hologram is shown. Each with a test.
- [ ] L29: Plain axes and readable docks at 1280×720 (found during the design review of 2026-12-09) [phase: 6]
  - Priority: low
  - Size: S
  - Depends on: nfqt Q5 and Q7 merged
  - Done when: (a) the profile plot (`gui/panels/views.py`) and the three plots in `gui/panels/analysis.py` call
    `nfqt.plots.plain_axes`; (b) at 1280×720 the Parameters and Sideband docks show their labels without truncation
    and without a horizontal scrollbar (shorter labels, tool tips for the long names, or two-row forms). Each with a
    test.

## In Progress
<!-- Claude Code moves a todo here when starting work. -->

- [~] K13: N-study [phase: 2]
  - Priority: medium
  - Size: S
  - Depends on: K2, K3, K12
  - Done when:
    - `tools/noise_vs_n.py` reports the noise in the reference region against the number of frames for
      subsets 1, 2, 4, … N and for each selection policy, from a replayed capture;
    - the evaluation on real data (captures with `keep_raw = all`) is recorded in WORKLOG.md and gives
      the input for O3. Partial result allowed while no such captures exist.
  - Note (2026-11-19, MIRA MI-31): report the noise with the shared definition `mira.noise.reference_noise`
    (optional import) so fusion, comparison and this study give the same number; `mira.noise.fit_noise_model`
    fits σ² = σt²/(Nf·Np) + σcoh²/Np (M4).
  - Status 2026-12-03: the tool part is done (`tools/noise_vs_n.py --experiment`: replay of one capture, subsets 1, 2, 4, … N, policies `all` / `robust` / `best_half` / `threshold`, reference noise of the kernel and optionally `mira.noise.reference_noise`; commits `8f314c1`, `00dda51`, `a58b859`). Open: the evaluation on real captures with `keep_raw = all` (none exist yet; `_system/LAB_PC_CHECKS.md` part C) and its record in WORKLOG.md as input for O3.

- [~] K9: Parameter sets and saveable configurations (O11) [phase: 4]
  - Priority: high
  - Size: L
  - Depends on: DHMConnect DL-A3 (schema home); nanofactorysystem T108 (material JSON export)
  - Done when:
    - a `ParameterSet` schema with named, saveable and loadable JSON configurations exists for camera
      (pixel pitch, ROI, bit depth, exposure as metadata), objective (magnification, NA, pixel pitch in
      the object plane — never from Koala) and reconstruction (default z with its `propagation_index`,
      `OrderCalibration` = stored position of the first order so that `locate_order` does not run for
      every capture, recalibration on request, freely definable mask shape and size, crop size, `eps`,
      unwrapping method, `optical_margin_um`), plus `phase_sign`, wavelength 0.674994 µm, `n_surround`;
      name, id and hash go into every result;
    - the modes "print" / "developed" are removed from the offline API (BREAKING CHANGE); the golden
      reference test passes with a parameter set that holds the old values;
    - material presets are generated from the registry JSON export of nanofactorysystem (G7); no silent
      default for any index (missing → error or warning naming the source);
    - the preset JSON inconsistencies (duplicate keys `xPixelSizeUm` / `pixelPitch`, `wavelengthUm` /
      `wavelength`, name `"Zeiss 63X"` against key `"Zeiss 63x"`) are cleaned without breaking the
      offline loader;
    - values that are not measured yet (63x pixel size, z) are marked `unverified`.
  - `ParameterSet` draft 0.1 and `parameter_set_hash` exist in DHMConnect `fc85f5c` (DL-A3); K9 finalises
    the schema there and must reproduce the hash of the vendored example.
  - Done (2026-12-02, `337ccad`, `67dfd12`): `offaxisholo.config.parameter_set`: load / save with a fresh `config_hash` (reproduces the vendored example and `dhmconnect.schemas.parameter_set_hash`), hash check on load, `to_realtime_config` (wavelength, object-plane pixel size, ROI, crop, circle mask, `eps_rel`, z with `propagation_index`, precision; stored order calibration `peak_px` [y, x] ↔ `(fx, fy)`), `order_calibration_entry`; ParameterSet 0.1 vendored in `tests/contracts/`.
  - Remaining: remove the modes "print" / "developed" from the offline API (BREAKING) with the golden test on a parameter set; preset JSON cleanup; material presets from the nanofactorysystem registry export (G7); `unverified` markers; mask shapes `ellipse` / `rectangle` in the realtime kernel; `dc_radius` is not in the contract (only needed to locate the order) — add it in DHMConnect if the service calibrates the order from a set; carry the set's `config_hash` into `ReconstructionResult` (today it holds the RealtimeConfig hash).

- [~] K10: z handling and focus sweep (G4) [phase: 4]
  - Priority: high
  - Size: M
  - Depends on: –
  - Done when:
    - z from the request (always with its `propagation_index`), a list of z values (one FFT, several
      transfer functions) and a z sweep with a sharpness metric of the reconstructed amplitude (default:
      minimum of std / mean) exist and are tested on synthetic defocused fields; used by
      nanofactorysystem T107 (focus from the corner markers);
    - per-capture autofocus can be computed behind a flag and is only reported in `quality`, never
      applied, until validated;
    - the focus study (real data, 20x / 63x) gives the final default z per objective; until then 63x
      uses −2.6 µm at n = 1.0 (recorded in the parameter set as `unverified`).
  - Done (2026-11-19, `c7ba13b`, `ca350ae`): z with its `propagation_index` per request (`ReconstructionSession.result(z, propagation_index=...)`), z lists with one FFT, `realtime.focus` (sweep with `amplitude_cv`, parabola-refined minimum, `at_edge`), `focus_sweep()` for stored fields (T107), autofocus behind `ReconstructionSession(autofocus=...)` reported only in `quality`; `tools/focus_study.py` on the 63x data: whole field print DOE1 −2.71, rect1 −2.01, stair1 −2.59, developed DOE1 −3.70, rect1 −2.79, stair1 −3.75 µm at n = 1.0; central-half ROI differs by up to 1.5 µm.
  - Remaining: the final default z per objective (no 20x data; maintainer decision) → K22.



## Blocked
<!-- Format: todo as above, plus the line "Blocked by: <reason or ID>". -->
- [ ] B3: Split the dependencies (carried over, partial) [phase: 0]
  - Priority: medium
  - Size: S
  - Depends on: K21, DL-C1, L1
  - Done when:
    - `pyproject.toml` has the extras `gpu`, `dev`, `gui` (PySide6, pyqtgraph; G3 decided) and `live`
      (`dhmconnect` client; after DL-C1); the default install stays as today (offline library works);
    - the minimum versions are installable on the DHM-PC Python (recorded in WORKLOG.md);
    - `[project.scripts]` entry `offaxisholo-gui` is added together with L1.
  - Already done: pytest configuration and markers (`04067ea`); `gpu` extra switched to `cupy-cuda13x`,
    `requires-python` ≥ 3.11 (`2c8abb5`); `gui` extra (PySide6 ≥ 6.10, pyqtgraph ≥ 0.13.7, resolves on Python 3.14,
    `6b5ecf4`, 2026-12-04). DHMConnect DL-C1 is done, but `dhmconnect` is not on PyPI: the `live` extra needs the
    install source of `dhmconnect` (tagged GitHub release, G9) before it can name it.
  - Blocked by: Python 3.14 is not yet installed on the DHM-PC (install check with DL-H1 / K14); the
    `live` extra waits for DHMConnect DL-C1, the script entry for L1. The `gui` extra may be added now.

## Done
- [x] L23: Single-page colour TIFF / PNG opened as many frames (found during the GUI acceptance test of 2026-12-09) — 2026-12-09 — a 1024 × 1024 RGB TIFF became 1024 frames of 1024 × 3; every page is now converted to grey like `io.loader.DataLoader` (BGR / BGRA → grey) — commits: `c239a03`.
- [x] L24: Failure message stayed after a successful reconstruction (found during the GUI acceptance test of 2026-12-09) — 2026-12-09 — the status line is cleared on the next shown result if it still shows the failure — commits: `dbf4f6f`.
- [x] L25: "Use simulated service" raised ModuleNotFoundError without dhmconnect (found during the GUI acceptance test of 2026-12-09) — 2026-12-09 — both live buttons explain the missing packages and how to install them — commits: `6c1dd6c`.
- [x] L26: IndexError on a hologram of another size than background or configuration (found during the GUI acceptance test of 2026-12-09) — 2026-12-09 — the readiness checklist and `problem()` name the size mismatch; nothing is computed until it is fixed — commits: `d36edfb`.
- [x] L27: Live view froze when frames came faster than the recompute delay (found during the GUI acceptance test of 2026-12-09) — 2026-12-09 — a live frame no longer restarts a running debounce timer (simulated service: 18 displays in 10 s instead of 0) — commits: `761e8da`.
- [x] L16: Connect the dead panel buttons (found during the maintainer's GUI test 2026-12-07) — 2026-12-07 — "Open hologram…", "Open background…", "Load parameter set…" and "Save as new parameter-set version…" were never connected (only the File menu worked; the tests called the methods directly); now wired to the same dialogs, with a test that clicks them — commits: `e6ef872`.
- [x] L17: Window fits the screen, docks resizable (found during the maintainer's GUI test 2026-12-07) — 2026-12-07 — the panels forced a minimum window size of 1622 × 1124 px on a 1920 × 1080 screen, so the analysis dock could not grow; all panel docks scroll (nfqt Q5 `add_dock(scroll=True)`), the minimum is now about 345 × 410 px, and nfqt keeps a restored window on the screen (85 % centred on the first start); the GUI package was formatted once with black / ruff (maintainer decision 2026-12-07) — commits: `3ced623`, `3916e02`; nfqt `c2cf201`.
- [x] L18: DHM presets in the GUI (found during the maintainer's GUI test 2026-12-07) — 2026-12-07 — "DHM preset" box (Zeiss 63x / 20x) as alternative to parameter sets: wavelength, pitch, DC radius and z from the preset, first order located on every opened hologram, mask / crop / propagation index as `HologramProcessor`; remembered in the session, detected from the magnification of a `.zdc`; Zeiss 63x `propagationDistance` set to −2 µm (maintainer decision 2026-12-07); checked on a real 63x capture (order (−263, 245), 1.2 s) — commits: `055a04d`, `7d79d43`, `61ab826`.
- [x] L19: Readiness checklist and Reconstruct button (found during the maintainer's GUI test 2026-12-07) — 2026-12-07 — the source dock shows ✓ / ✗ for hologram, background, preset or parameter set and first order, plus a Reconstruct button (automatic recomputation kept, maintainer 2026-12-07); problem texts name the real buttons — commits: `ae3d77b`, `61ab826`.
- [x] P21: First hologram filters for `offaxisholo.preprocessing` — 2026-12-06 — `median`, `gaussian`, `hot_pixel` (+ `hot_pixel_map` from dark / flat frames; detection on the hologram only with an explicit threshold, because fringes hide hot pixels) in `preprocessing/filters.py`, registered, NumPy and CuPy, selectable in `HologramProcessor.run(filter_applied=)` and `ReconstructionPipeline.run_reconstruction(list_filters=)`; default unchanged (golden test); limits measured on the synthetic hologram (median 3 × 3 needs a carrier period of several pixels) — commits: `d8f5bd2`, `7847ffc`. Evaluation on real holograms with the golden base (P24).
- [x] P22: Speckle fusion of several positions in OffAxisHolo — 2026-12-06 — maintainer: needed here more than in MIRA; `reconstruction/speckle_fusion.py` (`register_shift` two-stage sub-pixel registration, `fourier_shift`, `fuse_fields` with piston / optional tilt / reference mask / `min_count` / iterations, `fuse_processors`, `FusionResult.to_record`), NumPy and CuPy; synthetic tests (shift ≤ 0.03 px, camera-fixed speckle halved or better with 9 positions); USAGE.md §9 — commits: `82c38d3`, `e5da55f`. Evaluation on real data with protocol D of the golden base (P23).
- [x] K28: Remove the deprecated field names `z`, `wavelength`, `pixel_pitch` — 2026-12-06 — closed by decision: the maintainer keeps the Python aliases and the old JSON keys permanently; only the new names are written; no release tag needed.
- [x] P13: Extended documentation of the library — 2026-12-06 — `docs/library/USAGE.md` (offline library incl. `ReconstructionPipeline` = former docker; examples run in `tests/test_usage_examples.py`), Sphinx API reference `docs/api` (extra `docs`, built once with Sphinx 9.2; 62 docutils warnings from older docstrings remain, mainly `realtime/core.py`, `realtime/accumulators.py`, `hologram_class.py`) — commits: `965d818`, `cca677a`; found on the way: debug plot lost its size with a style (`1fca28e`).
- [x] P3: Refractive index out of the DHM preset — 2026-12-06 — the DHM presets hold no refractive index; material presets are generated from the nanofactorysystem registry export (`config/material_registry.py`, `tools/generate_material_presets.py`, SZ2080 regenerated, values unchanged); hand-written material presets and a `refractiveIndex` in DHM parameters load with a warning — commits: `f656a6f`, `9be1607`. (K9 keeps the rest: modes, `unverified` markers, ParameterSet.)
- [x] P2: Use the scidatacontainer `StructureContainer` in the library — 2026-12-06 — error found: creation never set an author in `meta.json` (scidatacontainer "Author name is missing!"), now `author=` / `email=` with a clear error; `dhm_params` returned legacy keys, now library keys with pixel pitch = sensor pixel / magnification (as `read_zdc`, B17; Koala fallback with warning, hard-coded 63x pitch removed); `ReconstructionPipeline` uses the container parameters over the presets unless a dictionary is given; no real StructureContainer files exist (nanofactorysystem now writes `HologramImage` containers, read by `read_zdc`) — commits: `b375b4d`, `2da13f2`.
- [x] P4: Clean up `HologramProcessor` — 2026-12-06 — `set_dhm_dict`, `set_material_dict`; the filter placeholder calls the new core module `offaxisholo.preprocessing` (registry, applied as step 0 to object and background hologram); golden results unchanged; decision 2026-12-06: hologram-quality methods in the core, no adapter to MIRA; the first filters follow in P21 — commits: `fd93571`, `99d56ef`.
- [x] P6: Rework plotting — 2026-12-06 — data export without matplotlib (`io/image_export.py`, `3f1f7ba`); maintainer 2026-12-06: combine the best of the OffAxisHolo and MIRA plotters, every setting per call, add debug plots → `offaxisholo.visualization` (`PlotStyle`, `plot_image`, `plot_image_with_profile`, `plot_height_map`, `plot_reconstruction_debug`), `DHMPlotter.plot_debug`, `plot_reconstruction(mode="debug")`; MIRA counterpart MI-100 — commits: `3d5fb66`, `715905f`.

- [x] P1: Data loader: array input and container comparison — 2026-12-06 — array input (`bf4c89a`); the container part, as clarified by the maintainer (the old docker script was a load function, an exact comparison is legacy): `io/zdc.py` `read_zdc()` returns the frames and the reconstruction metadata (shape, bit depth, wavelength, sensor pixel, magnification, sample pixel = sensor / magnification, never the Koala pixel size (B17), NA, location, capture times) — commits: `9ee8b29`, `7625e99`.
- [x] L8: User guide — 2026-12-05 — `docs/gui/USER_GUIDE.md` with four screenshots (`docs/gui/img/`) rendered offscreen from synthetic holograms by `tools/gui_screenshots.py`; nfqt fix found on the way (auto-range on new image geometry, nfqt `5384b2c`) — commits: `f4edcc2`.
- [x] L14: Remote computation for embedded use on the Work-PC (GUI-E2) — 2026-12-05 — sources declare `compute` (`local` / `remote` / `none`); `RemoteCompute` sends demodulation, z re-propagation, unwrapping, display spectrum and stability map to the DHM service (`client.previews`, newest request wins); `make_compute("remote_only")` makes every local computation raise; tested against `dhmconnect.testing.InProcessService(previews=True)`; `offaxisholo-gui --compute remote_only --host …`. Remote probe series need a service source (not sent fields) — commits: `981c5fb` `232cf6a` .
- [x] L4: Experiment browser — 2026-12-05 — `gui/panels/browser.py`: tree substrate / experiment → structure → capture (phase, layer) from K12, stored products shown, frames (file or raw archive) loaded with an optional background capture, captures reconstructed again with frame count and selection policy, batch export per capture — commits: `496f2f9` `6d95e13` .
- [x] L12: Averaging, stability-map and point-probe panels — 2026-12-05 — analysis dock tabs Stability (averaged stack next to the K24 stability map with threshold overlay) and Probes (points on the phase view, unwrapped series, circular mean / std / drift in a frame window, from the stack or appended live), exports through `export_bundle` — commits: `97e2c11` `5ea98ba` .
- [x] L13: Line profiles and spectrum analysis — 2026-12-05 — analysis dock tab Profile (line of the phase view on phase / height or intensity, band width) and PSD (radial PSD of P15, log-log, three limits that cannot cross), both exported with metadata — commits: see L12.
- [x] L7: GUI tests — 2026-12-05 — model, source, display and export tests run without Qt (`tests/gui/test_models.py`, `test_sources.py`, `test_display.py`); window, views, editor and workspace tests run offscreen with pytest-qt and are ignored without PySide6 / pyqtgraph / pytest-qt / nfqt (`tests/gui/conftest.py`); the live mode is tested against `dhmconnect.testing` (skipped without pyzmq) — commits: `4ecbf66`, `05351d7`, `e0b3fda`.
- [x] L5: Live mode — 2026-12-05 — `SourcePanel` connects to the DHM service as observer (host / port; status: state, queue, dropped frames, background age; frame rate and latency) through `LiveSource` + `nfqt.FramePump`; live hologram, spectrum and the service's phase / intensity are shown; without a service the simulated `dhmconnect.testing` service can be used and a red warning marks the data as simulated (G1) — commits: `d450d97`, `2f26330`, `e0b3fda`.
- [x] L3: Offline analysis — 2026-12-05 — files (tif / png / npy / zdc, videos) and backgrounds open from the source panel; `ParametersPanel` with parameter set (uncalibrated sets are calibrated on the open frames, never changed on disk), demodulation and compensation forms from the metadata, eps_rel, z slider re-propagating the cached compensated field, unwrapping method, phase / height view; `export_reconstruction` writes a new bundle with config_hash, method and limitations; assembled in `gui/workspace.py` — commits: `d450d97`, `53754e4`, `d23ab02`, `e0b3fda`.
- [x] L11: Demodulation calibration editor — 2026-12-05 — `gui/panels/demod.py`: drag / resize the filter circle, double click or auto-calibrate (`calibrate_order`); mask shape, radius, feather; integer order, sub-pixel peak as diagnosis (GUI-E7), distance to DC, largest radius without overlap; saves a new parameter-set version with the order calibration (G3, never overwrites); computation through K23 — commits: `cf37b41`, `05351d7`.
- [x] L2: Image views — 2026-12-05 — `gui/panels/views.py` (hologram, log spectrum with mask / order / circle, phase, intensity; phase and intensity linked; colour maps, colour bars with units, histograms; region statistics; line profile) on `gui/controller.py` (one `LatestOnly` compute worker, ~150 ms delay) and `gui/display.py`; unwrapped phase by default (G4) — commits: `6973eab`, `5ca4116`, `05351d7`.
- [x] L9: "Image source" input abstraction (O8) — 2026-12-05 — `gui/sources.py`: `ImageSource` protocol (frames + metadata, no control) with `ArraySource`, `FileSource` (tif / png / npy / zdc), `VideoSource`, `ReplaySource` (`experiment.h5` capture, raw archive), `RawArchiveSource`, `LiveSource` (DHMConnect live socket, observer); pattern for other devices in the module doc; views driven by a synthetic `ArraySource` in `tests/gui/test_views.py` — commits: `b88edf4`, `62b28ed`, `05351d7`.
- [x] L1: Application skeleton — 2026-12-05 — `offaxisholo.gui.app.MainWindow` with docks (layout in `QSettings`), log dock, editable operator (G8), progress / cancel, session (`nfqt.session`) and `run_job` (one `nfqt` job per area); entry point `offaxisholo-gui`; models without Qt; hygiene test: the core never imports the GUI — commits: `fd3d1ad`, `ed65c96`, `4ecbf66`.
- [x] L10: Create the shared Qt package `nfqt` (GUI-E1) — 2026-12-05 — repository `Code/nfqt` (base `main`): `pyproject.toml`, `CLAUDE.md`, `TODO.md`, `WORKLOG.md`; blocks `jobs.Job` / `LatestOnly`, `live.FramePump`, `events.QtEventBridge`, `image.ImageView` / `LineProfile`, `forms.ParamForm`, `plots.BoundedLines`, `docks.LogDock`, `session`, `export.export_bundle`; 36 offscreen pytest-qt tests; imports no repository; listed in `_system/CLAUDE.md` (master plan: with T200) — commits: nfqt `faf407e`, `34211ca`, `0db7382`, `811e947`.
- [x] L0: Design the GUI — 2026-12-05 — `docs/gui/DESIGN.md` approved by the maintainer with decisions G1–G8 (live mode in version 0 against the simulated service, unwrapped phase by default, legacy GUI review skipped for now); L10, L1, L9 and the rest of phase 6 can start — commits: see branch `docs/gui-design-approval`.
- [x] P14: LaTeX export of functions — 2026-12-04 — latexify-py evaluated: usable only for one-expression functions (the package functions are refused or render badly, no Python 3.14 wheel); `tools/latex_formulas.py` renders formula twins of the core formulas with paper symbols, and a test checks every twin against the code (`docs/latex_export.md`) — commits: `56aab12`.
- [x] P8: Further propagation algorithms — 2026-12-04 — `reconstruction/fresnel.py` (Fresnel transfer function, sampling check) compared with `angularSpectrum` on analytic cases (tilted plane waves, Gaussian beam; `docs/propagation_methods.md`); the angular spectrum method stays the default. The methods of the SPIE talk need its material — commits: `fa78b25`.
- [x] P9: Decide on the "full reconstruction" flag of `Hologram` — 2026-12-04 — the flag `finished_reconstruction` is needed (cache of `reconstruct()`, checked by `DHMPlotter`) and documented; the unused setter `set_full_reconstruction` is deprecated (warning, not removed) — commits: `b4f0479`.
- [x] P7: Rework the logger — 2026-12-04 — `offaxisholo.log.make_logger` (named loggers below `offaxisholo`, console and rotating file with own levels, idempotent); `utils.get_logger` unchanged — commits: `8edc478`.
- [x] P19: Power budget of the angular-spectrum propagation — 2026-12-04 — `power_outside_band` gives the field power where the transfer function is zero; `angularSpectrum` warns above `power_warning` (default 1 %, result unchanged); the realtime results carry `quality.propagation_power_lost_fraction` and a warning above `OffAxisPipeline.power_warning_fraction` — commits: `cad8568`, `b298604`.
- [x] K29: Guarded re-anchoring of the temporal unwrapper — 2026-12-04 — `TemporalUnwrapper(guard="regions")` replaces only small disagreement regions (2π slips of the temporal sum) and keeps large coherent regions (steps fast2d lost); in `tools/unwrapping_k11t.py` the guarded tracker stays at the temporal error on aliased walls and at the fast2d error at noise 0.6 rad (both criteria met); default unchanged — commits: `08ead3e`, `5e7ec33`.
- [x] K30: Custom sideband filter in `demod_preview` — 2026-12-04 — `demod_preview(filter_mask=)` uses a drawn centred (N, N) weight mask instead of the circle / Tukey window for one call (object and background with the same filter; raw background frames needed); a mask equal to the circle reproduces the circle phase within 1e-9 rad; DHMConnect DL-B18 passes it through — commits: `5236c1f`, `4121c1f`.
- [x] P15: Zernike decomposition and radial PSD as pure functions — 2026-12-03 — `offaxisholo.analysis`: `zernike_decompose` / `zernike_map` / `noll_to_nm` (Noll order and normalisation, named modes, masked aperture, coefficients in the input unit) and `radial_psd` (1/µm, normalisation of `mira.noise.radial_psd`); signatures given to MIRA in MI-74 / MI-75; the attic script `test_zernike.py` is not in the local attic — commits: `0af7e75`, `abbe130`, `f9facbd`.
- [x] K27: Progress and cancel callbacks in long offline calls — 2026-12-03 — `offaxisholo.progress` (same interface as nanofactorysystem T187); `progress` / `cancel` on `OffAxisPipeline.results` and `focus_sweep`, `reconstruct_frames`, `replay()` and `ReconstructionPipeline.run_reconstruction`; `ReconstructionPipeline(dialogs=)` replaces the Tk dialogs of the interactive branch; defaults unchanged — commits: `b514b92`, `ae04650`, `eeef7f2`, `47ad8eb`.
- [x] K25: Point probes with circular statistics — 2026-12-03 — `realtime.probes.probe_series` samples frames or results at points (bilinear interpolation of the complex field), returns phase series, circular mean / resultant length / circular std, drift per frame and per second; cancelling samples (four corners cancel) are rejected; `sliding_circular_mean` in O(n); tests with synthetic fields of known drift — commits: `0fb0a26`, `2b7e364`, `aaeb15c`.
- [x] K24: Pixel-wise stability map of a frame stack — 2026-12-03 — accumulators with `track_magnitude` give |⟨U⟩| / ⟨|U|⟩ per pixel (block / sliding / EMA, gate weights respected); `OffAxisPipeline(stability=True).stability_map()`, output `"stability"` → `ReconstructionResult.stability` and optional buffer `stability`; tests with known Gaussian phase noise (exp(−σ²/2)) — commits: `6f7fed8`, `da3b1fb`, `9412295`, `db34d8c`.
- [x] K11: Unwrapping per tile and test plan K11-T (O5) — 2026-12-03 — `realtime.unwrapping.unwrap_tile` (fast2d / least squares plain or congruent / none, residue count, consistency flag, valid mask) and optional re-anchoring of `TemporalUnwrapper` (every N updates or on a mismatch); synthetic part of K11-T run with `tools/unwrapping_k11t.py`: temporal keeps sharp walls that alias spatially, is worse at 0.6 rad noise, re-anchoring on fast2d is unsafe (K29), least squares never better; defaults unchanged, real data and O5 open — commits: `b1bd196`, `b859255`, `2beb210`, `f684691`.
- [x] K26: UI metadata and units in the configuration classes (GUI-E4) — 2026-12-02 — `offaxisholo.ui_meta` (`ui_field`, `field_ui`, keys of nanofactorysystem T186) on every field of `DHMConfig`, `DemodConfig`, `CompensationConfig`, `AveragingConfig`, `PropagationConfig`, `MetricsConfig`, `RealtimeConfig`, `AutofocusConfig`, `SelectionPolicy` (parameter sets are plain dicts of the vendored contract, K9, so there is no class to annotate); `z` → `z_m`, `wavelength` → `wavelength_m`, `pixel_pitch` → `pixel_pitch_m` with a deprecation path (keyword, `replace`, attribute, JSON key; BREAKING CHANGE: new JSON keys change every `config_hash`); no hidden constant needed promoting; `tests/realtime/test_ui_meta.py` checks the unit suffixes; golden unchanged — commits: `0c3161f`, `c10c2fb`.
- [x] K23: Intermediate stages for the GUI (`demod_preview`) — 2026-12-02 — `offaxisholo.realtime.demod_preview` returns a `DemodPreview` (windowed hologram, centred log spectrum, sideband filter, cropped sideband, field raw / after piston / compensated / propagated, phase, intensity) taken from `OffAxisPipeline` itself; phase equals the kernel path within 1e-9 rad (the float32 `ReconstructionResult` of `reconstruct_frames` within its rounding, 1e-5 rad), golden unchanged, CPU without Qt — commits: `8307147`.
- [x] K12: Replay reader for experiment files and the raw archive — 2026-11-26 — `offaxisholo.io.experiment` reads nanofactorysystem `experiment.h5` (schema 1.3, `EXPERIMENT_STORAGE.md` §15 there: captures, service attributes, frame records, `ProductSet` / `LayerProduct`) and DHMConnect raw archive files (`docs/RAW_ARCHIVE.md`, DL-B7) with `h5py` only and locking off; `capture_frames` takes frames from the file or the archive (`raw_root`, SHA-256 check); `tools/replay_experiment.py` reconstructs every DHM capture; tests with the vendored nanofactorysystem example and a synthetic file — commits: `3086217`.
- [x] K17: Frame gating for the sliding and EMA modes — 2026-11-19 — `AveragingConfig.gate` (metric → (lower, upper)) is evaluated per frame on the device into a 0/1 weight; sliding averages sum(wU)/sum(w) over the window, EMA steps only on accepted frames (equals the plain EMA of the accepted frames); gated frames get `used = False` and a `"gated: …"` reason, `quality.n_frames_gated`; hot-path check and CuPy test exist — commits: `71e26ab`.
- [x] K15: Public API and documentation — 2026-11-19 — `offaxisholo.__version__`, `offaxisholo.git_revision()` (short hash, `-dirty`, cached) recorded as `versions.offaxisholo_git` in every result; `offaxisholo.realtime` exports and docstring list the entry points; README section "Product Interface" (and OAH-E06 README fixes) — commits: `99c143e`, `4ae30d6`.
- [x] K8: Quality numbers — 2026-11-19 — SA4 reference ladder (a-priori mask via `set_reference_mask` / `reconstruct_frames(reference_mask=...)` → border ring → whole field) for piston, per-frame noise and `quality`; `phase_noise_rad` after piston + plane removal (null for the whole field), warning below `min_reference_fraction`; new per-frame metric and `quality.sideband_snr` (sideband vs Nyquist-corner noise block) — commits: `0c4a3b8`.
- [x] K19: Reference-mask rasteriser helper (G10 SA2) — 2026-11-18 — `offaxisholo.realtime.reference_mask`: pure NumPy function from `occupied_um` polygons (or a `uint8` raster), actual position, `pose_tolerance_um` + `optical_margin_um`, pixel size (y, x) and an optional image → stage matrix to a boolean mask (True = structure-free); tested for exact area, margin, rotation and raster parity — commits: `2c2666d`.
- [x] K20: Phase ↔ height in `fieldops` with explicit indices (G4) — 2026-11-18 — `phase_to_height_um` / `height_to_phase_rad` with keyword-only `n_structure`, `n_surround`, `wavelength_um`, `phase_sign`, no defaults, documented as the owner of the formulas for MIRA MI-51; tested on an analytic 15 µm step (SZ2080 Δn 0.012 in-situ, 0.52 developed) — commits: `906f9b8`.
- [x] K4: `ReconstructionResult` and `FrameRecord` — 2026-11-18 — Dataclasses, `to_message()` / `from_message()` and round trips since `43b772f`; the remaining criterion (validation against the vendored examples) was met by K16 — commits: `43b772f`, `84bb939`.
- [x] K16: Validate `ReconstructionResult` against the shared contract — 2026-11-18 — Result follows contract 1.0 of DHMConnect `fc85f5c`: `intensity_rel`, `pixel_um` (y, x), `propagation_index`, `parameter_set_id`, D13 reference keys, `created_utc` with `Z`, `schema_version` 1.0 (BREAKING CHANGE); schema and examples vendored in `tests/contracts/`, `tests/realtime/test_contract.py` checks them — commits: `adae46d`, `84bb939`, `5d01b8e`.
- [x] K21: Python baseline 3.12 / 3.14 (G9) — 2026-11-18 — `requires-python >= 3.12` with classifiers 3.12 / 3.14; the suite passed on CPython 3.12.3 and 3.14.10 (187 passed, 12 skipped each); `cupy-cuda13x` 14.2.0 resolves as a cp314 Windows wheel — commits: `dbfee72`.
- [x] K18: Cross-repository planning: reference mask, averaging and stitching — 2026-11-18 — Decision session 2026-11-17/18: SA1–SA7 decided (G10), recorded in master plan v0.4 (`e994707`) and the "Decided" tables; resulting todos K8 (unblocked), K19, MIRA MI-40/41, nanofactorysystem T104, DHMConnect DL-B4/B9.
- [x] P5: Mode "print" of the e-field calculation — 2026-11-18 — Dropped: O11 removes the modes; explicit parameters and parameter sets instead (K9).
- [x] L6: DHM operation panel — 2026-11-18 — Dropped: O9 makes the GUI a pure observer; DHM + stage operation moves to the nanofactorysystem system GUI (F15).
<!-- Claude Code adds: - [x] <ID>: title — YYYY-MM-DD — 1–2 sentences on what changed — commits: `<sha>`, … -->
- [x] P18: Translate the remaining German documentation in active code — 2026-11-17 — comment in `utils.get_logger` and docstring of `Hologram._locate_order` in English; the maintainer's own notes in `io/structure.py`, the verbatim reference skeleton and `docs/realtime/*.txt` stay German on purpose (found during the cross-repository review of 2026-11-17). — commits: `ca07542`
- [x] K7: Background model — 2026-11-16 — `BackgroundModel` with Ub, K, quality, id, creation time and a background hash of the relevant configuration parts; save / load as `.npz` without pickle with id check; validity check and age warning (O6) tested; usable in both entry points. — commits: `d2f5342`
- [x] K6: Entry points — 2026-11-16 — `realtime/api.py`: `reconstruct_frames` and `ReconstructionSession` over `OffAxisPipeline` with metrics on and selection `all` by default, acquisition info passed through; the import surface (entry points plus configuration classes) is tested in a fresh interpreter. — commits: `4cac2bd`
- [x] K3: Frame selection — 2026-11-16 — `realtime/selection.py`: policies `all` (default, O3), `threshold`, `robust`, `best_k` with enforced and reported `min_frames`; block mode keeps the fields (`keep_fields`, `FieldStore`) and `apply_selection` rebuilds the average; mask and reasons go into the frame records. Sliding / EMA gating is K17. — commits: `3a7c520`
- [x] K2: Frame metrics — 2026-11-16 — `realtime/metrics.py`: eleven per-frame metrics computed in `push` from the demodulation FFT without host synchronisation, kept in a device ring buffer and turned into `FrameRecord`s; opt-in via `MetricsConfig.enabled`; tested with saturation, shifted carrier and reduced fringe contrast, CuPy parity test skipped without CUDA. — commits: `aab56d6`, `efdda6c`
- [x] K5: Timings — 2026-11-16 — `realtime/timing.py` `StageTimer` fills `ReconstructionResult.timings_s` (seven stages plus total, stage sum ≤ total tested); device synchronisation only with `OffAxisPipeline(..., profile=True)`; caller values pass through unchanged. — commits: `c66838f`
- [x] Port of the offline library to the array backend (before the realtime plan) — 2026-11-13 — NumPy/CuPy backend with precision control, core reconstruction, DCT least-squares unwrapping, simulation, conversion at plot/save boundaries, backend tests and benchmark, GPU documentation. — commits: `27c0a23`, `bb0bd1b`, `63481b2`, `1c7a012`, `c4b8ada`, `38f49d0`, `e2e56ef`
- [x] B0: pytest configuration and golden reference of the offline library — 2026-11-13 — commits: `04067ea`
- [x] B1: Lazy imports (`offaxisholo`, `reconstruction`, `phaseUnwrapping`) with `tests/test_import_hygiene.py` — 2026-11-13 — commits: `2ba3aff`
- [x] B2: tkinter only in the interactive dialog branch; broken `__main__` block removed — 2026-11-13 — commits: `2b64026`
- [x] B4: Thread-safe explicit backend namespace, thread rule documented — 2026-11-13 — commits: `59d3908`
- [x] Specification and reference skeleton moved to `docs/realtime/` — 2026-11-13 — commits: `e57eed4`
- [x] C1–C12, C14: Realtime kernel (`realtime/`: configuration, calibration, demodulation with crop, piston correction, background and compensation factor, accumulators, compensation and propagation per result, outputs, unwrapping options, tests of gates G1.1–G1.6 on the CPU, benchmark, noise-vs-N tool) — 2026-11-13 — commits: `a446653`, `cfdb038`, `c6ab76e`, `d47eab8`, `885d513`, `a9e5466`, `0656e4f`, `c63d328`, `5a435c9`, `bd44a73`, `f36035a`
- [x] G1.8 (first part): Unwrapping comparison tool and first report — 2026-11-13 — Least Squares deviates 0.65–2.3 rad RMS from Fast 2D on developed structures; Fast 2D stays the default. — commits: `3790c7e`
- [x] B5: Repository hygiene — 2026-11-16 — Legacy scripts, old todo notes and planning inputs moved to `attic/` (with `git mv`; `attic/` stays gitignored), `console.log` deleted, README tree current, `Notes_reconstruction_order.txt` versioned as `docs/reconstruction_order.md`; the maintainer keeps `.git`, `.venv` and `build/` in the Seafile folder knowingly (G9). — commits: `ed74765`, `04e5030`, `5c18e66`, `083fcd4`, `8223404`, `8755f70`
- [x] K1: Finish the scope change in the documents — 2026-11-16 — Project files (`CLAUDE.md`, `TODO.md`, `WORKLOG.md`, system plan) created; `todo_realtime.txt` marked historical and `anweisung_realtime.txt` §4, §7, §8, §10 point to DHMConnect; no todo here asks for network or camera code. — commits: `b247181`, `ee39f40`
- [x] B5-X: Remove the B5 attic files from Git (X-B) — 2026-11-18 — The 28 files that stayed versioned in `attic/` were removed with `git rm --cached` and kept locally; `docs/ATTIC_INDEX.md` records path, original path and last commit. — commits: `22fc2c5`
