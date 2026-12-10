# Work Log

Append-only log of completed and partial tasks. Newest entry at the bottom.
Format and rules: see "Work log (mandatory)" in CLAUDE.md. Work before 2026-11-15 is documented in
`docs/realtime/todo_realtime.txt` (status block) and in the git history of `Holo_HR`.

### 2026-11-15 23:15 CET — [K1] Project files: CLAUDE.md, TODO.md, system plan
- **Status:** partial (the pointers in `docs/realtime/*.txt` remain open in K1)
- **Context:** Maintainer request: create a `CLAUDE.md` in the style of NanoFactorySystem_automated and
  sort all todos into one list. Inputs: `todo_claude/01_OFFAXISHOLO_PLAN.md`,
  `00_SOFTWARE_PLAN_OVERVIEW.md`, `anweisung.txt` (= `docs/realtime/anweisung_realtime.txt`), `todo.txt`
  (older copy of `docs/realtime/todo_realtime.txt` without the status block), `uebergabe_echtzeit_dhm.md`,
  `Notes_guteHandhabung.txt`, `OffAxisHolo_projectStructure_18052026.txt`, `src/offaxisholo/ToDos.txt`,
  plus the as-is analysis of the DHM interface and the DHM service architecture draft.
- **Decisions taken with the maintainer:** the communication repository is DHMConnect with the package
  `dhmconnect` (G1); the system plan is copied into every repository, master copy in
  NanoFactorySystem_automated; all four repositories use the TODO.md format of nanofactorysystem.
- **Changes:**
  - `CLAUDE.md` (new): overview, commands, architecture (backend, offline library, realtime kernel),
    system context, repository rules (golden reference, import hygiene, hot path, layer separation),
    maintainer instructions (English, work log, Definition of Done, todos, commits, tests).
  - `TODO.md` (new): phases 0–6 and B with K1–K15, L0–L8, carried-over B3, B5, C13, new package backlog
    P1–P15 (from `ToDos.txt`, plus P15 requested by MIRA), decisions O1–O11, mapping of every item of
    `todo_realtime.txt` (groups D–G moved to DHMConnect), done items with commits.
  - `docs/system/SOFTWARE_PLAN_OVERVIEW.md` (new): copy of the system plan v0.2.
  - `WORKLOG.md` (new): this file.
- **Tests:** none (documentation only).
- **Commits:** uncommitted — proposed messages (one per topic, on a branch `docs/project-files` from `Holo_HR`):
  1. `docs(system): add the plan for the four cooperating repositories [K1]`
     Files: `docs/system/SOFTWARE_PLAN_OVERVIEW.md` (new)
  2. `docs: add CLAUDE.md with architecture, rules and commit conventions [K1]`
     Files: `CLAUDE.md` (new)
  3. `docs(todo): collect all open todos in TODO.md and map the old realtime list [K1]`
     Files: `TODO.md` (new), `WORKLOG.md` (new)
- **Follow-ups:** K1 (pointers in `docs/realtime/`), B5 (untracked `Claude outputs/` and `todo_claude/`,
  legacy tests, `ToDos.txt` inside the package).

### 2026-11-16 09:26 CET — [K1] Finish the scope change in the realtime documents
- **Status:** done
- **Context:** The project files of 2026-11-15 were committed by the maintainer in `b247181`
  ("Organizing todos"); the commits proposed in the previous entry are therefore not needed.
  Work branch: `docs/k1-scope` from `Holo_HR`.
- **Changes:**
  - `docs/realtime/todo_realtime.txt`: English note at the top: historical, `TODO.md` is the
    maintained list with the mapping table, groups D/E/F/G moved to DHMConnect (DL-B…, DL-C…, DL-H…).
    CRLF line endings kept; German text unchanged.
  - `docs/realtime/anweisung_realtime.txt`: English pointer notes at the start of §4 (components:
    camera/service/client → DL-B1, B2, B3, B4, B5, B7, DL-C1, DL-H2), §7 (state machine → DL-B3,
    DL-B10), §8 (protocol → DL-A2, DL-A4, DL-C1, D4, D5; contracts G2) and §10 (camera abstraction →
    DL-B1, DL-H2; kernel tests use `tests/realtime/synthetic_dhm.py`). No other change.
  - `TODO.md`: K1 moved to Done.
  - `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest`: 90 passed, 8 skipped (GPU, no CUDA). Documentation-only change.
  Checked `TODO.md`: no todo asks for network or camera code (L5 only uses `dhmconnect.client`).
- **Commits:** `ee39f40` docs(realtime): mark the old todo list historical, point to DHMConnect [K1];
  todo bookkeeping in the following `docs(todo)` commit.
- **Follow-ups:** none. Next todo of phase 0: B5 (needs maintainer decisions), B3 (needs O10).

### 2026-11-16 14:24 CET — [K16, K18] Handover notes for DHMConnect and nanofactorysystem
- **Status:** done
- **Context:** Maintainer request: one document each for nanofactorysystem and DHMConnect with all
  decisions, information and new features of this session that concern them.
- **Changes:**
  - `pyproject.toml`: `gpu` extra `cupy-cuda13x>=13.6` (first CuPy for CUDA 13); `requires-python`
    `>=3.11` (numpy 2.4.5 / scipy 1.17.1 have no 3.10 wheels); ruff `target-version` py311.
  - `README.md`: GPU install note (CUDA 13, Python 3.11+).
  - `CLAUDE.md`: Python version, gpu extra, DHM-PC facts (CUDA 13, Python not installed yet).
  - `TODO.md`: B3 moved to Blocked with the remaining items; O10 updated (partly decided).
  - `WORKLOG.md`: this entry.
- **Tests:** `pip download --only-binary=:all: --platform win_amd64` of all minimum versions plus
  `cupy-cuda13x==13.6.0` succeeds for Python 3.11, 3.12 and 3.13; `python -m pytest`: 90 passed,
  8 skipped; `ruff check .` clean.
- **Commits:** `2c8abb5` build: target CUDA 13 and Python 3.11+ for the DHM-PC [B3]; todo bookkeeping in
  the following `docs(todo)` commit.
- **Follow-ups:** after Python is installed on the DHM-PC: `pip install -e ".[gpu,dev]"` and record the
  result here (closes the install item of B3, input for K14). Found: the local black 26.5 and the
  pre-commit black 24.10 format multi-line f-strings differently (`tests/test_import_hygiene.py`), and
  black 26 warns about Python 3.15 targets; the pre-commit hook is the reference, nothing changed.

### 2026-11-16 11:49 CET — [Phase 0] Phase summary
- **Finished:** K1 (scope change of the realtime documents), B5 (repository hygiene).
- **Blocked:** B3 (install check needs Python on the DHM-PC; `gui` extra waits for O7, `live` for
  DHMConnect DL-C1, script entry for L1). CUDA 13 and `requires-python` ≥ 3.11 are done (`2c8abb5`).
- **Tests:** `python -m pytest`: 90 passed, 8 skipped (GPU) at the end of phase 0.
- **Branches (stacked, merge in this order into `Holo_HR`):** `docs/k1-scope` → `chore/b5-hygiene` →
  `build/b3-dependencies` → `feat/k4-result`.
- **For the maintainer on the DHM-PC:** install Python 3.12, then `pip install -e ".[gpu,dev]"` and
  `python -m pytest -m gpu`; report the result (B3, K14).
- **Decisions still open:** G2 (home of the contracts) for K4 / K16; record G9 "kept knowingly" in the
  master system plan.

### 2026-11-16 11:49 CET — [K4] ReconstructionResult and FrameRecord
- **Status:** partial (validation against the vendored contract examples open: K16, needs G2 / DL-A3)
- **Context:** Phase 1 started. DHMConnect has no `schemas/` yet (only `TODO.md` with DL-A3); G2 is still
  a recommendation. Independent part implemented with the fields listed in K4 and the conventions of
  `docs/system/SOFTWARE_PLAN_OVERVIEW.md` §4. Branch `feat/k4-result` from `build/b3-dependencies`.
- **Design decisions:**
  - Units in the names and µm in the result (`pixel_pitch_um`, `z_um`, `wavelength_um`) as the contract
    conventions require; the kernel config keeps metres.
  - Phase and linear intensity as float32, field complex64 only with `include_field=True`.
  - Metadata (quality, timings, versions, config) is stored in JSON form, so result and round trip
    compare equal; NaN becomes `null`.
  - Wire format: JSON header with `message_type`, `schema_version` (draft `0.1`) and buffer descriptors
    (name, dtype, shape, byte order); buffers C-contiguous little-endian. `from_message` accepts arrays,
    raw bytes or (name, payload) pairs, rejects other major versions, ignores unknown keys.
  - `frames` stays empty unless given: the entry points (K6) fill one record per frame; K2/K3/K5/K8
    fill metrics, selection, timings and quality.
- **Changes:**
  - `src/offaxisholo/realtime/result.py` (new): `ReconstructionResult`, `FrameRecord`, `default_versions`.
  - `src/offaxisholo/realtime/__init__.py`: lazy exports `ReconstructionResult`, `FrameRecord`.
  - `tests/realtime/test_result.py` (new): 15 tests plus a CuPy parity test (skipped without CUDA).
  - `tests/test_import_hygiene.py`: `offaxisholo.realtime.result` added to the light modules.
  - `TODO.md`: K4 to In Progress with status; new K16 (follow-up of K4); phase table.
  - `WORKLOG.md`: this entry and the phase 0 summary.
- **Tests:** `python -m pytest`: 106 passed, 9 skipped (GPU); `ruff check .` clean.
- **Commits:** `43b772f` feat(realtime): add ReconstructionResult and FrameRecord [K4]; todo bookkeeping
  in the following `docs(todo)` commit.
- **Follow-ups:** K16; decision G2. Found: the local black 26.5 and the pre-commit black 24.10 format
  some constructs differently; the pre-commit hook is the reference.

### 2026-11-16 12:11 CET — [K5] Stage timings
- **Status:** done
- **Context:** Maintainer decisions of 2026-11-16: G2 as recommended (JSON Schema plus example messages
  in `dhmconnect/schemas/`); continue with phase 1, ask explicitly when a decision is due. Branch
  `feat/k5-timings` from `feat/k4-result`.
- **Design decisions:**
  - Seven cumulative stages (upload, demodulation, piston, averaging, compensation, propagation, download)
    plus `total` = first push to last timed step. The total includes the gaps between frames, so the
    stage sum cannot exceed it. "download" includes deriving phase and intensity.
  - `profile` is a constructor argument of `OffAxisPipeline`, not configuration (does not change the
    result or the config hash). Without it the timer never touches the device; GPU stage times are then
    enqueue times. With it, the current CUDA stream is synchronised before every clock reading.
  - The flag travels as `ReconstructionResult.timings_profiled` (not inside `timings_s`, which holds
    seconds only); draft `schema_version` 0.1 → 0.2.
  - Caller values: per frame in `FrameRecord.acquisition`, per measurement via
    `from_realtime(timings_s=...)`; both pass through unchanged (tested through a JSON round trip).
- **Changes:**
  - `src/offaxisholo/realtime/timing.py` (new): `StageTimer`, `STAGES`.
  - `src/offaxisholo/realtime/core.py`: `OffAxisPipeline.timer`, `profile` argument, timed `push` and
    `results`, `reset` clears the timings.
  - `src/offaxisholo/realtime/result.py`: download timing, pipeline timings plus caller values,
    `timings_profiled`, schema 0.2.
  - `tests/realtime/test_timing.py` (new): 11 tests plus a GPU test (skipped without CUDA).
  - `tests/test_import_hygiene.py`: `offaxisholo.realtime.timing` added.
  - `CLAUDE.md`: realtime modules `result.py`, `timing.py`; G2 decided.
  - `TODO.md`: G2 decided; K5 to Done.
  - `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest`: 118 passed, 10 skipped (GPU); `ruff check .` clean; static hot-path
  check of `push` passes.
- **Commits:** `c66838f` feat(realtime): add stage timings to the kernel and the result [K5];
  `388bdc0` docs: describe result.py and timing.py and the G2 decision in CLAUDE.md [K5]; todo
  bookkeeping in the following `docs(todo)` commit.
- **Follow-ups:** record G2 in the master system plan (NanoFactorySystem_automated); tell DHMConnect
  (DL-A3) that `realtime/result.py` (schema 0.2) is the proposed starting point for the
  `ReconstructionResult` contract.

### 2026-11-16 12:18 CET — [K2] Frame metrics
- **Status:** done
- **Context:** Branch `feat/k2-metrics` from `feat/k5-timings`.
- **Design decisions:**
  - Eleven metrics per frame (`METRIC_NAMES`): saturated / black counts, 5 / 50 / 95 % intensity
    quantiles (camera counts), sideband energy fraction and peak fraction (relative to the total spectral
    energy incl. DC via Parseval, so incoherent light lowers it), peak position relative to the calibrated
    order (px), piston phase against the background, phase noise in the reference region.
  - Phase noise uses `compensation.ref_border` and is NaN without it; the default reference region is
    decision O4 (K8).
  - Quantiles via `xp.quantile`; `cupy.bincount` would read the maximum on the host. Optimisation only
    after the K14 profile (C13).
  - `MetricsConfig` (enabled, saturation_level 255, black_level 0, capacity) is off by default; the new
    config part changes every config hash (no stored hashes exist).
  - Device ring buffer (capacity default `max(n_obj, window)`); one host copy per result.
  - Metrics do not change the field (bit-identical test with metrics on / off).
- **Changes:**
  - `src/offaxisholo/realtime/metrics.py` (new): metric functions, `MetricsRecorder`, `METRIC_NAMES`.
  - `src/offaxisholo/realtime/config.py`: `MetricsConfig` and its validation.
  - `src/offaxisholo/realtime/core.py`: `_demodulate_parts`, metrics in `push`, `frame_metrics()`, reset.
  - `src/offaxisholo/realtime/result.py`: `FrameRecord`s from the metrics unless the caller passes some.
  - `src/offaxisholo/realtime/timing.py`: stage `metrics`.
  - `src/offaxisholo/realtime/__init__.py`: lazy exports `MetricsConfig`, `MetricsRecorder`, `METRIC_NAMES`.
  - `tests/realtime/test_metrics.py` (new): 17 tests plus CuPy parity with `allow_synchronize(False)`.
  - `tests/test_import_hygiene.py`: `offaxisholo.realtime.metrics` added.
  - `tests/benchmark_realtime.py`: `--metrics` option (smoke run on the laptop only, numbers not recorded).
  - `CLAUDE.md`: module `metrics.py` described.
  - `TODO.md`: K2 to Done; K14 runs the benchmark with and without `--metrics`.
  - `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest`: 136 passed, 11 skipped (GPU); `ruff check .` clean; static hot-path
  check of the metric functions passes.
- **Commits:** `aab56d6` feat(realtime): add per-frame metrics from the demodulation FFT [K2];
  `efdda6c` test(realtime): add a --metrics option to the realtime benchmark [K2];
  `25b6303` docs: describe the frame metrics module in CLAUDE.md [K2]; todo bookkeeping in the
  following `docs(todo)` commit.
- **Follow-ups:** decisions O3 (K3), O4 (K8), O6 (K7) and "metrics on by default in the entry points"
  (K6) asked from the maintainer.

### 2026-11-16 12:29 CET — [K3] Frame selection
- **Status:** done
- **Context:** Maintainer decisions of 2026-11-16 (asked explicitly): O3 default policy `all` until K13;
  frame metrics on by default in the K6 entry points; O4 mask per objective with border-ring fallback;
  O6 background age only as a warning (default: no limit). Recorded in `TODO.md` (`794a799`). Branch
  `feat/k3-selection` from `feat/k2-metrics`.
- **Design decisions:**
  - `select_frames` is a pure host function run once per measurement on `frame_metrics()`.
  - `threshold`: NaN in a bounded metric rejects ("not available"), so a missing reference region is
    visible. `robust`: `|x − median| > k · 1.4826 · MAD` (k = 3.5); constant (MAD = 0) or missing metrics
    are not tested. `best_k`: by `rank_by` (default `phase_noise_rad`, lower is better), NaN last, ties by
    index.
  - `min_frames` re-adds the best rejected frames; their reason keeps the original text with the prefix
    "forced by min_frames: "; the quality summary reports policy, totals, `min_frames` and whether it was
    enforced.
  - Block mode: `OffAxisPipeline(..., keep_fields=True)` stores every corrected field in a fixed device
    stack (`FieldStore`, capacity `n_obj`, allocated once); `apply_selection(mask)` rebuilds the average
    and may be called again. Memory documented in the module docstring. Sliding / EMA are refused
    (follow-up K17: device-side gating).
- **Changes:**
  - `src/offaxisholo/realtime/selection.py` (new): `SelectionPolicy`, `Selection`, `select_frames`.
  - `src/offaxisholo/realtime/accumulators.py`: `FieldStore`.
  - `src/offaxisholo/realtime/core.py`: `keep_fields`, `apply_selection`, field store in `push` / `reset`.
  - `src/offaxisholo/realtime/result.py`: `from_realtime(selection=...)`.
  - `src/offaxisholo/realtime/__init__.py`: lazy exports `Selection`, `SelectionPolicy`, `select_frames`.
  - `tests/realtime/test_selection.py` (new): 22 tests.
  - `tests/test_import_hygiene.py`: `offaxisholo.realtime.selection` added.
  - `CLAUDE.md`: module `selection.py` described.
  - `TODO.md`: O3, O4, O6 decided; K3 to Done; new K17 (follow-up of K3).
  - `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest`: 159 passed, 11 skipped (GPU); `ruff check .` clean. Two test expectations
  were wrong at first (test data with MAD = 0; tie order) and were corrected, not the code.
- **Commits:** `794a799` docs(todo): record the maintainer decisions O3, O4 and O6 [K3];
  `3a7c520` feat(realtime): add frame selection with policies and a field store [K3];
  `4af6182` docs: describe the frame selection module in CLAUDE.md [K3]; todo bookkeeping in the
  following `docs(todo)` commit.
- **Follow-ups:** K17. Next: K6 (entry points), then K7, K8.

### 2026-11-16 12:32 CET — [K6] Entry points
- **Status:** done
- **Context:** Branch `feat/k6-entry-points` from `feat/k3-selection`.
- **Design decisions (no open decision touched):**
  - `outputs` always contains phase and intensity; `"field"` adds the complex field (K11 will add
    `phase_unwrapped`).
  - `metrics=True` by default (decision 2026-11-16) overrides `config.metrics.enabled`; the stored
    config shows the effective value. Policy `all` by default (O3); other policies need metrics and the
    block mode (fields kept), sliding / EMA gating is K17.
  - `reconstruct_frames` sets the averaging mode to block and `n_obj` to the number of frames (one
    measurement); the stored config shows it.
  - Acquisition info per frame is passed through unchanged; the session keeps it for the last
    `max(n_obj, window)` frames, like the metrics.
- **Changes:**
  - `src/offaxisholo/realtime/api.py` (new): `reconstruct_frames`, `ReconstructionSession`.
  - `src/offaxisholo/realtime/__init__.py`: lazy exports and docstring pointer.
  - `tests/realtime/test_api.py` (new): 14 tests plus a GPU test.
  - `tests/test_import_hygiene.py`: `offaxisholo.realtime.api` added.
  - `CLAUDE.md`: module `api.py` described.
  - `TODO.md`: K6 to Done.
  - `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest`: 174 passed, 12 skipped (GPU); `ruff check .` clean.
- **Commits:** `4cac2bd` feat(realtime): add the entry points reconstruct_frames and
  ReconstructionSession [K6]; `90cdd5a` docs: describe the entry points module in CLAUDE.md [K6]; todo
  bookkeeping in the following `docs(todo)` commit.
- **Follow-ups:** tell DHMConnect that DL-B4 can build on `ReconstructionSession`. Next: K7, K8.

### 2026-11-16 12:38 CET — [K7] Background model
- **Status:** done
- **Context:** Branch `feat/k7-background` from `feat/k6-entry-points`. Decision O6 (2026-11-16): no
  expiry, optional maximum age only as a warning.
- **Design decisions:**
  - Validity uses a separate `RealtimeConfig.background_hash()` (dhm, demod, eps_rel, piston,
    precision), not the full config hash: changing z, averaging, metrics, the object reference border or
    the backend keeps a background valid.
  - Content id = first 16 hex digits of sha256(background hash, creation time, field); checked on every
    construction, so a changed model or file is rejected.
  - `.npz` with a JSON meta text, `allow_pickle=False` on save and load (no code execution from files).
  - Results carry `background_id`, `background_created_utc`, `background_age_s` in quality and the new
    `warnings` list (draft schema 0.3).
- **Changes:**
  - `src/offaxisholo/realtime/background.py` (new): `BackgroundModel`, `model_id`, `utc_now`.
  - `src/offaxisholo/io/background.py` (new): `save_background`, `load_background`.
  - `src/offaxisholo/realtime/config.py`: `background_hash()`.
  - `src/offaxisholo/realtime/core.py`: `background_model()`, `use_background()`.
  - `src/offaxisholo/realtime/result.py`: `warnings`, background quality, schema 0.3, `to_jsonable`
    public.
  - `src/offaxisholo/realtime/api.py`: `use_background`, `background_model`, `background_max_age_s`,
    `BackgroundModel` accepted as background.
  - `src/offaxisholo/realtime/__init__.py`: lazy export `BackgroundModel`.
  - `tests/realtime/test_background.py` (new): 11 tests (all files under `tmp_path`).
  - `tests/test_import_hygiene.py`: `realtime.background`, `io.background` added.
  - `CLAUDE.md`: module described. `TODO.md`: K7 to Done. `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest`: 187 passed, 12 skipped (GPU); `ruff check .` clean.
- **Commits:** `d2f5342` feat(realtime): add a reusable background model with save, load and checks
  [K7]; `a8c9a9e` docs: describe the background model in CLAUDE.md [K7]; todo bookkeeping in the
  following `docs(todo)` commit.
- **Follow-ups:** K8 needs two details of O4 from the maintainer (asked): format of the reference mask
  and whether the border ring also becomes the default region of the piston correction.

### 2026-11-16 13:19 CET — [K18] Stitching and averaging problem document; K8 blocked
- **Status:** partial (K18 is a planning todo; the document is written, the decisions are open)
- **Context:** Before K8 the maintainer asked what "piston phase" and "reference mask" mean. After the
  explanation: structures differ from print to print, large structures will be stitched, MIRA detects
  structures with Otsu and sets the background to 0 (this already levels the absolute offset). The
  maintainer finds the a priori mask from the print job very sensible and the a posteriori mask from MIRA
  useful; detection, combination of holograms and stitching will be worked on intensively later. A fixed
  mask per objective (O4 of the same morning) therefore does not hold.
- **Findings (details in the document):** per-frame alignment before averaging (OffAxisHolo) and levelling
  of the final map / tile offsets (MIRA) are different steps; for a static structure the whole-field
  alignment is good enough, it fails when the structure changes during the measurement; the noise measure
  needs a per-capture mask; averaging within a position belongs here, across positions to MIRA (MI-30).
- **Changes:**
  - `docs/stitching_and_averaging.md` (new): terms, current state of OffAxisHolo / MIRA / nanofactorysystem,
    findings, problems P-A–P-F, decisions SA1–SA7 with proposals (not decided).
  - `CLAUDE.md`: pointer to the document.
  - `TODO.md`: O4 reopened and superseded by SA1–SA7; new K18 (planning session, found during K8); K8
    moved to Blocked (blocked by K18) with a note on what is already in every result; K4 status shows
    schema 0.3; phase table.
  - `WORKLOG.md`: this entry and the session summary below.
- **Tests:** `python -m pytest`: 187 passed, 12 skipped (GPU); `ruff check .` clean. No code changed.
- **Commits:** `5243359` docs: collect the reference mask, averaging and stitching problems [K18];
  todo bookkeeping in the following `docs(todo)` commit.
- **Follow-ups:** planning session K18 with access to all four repositories (start Claude Code in the
  common parent folder or use `/add-dir`).

### 2026-11-16 13:19 CET — Session summary (end of session)
- **Done today:** K1, B5, K5, K2, K3, K6, K7. **In Progress:** K4 (contract validation, K16).
  **Blocked:** B3 (Python on the DHM-PC, O7, DL-C1, L1), K8 (K18). **New:** K16, K17, K18, P16, P17.
- **Decisions of the maintainer today:** B5 items (attic, notes versioned, G9 kept knowingly, `attic/`
  stays ignored); CUDA 13 on the DHM-PC, Python to be installed there; G2 as recommended; O3 `all`;
  metrics on in the entry points; O6 warning only; O4 decided and reopened the same day (→ K18).
- **Branches (stacked, merge in this order into `Holo_HR`; nothing pushed):** `docs/k1-scope` →
  `chore/b5-hygiene` → `build/b3-dependencies` → `feat/k4-result` → `feat/k5-timings` →
  `feat/k2-metrics` → `feat/k3-selection` → `feat/k6-entry-points` → `feat/k7-background`.
  The last branch contains all commits of the session.
- **Tests at the end:** `python -m pytest`: 187 passed, 12 skipped (GPU tests, no CUDA on this machine).
- **For the maintainer:**
  - record G2 (decided) and G9 (kept knowingly) in the master system plan (NanoFactorySystem_automated);
  - tell DHMConnect that `realtime/result.py` (draft schema 0.3) is the proposed starting point for the
    `ReconstructionResult` contract (DL-A3) and that DL-B4 can build on `ReconstructionSession`;
  - on the DHM-PC: install Python 3.12, `pip install -e ".[gpu,dev]"`, `python -m pytest -m gpu`,
    `python tests/benchmark_realtime.py 1024 --metrics` and without `--metrics` (B3, K14);
  - local black 26.5 and the pre-commit black 24.10 format some constructs differently; the hook is the
    reference.
- **Next todos:** K18 (planning session), then K8; phase 2 (K12 replay reader, K15 public API) can start
  independently.

### 2026-11-17 15:58 CET — [P18] Translate the remaining German documentation in active code
- **Status:** done
- **Changes:**
  - `src/offaxisholo/utils.py`: comment in `get_logger` translated.
  - `src/offaxisholo/reconstruction/hologram_class.py`: docstring of `_locate_order` translated and made
    descriptive.
  - `TODO.md`: P18 added directly to Done.
- **Tests:** `python -m pytest`: 187 passed, 12 skipped (GPU / optional), unchanged; pre-commit black and
  ruff passed.
- **Commits:** `ca07542` docs(utils): translate the last German comment and docstring [P18]; bookkeeping in
  the following `docs(todo)` commit.
- **Follow-ups:** German that stays on purpose: the maintainer's notes in `src/offaxisholo/io/structure.py`
  (lines 6, 9), the commented-out `print("Gleich")` in `hologram_class.py`,
  `docs/realtime/reference/holo_gpu_pipeline.py` (verbatim), `docs/realtime/anweisung_realtime.txt` and
  `todo_realtime.txt`, the attic. The cross-repository overview of this session lives in `../_system/`.

### 2026-11-18 17:42 CET — [X-J, X-D, K18] Merge, plan v0.4 and revision after the decision session 2026-11-18
- **Status:** done
- **Changes:**
  - `docs/system/SOFTWARE_PLAN_OVERVIEW.md`: unchanged copy of master v0.4
  - `TODO.md`: "Open decisions" reduced to the deferred points, new table "Decided" (O1–O11, G2, G7, G10, DL-A3 b); rewritten K8 (unblocked), K9 (parameter sets, O11), K10, K11, K14, K16, L0, L5, P3, B3; new K19, K20, K21, L9; K18 done, P5 and L6 dropped
  - `docs/realtime/unwrapping_comparison.md`: new section "K11-T — test plan: temporal vs. spatial unwrapping"
  - `CLAUDE.md`: SA1–SA7 decided, DHM-PC facts of 2026-11-18, rule 6 (explicit parameters), new rule 7 (scope after G5-new), rules renumbered
  - `WORKLOG.md`: this entry
- **Tests:** `tests/test_offline_golden.py`, `tests/test_import_hygiene.py`: 29 passed; full suite before the changes: 187 passed, 12 skipped.
- **Commits:** `d834c31` Merge branch 'docs/translate-german' into Holo_HR [P18], `e994707` docs(system): copy master plan v0.4 unchanged [X-D], `63def7b` docs(todo): derive the todos from the decisions of 2026-11-18, plus the `docs(todo)` commit of this entry.
- **Follow-ups:** the 28 files in `attic/` are still tracked although `.gitignore` ignores `attic/`; decision X-B covers only new moves → question to the maintainer.

### 2026-11-18 20:57 CET — [B5-X, X-B] Remove the B5 attic files from Git
- **Status:** done
- **Changes:**
  - `docs/ATTIC_INDEX.md` (new): path in Git, original path before B5, last commit and reason of every file
  - `CLAUDE.md`: `attic/` is local and Git-ignored, points to the index
  - `README.md`: tree comment for `attic/`
  - `attic/ToDos.txt`, `attic/legacy_tests/**` (15 files), `attic/planning_2026-11-15/**` (12 files): removed from Git with `git rm --cached`, kept locally unchanged
  - `TODO.md`, `WORKLOG.md`: bookkeeping
- **Tests:** `tests/test_offline_golden.py`, `tests/test_import_hygiene.py`: 29 passed.
- **Commits:** `22fc2c5` chore(attic): remove the B5 attic files from Git [X-B], plus the `docs(todo)` commit of this entry; merged into `Holo_HR`.
- **Follow-ups:** none; resolves the question of the previous entry.

### 2026-11-18 21:34 CET — [K21] Python baseline 3.12 / 3.14
- **Status:** done
- **Changes:**
  - `pyproject.toml`: `requires-python >= 3.12` (was 3.11), classifiers for Python 3.12 and 3.14
- **Tests:** `python -m pytest` on the Office PC, 2026-11-18: CPython 3.12.3 (repository `.venv`) 187 passed, 12 skipped; CPython 3.14.10 (fresh venv `%LOCALAPPDATA%\Temp\oah314`, `pip install -e ".[dev]"`) 187 passed, 12 skipped. `uv pip compile` of `cupy-cuda13x>=13.6` for Python 3.14 / `x86_64-pc-windows-msvc` with `--only-binary :all:` resolves to `cupy-cuda13x==14.2.0` (+ `cuda-pathfinder`, `numpy`).
- **Commits:** `dbfee72` build(packaging): raise requires-python to 3.12 and name 3.12 / 3.14 [K21]
- **Follow-ups:** B3 still waits for the install check on the DHM-PC (DL-H1 / K14), DL-C1 (`live` extra) and L1 (script entry); the `gui` extra could be added now.

### 2026-11-18 21:41 CET — [K16, K4] Contract 1.0 for `ReconstructionResult`
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/result.py`: `intensity` → `intensity_rel`, `pixel_pitch_um` (x, y) → `pixel_um` (y, x), `n_medium` → `propagation_index`, new `parameter_set_id` (default `config-<hash12>`), `REFERENCE_QUALITY_DEFAULTS` (`whole_field`, 0.0, null), selection summary without metrics, `created_utc` with `Z`, `SCHEMA_VERSION` 1.0
  - `src/offaxisholo/realtime/api.py`: `OUTPUTS` with `intensity_rel` (alias `intensity`), `parameter_set_id` in `ReconstructionSession` and `reconstruct_frames`
  - `tests/realtime/test_result.py`, `tests/realtime/test_api.py`: new names; major / minor version checks with 2.0 / 1.99; timestamp with `Z`; selection summary without metrics
  - `tests/contracts/` (new): `ReconstructionResult` / `FrameRecord` schema + example, `common.schema.json`, `MANIFEST.json` (DHMConnect `fc85f5c`)
  - `tests/realtime/test_contract.py` (new): 8 tests (manifest, required fields, values, full validation with dhmconnect / jsonschema when installed, vendored example, default id, `intensity_rel` = 1 on an empty stack)
  - `CLAUDE.md`: description of `result.py`
- **Tests:** `python -m pytest` (Python 3.12.3, repository venv; contains `test_offline_golden.py` and `test_import_hygiene.py`): 195 passed, 12 skipped. The contract test found that `created_utc` used `+00:00` instead of `Z` (fixed in `adae46d`).
- **Commits:** `adae46d` feat(realtime): align ReconstructionResult with the shared contract 1.0 [K16], `84bb939` test(realtime): validate the result header against the vendored contract [K16], `5d01b8e` docs(realtime): describe the result as contract 1.0 [K16]
- **Follow-ups:** K4 closed with K16 (its open part was the validation against the vendored examples). `config.propagation.n_medium` keeps its kernel name until K9 introduces the parameter set. `BackgroundModel.created_utc` still uses `+00:00` (not part of the contract; changing it would change new model ids only).

### 2026-11-18 21:53 CET — [K20] Phase ↔ height with explicit indices
- **Status:** done
- **Changes:**
  - `src/offaxisholo/reconstruction/fieldops.py`: `phase_to_height_um`, `height_to_phase_rad` (keyword-only, no default index, sign convention of G4 with `phase_sign`), parameter check
  - `tests/test_phase_height.py` (new): 13 tests
- **Tests:** `python -m pytest` (Python 3.12.3): 206 passed, 12 skipped (incl. golden and import hygiene).
- **Commits:** `906f9b8` feat(reconstruction): phase <-> height with explicit indices in fieldops [K20]
- **Follow-ups:** MIRA MI-51 imports or mirrors the two functions; the legacy positional `phase_to_height` (metres) and `HologramProcessor.phase_to_height` (default `n_medium = N_AIR`) stay for the offline path and could delegate later (P4).

### 2026-11-18 21:55 CET — [K19] Reference-mask rasteriser
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/reference_mask.py` (new): `reference_mask`, `pixel_positions_um`
  - `src/offaxisholo/realtime/__init__.py`: lazy export of `reference_mask`
  - `tests/realtime/test_reference_mask.py` (new): 13 tests
- **Tests:** `python -m pytest` (Python 3.12.3): 219 passed, 12 skipped. Correction to the K20 entry above: `tests/test_phase_height.py` has 11 tests, not 13.
- **Commits:** `2c2666d` feat(realtime): rasterise the a-priori reference mask from occupied_um [K19]
- **Follow-ups:** K8 can now compute the phase noise on the mask; DHMConnect DL-B4 calls it per capture. The image → stage orientation (possible flips of camera axes) is part of the calibration T104 / MI-41; until then identity.

### 2026-11-19 08:57 CET — [K8] Quality numbers
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/quality.py` (new): `reference_phase_noise_after_plane`, `reference_quality` (SA4 keys + warning), `median_metric`
  - `src/offaxisholo/realtime/core.py`: `OffAxisPipeline.set_reference_mask` (a-priori mask → border ring → whole field; drives piston and per-frame noise), `_noise_block` for the SNR, spectrum passed to the metrics
  - `src/offaxisholo/realtime/metrics.py`: per-frame metric `sideband_snr`
  - `src/offaxisholo/realtime/result.py`: `from_realtime` fills `reference_source`, `reference_fraction`, `phase_noise_rad`, `sideband_snr`; `min_reference_fraction` warning
  - `src/offaxisholo/realtime/api.py`: `ReconstructionSession.set_reference_mask`, `min_reference_fraction`; `reconstruct_frames(reference_mask=..., min_reference_fraction=...)`
  - `tests/realtime/test_quality.py` (new): 9 tests; `tests/realtime/test_contract.py`: the fixture uses a border ring → expects `border_ring`
  - `TODO.md`: K8 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest` (Python 3.12.3; incl. golden and import hygiene): 228 passed, 12 skipped; ruff, black clean. Known noise: plane + 0.05 rad Gaussian noise (wrapped at ±π) recovered within 5 %; camera noise 0.2 → 2.0 counts raises the phase noise > 2× and lowers the SNR > 2× (synthetic DHM).
- **Commits:** `0c4a3b8` feat(realtime): report reference, noise and sideband SNR quality [K8], plus the `docs(todo)` commit.
- **Follow-ups:** the SNR is only comparable between captures of the same geometry (block size `max(4, N/32)` at the Nyquist corner); DHMConnect DL-B4 passes the K19 mask per capture via `set_reference_mask`; `min_reference_fraction` comes from the parameter set (K9). To check on the DHM-PC (K14): cost of the extra block sum per frame (expected negligible).

### 2026-11-19 08:59 CET — [K15] Public API and documentation
- **Status:** done
- **Changes:**
  - `src/offaxisholo/_version.py` (new): `__version__` (distribution metadata), `git_revision()` (`git describe --always --dirty`, cached, 5 s timeout, None outside a working copy)
  - `src/offaxisholo/__init__.py`: re-exports both
  - `src/offaxisholo/realtime/__init__.py`: exports `reference_quality`, `reference_phase_noise_after_plane`, `default_versions`; docstring lists the entry points
  - `src/offaxisholo/realtime/result.py`: `default_versions` adds `offaxisholo_git`
  - `tests/test_version.py` (new): 3 tests
  - `README.md`: section "Product Interface"; OAH-E06 fixes (missing import, placeholder, stray fence)
  - `TODO.md`: K15 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest` (Python 3.12.3; incl. golden and import hygiene): 231 passed, 12 skipped; ruff, black clean.
- **Commits:** `99c143e` feat(realtime): add __version__, git revision and the public exports [K15], `4ae30d6` docs(readme): document the product interface of the realtime package [K15], plus the `docs(todo)` commit.
- **Follow-ups:** P13 (extended documentation) can build on the README section; on the DHM-PC (tagged release from GitHub, no working copy) `offaxisholo_git` is null — the version tag identifies the code there.

### 2026-11-19 10:26 CET — [K17] Frame gating for the sliding and EMA modes
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/accumulators.py`: `SlidingAccumulator.add(field, weight)` / `EMAAccumulator.add(field, weight)` with a 0/1 device weight; gated `n_effective` and `mean` (raise when no frame passed)
  - `src/offaxisholo/realtime/config.py`: `AveragingConfig.gate` (tuples normalised in `__post_init__`), `_validate_gate` (sliding / EMA only, metrics on, known metric, at least one bound, lower ≤ upper)
  - `src/offaxisholo/realtime/core.py`: `_metric_values` (was `_record_metrics`), `_gate_weight`, `gate`, `frame_gate()`; with a gate the metrics are computed before averaging
  - `src/offaxisholo/realtime/metrics.py`: `MetricsRecorder` keeps the gate weights, `weights()`
  - `src/offaxisholo/realtime/selection.py`: `threshold_reason` shared by the `threshold` policy and the gate
  - `src/offaxisholo/realtime/result.py`: gated records `used = False`, reason `"gated: …"`, `quality.n_frames_gated`, `n_frames_used` without gated frames
  - `src/offaxisholo/realtime/api.py`: docstring and error message
  - `tests/realtime/test_gating.py` (new): 19 tests (+ 2 CuPy tests skipped without CUDA)
  - `tests/realtime/test_metrics.py`: hot-path check names `_metric_values`, `_gate_weight`
  - `CLAUDE.md` (architecture, `selection.py` line), `TODO.md` (K17 to Done), `WORKLOG.md`: bookkeeping
- **Tests:** `python -m pytest` (Python 3.12.3, incl. golden and import hygiene): 250 passed, 14 skipped; ruff, black clean. Gated sliding (window = all frames) equals the block average of the accepted frames, gated EMA equals the EMA of the accepted frames (rtol 1e-10); bright frames (+20 counts offset) are rejected by `sideband_fraction ≥ 0.03`.
- **Commits:** `71e26ab` feat(realtime): gate frames on the device in sliding and EMA modes [K17], plus the `docs(todo)` commit. Branch `feat/k17-frame-gating`, not merged (the maintainer merges).
- **Follow-ups:** gate thresholds belong into the parameter set (K9) once the N-study (K13) gives values; DHMConnect DL-B10 (live mode) can set `averaging.gate`. To check on the DHM-PC (K14): the CuPy gating test (`-m gpu`). Note: black 26.5 would reformat `tests/realtime/test_api.py` and `tests/test_import_hygiene.py` (style drift, left unchanged).

### 2026-11-19 10:26 CET — [Phase 1] Phase summary
- **Status:** done
- **Changes:** none beyond the entries above (phase 1 todos K4, K16, K5, K2, K3, K6, K17, K7, K18, K8, K19 are done).
- **Tests:** `python -m pytest`: 250 passed, 14 skipped (GPU tests skipped on the office PC).
- **Commits:** see the K17 entry.
- **Follow-ups:** to check on the DHM-PC (K14): all `-m gpu` tests incl. the hot-path guards with metrics, quality and gating; cost of the per-frame metrics (quantile sort, SNR block) on the RTX A2000. Open in later phases: K12, K13 (phase 2), K14 (phase 3), K9, K10, K11 (phase 4).

### 2026-11-19 11:06 CET — [K10] z handling and focus sweep
- **Status:** partial
- **Changes:**
  - `src/offaxisholo/realtime/focus.py` (new): `amplitude_cv`, `refine_minimum`, `FocusSweep`, `AutofocusConfig`, `sweep_range`, `focus_sweep` (stored fields)
  - `src/offaxisholo/realtime/core.py`: `_propagate` (shared loop), `results` / `result` with `propagation_index`, transfer cache keyed by (shape, z, index), `focus_sweep` (uncached transfer functions)
  - `src/offaxisholo/realtime/result.py`: `propagation_index` from the kernel result meta
  - `src/offaxisholo/realtime/api.py`: `ReconstructionSession(autofocus=...)`, `result(..., propagation_index=...)`; `reconstruct_frames(propagation_index=..., autofocus=...)`
  - `src/offaxisholo/realtime/__init__.py`: lazy exports
  - `tests/realtime/test_focus.py` (new): 13 tests (defocused phase objects found within 0.1 µm, index scaling 1.5 ± 10 %, kernel = pure sweep, cache not grown, autofocus reported but not applied, structure ROI from the a-priori mask)
  - `tools/focus_study.py` (new): focus study on the data of `data/developed`, `data/print`
  - `CLAUDE.md`: architecture line for `focus.py`; `TODO.md`: K10 to In Progress with the result, new K22; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest` (Python 3.12.3, incl. golden and import hygiene): 244 passed, 12 skipped; ruff, black clean. Focus study (63x preset, step 0.25 µm, n = 1.0; whole field): print DOE1 −2.71, rect1 −2.01, stair1 −2.59, developed DOE1 −3.70, rect1 −2.79, stair1 −3.75 µm — reproduces `docs/reconstruction_order.md` §5b. Central-half ROI: print DOE1 −3.93, rect1 −1.08, stair1 −2.65; developed −3.66 / −3.26 / −3.69 µm. n = 1.508 (central half): print −6.00 (edge), −1.97, −3.96 µm. About 0.8 s per distance at 1024² double on the office PC.
- **Commits:** `c7ba13b` feat(realtime): add focus sweep and the propagation index per request [K10], `ca350ae` feat(tools): add the focus study script for real holograms [K10], plus the `docs(todo)` commit. Branch `feat/k10-focus-sweep` (from `Holo_HR`, independent of `feat/k17-frame-gating`), not merged.
- **Follow-ups:** K22 (default z per objective: 20x data, ROI rule, maintainer decision G4). The estimate is ROI-sensitive; nanofactorysystem T107 should evaluate the sweep on the corner markers only. DHMConnect DL-B4 note added (z with index, autofocus). Branches K17 and K10 both touch `core.py` / `api.py`; expect a small merge conflict in `OffAxisPipeline.push` / `ReconstructionSession.__init__` when both are merged.

### 2026-11-26 14:12 CET — [K12] Replay reader for experiment files and the raw archive
- **Status:** done
- **Changes:**
  - `src/offaxisholo/io/experiment.py` (new): `open_experiment`, `list_captures`, `read_capture` (`ExperimentCapture` with holograms, device, service job attributes, `FrameRecord`s), `read_products`, `list_groups`, `read_layer_product`, `read_raw_archive` (`RawFrames`, SHA-256 check), `resolve_raw_path`, `capture_frames`, `iter_dhm_captures`; `h5py` imported on first use, HDF5 file locking always off.
  - `tools/replay_experiment.py` (new): `replay()` and command line; background from a capture or a stored model (K7); optional `.npz` / `.json` output per capture.
  - `tests/realtime/test_replay_experiment.py` (new): the vendored nanofactorysystem example (captures, products, groups, legacy holograms, refused capture without frames), a synthetic file of the documented layout with a background, a legacy object capture and a service capture whose frames are in a raw archive file; replay equals `reconstruct_frames` within 1e-6 rad; command line.
  - `tests/fixtures/nanofactorysystem_dhm_example.h5` (new): copy of nanofactorysystem `test/storage/data/dhm_example/experiment.h5` (`c4f768d` there).
  - `tests/test_import_hygiene.py`: `offaxisholo.io.experiment` in the light-import list.
  - `pyproject.toml`: extra `io` (`h5py>=3.10`), `h5py` in `dev`.
  - `README.md`: experiment files and raw archive in "Product Interface".
  - `TODO.md`: K12 to Done. `WORKLOG.md`: this entry.
- **Tests:** fresh venv (Python 3.12, CPU): `python -m pytest` 272 passed, 14 skipped (incl. `test_offline_golden.py` and `test_import_hygiene.py`); pre-commit black + ruff passed.
- **Commits:** `3086217` feat(io): read experiment files and raw archives for replay [K12]; this docs(todo) commit.
- **Follow-ups:** K13 (N-study) can read archived captures with `capture_frames`; the layouts come from nanofactorysystem T83 / T79 and DHMConnect DL-B7 (cross-repository work package AP4, planning 2026-11-26).

### 2026-12-02 13:09 CET — [GUI-E1–E11] Todos from the review of the colleague's GUI software
- **Status:** done
- **Changes:**
  - `TODO.md`: Source: review of the colleague's GUI software (`Datentransfer/Software`) with the maintainer, results and decisions GUI-E1–E11 in `Code/Output_Software/` (files 40, 60, 70, 80). New L10 (shared Qt package `nfqt`, GUI-E1), K23 (intermediate stages for the GUI), K24 (stability map), K25 (point probes), K26 (UI metadata and units), K27 (progress / cancel), L11 (demodulation calibration editor), L12 (averaging / stability / probe panels), L13 (profiles and PSD), L14 (remote computation for embedded use, GUI-E2), L15 (optional EXE viewer) in phase 6; P19 (power budget) and P20 (subpixel study, GUI-E7) in phase B; notes on L0, L1, L3, L9; phase-plan rows; decided row GUI-E1–E11.
  - `WORKLOG.md`: this entry.
- **Tests:** none (todo files only, no code changed).
- **Commits:** this docs(todo) commit on branch `docs/gui-review-todos` (not merged, not pushed).
- **Follow-ups:** L0 now names the colleague's templates; the coordinate convention comes from nanofactorysystem T183.

### 2026-12-02 13:56 CET — [L10, L14] Maintainer answers of 2026-12-02
- **Status:** done
- **Changes:**
  - `TODO.md`: L14 records that a GUI started on its own computes on its own PC (remote only when embedded on the Work-PC or chosen); L10 records the proposal of a separate repository `nfqt` with base branch `main` (waiting for the maintainer).
  - `WORKLOG.md`: this entry.
- **Tests:** none (todo files only).
- **Commits:** this docs(todo) commit on branch `docs/gui-review-todos`.
- **Follow-ups:** the maintainer creates the `nfqt` remote.

### 2026-12-02 14:16 CET — [L10] nfqt repository created; axis rule
- **Status:** done
- **Changes:**
  - `TODO.md`: L10 records the repository `https://github.com/hannesrobben/nfqt` (cloned to `Code/nfqt`, base `main`); decided row GUI-E11 amended (document and check only, nothing fundamental changes).
  - `WORKLOG.md`: this entry.
- **Tests:** none (todo files only).
- **Commits:** this docs(todo) commit on branch `docs/gui-review-todos`.
- **Follow-ups:** none.

### 2026-12-02 16:23 CET — [K9] Parameter sets: file IO, hash and RealtimeConfig mapping
- **Status:** partial
- **Changes:**
  - `src/offaxisholo/config/parameter_set.py` (new): `load_parameter_set`, `save_parameter_set`, `parameter_set_hash`, `to_realtime_config`, `order_calibration_entry`, `order_from_parameter_set`.
  - `tests/realtime/test_parameter_set.py` (new): 7 tests.
  - `tests/contracts/ParameterSet.example.json`, `ParameterSet.schema.json` (new), `MANIFEST.json`: vendored from DHMConnect `61219fc`.
  - `TODO.md`: K9 to In Progress with done / remaining parts. `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest` (Python 3.14 venv, NumPy backend): 279 passed, 14 skipped; ruff and black clean on the new files.
- **Commits:** `337ccad` test(contracts): vendor the ParameterSet contract from DHMConnect [K9], `67dfd12` feat(config): load, save and map parameter sets to RealtimeConfig [K9], plus this docs(todo) commit.
- **Follow-ups:** remaining K9 items (see TODO.md); DHMConnect DL-B4a can use `to_realtime_config` as default `config_factory` (needs a stored order calibration or the order from the first capture).
### 2026-12-02 20:12 CET — [K23] Intermediate stages for the GUI (`demod_preview`)
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/preview.py` (new): `DemodPreview`, `demod_preview` (stages from `_demodulate_parts`, `_piston`, `push`, `compensated_field`, `result`).
  - `src/offaxisholo/realtime/__init__.py`: lazy export of both.
  - `tests/realtime/test_preview.py` (new): 5 tests (parity 1e-9 rad with the kernel path, float32 rounding against `reconstruct_frames`, stage consistency, Tukey window without piston, stored background model, no Qt / matplotlib import).
  - `CLAUDE.md`: `preview.py` in the realtime section.
  - `TODO.md`: K23 to Done. `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest` (Python 3.14 venv, NumPy backend): 284 passed, 14 skipped (GPU); `test_offline_golden.py` unchanged and passing; ruff and black clean.
- **Commits:** `8307147` feat(realtime): add demod_preview with the stages of one hologram [K23], plus the docs commit and this docs(todo) commit on `feat/k23-demod-preview`.
- **Follow-ups:** "equals `reconstruct_frames` within 1e-9 rad" holds for the double kernel path; the product result stores float32 phase, so against it only its rounding holds (noted in the Done entry). Merged into `Holo_HR` locally on the maintainer's session instruction (merge before the next branch).

### 2026-12-02 20:21 CET — [K26] UI metadata and units in the configuration classes
- **Status:** done
- **Changes:**
  - `src/offaxisholo/ui_meta.py` (new): `UI_KEYS`, `UNIT_SUFFIXES`, `COUNT_UNITS`, `ui`, `ui_field`, `field_ui`, `renamed_fields` (old field names as keyword, `replace` argument and attribute with a `DeprecationWarning`).
  - `src/offaxisholo/realtime/config.py`: UI metadata on every field; `PropagationConfig.z` → `z_m`, `DHMConfig.wavelength` → `wavelength_m`, `DHMConfig.pixel_pitch` → `pixel_pitch_m`; `from_dict` accepts the old keys with a warning.
  - `src/offaxisholo/realtime/focus.py`: `AutofocusConfig` metadata, `AUTOFOCUS_ROIS`. `src/offaxisholo/realtime/selection.py`: `SelectionPolicy` metadata.
  - `src/offaxisholo/realtime/core.py`, `result.py`, `src/offaxisholo/config/parameter_set.py`: new field names.
  - `tools/focus_study.py`, `tools/noise_vs_n.py`, `tests/benchmark_realtime.py`, `tests/realtime/synthetic_dhm.py`, `test_api.py`, `test_background.py`, `test_config.py`, `test_contract.py`, `test_core.py`, `test_focus.py`, `test_parameter_set.py`, `test_preview.py`, `test_replay_experiment.py`, `test_result.py`, `test_timing.py`: new field names.
  - `tests/realtime/test_ui_meta.py` (new): 26 tests (labels and keys, unit suffixes, choices, ranges against `validate`, defaults, deprecation path, JSON round trip with old keys, helpers).
  - `README.md`: example with `z_m`. `CLAUDE.md`: `config.py` bullet.
  - `TODO.md`: K26 to Done, new K28 (found during K26). `WORKLOG.md`: this entry.
  - `_system/OPERATION_CHANGES.md`, `.de.md` (outside Git): K26 entry (renamed fields, JSON keys, `config_hash`).
- **Tests:** `python -m pytest -W "error:.*K26:DeprecationWarning"` (Python 3.14 venv, NumPy backend): 310 passed, 14 skipped (GPU), no use of an old name left; `test_offline_golden.py` passes unchanged; ruff and black clean.
- **Commits:** `0c3161f` feat(config): add UI metadata and unit names to the configurations [K26], `c10c2fb` docs(config): document the unit names and UI metadata [K26], plus this docs(todo) commit on `feat/k26-ui-metadata`.
- **Follow-ups:** K28 (DHMConnect and MIRA tests still use `wavelength=` / `pixel_pitch=` and only warn; removal of the aliases is a maintainer decision). The limits in the metadata are the validated ranges; real working ranges for the GUI (e.g. eps_rel, z) are not measured yet.

### 2026-12-03 11:22 CET — [K13] N-study on replayed captures
- **Status:** partial (tool done; evaluation on real captures waits for captures with `keep_raw = all`)
- **Changes:**
  - `tools/noise_vs_n.py`: replay mode `--experiment … --capture … --background-capture … --config …` (frames through the K12 reader); `noise_table()` (subsets 1, 2, 4, … N × policies `all`, `robust`, `best_half`, optional `threshold`), `subset_sizes()`, `selection_policies()`, `reference_region()`, `format_noise_table()`, optional MIRA column (`mira.noise.reference_noise`, plane removed); `main(argv)`. Synthetic and folder modes unchanged.
  - `tests/realtime/test_noise_study.py` (new): 4 tests. `tests/realtime/test_replay_experiment.py`: N-study command line on the synthetic experiment file.
  - `CLAUDE.md`: commands list.
  - `TODO.md`: K13 to In Progress with the remaining gap. `WORKLOG.md`: this entry.
  - `_system/LAB_PC_CHECKS.md`, `.de.md` (outside Git): part C row K13 with the command; `_system/OPERATION_CHANGES.md`, `.de.md`: entry K13.
- **Tests:** targeted: `tests/realtime/test_noise_study.py`, `test_replay_experiment.py`, `tests/test_import_hygiene.py`, `tests/test_offline_golden.py` 43 passed; the noise tests also with MIRA on the path (kernel and MIRA noise agree to 1e-6). Synthetic mode run once by hand (unchanged output format).
- **Commits:** `8f314c1` feat(tools): noise against frame count per selection policy on replay [K13], `00dda51` test(tools): check the N-study on synthetic stacks and a replayed capture [K13], `a58b859` docs(tools): name the replay mode of the N-study [K13], plus this docs(todo) commit.
- **Follow-ups:** real-data evaluation (part C of the lab checks) gives the input for O3; K13 stays In Progress until then.

### 2026-12-03 11:32 CET — [K11] Unwrapping per tile and test plan K11-T
- **Status:** done (synthetic part of K11-T; the real-data part stays in `_system/LAB_PC_CHECKS.md` part C)
- **Changes:**
  - `src/offaxisholo/realtime/unwrapping.py`: `unwrap_tile()` → `TileUnwrap` (method, residues, consistency flag up to one offset, max congruence error, valid pixels; `quality()`), `residue_count()`, `CONSISTENCY_TOL_RAD`; `TemporalUnwrapper(reanchor_every=, reanchor_method=, max_mismatch_fraction=)` with `n_updates`, `reanchored`, `mismatch_fraction` (default unchanged).
  - `src/offaxisholo/realtime/__init__.py`: lazy exports `unwrap_tile`, `TileUnwrap`, `residue_count`.
  - `tools/unwrapping_k11t.py` (new): the synthetic K11-T study (5 structures × 3 Δn × 3 noise levels + missing / shifted layer; 5 methods; criterion) writing its section of the report.
  - `tests/realtime/test_tile_unwrapping.py` (new): 10 tests; `tests/realtime/test_unwrapping_k11t.py` (new): 3 tests.
  - `docs/realtime/unwrapping_comparison.md`: K11-T results (table, runtime, criterion) and findings. `CLAUDE.md`: unwrapping module.
  - `TODO.md`: K11 to Done, new K29 (guarded re-anchoring). `WORKLOG.md`: this entry.
- **Tests:** targeted: `tests/realtime` + `tests/test_import_hygiene.py` + `tests/test_offline_golden.py` 296 passed, 8 skipped (before the last lint fixes); after them the unwrapping tests, the tool tests and the hygiene test 38 passed. Study run: 55 sequences in ≈ 30 s (CPU, 128 × 128 px).
- **Commits:** `b1bd196` feat(realtime): unwrap one tile with quality data, re-anchor temporal [K11], `b859255` test(realtime): check tile unwrapping and temporal re-anchoring [K11], `2beb210` feat(tools): run the test plan K11-T on synthetic layer sequences [K11], `f684691` docs(unwrapping): record the synthetic K11-T results and findings [K11], plus this docs(todo) commit.
- **Follow-ups:** K29 (guarded re-anchor). Criterion on synthetic data: temporal not a general default (worse at 0.6 rad noise), but the method for steep walls with Δn ≥ 0.03; least squares not a default. Decision O5 stays with the maintainer after the real-data part. MIRA's stitching (MI-40) has its own per-tile unwrapping; `unwrap_tile` can replace it later (no change in MIRA now).

### 2026-12-03 11:36 CET — [K24] Pixel-wise stability map of a frame stack
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/accumulators.py`: `track_magnitude` for `BlockAccumulator`, `SlidingAccumulator`, `EMAAccumulator`; `mean_magnitude()`, `stability()`; `make_accumulator(..., track_magnitude)`.
  - `src/offaxisholo/realtime/core.py`: `OffAxisPipeline(stability=)`, `stability_map()`.
  - `src/offaxisholo/realtime/result.py`: `ReconstructionResult.stability` (float32), buffer `stability`, `from_realtime(include_stability=)`.
  - `src/offaxisholo/realtime/api.py`: output `"stability"` (session and `reconstruct_frames`).
  - `tests/realtime/test_stability_map.py` (new): 8 tests. `CLAUDE.md`.
  - `TODO.md`: K24 to Done. `WORKLOG.md`: this entry. DHMConnect `TODO.md`: new DL-A3c (contract description of the buffer).
- **Tests:** full `python -m pytest` (OffAxisHolo, CPU): 336 passed, 14 skipped (incl. golden, hygiene, contract tests).
- **Commits:** `6f7fed8` feat(realtime): pixel-wise stability map in the accumulators [K24], `da3b1fb` feat(realtime): stability map as optional output of a result [K24], `9412295` test(realtime): check the stability map against known phase noise [K24], `db34d8c` docs(realtime): describe the stability map [K24], plus this docs(todo) commit.
- **Follow-ups:** the map is computed in the hologram plane (crop grid) before compensation and propagation, i.e. it describes the frame-to-frame phase stability of the object field; the buffer name is to be added to the contract description in DHMConnect (DL-A3c) and re-vendored. GUI panel: L12.

### 2026-12-03 11:39 CET — [K25] Point probes with circular statistics
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/probes.py` (new): `sample_complex` (bilinear, complex; optional corner magnitude), `circular_stats`, `sliding_circular_mean`, `probe_series`, `ProbeStats` (`summary()`), `CANCEL_RATIO` = 0.1.
  - `src/offaxisholo/realtime/__init__.py`: lazy exports `probe_series`, `ProbeStats`. `tests/test_import_hygiene.py`: probes in `LIGHT_MODULES`.
  - `tests/realtime/test_probes.py` (new): 8 tests. `CLAUDE.md`.
  - `TODO.md`: K25 to Done. `WORKLOG.md`: this entry.
- **Tests:** targeted: `tests/realtime/test_probes.py`, `tests/test_import_hygiene.py` 30 passed.
- **Commits:** `0fb0a26` feat(realtime): point probes with circular statistics [K25], `2b7e364` test(realtime): check point probes on fields of known drift [K25], `aaeb15c` docs(realtime): describe the point probes [K25], plus this docs(todo) commit.
- **Follow-ups:** the cancellation test follows the colleague's rule on the interpolation corners (a uniform drift over many turns is not cancellation); template tracking of moving points is not part of it (fixed points). GUI plot: L12/L13.

### 2026-12-03 12:53 CET — [K27] Progress and cancel callbacks in long offline calls
- **Status:** done
- **Changes:**
  - `src/offaxisholo/progress.py` (new): `Progress`, `CancelToken`, `OperationCancelled` (interface of nanofactorysystem T187).
  - `src/offaxisholo/realtime/core.py`: `results(..., progress=, cancel=)`, `focus_sweep(..., progress=, cancel=)` (per distance).
  - `src/offaxisholo/realtime/api.py`: `reconstruct_frames(..., progress=, cancel=)` (per frame, result as last 10 %).
  - `tools/replay_experiment.py`: `replay(..., progress=, cancel=)` (per capture).
  - `src/offaxisholo/pipeline/reconstruction_pipeline.py`: `dialogs=` (`ask_yes_no`, `ask_open_file`) instead of tkinter in the interactive branch (default `_TkDialogs` = the former dialogs), `BACKGROUND_FILETYPES`, `run_reconstruction(progress=, cancel=)`.
  - `tests/test_progress_cancel.py` (new): 5 tests; `tests/realtime/test_replay_experiment.py`: replay progress / cancel. `CLAUDE.md`.
  - `TODO.md`: K27 to Done. `WORKLOG.md`: this entry.
- **Tests:** full `python -m pytest` (OffAxisHolo, CPU): 350 passed, 14 skipped; doctest of `progress.py`; replay tests 10 passed after the last addition.
- **Commits:** `b514b92` feat(progress): progress and cancel in long offline calls [K27], `ae04650` feat(pipeline): injectable dialogs and progress in the batch pipeline [K27], `eeef7f2` test(progress): check progress, cancel and injected dialogs [K27], `47ad8eb` docs(progress): describe progress, cancel and the dialog hook [K27], plus this docs(todo) commit.
- **Follow-ups:** `HologramProcessor.run` (golden reference) stays one step without inner progress. No operation change for the operator (defaults unchanged).

### 2026-12-03 12:56 CET — [P15] Zernike decomposition and radial PSD
- **Status:** done
- **Changes:**
  - `src/offaxisholo/analysis/__init__.py`, `wavefront.py`, `spectral.py` (new): `zernike_decompose`, `ZernikeFit`, `zernike_map`, `noll_to_nm`, `NOLL_NAMES`, `radial_psd`.
  - `tests/test_analysis.py` (new): 9 tests (1 skipped without MIRA; passes with MIRA on the path). `tests/test_import_hygiene.py`: `offaxisholo.analysis` light.
  - `CLAUDE.md`. `TODO.md`: P15 to Done. `WORKLOG.md`: this entry. MIRA `TODO.md`: signatures noted at MI-74 / MI-75.
- **Tests:** targeted: `tests/test_analysis.py`, `tests/test_import_hygiene.py` 31 passed, 1 skipped; PSD agreement with `mira.noise.radial_psd` 1 passed with MIRA on the path.
- **Commits:** `0af7e75` feat(analysis): Zernike decomposition and radial PSD as pure functions [P15], `abbe130` test(analysis): recover known Zernike coefficients and PSD properties [P15], `f9facbd` docs(analysis): describe the Zernike and PSD functions [P15], plus this docs(todo) commit.
- **Follow-ups:** the legacy script `attic/legacy_tests/test_zernike.py` was not available locally, so it was not reviewed. With the default aperture (centroid, farthest valid pixel) coefficients refer to that disc; pass `center` / `radius` for a fixed structure disc (MIRA maps the structure onto the unit disc).

### 2026-12-04 15:43 CET — [K30] Custom sideband filter in demod_preview
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/preview.py`: parameter `filter_mask`, helper `_use_filter`; refused with a stored `BackgroundModel`.
  - `tests/realtime/test_preview.py`: 3 tests.
  - `CLAUDE.md`: architecture line of `preview.py`.
  - `TODO.md`: K30 to Done. `WORKLOG.md`: this entry.
- **Tests:** `pytest tests/realtime/test_preview.py tests/test_import_hygiene.py tests/test_offline_golden.py`: 40 passed.
- **Commits:** `5236c1f` feat(realtime): accept a drawn sideband filter in demod_preview [K30], `4121c1f` docs: mention the filter_mask of demod_preview in CLAUDE.md [K30], plus this docs(todo) commit.
- **Follow-ups:** DHMConnect DL-B18 (pass the request's `filter_mask` to `demod_preview`; the engine keeps the raw background frames already).

### 2026-12-04 15:47 CET — [K29] Guarded re-anchoring of the temporal unwrapper
- **Status:** done
- **Changes:**
  - `src/offaxisholo/realtime/unwrapping.py`: `TemporalUnwrapper(guard=, max_region_fraction=)`, `replaced_fraction`, `_small_regions` (scipy `ndimage.label`, host, once per re-anchor).
  - `tests/realtime/test_tile_unwrapping.py`: 3 tests.
  - `tools/unwrapping_k11t.py`: method `temporal_guarded`, K29 criterion, table columns.
  - `docs/realtime/unwrapping_comparison.md`: regenerated K11-T results (earlier columns identical), section "K29".
  - `CLAUDE.md`: unwrapping line.
  - `TODO.md`: K29 to Done. `WORKLOG.md`: this entry.
- **Tests:** `pytest tests/realtime/test_tile_unwrapping.py tests/realtime/test_calibration_unwrapping.py tests/realtime/test_unwrapping_k11t.py tests/test_import_hygiene.py`: all passed; `python tools/unwrapping_k11t.py` (42 s): both K29 criteria yes.
- **Commits:** `08ead3e` feat(unwrapping): guard the re-anchoring of the temporal unwrapper [K29], `5e7ec33` docs(unwrapping): add the guarded re-anchor to the K11-T study [K29], plus this docs(todo) commit.
- **Follow-ups:** `max_region_fraction` (0.2 %) is a synthetic choice; check it with the real-data part of K11-T before O5 decides a default.

### 2026-12-04 18:50 CET — [P19] Power budget of the angular-spectrum propagation
- **Status:** done
- **Changes:**
  - `src/offaxisholo/reconstruction/numericalPropagation.py`: `POWER_WARNING_FRACTION`, `PropagationPowerWarning`, `power_outside_band`, `angularSpectrum(power_warning=)`.
  - `src/offaxisholo/realtime/core.py`, `src/offaxisholo/realtime/result.py`: lost power per result in the quality, warning.
  - `tests/realtime/test_propagation_power.py` (new): 4 tests.
  - `TODO.md`: P19 to Done. `WORKLOG.md`: this entry.
- **Tests:** `pytest tests/realtime tests/test_offline_golden.py tests/test_import_hygiene.py`: 325 passed, 8 skipped.
- **Commits:** `cad8568` feat(propagation): warn when the field power leaves the propagated band [P19], `b298604` feat(realtime): report the lost propagation power in the quality [P19], plus this docs(todo) commit.
- **Follow-ups:** `quality.propagation_power_lost_fraction` is a new optional quality key of `ReconstructionResult` (the contract allows further quality keys); DHMConnect's FakeEngine does not set it.

### 2026-12-04 18:50 CET — [P7] Rework the logger
- **Status:** done
- **Changes:**
  - `src/offaxisholo/log.py` (new): `make_logger`.
  - `tests/test_log.py` (new): 3 tests.
  - `TODO.md`: P7 to Done. `WORKLOG.md`: this entry.
- **Tests:** `pytest tests/test_log.py tests/test_import_hygiene.py`: 26 passed.
- **Commits:** `8edc478` feat(log): add a logger factory with levels and rotating files [P7], plus this docs(todo) commit.
- **Follow-ups:** the existing callers (`ReconstructionPipeline`, `HologramProcessor`) keep `get_logger`; switching them is optional and changes their log output.

### 2026-12-04 18:51 CET — [B3] Split the dependencies (gui extra)
- **Status:** partial
- **Changes:**
  - `pyproject.toml`: extra `gui` (PySide6 ≥ 6.10, pyqtgraph ≥ 0.13.7).
  - `TODO.md`: B3 "Already done" extended. `WORKLOG.md`: this entry.
- **Tests:** `pip install --dry-run "PySide6>=6.10" "pyqtgraph>=0.13.7"` on Python 3.14.10: resolves.
- **Commits:** `6b5ecf4` build: add the gui extra (PySide6, pyqtgraph) [B3], plus this docs(todo) commit.
- **Follow-ups:** still open in B3: the `live` extra (needs the install source of `dhmconnect`), the `offaxisholo-gui` script (with L1), the install check on the DHM-PC (DL-H1 / K14).

### 2026-12-04 19:03 CET — [P9] Decide on the "full reconstruction" flag of Hologram
- **Status:** done
- **Changes:**
  - `src/offaxisholo/reconstruction/hologram_class.py`: comment on `finished_reconstruction`; `set_full_reconstruction` deprecated with docstring.
  - `tests/test_hologram_flags.py` (new): 2 tests.
  - `TODO.md`: P9 to Done. `WORKLOG.md`: this entry.
- **Tests:** `pytest tests/test_hologram_flags.py tests/test_offline_golden.py tests/test_import_hygiene.py`: 34 passed.
- **Commits:** `b4f0479` refactor(reconstruction): deprecate Hologram.set_full_reconstruction [P9], plus this docs(todo) commit.
- **Follow-ups:** removing the setter is a later release decision.

### 2026-12-04 19:04 CET — [P8] Further propagation algorithms (Fresnel)
- **Status:** done
- **Changes:**
  - `src/offaxisholo/reconstruction/fresnel.py` (new), `tests/test_fresnel.py` (new, 4 tests), `docs/propagation_methods.md` (new).
  - `TODO.md`: P8 to Done. `WORKLOG.md`: this entry.
- **Tests:** `pytest tests/test_fresnel.py`: 4 passed.
- **Commits:** `fa78b25` feat(propagation): add the Fresnel transfer function for comparison [P8], plus this docs(todo) commit.
- **Follow-ups:** the further methods of the SPIE Photonics West talk need the talk material (not in the repository).

### 2026-12-04 19:08 CET — [P14] LaTeX export of functions
- **Status:** done
- **Changes:**
  - `tools/latex_formulas.py` (new), `tests/test_latex_formulas.py` (new, 4 tests, the latexify one skipped without latexify), `docs/latex_export.md` (new).
  - `TODO.md`: P14 to Done. `WORKLOG.md`: this entry.
- **Tests:** `pytest tests/test_latex_formulas.py`: 3 passed, 1 skipped; the tool ran in a Python 3.11 scratch environment with latexify-py 0.4.4.
- **Commits:** `56aab12` docs(tools): evaluate latexify and export the core formulas as LaTeX [P14], plus this docs(todo) commit.
- **Follow-ups:** none.

### 2026-12-05 11:22 CET — [K28, P20] Record the maintainer decisions of 2026-12-05
- **Status:** done
- **Changes:**
  - `TODO.md`: decisions K28 (old JSON keys readable, aliases removed after a release) and P20 (study) in Decided and in the todos
- **Tests:** none (documentation only)
- **Commits:** `8c4bb73` docs(todo): record the maintainer decisions of 2026-12-05 [K28, P20]
- **Follow-ups:** the decided todos can now be implemented (see `_system/OFFENE_ENTSCHEIDUNGEN_2026-12-05.md`)

### 2026-12-05 11:44 CET — [L0] Design the GUI
- **Status:** partial (design written, waiting for maintainer approval)
- **Changes:**
  - `docs/gui/DESIGN.md` (new): GUI design with screens, architecture, ImageSource, compute location, templates, napari evaluation, nfqt scope, open points G1–G8
  - `TODO.md`: L0 moved to Blocked (waiting for approval)
- **Tests:** none (documentation only)
- **Commits:** `652ba26` docs(gui): add the design of the OffAxisHolo GUI [L0]
- **Follow-ups:** approval of G1–G8; then L10, L1, L9, L2 …; the legacy `DHM_User_Interface` was not found on this PC (G6)

### 2026-12-05 12:54 CET — [L0] Approve the GUI design
- **Status:** done
- **Changes:**
  - `docs/gui/DESIGN.md`: status approved 2026-12-05 12:54 CET, decisions recorded
  - `TODO.md`: L0 moved to Done; L5 note (part of version 0)
- **Tests:** none (documentation only)
- **Commits:** `b833d25` docs(gui): approve the GUI design with the maintainer's decisions [L0]
- **Follow-ups:** L10 (nfqt) and L1 can start

### 2026-12-05 13:04 CET — [L10] Create the shared Qt package `nfqt`
- **Status:** done
- **Changes:**
  - `TODO.md`: L10 moved to Done (work happened in the repository `Code/nfqt`, see its WORKLOG)
- **Tests:** nfqt: 36 passed (offscreen pytest-qt)
- **Commits:** nfqt `faf407e`, `34211ca`, `0db7382`, `811e947`
- **Follow-ups:** L1 (skeleton) builds on nfqt; the master plan entry comes with nanofactorysystem T200

### 2026-12-05 13:08 CET — [L1] Application skeleton
- **Status:** done
- **Changes:**
  - `pyproject.toml`: entry point
  - `src/offaxisholo/gui/{__init__,__main__,app,models}.py` (new): skeleton
  - `tests/gui/{conftest,test_app,test_models}.py` (new), `tests/test_import_hygiene.py`: tests
  - `TODO.md`: L1 moved to Done
- **Tests:** GUI venv (Python 3.14, PySide6 6.12.1, nfqt): tests/gui + tests/test_import_hygiene.py → 33 passed
- **Commits:** `fd3d1ad`, `ed65c96`, `4ecbf66`
- **Follow-ups:** L9 (sources), L2 (views)

### 2026-12-05 13:18 CET — [L9] Image source input abstraction
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/sources.py` (new)
  - `tests/gui/test_sources.py` (new)
  - `TODO.md`: L9 moved to Done
- **Tests:** GUI venv: tests/gui + tests/test_import_hygiene.py → 53 passed
- **Commits:** `b88edf4`, `62b28ed`, `05351d7`
- **Follow-ups:** L14 adds the remote compute capability

### 2026-12-05 13:18 CET — [L2] Image views
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/{compute,display,controller}.py` (new)
  - `src/offaxisholo/gui/panels/{__init__,views}.py` (new)
  - `tests/gui/{conftest,test_display,test_views}.py`
  - `TODO.md`: L2 moved to Done
- **Tests:** GUI venv: tests/gui + tests/test_import_hygiene.py → 53 passed
- **Commits:** `6973eab`, `5ca4116`, `05351d7`
- **Follow-ups:** L3 wires sources, parameter sets and export into the main window

### 2026-12-05 13:18 CET — [L11] Demodulation calibration editor
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/panels/demod.py` (new)
  - `TODO.md`: L11 moved to Done
- **Tests:** GUI venv: tests/gui + tests/test_import_hygiene.py → 53 passed
- **Commits:** `cf37b41`, `05351d7`
- **Follow-ups:** the mask size is not written to the parameter set (contract mask mapping: circle size_px only, K9)

### 2026-12-05 13:25 CET — [L3] Offline analysis
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/{export,workspace}.py` (new), `gui/panels/parameters.py` (new)
  - `src/offaxisholo/gui/{compute,controller,display,app}.py`: re-propagation, workspace
  - `tests/gui/test_panel_workspace.py` (new)
  - `TODO.md`: L3 moved to Done
- **Tests:** GUI venv: tests/gui + tests/test_import_hygiene.py → 61 passed (live against the simulated DHMConnect service)
- **Commits:** `d450d97`, `53754e4`, `d23ab02`, `e0b3fda`
- **Follow-ups:** with a remote source the z slider goes through L14

### 2026-12-05 13:25 CET — [L5] Live mode
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/live.py` (new), `gui/panels/source.py` (new)
  - `src/offaxisholo/gui/sources.py`: live products
  - `TODO.md`: L5 moved to Done
- **Tests:** GUI venv: tests/gui + tests/test_import_hygiene.py → 61 passed (live against the simulated DHMConnect service)
- **Commits:** `d450d97`, `2f26330`, `e0b3fda`
- **Follow-ups:** real source after DHMConnect DL-H1 / DL-H2 (lab)

### 2026-12-05 13:26 CET — [L7] GUI tests
- **Status:** done
- **Changes:**
  - `TODO.md`: L7 moved to Done (the tests came with L1–L5)
- **Tests:** with Qt: 61 passed; with PySide6 / pyqtgraph / pytest-qt / nfqt blocked: 42 passed, Qt tests ignored
- **Commits:** `4ecbf66`, `05351d7`, `e0b3fda`
- **Follow-ups:** –

### 2026-12-05 13:29 CET — [L13] Line profiles and spectrum analysis
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/panels/analysis.py` (new), `gui/compute.py`, `gui/workspace.py`
  - `tests/gui/test_panel_analysis.py` (new)
  - `TODO.md`: L13 moved to Done
- **Tests:** GUI venv: tests/gui → 41 passed
- **Commits:** 97e2c11 5ea98ba 
- **Follow-ups:** –

### 2026-12-05 13:29 CET — [L12] Averaging, stability-map and point-probe panels
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/panels/analysis.py` (new)
  - `TODO.md`: L12 moved to Done
- **Tests:** GUI venv: tests/gui → 41 passed
- **Commits:** 97e2c11 5ea98ba 
- **Follow-ups:** –

### 2026-12-05 13:31 CET — [L4] Experiment browser
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/panels/browser.py` (new), `gui/workspace.py`
  - `tests/gui/test_panel_browser.py` (new), `test_panel_workspace.py`
  - `TODO.md`: L4 moved to Done
- **Tests:** GUI venv: tests/gui → 45 passed
- **Commits:** 496f2f9 6d95e13 
- **Follow-ups:** –

### 2026-12-05 13:34 CET — [L14] Remote computation for embedded use
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/{compute,controller,display,app}.py`
  - `tests/gui/test_panel_remote.py` (new), `test_models.py`
  - `TODO.md`: L14 moved to Done
- **Tests:** GUI venv: tests/gui → 51 passed
- **Commits:** 981c5fb 232cf6a 
- **Follow-ups:** nanofactorysystem T199 embeds the views with RemoteCompute

### 2026-12-05 13:36 CET — [L8] User guide
- **Status:** done
- **Changes:**
  - `docs/gui/USER_GUIDE.md`, `docs/gui/img/*.png`, `tools/gui_screenshots.py` (new)
  - `TODO.md`: L8 moved to Done
- **Tests:** screenshots rendered; GUI tests 51 passed after the nfqt fix
- **Commits:** `f4edcc2`
- **Follow-ups:** –

### 2026-12-05 13:36 CET — [L15] Optional EXE of the offline viewer
- **Status:** partial
- **Changes:**
  - `docs/gui/EXE.md` (new)
  - `TODO.md`: L15 status
- **Tests:** none (build not run)
- **Commits:** `bbbb5ef`
- **Follow-ups:** run the build and fill in the test protocol

### 2026-12-05 17:01 CET — [K28] Remove the deprecated field names — blocked
- **Status:** blocked
- **Changes:**
  - `TODO.md`: K28 moved to Blocked (no release with the warning yet)
- **Tests:** none (bookkeeping)
- **Commits:** see the docs(todo) commit of this entry
- **Follow-ups:** after the first tagged release: remove `renamed_fields` aliases, keep reading the old JSON keys

### 2026-12-05 17:05 CET — [P20] Study subpixel carrier and residual tilt — synthetic part
- **Status:** partial
- **Changes:**
  - `tools/subpixel_carrier_study.py`, `docs/realtime/subpixel_carrier_study.md` (new)
  - `TODO.md`: P20 status
- **Tests:** study run (synthetic)
- **Commits:** `2a98ce3`
- **Follow-ups:** real part with K9

### 2026-12-05 17:44 CET — [nfqt Q4] MainWindow built on nfqt.app.AppWindow
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/app.py`: `MainWindow` subclasses `nfqt.app.AppWindow`; keeps `AppState` (state hooks), Source menu, About, logged status messages, workspace shutdown hook; object name unchanged
- **Tests:** `tests/gui` 51 passed (unchanged), `tests/test_import_hygiene.py` 25 passed
- **Commits:** `2596264` refactor(gui): build MainWindow on nfqt.app.AppWindow [Q4]
- **Follow-ups:** none (needs nfqt `ed7d3f1` or later)

### 2026-12-05 21:43 CET — [P6] Image data export without matplotlib
- **Status:** partial (plot rework open)
- **Changes:**
  - `src/offaxisholo/io/image_export.py` (new): `export_data_image`, `read_data_image`
  - `tests/test_image_export.py` (new): 6 tests
  - `CLAUDE.md`: architecture entry; `TODO.md`: P6 status
- **Tests:** `tests/test_image_export.py` + `tests/test_import_hygiene.py` 31 passed
- **Commits:** `3f1f7ba` feat(io): export maps as image data without matplotlib [P6]
- **Follow-ups:** plot rework in the style of the visualization scripts (needs the maintainer's style choice)

### 2026-12-05 21:44 CET — [P1] DataLoader array input
- **Status:** partial (container comparison open)
- **Changes:**
  - `src/offaxisholo/io/loader.py`: numpy array input, shared `_prepare_image`
  - `tests/test_loader_array.py` (new): 3 tests
  - `TODO.md`: P1 status
- **Tests:** new tests + `tests/test_offline_golden.py` + import hygiene 37 passed
- **Commits:** `bf4c89a` feat(io): accept numpy arrays in DataLoader [P1]
- **Follow-ups:** what the old docker script compared in `.zdc` containers (maintainer)

### 2026-12-06 01:03 CET — [P1] Load .zdc containers with their reconstruction metadata
- **Status:** done
- **Changes:**
  - `src/offaxisholo/io/zdc.py` (new): `read_zdc()` → `ZdcCapture` (frames as one stack, metadata: type, shape, bit depth, wavelength, sensor pixel, magnification, sample pixel = sensor / magnification, Koala pixel only reported (B17), NA, objective, location, capture times)
  - `tests/test_zdc_loader.py` (new): 3 tests (DHM and camera containers, refused containers)
  - `CLAUDE.md`: `io/zdc.py`
  - `TODO.md`: P1 → Done; P4 proposal and P6 explanation recorded
- **Tests:** `tests/test_zdc_loader.py` 3 passed (targeted; `DataLoader` unchanged, golden not affected)
- **Commits:** `9ee8b29` feat(io): load .zdc capture containers with their reconstruction metadata [P1], `7625e99` docs(io): describe read_zdc [P1]
- **Follow-ups:** P4 (maintainer to confirm the proposal: hologram-quality methods stay in offaxisholo core), P6 (style template)

### 2026-12-06 01:03 CET — [L15] Build the offline viewer EXE
- **Status:** partial (test protocol on a PC without Python open)
- **Changes:**
  - `tools/exe/offaxisholo_viewer.py` (new): PyInstaller entry (the relative import of `gui/__main__.py` fails when frozen)
  - `docs/gui/EXE.md`: working build commands; build of 2026-12-06 (PyInstaller 6.22.3, Python 3.14.10, 412 MB, archive SHA-256 `e368d4ef…f7c1`), smoke test
  - `TODO.md`: L15 status
- **Tests:** smoke test: the EXE starts on the build PC and shows the main window after 25 s, no error dialog
- **Commits:** `ad8bffa` build(gui): build the offline viewer EXE and record the build [L15]
- **Follow-ups:** test protocol of `docs/gui/EXE.md` on a PC without Python (maintainer); build output in `Code/_exe_build/` (not versioned)

### 2026-12-06 09:22 CET — [P6] Plot style, single plots and reconstruction debug plot
- **Status:** done
- **Changes:**
  - `src/offaxisholo/visualization/__init__.py` (new): public plotting API
  - `src/offaxisholo/visualization/style.py` (new): `PlotStyle`, `resolve_style`, colour limits, font hierarchy, scale bar, saving; field names shared with `mira.visualization.style`
  - `src/offaxisholo/visualization/plots.py` (new): `plot_image`, `plot_image_with_profile`, `plot_height_map`
  - `src/offaxisholo/visualization/debug.py` (new): `plot_reconstruction_debug`, `reconstruction_parameters`
  - `src/offaxisholo/reconstruction/plotter_class.py`: `DHMPlotter.plot_debug` (other defaults unchanged)
  - `src/offaxisholo/reconstruction/processor_class.py`: `plot_reconstruction(mode="debug", **settings)`; settings in other modes raise
  - `tests/test_visualization.py` (new): 8 tests
  - `CLAUDE.md`: architecture entry
  - `TODO.md`: P6 → Done
- **Tests:** `tests/test_visualization.py` 8 passed; full suite 456 passed, 15 skipped (golden and import hygiene included). Debug and profile plots checked visually on the golden synthetic hologram. black / ruff not run (not installed in the available venvs).
- **Commits:** `3d5fb66` feat(visualization): add PlotStyle, single plots and debug plot [P6], `715905f` docs(claude): describe offaxisholo.visualization [P6]
- **Follow-ups:** MIRA counterpart MI-100 (same `PlotStyle` fields, detection debug plot). Optional later: the old overview plots of `DHMPlotter` could take a `PlotStyle` too (defaults must stay).

### 2026-12-06 12:14 CET — [P4] Hologram preprocessing module and processor setters
- **Status:** done (filter choice moved to P21)
- **Changes:**
  - `src/offaxisholo/preprocessing/__init__.py` (new): filter registry, `apply_filters`, `describe_filters`
  - `src/offaxisholo/reconstruction/processor_class.py`: filters as step 0 on object and background hologram (copies), `hologram_preprocessed`, `usedFilter` in the metadata, `set_dhm_dict`, `set_material_dict`, `available_filters` from the registry
  - `tests/test_preprocessing.py` (new): 5 tests
  - `CLAUDE.md`: architecture entry
  - `TODO.md`: P4 → Done, new P21 (first filters)
- **Tests:** `test_preprocessing.py`, `test_offline_golden.py`, `test_import_hygiene.py`, `test_visualization.py`: 47 passed (golden unchanged)
- **Commits:** `fd93571` feat(preprocessing): add hologram filter module and processor setters [P4], `99d56ef` docs(claude): describe offaxisholo.preprocessing [P4]
- **Follow-ups:** P21 (maintainer chooses the first filters)

### 2026-12-06 12:18 CET — [P2] StructureContainer usable, its DHM parameters used
- **Status:** done
- **Changes:**
  - `src/offaxisholo/io/structure.py`: author / e-mail handling on creation (cause of the "metadata error" of the old note), `dhm_params` in library keys (camelCase and snake_case objective keys, pixel pitch sensor / magnification, Koala fallback with warning, hard-coded 63x pitch removed, unstored values left out)
  - `src/offaxisholo/io/loader.py`: f-string of the `get_dhm_params` error message
  - `src/offaxisholo/pipeline/reconstruction_pipeline.py`: `_use_container_parameters` (container over preset, explicit dictionary over container)
  - `tests/test_structure_container.py` (new): 6 tests incl. a full reconstruction from a container
  - `CLAUDE.md`, `TODO.md`: P2 → Done
- **Tests:** structure, zdc, loader, import hygiene, golden: 46 passed
- **Commits:** `b375b4d` fix(io): make StructureContainer usable and use its DHM parameters [P2], `2da13f2` docs(claude): describe StructureContainer parameters [P2]
- **Follow-ups:** none; no real StructureContainer files found on this PC (verification with synthetic containers only)

### 2026-12-06 12:23 CET — [P3] Material presets from the registry export
- **Status:** done
- **Changes:**
  - `src/offaxisholo/config/material_registry.py` (new): read the registry export, map states to preset keys, write presets
  - `src/offaxisholo/config/presets.py`: material presets discovered from the folder, warning for hand-written presets
  - `src/offaxisholo/config/Background_preset/SZ2080.json`: regenerated (1.52 / 1.508 as before; unused placeholder fields dropped)
  - `src/offaxisholo/reconstruction/processor_class.py`: `refractiveIndex` in DHM parameters → DeprecationWarning, used only without a material index
  - `tools/generate_material_presets.py` (new), `tests/contracts/material_registry.example.json` (new; export of the nanofactorysystem seed `config/material_seed.csv` made with `MaterialRegistry.export_json`)
  - `tests/test_material_presets.py` (new): 7 tests
  - `CLAUDE.md`, `TODO.md`: P3 → Done
- **Tests:** full suite 474 passed, 15 skipped (second run; the first run had one failure of `tests/gui/test_app.py::test_run_job_one_per_area_progress_and_cancel`, which passes alone and on the base branch: timing-dependent, not related)
- **Commits:** `f656a6f` feat(config): generate material presets from the registry export [P3], `9be1607` docs(claude): describe the generated material presets [P3]
- **Follow-ups:** watch the flaky GUI job test

### 2026-12-06 12:31 CET — [P17] Numerical aberration compensation, synthetic part
- **Status:** partial (real-data comparison open)
- **Changes:**
  - `src/offaxisholo/reconstruction/numerical_compensation.py` (new): `fit_aberration`, `compensate_numerically`, `NumericalCompensation`
  - `src/offaxisholo/reconstruction/processor_class.py`: `compensation_mode="ZernikePolynomial"` with `compensation_options`, works without background hologram, `numerical_compensation` attribute, metadata label
  - `tools/numerical_compensation_study.py` (new), `docs/numerical_compensation_study.md` (new), `docs/reconstruction_order.md` §6
  - `tests/test_numerical_compensation.py` (new): 4 tests
  - `TODO.md`: P17 status
- **Tests:** numerical compensation, golden, preprocessing, visualization: 26 passed
- **Commits:** `a5d13c2` feat(reconstruction): numerical aberration compensation without background [P17], `1176ec5` docs(reconstruction): report the synthetic numerical compensation study [P17]
- **Follow-ups:** real holograms (none on this PC); enable the mode in `ReconstructionPipeline`
- **Correction:** the timestamp of this entry is wrong; system time was 2026-12-06 12:27 CET.

### 2026-12-06 12:32 CET — [P13] Usage guide and Sphinx API reference
- **Status:** done
- **Changes:**
  - `docs/library/USAGE.md` (new): usage guide of the offline library with runnable examples
  - `docs/api/conf.py`, `index.rst`, `offline.rst`, `io_config.rst`, `realtime.rst`, `analysis.rst` (new): Sphinx reference
  - `tests/test_usage_examples.py` (new): runs every `python` block of the guide
  - `src/offaxisholo/visualization/debug.py`: default figure size also with a style (bug of P6)
  - `src/offaxisholo/config/material_registry.py`, `src/offaxisholo/visualization/plots.py`: docstrings that broke the build
  - `pyproject.toml` (extra `docs`), `README.md` (section "Offline Library"), `.gitignore` (`docs/api/_build/`)
  - `TODO.md`: P13 → Done
- **Tests:** usage examples, visualization, material presets: 16 passed. Sphinx 9.2 build (scratch venv outside the repository): HTML written, 62 warnings from older docstrings.
- **Commits:** `1fca28e` fix(visualization): keep the debug figure size when a style is given [P6], `965d818` docs(library): add usage guide and Sphinx API reference [P13], `cca677a` docs(api): fix docstrings that broke the Sphinx build [P13]
- **Follow-ups:** optional cleanup of the RST formatting of the older docstrings (warnings list from the Sphinx build)

### 2026-12-06 14:02 CET — [P21, K28] Maintainer decisions of 2026-12-06
- **Status:** done
- **Changes:**
  - `TODO.md`: P21 filters chosen (median, Gaussian, hot pixel; speckle reduction stays MIRA fusion), K28 closed (aliases kept)
- **Tests:** none (todo bookkeeping only)
- **Commits:** see `docs(todo): record the maintainer decisions of 2026-12-06`
- **Follow-ups:** overview of open decisions, data and lab tests in `_system/UEBERSICHT_LABOR_DATEN_ENTSCHEIDUNGEN_2026-12-06.md`

### 2026-12-06 18:30 CET — [P22] Speckle fusion of several positions
- **Status:** done
- **Changes:**
  - `src/offaxisholo/reconstruction/speckle_fusion.py` (new): two-stage sub-pixel registration, Fourier shift, fusion with piston / tilt / reference mask / min_count / iterations, `fuse_processors`, `FusionResult`
  - `tests/test_speckle_fusion.py` (new): synthetic tests incl. camera-fixed speckle with 9 positions and CuPy parity (gpu)
  - `docs/library/USAGE.md`: section 9 speckle fusion (later sections renumbered); `docs/api/offline.rst`: module entry
  - `CLAUDE.md`: architecture entry, scope exception in system context and rule 7
  - `TODO.md`: decision P22, P22 → Done, P21 note updated, new P23 (real data, protocol D)
- **Tests:** `tests/test_speckle_fusion.py` 13 passed, 1 skipped (gpu); `test_offline_golden.py`, `test_import_hygiene.py`, `test_usage_examples.py` passed. black / ruff not installed in the test venv.
- **Commits:** `82c38d3` feat(reconstruction): add speckle fusion of shifted fields [P22], `e5da55f` docs(reconstruction): document the speckle fusion and its scope [P22]
- **Follow-ups:** P23 (real data); MIRA MI-103 (use or mirror the kernel)

### 2026-12-06 18:38 CET — [P21] Median, Gaussian and hot-pixel hologram filters
- **Status:** done
- **Changes:**
  - `src/offaxisholo/preprocessing/filters.py` (new): `median`, `gaussian`, `hot_pixel`, `hot_pixel_map`
  - `src/offaxisholo/preprocessing/__init__.py`: built-ins registered; array options summarised in `describe_filters`
  - `tests/test_hologram_filters.py` (new): filters, map, processor and pipeline runs, CuPy parity (gpu)
  - `docs/library/USAGE.md` §8, `CLAUDE.md`: documentation
  - `TODO.md`: P21 → Done, new P24 (real data), phase plan row B
- **Tests:** filters, preprocessing, usage examples, golden, import hygiene: 57 passed, 1 skipped (gpu)
- **Commits:** `d8f5bd2` feat(preprocessing): add median, Gaussian and hot-pixel hologram filters [P21], `7847ffc` docs(preprocessing): document the built-in hologram filters [P21]
- **Follow-ups:** P24; the golden base needs dark and flat frames per camera / objective (added to the data document)

### 2026-12-06 19:05 CET — [P17] Numerical compensation in ReconstructionPipeline
- **Status:** partial (P17 stays open for real holograms)
- **Changes:**
  - `src/offaxisholo/pipeline/reconstruction_pipeline.py`: `compensation_method="ZernikePolynomial"` works (constructor, dialog, run, data loading)
  - `tests/test_numerical_compensation.py`, `tests/test_progress_cancel.py`: pipeline tests
  - `docs/library/USAGE.md` §7; `TODO.md`: P17 status
- **Tests:** numerical compensation, progress / dialogs, golden, import hygiene: 44 passed
- **Commits:** `12d6132` feat(pipeline): enable the numerical compensation in ReconstructionPipeline [P17]
- **Follow-ups:** real pairs from the golden base

### 2026-12-07 16:54 CET — [L16, L17, L18, L19] GUI usability fixes after the maintainer's test
- **Status:** done (maintainer check on the real screen open: L22)
- **Changes:**
  - `src/offaxisholo/gui/*.py`, `src/offaxisholo/gui/panels/*.py`, `tests/gui/*.py`: formatted once with black / ruff (maintainer decision; the GUI was never formatted and blocked the pre-commit hook)
  - `src/offaxisholo/gui/workspace.py`: panel buttons connected (L16), scrolling docks (L17), preset restore / detection and export id (L18)
  - `src/offaxisholo/gui/presets.py` (new): library DHM presets → `RealtimeConfig` (L18)
  - `src/offaxisholo/gui/panels/parameters.py`: preset box, automatic order location, `source_id` (L18)
  - `src/offaxisholo/gui/models.py`: `AppState.preset` (L18)
  - `src/offaxisholo/gui/controller.py`: `checklist()`, `state_changed`, problem texts (L19)
  - `src/offaxisholo/gui/panels/source.py`: Reconstruction box with checklist and Reconstruct button (L19)
  - `src/offaxisholo/config/DHM_preset/Zeiss_63x.json`: `propagationDistance` 1.1e-7 → −2e-6 m (maintainer decision); `CLAUDE.md`: hardware fact
  - `tests/gui/test_presets.py` (new), `tests/gui/test_panel_workspace.py`: click test, preset workflow, checklist
  - `docs/gui/USER_GUIDE.md`, `docs/gui/EXE.md`: three-step workflow
  - `TODO.md`: L16–L19 done, new L20–L22
  - nfqt (own repository, branch `feat/q5-fit-screen`): scrolling docks, `fit_to_screen` (Q5)
- **Tests:** `tests/gui` + `tests/test_import_hygiene.py` 83 passed (offscreen, pytest-qt installed into the venv); all other tests 458 passed, 18 skipped; nfqt 43 passed. Real data: `dhm_Hollow_rectangle_0_after.zdc` with `_before.zdc` as background: preset Zeiss 63x detected, order (−263, 245), reconstruction shown, unwrapped phase −8.3 … 8.0 rad. Measured: window minimum 1622 × 1124 px before, about 345 × 410 px after.
- **Commits:** `3ced623` chore(gui): format the GUI package and its tests with black and ruff [L17], `e6ef872` fix(gui): connect the open, background, parameter-set and save buttons [L16], `3916e02` fix(gui): let every panel dock scroll so the window fits the screen [L17], `055a04d` feat(config): set the Zeiss 63x propagation distance to -2 um [L18], `7d79d43` feat(gui): choose a library DHM preset instead of a parameter set [L18], `ae3d77b` feat(gui): show a readiness checklist and a Reconstruct button [L19], `61ab826` docs(gui): describe the three-step workflow with presets [L18, L19]; nfqt `c2cf201`
- **Follow-ups:** L20 (flaky run_job test), L21 (pytest-qt for GUI tests), L22 (maintainer check); merge nfqt `feat/q5-fit-screen` together with this branch (the GUI needs `add_dock(scroll=)`); a full GUI test run once hung for 10 min and could not be reproduced (three later runs 12–21 s)

### 2026-12-09 19:02 CET — [L0, K28] Master plan v0.6 copy, CLAUDE.md facts, K28 decided row
- **Status:** done
- **Changes:**
  - `docs/system/SOFTWARE_PLAN_OVERVIEW.md`: byte-identical copy of the master v0.6 (GUI-E5/E6 in §12, milestone state in §8)
  - `CLAUDE.md`: Python ≥ 3.12; product interface and GUI described as existing; architecture adds `gui/`, `config/parameter_set.py`, `log.py`, `reconstruction/fresnel.py`, `reconstruction/numerical_compensation.py`, `realtime/quality.py`, `realtime/reference_mask.py` (Current Status / Status Update Anchor untouched)
  - `TODO.md`: the "Decided" row K28 of 2026-12-05 ("aliases removed after one release") carries the note that the decision of 2026-12-06 superseded it (aliases and old JSON keys stay permanently)
  - `WORKLOG.md`: this entry
- **Tests:** none (documentation only); baseline of the day on `fix/gui-usability`: 509 passed, 21 skipped (venv `%LOCALAPPDATA%\nanofactory-venvs\oah`)
- **Commits:** `a11cc73` docs(system): copy master plan v0.6; `ade9033` docs: bring the CLAUDE.md facts up to date; this `docs(todo)` commit
- **Follow-ups:** none (branch `docs/plan-v0.6-and-claude-md` from `Holo_HR` for the maintainer to merge; independent of `fix/gui-usability`)

### 2026-12-09 19:24 CET — [L23, L24, L25, L26, L27] GUI acceptance test and fixes
- **Status:** done
- **Changes:**
  - `src/offaxisholo/gui/sources.py`: colour pages converted to grey (L23)
  - `src/offaxisholo/gui/workspace.py`: failure message cleared by the next result (L24)
  - `src/offaxisholo/gui/panels/source.py`: missing dhmconnect explained on both live buttons (L25)
  - `src/offaxisholo/gui/controller.py`: size checks in `problem()` / `checklist()`, `frames_changed` on a shape change (L26); `schedule(restart=False)` for live frames (L27)
  - `tests/gui/test_sources.py` (L23), `tests/gui/test_panel_workspace.py` (L24–L27): one regression test per fix
  - `TODO.md`: L23–L27 to Done, new L28 (minor findings)
- **Tests:** OffAxisHolo full suite 514 passed, 21 skipped (oah venv, nfqt `feat/q5-fit-screen`); GUI driven offscreen with `data/developed/DOE1.tif` + `DOE_background.tif` (63x) and `data/print/rect1.png` (20x): checklist, Reconstruct, views, PSD, stability, probes, z refocus, height mode, export, experiment browser, simulated live
- **Commits:** `c239a03`, `dbf4f6f`, `6c1dd6c`, `d36edfb`, `761e8da` (branch `fix/gui-acceptance` on `fix/gui-usability`)
- **Follow-ups:** L28; merge order nfqt Q5 → `fix/gui-usability` → `fix/gui-acceptance`; L22 (maintainer check on the real screen) still open

### 2026-12-09 23:27 CET — [L29] Design review findings recorded
- **Status:** done (todo recorded; implementation open)
- **Changes:**
  - `TODO.md`: new L29 (plain axes on the profile and analysis plots, Parameters/Sideband docks at 1280×720)
- **Tests:** OffAxisHolo GUI 63 passed against a temporary merge of nfqt Q5 + Q6 + Q7
- **Commits:** see the docs(todo) commit of this entry
- **Follow-ups:** L29 after nfqt Q5 and Q7 are merged
