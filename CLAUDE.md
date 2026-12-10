# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`offaxisholo` is a Python package (src layout, Python ≥ 3.12) for the reconstruction and simulation of off-axis holograms recorded with a transmissive digital holographic microscope (DHM, LyncéeTec, 674.99 nm laser). It has two parts:

- the **offline library** (`Hologram`, `HologramProcessor`, `ReconstructionPipeline`, `reconstruct_hologram`, …): CPU or GPU, the **golden reference** for everything new;
- the **realtime kernel** `offaxisholo.realtime` (`OffAxisPipeline`): reconstructs a stream of camera frames on the GPU (CuPy) or CPU (NumPy) and averages several object and background holograms. It becomes the computational core of the DHM service on the DHM-PC (service and protocol live in DHMConnect).

Around the kernel: the product interface (frame metrics, frame selection, `ReconstructionResult`, timings, background model, parameter sets, replay reader; group K, done except K9, K10, K13, K14, K22) and the GUI `offaxisholo-gui` for hologram analysis and live DHM operation (group L, L0–L19 done; it needs the extra `gui` and `nfqt`, installed by hand from `../nfqt`).

Repository: upstream `github.com/reincas/OffAxisHolo` (Reinhard Caspary, MIT licence). The maintainer works on the branch `Holo_HR`; `main` belongs to the upstream author.

Project files:
- `TODO.md`: the only maintained task list (sections Open / In Progress / Blocked / Done; format rules and phase plan at the top). It also maps every item of the earlier list `docs/realtime/todo_realtime.txt` to its new place.
- `WORKLOG.md`: append-only work log (see "Work log").
- `docs/system/SOFTWARE_PLAN_OVERVIEW.md`: the plan for the four cooperating repositories (copy; master in NanoFactorySystem_automated).
- `docs/realtime/anweisung_realtime.txt` (German): specification of the realtime kernel and the originally planned service — the WHAT and WHY, including the mathematical processing chain (§3), hot-path rules (§6) and gates (§11). Still valid for the kernel; its service, camera and protocol parts moved to DHMConnect.
- `docs/realtime/todo_realtime.txt` (German): the change list of 2026-11-13 (groups A–J) with its status. Historical: do not maintain it, use `TODO.md`.
- `docs/realtime/unwrapping_comparison.md`: first report Fast 2D vs. Least Squares (G1.8).
- `docs/realtime/reference/holo_gpu_pipeline.py`: CPU-validated reference skeleton, kept verbatim (excluded from black and ruff).
- `attic/`: archived material (B5): `legacy_tests/` (the former `tests/test/` scripts and their data), `ToDos.txt` (the maintainer's old todo notes; their items are in `TODO.md`, group P), `planning_2026-11-15/` (the planning inputs of `CLAUDE.md`, `TODO.md` and `docs/system/`). `attic/` is local and Git-ignored (X-B, 2026-11-18): its files were removed from Git with `git rm --cached`; `docs/ATTIC_INDEX.md` lists each path with its last commit for restoring.
- `docs/stitching_and_averaging.md`: open problem collection on reference masks, piston phase, averaging within and across positions and stitching; decisions SA1–SA7, **decided 2026-11-18** (G10; results in master plan v0.4 §6 and the "Decided" table of `TODO.md`).
- `docs/reconstruction_order.md`: why compensation happens in the hologram plane before propagation, the padding trick of the propagation, numerical tests and the focus measured on real data (formerly the local `Notes_reconstruction_order.txt`; original in `attic/notes/`).

## Commands

```bash
python -m pip install -e ".[dev]"     # editable install with pytest, black, ruff
python -m pip install -e ".[gpu]"     # CuPy for CUDA 13 (cupy-cuda13x, DHM-PC); with a CUDA 12 driver install cupy-cuda12x instead
python -m pytest                      # all tests; GPU tests are skipped without CUDA
python -m pytest tests/realtime       # realtime kernel (gates G1.1–G1.6 on the CPU)
python -m pytest tests/test_offline_golden.py   # golden reference of the offline library
python -m pytest -m gpu               # GPU tests, only on a machine with CUDA (DHM-PC)
python tests/benchmark_backend.py 1024 2048      # single-step timings of the offline library
python tests/benchmark_realtime.py 1024 2048     # realtime kernel throughput and stage timings
python tools/compare_unwrapping.py    # unwrapping comparison report
python tools/noise_vs_n.py            # phase noise against the number of frames (C14); --experiment: per selection policy from a replayed capture (K13)
black . && ruff check --fix .         # formatting and linting (line length 88)
```

- pytest configuration is in `pyproject.toml`: `testpaths = ["tests"]`; `tests/golden/` is not collected. Markers: `gpu` (CuPy and a CUDA device), `slow`, `hardware` (DHM-PC with camera).
- `tests/golden/golden_offline.npz` is produced by `tests/golden/make_golden_offline.py`. Regenerate it only when a todo says so, and give the reason in `WORKLOG.md`.
- `tests/realtime/synthetic_dhm.py` and `tests/realtime/conftest.py` provide synthetic holograms (carrier fringes, piston phase, noise) for kernel tests.
- Measurement and comparison scripts live in `tools/`, because `scripts/` is gitignored (only `scripts/clean.py` lives there, locally). `data/` (example holograms and results) is gitignored as well; test data must be small and live under `tests/`.
- `.pre-commit-config.yaml` (black, ruff) is local and gitignored.

## Architecture

**Backend** (`backend.py`)
- NumPy (default) or CuPy, precision `"double"` (default, reproduces the CPU results) or `"single"` (float32/complex64; much faster on consumer GPUs, not yet validated on real hardware).
- `set_backend`, `use_backend(...)` and `set_precision` change a module-global state (`_state`) and are **not thread-safe**. `namespace(name)` returns an array namespace without touching the global state; the realtime kernel receives its `xp` explicitly.
- `to_numpy()` converts results at plot and save boundaries.

**Offline library (golden reference, do not change its behaviour)**
- `reconstruction/hologram_class.py`: `Hologram`, `ReferenceHologram`. `locate_order` searches the −1st order on the left half of the spectrum, which fixes the sign convention (field ∝ O·conj(R)).
- `reconstruction/processor_class.py`: `HologramProcessor.run`: spatial filtering of object and background → compensation in the hologram plane (E_obj · conj(E_ref) / |E_ref|²) → propagation of the compensated field → unwrapping → height `h = λ0 φ / (2π (n_structure − n_medium))` (mode "developed": air; mode "print": liquid resin).
- `reconstruction/numericalPropagation.py`: band-limited angular spectrum method, split into `transfer_function` / `apply_transfer_function` (shared with the realtime kernel) plus the optional padding trick (`border_mean`, `pad_centered`, `crop_centered`).
- `reconstruction/phaseUnwrapping.py`: `"Fast 2D"` (scikit-image, CPU, default) and `"Least Squares"` (DCT, GPU-capable, not validated on DHM data), plus older variants.
- `reconstruction/fieldops.py`: pure functions `phase`, `intensity`, `phase_to_height`.
- `reconstruction/fresnel.py` (P8): paraxial Fresnel propagation for comparison with the angular spectrum method. `reconstruction/numerical_compensation.py` (P17): aberration compensation without a background hologram (used by `ReconstructionPipeline` on request).
- `reconstruction/plotter_class.py`: `DHMPlotter` (matplotlib; `plot_debug` and `HologramProcessor.plot_reconstruction(mode="debug")` since P6, other defaults unchanged). `reconstruction/base_class.py`: `HologramCore`.
- `visualization/` (P6, loads matplotlib; never imported by the core): `style.py` `PlotStyle` + `resolve_style` — every setting per call (cmap, fontsize with titles / labels −2 / ticks −4, figsize, dpi, colour bar, scale bar 1-2-5 rounded, percentile limits, save path, show; priority keyword > style > function defaults), same field names as `mira.visualization.style.PlotStyle` (kept in step by hand); `plots.py` `plot_image`, `plot_image_with_profile` (one figure, marked row / column), `plot_height_map` (2D or 3D, metres → display unit); `debug.py` `plot_reconstruction_debug`: hologram, spectrum with DC and order circles, filtered spectrum, object / background / compensated / propagated phase (wrapped, ±π, cyclic map), unwrapped phase, height and a parameter panel. Lengths in metres, pixel pitch one value or `(x, y)` like `pixelPitch`, rows as stored.
- `preprocessing/` (P4, core, no matplotlib): hologram-domain quality methods before the spatial filtering; registry `register_filter` / `available_filters` / `apply_filters` (names or `(name, options)`, shape kept, NumPy and CuPy). `HologramProcessor.run(filtering=True, filter_applied=[...])` applies them as step 0 to object and background hologram (copies; first-order position kept); no filter = golden results. Built-in filters (P21, `preprocessing/filters.py`): `median` (`size`), `gaussian` (`sigma`), `hot_pixel` (`mask` from `hot_pixel_map(dark or flat frames)` or a detection `threshold`; fringes hide hot pixels in holograms); float output; array options appear in `usedFilter` as shape / dtype / count. MIRA may import kernels from here, never the reverse.
- `reconstruction/speckle_fusion.py` (P22, maintainer decision 2026-12-06, core, no matplotlib): speckle fusion of reconstructed fields of one structure at a few µm shifted positions on one pixel grid: `register_shift` (complex cross-correlation, two stages: whole pixels, then the sub-pixel rest by the upsampled matrix DFT of Guizar-Sicairos with one Tukey window over the common valid region and the median as substrate level, so nothing fixed in the camera frame pulls towards zero shift), `fourier_shift`, `fuse_fields` (optional tilt from the phasor gradient, removed before the Fourier shift, then re-registration; piston from the complex sum, optionally on a `reference_mask`; complex mean with count and `min_count`, M3; `iterations` > 1 registers against the fused field) → `FusionResult` (field, count, shifts, pistons, tilts, residuals, `to_record`), `fuse_processors` (`field_reconstructed` of several `HologramProcessor` runs). NumPy and CuPy. Stitching with stage positions, global adjustment and products stay in MIRA (`mira.mosaic`); MIRA may import this kernel.
- `pipeline/reconstruction_pipeline.py`: `ReconstructionPipeline` (batch workflow; tkinter dialogs only in the interactive branch, replaceable with `dialogs=` (`ask_yes_no`, `ask_open_file`) so a GUI never opens Tk, K27; `run_reconstruction(progress=, cancel=)`).
- `progress.py` (K27): `Progress`, `CancelToken`, `OperationCancelled` (same interface as `nanofactorysystem.progress`, T187); `progress(fraction, message)` / `cancel` on `OffAxisPipeline.results` and `focus_sweep` (per distance), `reconstruct_frames` (per frame), `tools/replay_experiment.replay` (per capture) and the batch pipeline; without them nothing changes.
- `single_functions/functions.py`: `reconstruct_hologram`, `reconstruct_single_hologram`.
- `io/zdc.py` (P1): `read_zdc(path)` → `ZdcCapture` (frames `meas/image*.png` as one stack, `meta` with container type, shape, bit depth, wavelength, sensor pixel, magnification, `sample_pixel_um` = sensor / magnification (never the Koala objective pixel size, finding B17; that one only as `koala_pixel_um` with a note), NA, objective, stage location, capture times; missing values None) for DHM `HologramImage`, camera `CameraImage` and any container with `meas/image.png`; `DataLoader` is unchanged.
- `io/image_export.py` (P6): `export_data_image(values, path, unit=)` / `read_data_image(path)`: maps as image data without matplotlib (float32 TIFF exact; 16-bit PNG with a JSON sidecar scale, count 0 = NaN; uint8 / uint16 holograms unchanged; rows as stored).
- `io/loader.py` (`DataLoader`), `io/structure.py` (scidatacontainer containers; `StructureContainer.dhm_params` in library keys, pixel pitch = sensor pixel / magnification like `read_zdc`; creation needs `author=` / `email=` or the scidatacontainer config; `ReconstructionPipeline` overlays the container parameters on the presets unless a dictionary is given, P2), `simulation/simulate.py` (synthetic holograms), `utils.py` (`get_logger`, `get_hologram`).
- `config/parameter_set.py` (O11): the `ParameterSet` schema of the shared contract (`dhmconnect/schemas/`, version 0.3).
- `log.py` (P7): `make_logger` (levels, rotating files) next to the old `utils.get_logger`.
- `config/`: presets as JSON (`DHM_preset/Zeiss_20x.json`, `Zeiss_63x.json`; `Background_preset/SZ2080.json`) loaded by `config/presets.py`. Material presets are generated from the nanofactorysystem registry export (P3, G7): `config/material_registry.py` + `tools/generate_material_presets.py` (states `cured_developed` → `refractiveIndex`, `cured_in_resin` → `refractiveIndexCuredInResin`, `uncured` → `refractiveIndexLiquid`, sources in `_registry`; vendored export `tests/contracts/material_registry.example.json`); never edit them by hand. Hand-written presets and a `refractiveIndex` in DHM parameters still load, with a warning. Known inconsistencies, documented but not fixed (K9): duplicate keys (`xPixelSizeUm`/`yPixelSizeUm` vs `pixelPitch`, `wavelengthUm` vs `wavelength`) and `"name": "Zeiss 63X"` against the preset key `"Zeiss 63x"`.

**Lazy imports**
- `offaxisholo/__init__.py`, `reconstruction/__init__.py` and `realtime/__init__.py` load their heavy members on first access (PEP 562). `import offaxisholo.realtime` must load neither tkinter, matplotlib, scikit-image, OpenCV nor scidatacontainer (`tests/test_import_hygiene.py`). `calibrate_order` and `"fast2d"` unwrapping load OpenCV / scikit-image on first use.

**Realtime kernel** (`realtime/`)
- `config.py`: typed dataclasses `DHMConfig` (from a preset; `wavelength_m`, `pixel_pitch_m`), `DemodConfig` (size, order, crop, radius, mask, windows), `CompensationConfig` (`eps_rel`), `AveragingConfig` (`block` / `sliding` / `ema`), `PropagationConfig` (`z_m`, padding, band limit), `RealtimeConfig` with JSON round trip and `config_hash`. Field names carry their physical unit and every field has GUI form metadata (K26): `offaxisholo.ui_meta` (`ui_field`, `field_ui`, keys `UI_KEYS` = nanofactorysystem T186, `UNIT_SUFFIXES`; counting units px / frames / counts need no suffix; `tests/realtime/test_ui_meta.py` checks it), also on `AutofocusConfig` and `SelectionPolicy`. The old names `z`, `wavelength`, `pixel_pitch` still work as keyword, attribute and JSON key with a `DeprecationWarning` (`renamed_fields`); JSON is written with the new keys.
- `calibration.py`: `calibrate_order` → `OrderCalibration` (order position and radius, once, offline; never per frame).
- `core.py`: `OffAxisPipeline` with `set_background(frames)`, `push(frame)`, `result()` → `RealtimeResult`. Chain: upload raw frame → FFT → crop the sideband n×n around the order by index arithmetic → IFFT n×n (pixel pitch dx' = dx·N/n, `config.crop_pitch`) → piston correction against a reference region (float64 reduction, no host sync) → accumulate complex fields. Per result only: compensation `E = mean(U_obj) · K` with `K = conj(Ub) / (|Ub|² + eps_rel·max|Ub|²)` (computed once per background, `eps_rel` start value 1e-3) → propagation with a cached transfer function H(z).
- Parity mode (`crop=None`, `mask="circle"`, `eps_rel="machine"`, `piston=False`, `precision="double"`) reproduces `HologramProcessor` up to round-off.
- `accumulators.py`: `BlockAccumulator`, `SlidingAccumulator` (ring buffer, periodic re-summation), `EMAAccumulator` (N_eff = (2 − α)/α). Optional `track_magnitude` (K24): also averages |U|, `stability()` = |⟨U⟩| / ⟨|U|⟩ per pixel (1 = stable phase, 0 = random); `OffAxisPipeline(stability=True)` / `stability_map()`, output `"stability"` of the entry points → `ReconstructionResult.stability` (float32, crop grid, hologram plane) and the optional message buffer `stability`.
- `unwrapping.py`: `unwrap(phase, method)`, `unwrap_tile(phase, method, congruent=, valid=)` → `TileUnwrap` (one tile with method, residue count, consistency flag; for MIRA's group step MI-40, K11), `residue_count`, and `TemporalUnwrapper` (live tracking; optional re-anchoring every N updates or on a mismatch with a spatial unwrap, K11; `guard="regions"` replaces only small disagreement regions, so a wall the spatial unwrap loses keeps its temporal value, K29). Test plan K11-T on synthetic layer sequences: `tools/unwrapping_k11t.py` (results in `docs/realtime/unwrapping_comparison.md`).
- `result.py` (K4, K16): `ReconstructionResult` = contract `ReconstructionResult` 1.0 of `dhmconnect/schemas/` (DL-A3): phase float32, `intensity_rel` (I_object / I_background, 1.0 = empty substrate), optional complex64 field, optional `stability` map (K24), `pixel_um` `(y, x)` after the crop, `z_um` with its `propagation_index`, `wavelength_um`, `parameter_set_id` + `config_hash`, `FrameRecord` list, quality (always with `reference_source`, `reference_fraction`, `phase_noise_rad`; selection summary), `timings_s`, config, versions, `created_utc` (UTC with `Z`), with `from_realtime` (the only device → host copy), `to_message` (JSON header + named little-endian buffers) and `from_message`. The vendored schema and examples live in `tests/contracts/` (`tests/realtime/test_contract.py`); a contract change starts in DHMConnect.
- `metrics.py` (K2): per-frame metrics computed in `push` from the demodulation FFT (saturated / black counts, intensity quantiles, sideband energy fraction and peak position, piston phase, phase noise in the reference region); device ring buffer `MetricsRecorder`, host copy via `OffAxisPipeline.frame_metrics()`. Switched on by `MetricsConfig.enabled` (off by default, so parity and benchmarks are unchanged).
- `selection.py` (K3): `select_frames(frame_metrics, SelectionPolicy)` → `Selection` (mask, reasons, quality summary); policies `all` (default, O3), `threshold`, `robust` (median / MAD), `best_k`; `min_frames` always enforced. Block mode keeps the fields with `OffAxisPipeline(..., keep_fields=True)` (`FieldStore`, memory `n_obj · n²` complex values) and `apply_selection(mask)` rebuilds the average; sliding / EMA gate frames by fixed thresholds on the device instead (`AveragingConfig.gate`, K17: 0/1 weight per frame, gated frames reported with `used = False` and a `"gated: …"` reason, `quality.n_frames_gated`).
- `api.py` (K6): the entry points `reconstruct_frames(frames, background, config, *, selection, outputs, frame_info, metrics, z)` and `ReconstructionSession` (`warmup`, `set_background`, `push(frame, info)`, `result`, `reset`) → `ReconstructionResult`. The service (DHMConnect DL-B4) and the GUI import only these plus the configuration classes. Metrics on by default, selection `all` by default (decisions 2026-11-16).
- `background.py` (K7): `BackgroundModel` (Ub, K, quality, frames, creation time, content id, `RealtimeConfig.background_hash()` over dhm, demod, eps_rel, piston, precision); `OffAxisPipeline.background_model()` / `use_background(model)`; save and load in `io/background.py` (`.npz`, no pickle). No expiry; `background_max_age_s` only adds a warning to the result (O6).
- `focus.py` (K10, G4): `amplitude_cv` (std / mean of |E|, minimum = focus of a phase object), `focus_sweep(field, z_um, pixel_um=, wavelength_um=, propagation_index=)` for stored fields, `FocusSweep` (parabola-refined minimum, `at_edge`), `AutofocusConfig`, `sweep_range`. `OffAxisPipeline.results(z_list, propagation_index)` / `result(z, propagation_index)` take the index of the request (stored as `meta["propagation_index"]` → `ReconstructionResult.propagation_index`); `OffAxisPipeline.focus_sweep` shares one FFT, uncached transfer functions. `ReconstructionSession(autofocus=...)` reports `autofocus_*` in `quality`, never applies it. Study script: `tools/focus_study.py`.
- `timing.py` (K5): `StageTimer`, cumulative seconds per stage (upload, demodulation, piston, averaging, compensation, propagation, download) and `total`; `OffAxisPipeline.timer`. Without `profile=True` it never synchronises the device (GPU numbers are then enqueue times).
- `probes.py` (K25): point probes `probe_series(fields, points_yx, times_s=, pixel_um=)` → `ProbeStats` per point (wrapped and unwrapped phase series, circular mean, resultant length, circular std √(−2 ln R), drift per frame / per second); bilinear interpolation of the complex field, never of the wrapped phase; samples whose four corner pixels cancel are rejected; `sliding_circular_mean` (cumulative sums). Diagnostic for drift and vibrations (GUI plot).
- `preview.py` (K23): `demod_preview(hologram, background, config, *, z, propagation_index, reference_mask, filter_mask)` → `DemodPreview` (windowed hologram, centred log spectrum, sideband filter at the order, cropped sideband, field raw / after piston / compensated / propagated, phase, intensity; host arrays) for the analysis GUI; every stage comes from `OffAxisPipeline` itself (one frame, block mode), so the phase equals the kernel path within 1e-9 rad; `filter_mask` (K30) replaces the circle / Tukey filter for one call by a drawn centred (N, N) weight mask (needs raw background frames).
- `quality.py` (K8, G10 SA4): quality numbers of a result (reference ladder). `reference_mask.py` (K19, G10 SA2): a-priori reference mask from the printed geometry.
- Noise model: σ² ≈ σ_obj²/N_obj + σ_bg²/N_bg (background floor).

**GUI** (`gui/`, group L, GUI-E1–E11; extra `gui` + `nfqt`; never imported by the core)
- `app.py` (`offaxisholo-gui`, main window on `nfqt.app.AppWindow`), `controller.py`, `models.py`, `sources.py` (image-source abstraction: files, experiment, live, O8), `compute.py` (local or remote computation through DHMConnect previews, L14), `live.py`, `display.py`, `export.py`, `workspace.py`; `panels/` (`source`, `views`, `demod`, `parameters`, `analysis`, `browser`). User guide `docs/gui/USER_GUIDE.md`, design `docs/gui/DESIGN.md`. GUI tests in `tests/gui/` need pytest-qt and `nfqt`.

**Analysis functions** (`analysis/`, P15; pure, NumPy or CuPy, no plotting)
- `analysis.wavefront`: `zernike_decompose(values, mask=, n_modes=15, center=, radius=)` → `ZernikeFit` (Noll order and normalisation, named modes `NOLL_NAMES` such as `defocus`, `astigmatism_0`, `coma_x`; coefficients in the unit of the input, `variance_share`, `residual_rms`, fitted map), `zernike_map`, `noll_to_nm`; theta from +x (axis 1) towards +y (axis 0).
- `analysis.spectral`: `radial_psd(values, pixel_um, mask=, n_bins=32, detrend="plane")` → (frequency in 1/µm, PSD in unit² · µm²), the normalisation of `mira.noise.radial_psd` (Parseval). MIRA wraps both (MI-74, MI-75).

**Facts from the hardware analysis that matter here**
- Camera: Basler acA1920-155um, ROI 1024 × 1024, 8 bit (1 MiB per frame), exposure about 16.8 ms. Zeiss 63x preset: pixel pitch 0.0869 µm in the object plane, `dcRadius` 304, `propagationDistance` −2e-6 m (maintainer, 2026-12-07; was 1.1e-7 m; about −2.6 µm was measured, G4 / O1).
- The pixel size reported by Koala configuration 180 belongs to a 20x objective (finding B17). The pixel size always comes from the parameter set, never from the device.
- The DHM-PC driver supports CUDA 13 (maintainer, 2026-11-16). Python is not installed there yet (the PC was only reached through the C server so far); target: **Python 3.14** with `uv` (G9, 2026-11-18). DxDiag 2026-11-18: NVIDIA RTX A2000 12 GB, Windows 11 Pro, i9-14900K, 64 GB; repeated GPU TDR events (LiveKernelEvent 141) → keep kernels short (master plan v0.4 §10).

## System context

This repository is one of four that together build a 2PP system with real-time feedback from the DHM (details: `docs/system/SOFTWARE_PLAN_OVERVIEW.md`).

| Package | Repository | Owns |
|---|---|---|
| `offaxisholo` (this one) | OffAxisHolo | Everything about one hologram stack: frame metrics and selection, demodulation, averaging, compensation, propagation, phase and intensity, quality numbers, timings. Analysis and live GUI. |
| `dhmconnect` | DHMConnect | Protocol v1, client, the DHM service on the DHM-PC (state machine, jobs, camera and hardware gateway, calibration procedures, result store, raw archive). It calls this package. |
| `nanofactorysystem` | NanoFactorySystem_automated | Orchestration of the print, `experiment.h5` (single writer), measurement recipes, operating modes. |
| `mira` | MIRA | Registration by stage position, stitching, products of fused groups, comparison with the target structure. |

Rules that follow from this:
- No network server, protocol, camera or hardware driver, service state machine or raw archive in this repository (moved to DHMConnect: groups D, E, F, G of `todo_realtime.txt`). No stitching, registration by stage position or target comparison (MIRA). Exception (maintainer, 2026-12-06, P22): the speckle fusion of fields of one structure on one pixel grid lives in `reconstruction/speckle_fusion.py`.
- The core of `offaxisholo` imports none of the other three packages. Only the optional GUI (`offaxisholo.gui`, extras `[gui]` / `[live]`) may import `dhmconnect.client`.
- Shared contracts (`ReconstructionResult`, `FrameRecord`, `ProductSet`, …) are defined in DHMConnect as JSON Schema plus example messages (`dhmconnect/schemas/`, decision G2, decided 2026-11-16); this repository vendors the example messages under `tests/contracts/`. Conventions: units in names (`_um`, `_rad`, `_s`), float32 / complex64, axis 0 = y, axis 1 = x, `schema_version` in every message, never `pickle` across a process or network boundary.
- Todo IDs of the other repositories may be referenced: `T…`/`F…` (NanoFactorySystem_automated), `DL-…` (DHMConnect), `MI-…` (MIRA).

## Repository rules

1. The offline library stays unchanged in behaviour and is the golden reference (`tests/test_offline_golden.py`). New code goes into new modules. An existing file is changed only when a todo says so, and its default behaviour stays the same.
2. `import offaxisholo.realtime` stays lightweight (`tests/test_import_hygiene.py`). The GUI is an optional extra and is never imported by the core.
3. Kernels are backend-agnostic (NumPy / CuPy, `xp` passed explicitly). Exactly one thread owns the CUDA context.
4. Hot path (per frame): no host synchronisation (`.item()`, `.get()`, `bool()` of a device array, boolean indexing, `xp.nonzero`, Python decisions on device values), no allocation after warm-up, no logging above debug level and no f-strings in the loop.
5. Average complex fields, never phases. Compensation before propagation, unwrapping last.
6. No invented physics: sign convention (`phase_sign`), propagation distance with its `propagation_index`, `n_surround` and `n_structure` are explicit parameters of the parameter set or the request (G4, O11, decided 2026-11-18), never hard-wired assumptions and never silent defaults.
7. Scope after G5-new (2026-11-18): this package reconstructs **one hologram stack** (frames of one position) and stays wrapped; unwrapping across tiles, registration by stage position, stitching and levelling belong to MIRA; exception (maintainer, 2026-12-06, P22): the speckle fusion of several positions of one structure on one pixel grid (`reconstruction/speckle_fusion.py`). The GUI is a pure observer that takes only images as input (O8, O9); no operating modes such as "print" (O11).
8. The pixel size never comes from Koala (B17). It is part of the parameter set.
9. Test before optimising. Record measured numbers in `docs/realtime/benchmarks.md` with date, machine, GPU, backend and precision. No performance number without a measurement.
10. Strict layer separation (maintainer note): DATA (configuration, results, records), PROCESSING (pure computation, no file IO, plotting, logging or network), IO (loading and saving), PIPELINE (orchestration). Plotting stays in the plotting modules.
11. Nothing is deleted. Legacy material lives in `attic/` (B5); anything else is moved there only after the maintainer approves.

## Maintainer Instructions (Hannes)

### Language
Everything is written in English: variable, function, class and module names, docstrings,
comments, README and other documentation, design documents, todo entries, commit messages,
pull request texts and log entries. If you encounter German identifiers or comments within
the scope of your current task, translate them. Outside that scope, add a todo instead of
renaming them unasked. German material handed over by the maintainer (for example
`docs/realtime/anweisung_realtime.txt`) is translated when it is turned into documentation or
todos; do not rewrite it in place unasked.

### Session start
1. Read `## Current Status` and `## Status Update Anchor` at the end of this file. As long as
   they hold no status yet, go by the phase plan in `TODO.md`.
2. Read `TODO.md` and pick a task (working rule 1 at the top of `TODO.md`).
3. Read the most recent entries in `WORKLOG.md`.
4. For work on the realtime kernel, read the relevant sections of
   `docs/realtime/anweisung_realtime.txt`; for anything that crosses repository borders, read
   `docs/system/SOFTWARE_PLAN_OVERVIEW.md`.

### Work log (mandatory)
After every completed task, and before ending a session even if the task is unfinished,
append an entry to `WORKLOG.md`.

- Get the timestamp from the system: `TZ=Europe/Berlin date "+%Y-%m-%d %H:%M %Z"`. Never guess it.
  (In Git Bash on Windows without tzdata, use PowerShell `Get-Date -Format "yyyy-MM-dd HH:mm"`.)
- The log is append-only. Put the newest entry at the bottom. Never edit past entries.
- Write one entry per task. List **every** file that was created, modified, deleted or renamed.

Format:
```
### <YYYY-MM-DD HH:MM TZ> — [<Todo ID>] <Short task title>
- **Status:** done | partial | blocked
- **Changes:**
  - `path/to/file.py`: what changed and why
  - `path/to/new_file.py` (new): purpose
  - `path/to/old_file.py` (deleted | renamed → `new/path.py`)
- **Tests:** what was run and the result, or "none" with the reason
- **Commits:** `<short SHA>` <commit subject line>, … (or "uncommitted — proposed message:" followed by the full message)
- **Follow-ups:** open points or new todos created
```

### Definition of Done
A task counts as done only if all of the following hold:
- All acceptance criteria stated in the todo are met.
- The code runs, and existing tests pass, in particular `tests/test_offline_golden.py` and
  `tests/test_import_hygiene.py`. New logic has tests where that is feasible.
- Public functions and classes have English docstrings (NumPy style).
- No new `TODO`/`FIXME` related to the task remains in the code.
- The change is committed and logged in `WORKLOG.md`.

If a task does not meet this, mark it `partial` in the log and describe the remaining gap.

### Todos
- Follow the format rules at the top of `TODO.md`.
- When you start a todo, move it to "In Progress". If it cannot proceed, move it to "Blocked"
  and state the reason.
- When a todo meets the Definition of Done, move it to "Done" with the date, 1–2 sentences
  and the commit SHAs. Never move entries to `ARCHIVE.md`; the status review routine does that.
- If a todo is only partially done, keep it in "In Progress" and add a follow-up todo that
  describes the remaining gap and the decision or measurement it needs.
- A todo that needs an open decision (table "Open decisions" in `TODO.md`) is never guessed:
  implement the independent part and ask.
- If you discover new problems, add them to "Open" and tag them with `(found during <ID>)`.
- A todo that belongs to another repository (network, camera, registration, …) is added to that
  repository's `TODO.md` or reported to the maintainer, not implemented here.

### Commits (mandatory)
- Work on a feature branch created from `Holo_HR` (`feat/…`, `fix/…`, `docs/…`); the maintainer
  merges into `Holo_HR`. Never commit to `main` (upstream).
- Commit after every completed task and after every coherent sub-step of larger tasks. A task
  that ends without a commit is not done.
- Split commits by topic: one logical change per commit. Do not mix refactoring, formatting,
  feature work, tests of unrelated code and documentation of other tasks. Todo bookkeeping
  (`TODO.md`, `WORKLOG.md`) goes into its own `docs(todo): …` commit at the end of a task.
- Write every message for a human who reads `git log` months later without the session: the
  subject says what the change does (not "update files", "fixes", "WIP"), the body says why it
  was needed and what a reader must know (decisions, side effects, limits, measured numbers).
  Example of a good subject: `feat(realtime): add frame metrics from the demodulation FFT [K2]`.
- Always write a complete commit message in this format (Conventional Commits):
```
  <type>(<scope>): <imperative summary, max. 72 chars> [<Todo ID>]

  <Body: what changed and why, wrapped at 72 chars. Mention design
  decisions and side effects. No restatement of the diff.>

  Files:
  - path/to/file.py: short description of the change
  - path/to/new_file.py (new): purpose

  Refs: <Todo ID>
```
  - `type` is one of: `feat`, `fix`, `refactor`, `test`, `docs`, `perf`, `build`, `chore`.
  - `scope` is the affected module or package, e.g. `realtime`, `propagation`, `unwrapping`,
    `config`, `gui`, `io`, `backend`.
  - Add `BREAKING CHANGE: <description>` as a footer if a public API changes.
  - Earlier commits on `Holo_HR` use plain imperative subjects ("Add …"); new commits use the
    format above.
- If you cannot or should not commit, do not commit. This applies to failing tests, unrelated
  uncommitted changes in the working tree, and cases where the maintainer said not to commit.
  Still generate the full commit message: print it at the end of your response and record it
  in WORKLOG.md.
- When working on a feature branch, also generate a pull request title and description:
  Summary, Changes (with files), How it was tested, Linked todos, Open points.
- Do not push, amend, rebase or force-push unless explicitly instructed.
- Do not edit `## Status Update Anchor` or `## Current Status`. These sections are maintained
  exclusively by the status review routine.

### Testing conventions
- `python -m pytest` must pass on a CPU-only machine, without CuPy, without Qt and without
  `dhmconnect`, `mira` or `nanofactorysystem`. GPU tests carry the marker `gpu` and are skipped
  without CUDA; tests that need the DHM-PC camera carry `hardware`.
- Every new kernel is tested against the offline library (CPU, double) or an analytic case
  before it is optimised; CuPy parity tests exist for every kernel and are skipped without CUDA.
- Tolerances are stated in the test (CPU double ≈ 1e-9 rad, GPU single ≤ 1e-3 rad unless a
  todo says otherwise).
- Never make a test pass by weakening or deleting assertions without justification.
  If a test reveals a real bug, fix it in a separate `fix:` commit if the fix is small and clear.
  Otherwise, mark the test `xfail(reason=..., strict=True)` and add a todo.
- Tests write only to `tmp_path`.
- Never modify the legacy scripts in `attic/legacy_tests/`; they are not collected.

## Current Status
<!-- Maintained exclusively by the status review routine. Claude Code reads it, never edits it. -->
No status written yet (file created 2026-11-15).

## Status Update Anchor
<!-- Maintained exclusively by the status review routine. Claude Code reads it, never edits it. -->
No anchor set yet.
