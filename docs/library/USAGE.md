# Offline library — usage guide

This guide shows how the offline library of `offaxisholo` reconstructs off-axis holograms, from one call to the
batch pipeline. The realtime kernel (`offaxisholo.realtime`) and the DHM service interface are described in the
README and in `docs/realtime/`; the GUI in `docs/gui/USER_GUIDE.md`.

Every `python` code block of this file runs in order in one namespace in the test
`tests/test_usage_examples.py`, so the examples stay correct. Blocks marked `python skip` need real files or a GPU
and are not run.

Conventions used throughout: lengths in metres (pixel pitch, wavelength, propagation distance), heights in metres,
phases in rad; images are arrays as stored, axis 0 = y (rows), axis 1 = x (columns).

## 1. Processing order

`HologramProcessor.run` executes the steps in the physically correct order (`docs/reconstruction_order.md`):

| Step | What | Where |
|---|---|---|
| 0 | optional hologram filters (`offaxisholo.preprocessing`) on object and background hologram | `filtering=True, filter_applied=[...]` |
| 1 | spatial filtering of the first diffraction order → complex field in the hologram plane | `Hologram.reconstruct` |
| 2 | aberration compensation in the hologram plane: background hologram, or numerical Zernike fit | `compensation_mode` |
| 3 | propagation to the focal plane (angular spectrum) | `prop_dist`, `propagate` |
| 4 | phase unwrapping ("Fast 2D" by default) | `phase_unwrapping_method` |
| 5 | phase → height with the refractive indices of structure and medium | `refractive_index`, `mode` |

## 2. Example data

Real holograms are loaded with `DataLoader` (section 4). For the examples a small synthetic hologram pair is
built: a carrier, a curved wavefront (the aberration) and a phase bump (the structure).

```python
import numpy as np

N = 128
y, x = np.indices((N, N), dtype=float)
carrier = np.exp(2j * np.pi * (x * 32 / N + y * 32 / N))
aberration = 3.0 * (((x - N / 2) / N) ** 2 + ((y - N / 2) / N) ** 2)
bump = 6.0 * np.exp(-((x - N / 2) ** 2 + (y - N / 2) ** 2) / (2 * 12.0**2))
rng = np.random.default_rng(0)

def make_hologram(phase):
    return np.abs(np.exp(1j * (phase + aberration)) + carrier) ** 2 + 0.05 * rng.random((N, N))

hologram = make_hologram(bump)                 # object hologram
background = make_hologram(np.zeros((N, N)))   # same optics, no structure

dhm = {                                        # DHM parameters (keys of the presets)
    "name": "example",
    "dcRadius": 10,                            # radius of the DC term to skip, in spectrum pixels
    "pixelPitch": [0.1e-6, 0.1e-6],            # object-plane pixel pitch (x, y) in m
    "wavelength": 0.675e-6,                    # m
    "propagationDistance": 1.1e-7,             # m
}
material = {"refractiveIndex": 1.52, "refractiveIndexLiquid": 1.508}
```

## 3. One call

```python
from offaxisholo.single_functions import reconstruct_hologram, reconstruct_single_hologram

processor = reconstruct_hologram(hologram, background, dhm_dictionary=dhm, material_dictionary=material)
height_nm = processor.height_profile * 1e9
print(f"bump height ≈ {np.nanmax(height_nm) - np.nanmedian(height_nm):.0f} nm")

single = reconstruct_single_hologram(hologram, dhm_dictionary=dhm, material_dictionary=material)
```

`reconstruct_hologram` uses the background hologram for the compensation, `reconstruct_single_hologram` none.
Further keywords go to `HologramProcessor.run` (e.g. `prop_dist=`, `phase_unwrapping_method=`,
`propagation_padding=True`). Without `dhm_dictionary` / `material_dictionary` the presets `"Zeiss 63x"` and
`"SZ2080"` are used.

## 4. Loading data

```python skip
from offaxisholo import DataLoader
from offaxisholo.io.zdc import read_zdc

hologram = DataLoader(file_path="DOE1.tif").get_data()           # png / tif, bit depth kept
capture = read_zdc("capture.zdc")                                # nanofactorysystem HologramImage container
frames, meta = capture.frames, capture.meta                      # (n, rows, columns), pixel pitch, wavelength, ...

# legacy StructureContainer (hologram, background and DHM parameters in one file)
loader = DataLoader("structure.zdc", "zdc", structure_container=True, loading_background=True)
hologram, background = loader.get_data()
dhm = loader.get_dhm_params()                                    # library keys (name, dcRadius, pixelPitch, ...)
```

`read_zdc` computes the object-plane pixel pitch as sensor pixel / magnification; the Koala objective pixel size
is wrong for 63x (finding B17 of nanofactorysystem) and only reported.

## 5. Step by step with `HologramProcessor`

```python
from offaxisholo.reconstruction.hologram_class import Hologram, ReferenceHologram
from offaxisholo.reconstruction.processor_class import HologramProcessor

holo = Hologram(hologram, dhm)                                   # locates the first order
ref = ReferenceHologram(background, holo.first_diffraction_order_pos, dhm)
processor = HologramProcessor(holo, ref, dhm, material)
processor.run(prop_dist=1.1e-7, phase_unwrapping_method="Fast 2D", mode="developed")

print(holo.first_diffraction_order_pos, holo.radius_mask)       # order (fx, fy) relative to the centre, mask radius
results = {
    "compensated field": processor.field_compensated,            # hologram plane
    "propagated field": processor.field_propagated,              # focal plane
    "wrapped phase": processor.phase_wrapped,                    # rad, (-pi, pi]
    "unwrapped phase": processor.phase_map,                      # rad
    "height": processor.height_profile,                          # m
    "intensity": processor.intensity_reconstructed,              # dB
}
metadata = processor.get_dict()                                  # parameters actually used
```

`mode="developed"` puts the structure in air; `mode="print"` in the liquid resin (`refractiveIndexLiquid` of the
material dictionary). `refractive_index=` and `n_medium=` override both.

Parameters can be exchanged without a new processor:

```python
processor.set_dhm_dict({**dhm, "propagationDistance": 0.0})
processor.set_material_dict({"refractiveIndex": 1.50})
processor.run()
```

## 6. Presets

```python
from offaxisholo.config.presets import DHM_PRESETS, MATERIAL_PRESETS, load_dhm_preset, load_material_preset

print(sorted(DHM_PRESETS), sorted(MATERIAL_PRESETS))
zeiss63 = load_dhm_preset("Zeiss 63x")
sz2080 = load_material_preset("SZ2080")                          # generated from the material registry
print(sz2080["refractiveIndex"], sz2080["refractiveIndexLiquid"], sz2080["_registry"]["sources"].keys())
```

The material presets are generated from the nanofactorysystem material registry export (decision G7) and must not
be edited by hand:

```bash
# in nanofactorysystem: MaterialRegistry(db).export_json("material_registry.json"), then here:
python tools/generate_material_presets.py material_registry.json
```

## 7. Aberration compensation

```python
# background hologram (default, most accurate)
processor.run(compensation_mode="Background")

# numerical: Zernike fit of the phase, no background hologram needed (P17)
numerical = HologramProcessor(holo, None, dhm, material)
numerical.run(compensation_mode="ZernikePolynomial", compensation_options={"n_modes": 15})
print(numerical.numerical_compensation.coefficients["defocus"])

# none
numerical.run(compensate=False)
```

The numerical compensation excludes the structure from the fit automatically; for large smooth structures pass
`compensation_options={"mask": flat_background}` (True = structure-free). Comparison with the background
compensation: `docs/numerical_compensation_study.md`. In the batch pipeline:
`ReconstructionPipeline(path, out, compensation_method="ZernikePolynomial")` needs no background file, and
`run_reconstruction(compensation_options={"n_modes": 15})` passes the options.

## 8. Hologram filters (preprocessing)

Filters act on the raw holograms (object and background) before step 1; without a filter the reconstruction is
unchanged. Built in (P21): `"median"` (`size`), `"gaussian"` (`sigma`) and `"hot_pixel"` (`mask` from dark or flat
frames, or a detection `threshold`). Keep low-pass kernels small against the carrier period: on the example
hologram (period 2.8 px) `sigma=0.5` changes the phase by about 1 mrad, a 3 × 3 median destroys the fringes.

```python
from offaxisholo.preprocessing.filters import hot_pixel_map

dark = np.random.default_rng(0).normal(4.0, 1.0, (10, *hologram.shape))  # laser off, 10 frames
dark[:, 40, 64] += 60.0                                                    # one hot pixel
mask = hot_pixel_map(dark)                                                 # store it with the camera
processor.run(filtering=True, filter_applied=[("gaussian", {"sigma": 0.5}), ("hot_pixel", {"mask": mask})])
print(processor.reconstruction_dict["usedFilter"])                         # the mask as shape and count
```

`ReconstructionPipeline.run_reconstruction(list_filters=[...])` takes the same list. Own filters are functions of the
hologram that keep its shape and are registered by name:

```python
from offaxisholo import preprocessing

def scale(data, factor=1.0):
    return data * factor

preprocessing.register_filter("example_scale", scale)
processor.run(filtering=True, filter_applied=[("example_scale", {"factor": 2.0})])
print(processor.reconstruction_dict["usedFilter"])
preprocessing.unregister_filter("example_scale")
```

## 9. Speckle fusion of several positions

Coherent noise (speckle, parasitic fringes) is fixed in the camera frame, the structure moves with the stage. Fields
of the same structure taken at a few µm shifted positions are registered with sub-pixel accuracy, freed from their
piston (and optionally tilt) and averaged as complex fields (P22, maintainer method of 2026-12-06; at least 9
positions, decision M4). Reconstruct each position with the same parameters, then:

```python
from offaxisholo.reconstruction.speckle_fusion import fourier_shift, fuse_fields, fuse_processors

field = processor.field_reconstructed
# stand-in for real captures: the same field at shifted positions
captures = [fourier_shift(field, shift) for shift in [(0, 0), (2.5, -1.0), (-1.5, 3.0)]]
fused = fuse_fields(captures, border_px=8, fit_tilt=True, iterations=2)
print(fused.shifts_px[1], fused.pistons_rad[1])   # (row, column) px against field 0, rad
phase = fused.phase                                # wrapped; NaN where fewer than min_count fields are valid
record = fused.to_record()                         # shifts, pistons, tilts, residuals as plain data
# with one HologramProcessor per position: fuse_processors(processors, border_px=8)
```

The result is in the frame of `reference_index` (default the first field). `reference_mask=` restricts the
piston / tilt fit to the substrate. Unwrap the fused phase with the usual unwrapping functions. Stitching of tiles
with stage positions stays in MIRA (`mira.mosaic`).

## 10. Plots

`offaxisholo.visualization` (loads matplotlib; the core does not). Every setting can be given per call; a
`PlotStyle` keeps a set of settings.

```python
import matplotlib

matplotlib.use("Agg")
from pathlib import Path

from offaxisholo.visualization import (
    PlotStyle,
    plot_height_map,
    plot_image,
    plot_image_with_profile,
    plot_reconstruction_debug,
)

out = Path("results")
plot_image(processor.phase_map, pixel_pitch=dhm["pixelPitch"], cmap="gray", fontsize=16,
           scale_bar=True, colorbar_label="phase / rad", save_path=out / "phase.png", close=True)
style = PlotStyle(cmap="viridis", fontsize=12, dpi=150, close=True)
plot_height_map(processor.height_profile, pixel_pitch=dhm["pixelPitch"], height_unit="nm",
                style=style, save_path=out / "height.png")
profile = plot_image_with_profile(processor.height_profile * 1e9, axis="x", location="mid",
                                  pixel_pitch=dhm["pixelPitch"], colorbar_label="height / nm",
                                  style=style, save_path=out / "profile.png")
plot_reconstruction_debug(processor, style=style, save_path=out / "debug.png")   # every step in one figure
```

`processor.plot_reconstruction(mode="short" | "full" | "debug")` keeps the figures of the former `DHMPlotter`.

## 11. Export as image data

```python
from offaxisholo.io.image_export import export_data_image, read_data_image

path = export_data_image(processor.height_profile * 1e6, out / "height_um.tif", unit="µm")
assert np.allclose(read_data_image(path), processor.height_profile * 1e6)
```

TIFF keeps float values; PNG is scaled to 16 bit with the scale in a JSON sidecar.

## 12. Batch processing with `ReconstructionPipeline`

`ReconstructionPipeline` (formerly the "docker" script, `DockerImageFile`) loads a file, reconstructs it and saves
plots and arrays. Here with the example holograms written as 16-bit PNG files:

```python
import logging

import cv2

from offaxisholo import ReconstructionPipeline

out.mkdir(exist_ok=True)
for name, image in (("object.png", hologram), ("background.png", background)):
    cv2.imwrite(str(out / name), np.round(image / image.max() * 65535).astype(np.uint16))

pipeline = ReconstructionPipeline(str(out / "object.png"), str(out / "batch"),
                                  dhm_dictionary=dhm, material_dictionary=material,
                                  background_data_path=str(out / "background.png"),
                                  logger=logging.getLogger("example"))
pipeline.run_reconstruction(propagation_distance=1.1e-7, phase_unwrapping_method="Fast 2D")
pipeline.save_data(mode="short")                                 # arrays (.npy) into save_path
print(pipeline.processor.height_profile.shape)
```

`compensation_method="None"` reconstructs without background; `.zdc` StructureContainer files bring their own
background and DHM parameters. Without `background_data_path` the pipeline asks with dialogs (tkinter by default,
`dialogs=` for a GUI).

## 13. GPU

```python skip
import offaxisholo as oah

processor = reconstruct_hologram(hologram, background, dhm_dictionary=dhm, backend="cupy", return_numpy=True)
with oah.use_backend("cupy", precision="single"):
    processor = reconstruct_hologram(hologram, background, dhm_dictionary=dhm)
phase = oah.to_numpy(processor.phase_map)
```

Details (precision, unwrapping on the CPU): README section "GPU Backend".

## 14. API reference

The API reference is generated from the docstrings with Sphinx (`docs/api/`):

```bash
python -m pip install sphinx
python -m sphinx -b html docs/api docs/api/_build/html
```
