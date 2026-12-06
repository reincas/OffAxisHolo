"""Built-in hologram filters median, Gaussian and hot pixel (P21)."""

import logging
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent / "golden"))
from make_golden_offline import DHM, MATERIAL, synthetic_inputs  # noqa: E402

from offaxisholo import preprocessing  # noqa: E402
from offaxisholo.preprocessing import filters  # noqa: E402


def _fringes(n=64, period=4.0):
    y, x = np.indices((n, n), dtype=float)
    return 100 + 50 * np.cos(2 * np.pi * (x + 0.5 * y) / period)


def test_builtins_are_registered():
    assert {"median", "gaussian", "hot_pixel"} <= set(preprocessing.available_filters())


def test_median_matches_scipy_and_returns_float():
    data = (_fringes() + np.random.default_rng(1).normal(0, 3, (64, 64))).astype(np.uint8)
    out = preprocessing.apply_filters(data, [("median", {"size": 3})])
    assert out.dtype == np.float64 and out.shape == data.shape
    np.testing.assert_array_equal(out, ndimage.median_filter(data.astype(float), 3, mode="reflect"))


def test_gaussian_matches_scipy_and_has_no_uint8_truncation():
    data = _fringes().astype(np.uint8)
    out = filters.gaussian(data, sigma=0.8)
    np.testing.assert_allclose(out, ndimage.gaussian_filter(data.astype(float), 0.8, mode="reflect"))
    assert not np.allclose(out, np.round(out))  # kept as floating point


def _dark_frames(rng, spots):
    """Ten dark frames: offset 4 counts, read noise 1 count, hot pixels at ``spots``."""
    frames = 4 + rng.normal(0, 1.0, (10, 64, 64))
    for r, c in spots:
        frames[:, r, c] += 60.0
    return frames


SPOTS = [(10, 10), (20, 41), (50, 7), (33, 33)]


def test_hot_pixel_map_from_dark_frames():
    rng = np.random.default_rng(2)
    mask = filters.hot_pixel_map(_dark_frames(rng, SPOTS))
    assert mask.dtype == bool and {tuple(p) for p in np.argwhere(mask)} == set(SPOTS)
    single = filters.hot_pixel_map(_dark_frames(rng, SPOTS)[0])
    assert {tuple(p) for p in np.argwhere(single)} == set(SPOTS)


def test_hot_pixel_with_mask_changes_only_the_masked_pixels():
    rng = np.random.default_rng(3)
    mask = filters.hot_pixel_map(_dark_frames(rng, SPOTS))
    hologram = _fringes() + rng.normal(0, 1.0, (64, 64))
    for r, c in SPOTS:
        hologram[r, c] += 60.0
    out = preprocessing.apply_filters(hologram, [("hot_pixel", {"mask": mask})])
    assert {tuple(p) for p in np.argwhere(out != hologram)} == set(SPOTS)
    local = ndimage.median_filter(hologram, 3, mode="reflect")
    for r, c in SPOTS:
        assert out[r, c] == local[r, c]
    # the metadata summarises the mask instead of storing it
    assert preprocessing.describe_filters([("hot_pixel", {"mask": mask})]) == [
        {"name": "hot_pixel",
         "options": {"mask": {"array_shape": [64, 64], "dtype": "bool", "count": 4}}}
    ]


def test_hot_pixel_detection_on_a_smooth_image():
    y, x = np.indices((64, 64), dtype=float)
    smooth = 80 + 0.3 * x + 0.2 * y + np.random.default_rng(4).normal(0, 1.0, (64, 64))
    hot = smooth.copy()
    for r, c in SPOTS:
        hot[r, c] = 255.0
    out = filters.hot_pixel(hot, threshold=10.0)
    assert {tuple(p) for p in np.argwhere(out != hot)} == set(SPOTS)


def test_hot_pixel_needs_mask_or_threshold():
    with pytest.raises(ValueError, match="mask"):
        filters.hot_pixel(np.zeros((8, 8)))
    with pytest.raises(ValueError, match="does not match"):
        filters.hot_pixel(np.zeros((8, 8)), mask=np.zeros((4, 4), bool))


def test_hot_pixel_on_a_flat_image():
    data = np.full((16, 16), 7.0)
    data[5, 5] = 200.0
    out = filters.hot_pixel(data, threshold=5.0)
    assert out[5, 5] == 7.0 and np.count_nonzero(out != data) == 1


@pytest.mark.parametrize(
    "func, kwargs",
    [
        (filters.median, {"size": 2}),
        (filters.median, {"size": 0}),
        (filters.gaussian, {"sigma": 0}),
        (filters.hot_pixel, {"size": 1, "threshold": 5.0}),
        (filters.hot_pixel, {"threshold": 0}),
        (filters.hot_pixel_map, {"size": 4}),
        (filters.hot_pixel_map, {"threshold": -1}),
    ],
)
def test_invalid_options(func, kwargs):
    with pytest.raises(ValueError):
        func(np.zeros((8, 8)), **kwargs)


@pytest.fixture
def quiet():
    logging.disable(logging.INFO)
    yield
    logging.disable(logging.NOTSET)


def test_processor_runs_each_builtin_and_records_it(quiet):
    from offaxisholo.reconstruction.hologram_class import Hologram, ReferenceHologram
    from offaxisholo.reconstruction.processor_class import HologramProcessor

    holo, bg = synthetic_inputs()
    hologram = Hologram(holo, DHM)
    background = ReferenceHologram(bg, hologram.first_diffraction_order_pos, DHM)
    processor = HologramProcessor(hologram, background, DHM, MATERIAL)
    processor.run()
    reference = processor.phase_wrapped.copy()
    mask = np.zeros(holo.shape, bool)
    mask[[5, 40, 90], [7, 64, 100]] = True
    # (filter, maximum RMS change of the wrapped phase in rad); synthetic fringe
    # period 2.8 px: a 3 x 3 median destroys the fringes, so it is only run
    for spec, limit in ((("gaussian", {"sigma": 0.5}), 2e-3),
                        (("hot_pixel", {"mask": mask}), 0.05),
                        (("median", {"size": 3}), None)):
        processor.run(filtering=True, filter_applied=[spec])
        diff = np.angle(np.exp(1j * (processor.phase_wrapped - reference)))
        diff -= np.angle(np.mean(np.exp(1j * diff)))
        if limit is not None:
            assert np.sqrt(np.mean(diff**2)) < limit
        assert processor.reconstruction_dict["usedFilter"][0]["name"] == spec[0]


def test_reconstruction_pipeline_selects_filters(tmp_path, quiet):
    cv2 = pytest.importorskip("cv2")
    from offaxisholo import ReconstructionPipeline

    holo, bg = synthetic_inputs()
    for name, image in (("object.png", holo), ("background.png", bg)):
        cv2.imwrite(str(tmp_path / name),
                    np.round(image / image.max() * 65535).astype(np.uint16))
    pipe = ReconstructionPipeline(str(tmp_path / "object.png"), str(tmp_path / "out"),
                                  dhm_dictionary=DHM, material_dictionary=MATERIAL,
                                  background_data_path=str(tmp_path / "background.png"),
                                  logger=logging.getLogger("p21"))
    pipe.run_reconstruction(propagation_distance=0.0, list_filters=[("median", {"size": 3})])
    assert pipe.processor.reconstruction_dict["usedFilter"] == [
        {"name": "median", "options": {"size": 3}}
    ]


@pytest.mark.gpu
def test_cupy_parity():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # pragma: no cover - no CUDA device
        pytest.skip("no CUDA device")
    data = _fringes()
    data[3, 4] = 400.0
    mask = np.zeros(data.shape, bool)
    mask[3, 4] = True
    for spec in (("median", {"size": 3}), ("gaussian", {"sigma": 0.8}),
                 ("hot_pixel", {"threshold": 10.0}), ("hot_pixel", {"mask": mask})):
        cpu = preprocessing.apply_filters(data, [spec])
        name, options = spec
        options = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in options.items()}
        gpu = preprocessing.apply_filters(cp.asarray(data), [(name, options)])
        np.testing.assert_allclose(cp.asnumpy(gpu), cpu, atol=1e-9)
