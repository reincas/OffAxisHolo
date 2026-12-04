"""Intermediate stages of one hologram (K23): demod_preview."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest
from synthetic_dhm import SyntheticDHM, make_config

from offaxisholo.realtime import (
    DemodPreview,
    OffAxisPipeline,
    demod_preview,
    reconstruct_frames,
)

Z = -2.6e-6


def _config(**overrides):
    parts = {
        "demod": {"crop": 64, "radius": 20},
        "compensation": {"ref_border": 8},
        "propagation": {"z_m": (Z,)},
    }
    for part, values in overrides.items():
        parts[part] = {**parts.get(part, {}), **values}
    return make_config(**parts)


def _background():
    return list(SyntheticDHM().frames(4, obj=False))


def _hologram():
    return next(iter(SyntheticDHM(seed=3).frames(1, piston_std=0.3, noise=0.02)))


def _kernel_phase(hologram, background, config, z=None):
    """Phase of the kernel path that reconstruct_frames runs (double)."""
    from dataclasses import replace

    averaging = replace(config.averaging, mode="block", n_obj=1)
    pipe = OffAxisPipeline(replace(config, averaging=averaging))
    pipe.set_background(background)
    pipe.push(hologram)
    return pipe.result(z).to_numpy(("phase",))["phase"]


def test_final_phase_equals_the_kernel_and_reconstruct_frames():
    config, background, hologram = _config(), _background(), _hologram()
    preview = demod_preview(hologram, background, config)
    assert isinstance(preview, DemodPreview)

    # same code path, double precision: within 1e-9 rad
    np.testing.assert_allclose(
        preview.phase, _kernel_phase(hologram, background, config), atol=1e-9
    )
    # the product result stores phase as float32 (contract 1.0): its rounding
    res = reconstruct_frames([hologram], background, config)
    difference = np.angle(np.exp(1j * (preview.phase - res.phase_rad)))
    assert np.max(np.abs(difference)) < 1e-5
    np.testing.assert_allclose(preview.intensity, res.intensity_rel, rtol=1e-5)
    assert preview.z == pytest.approx(Z)


def test_stages_are_consistent():
    config, background, hologram = _config(), _background(), _hologram()
    p = demod_preview(hologram, background, config)
    size, n = config.demod.size, config.demod.n

    assert p.hologram.shape == p.log_spectrum.shape == p.mask.shape == (size, size)
    for name in ("sideband", "field_raw", "field_piston", "field_compensated"):
        assert getattr(p, name).shape == (n, n)
        assert np.iscomplexobj(getattr(p, name))
    assert p.phase.shape == p.intensity.shape == (n, n)
    assert all(isinstance(a, np.ndarray) for a in (p.mask, p.field, p.phase))

    # the circular mask sits at the order; its area is the circle
    assert p.mask[p.order_px] == 1.0
    radius = config.radius
    assert abs(p.mask.sum() - np.pi * radius**2) < 4 * np.pi * radius
    fx, fy = config.demod.order
    assert p.order_px == ((fy + size // 2) % size, (fx + size // 2) % size)

    # the sideband is the masked spectrum around the order, field_raw its IFFT
    np.testing.assert_allclose(
        np.fft.ifftn(np.fft.ifftshift(p.sideband)), p.field_raw, atol=1e-9
    )
    # the sideband peak is the brightest spot of the log spectrum outside DC
    assert p.log_spectrum[p.order_px] > np.median(p.log_spectrum) + 2

    # piston only rotates the phase by a constant
    ratio = p.field_piston / p.field_raw
    np.testing.assert_allclose(np.abs(ratio), 1.0, atol=1e-9)
    np.testing.assert_allclose(ratio, ratio.flat[0], atol=1e-9)

    # at z = 0 the propagated field is the compensated field
    at_zero = demod_preview(hologram, background, config, z=0.0)
    np.testing.assert_allclose(at_zero.field, at_zero.field_compensated, atol=1e-12)
    np.testing.assert_allclose(at_zero.intensity, np.abs(at_zero.field) ** 2)


def test_without_piston_and_with_a_tukey_window():
    config = _config(
        compensation={"piston": False}, demod={"mask": "tukey", "crop": 64}
    )
    p = demod_preview(_hologram(), _background(), config)
    np.testing.assert_array_equal(p.field_piston, p.field_raw)
    assert 0.0 < p.mask.max() <= 1.0 and p.mask.min() == 0.0
    np.testing.assert_allclose(
        p.phase, _kernel_phase(_hologram(), _background(), config), atol=1e-9
    )


def test_a_stored_background_model_gives_the_same_preview():
    config, background, hologram = _config(), _background(), _hologram()
    pipe = OffAxisPipeline(config)
    pipe.set_background(background)
    model = pipe.background_model()
    a = demod_preview(hologram, background, config)
    b = demod_preview(hologram, model, config)
    np.testing.assert_allclose(a.phase, b.phase, atol=1e-12)


def test_preview_runs_without_qt_or_plotting_libraries():
    code = textwrap.dedent("""
        import sys
        from offaxisholo.realtime import demod_preview
        loaded = [m for m in ("PyQt5", "PyQt6", "PySide6", "matplotlib", "tkinter")
                  if m in sys.modules]
        print(",".join(loaded))
        """)
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


# ------------------------------------------------------------------ K30
def test_a_filter_mask_equal_to_the_circle_gives_the_circle_result():
    config, background, hologram = _config(), _background(), _hologram()
    circle = demod_preview(hologram, background, config)
    custom = demod_preview(hologram, background, config, filter_mask=circle.mask)
    np.testing.assert_allclose(custom.phase, circle.phase, atol=1e-9)
    np.testing.assert_allclose(custom.mask, circle.mask, atol=0)
    as_uint8 = (circle.mask * 255).astype(np.uint8)  # GUI masks are 0...255
    np.testing.assert_allclose(
        demod_preview(hologram, background, config, filter_mask=as_uint8).phase,
        circle.phase,
        atol=1e-9,
    )


def test_a_smaller_filter_changes_the_result_and_is_shown():
    config, background, hologram = _config(), _background(), _hologram()
    circle = demod_preview(hologram, background, config)
    yy, xx = np.indices(circle.mask.shape)
    oy, ox = circle.order_px
    small = ((yy - oy) ** 2 + (xx - ox) ** 2 <= 8**2).astype(float)
    custom = demod_preview(hologram, background, config, filter_mask=small)
    np.testing.assert_allclose(custom.mask, small)
    assert np.max(np.abs(np.angle(np.exp(1j * (custom.phase - circle.phase))))) > 1e-3
    assert config.demod.radius == 20  # the configuration is unchanged


def test_bad_filter_masks_are_refused():
    config, background, hologram = _config(), _background(), _hologram()
    size = config.demod.size
    with pytest.raises(ValueError, match="must be"):
        demod_preview(hologram, background, config, filter_mask=np.ones((8, 8)))
    with pytest.raises(ValueError, match="passes nothing"):
        demod_preview(hologram, background, config, filter_mask=np.zeros((size, size)))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        demod_preview(hologram, background, config, filter_mask=-np.ones((size, size)))
    from offaxisholo.realtime import OffAxisPipeline as Pipe

    pipe = Pipe(config)
    pipe.set_background(background)
    with pytest.raises(ValueError, match="raw background"):
        demod_preview(
            hologram, pipe.background_model(), config, filter_mask=np.ones((size, size))
        )
