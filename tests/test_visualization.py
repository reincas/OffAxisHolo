"""Plot style, single plots and the reconstruction debug plot (P6)."""

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "golden"))
from make_golden_offline import DHM, MATERIAL, synthetic_inputs  # noqa: E402

from offaxisholo.visualization import (  # noqa: E402
    PlotStyle,
    extract_profile,
    plot_height_map,
    plot_image,
    plot_image_with_profile,
    plot_reconstruction_debug,
    resolve_style,
)
from offaxisholo.visualization.debug import PANEL_TITLES  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def processor():
    from offaxisholo.single_functions import reconstruct_hologram

    logging.disable(logging.INFO)
    holo, bg = synthetic_inputs()
    try:
        return reconstruct_hologram(
            holo, bg, dhm_dictionary=DHM, material_dictionary=MATERIAL
        )
    finally:
        logging.disable(logging.NOTSET)


def test_settings_win_over_style_and_defaults():
    style = PlotStyle(cmap="gray", fontsize=20)
    assert resolve_style(style, {"cmap": "magma"}).cmap == "gray"  # style beats defaults
    assert resolve_style(None, {"cmap": "magma"}).cmap == "magma"
    resolved = resolve_style(style, cmap="inferno", vmin=None)
    assert resolved.cmap == "inferno" and resolved.fontsize == 20  # None is ignored
    with pytest.raises(TypeError, match="unknown plot setting"):
        resolve_style(None, colour_map="gray")
    with pytest.raises(ValueError, match="scale_bar_location"):
        resolve_style(None, scale_bar_location="middle")


def test_plot_image_uses_physical_axes_fonts_and_percentiles():
    data = np.arange(100 * 50, dtype=float).reshape(50, 100)
    fig = plot_image(data, pixel_pitch=(0.1e-6, 0.2e-6), unit="µm", cmap="gray",
                     fontsize=18, clip_percentile=(10, 90), title="map",
                     colorbar_label="phase / rad", scale_bar=True)
    ax = fig.axes[0]
    image = ax.images[0]
    assert image.get_extent() == pytest.approx([0, 10.0, 10.0, 0])  # x: 100 × 0.1 µm, y: 50 × 0.2 µm
    assert image.get_cmap().name == "gray"
    assert image.get_clim() == pytest.approx(tuple(np.percentile(data, [10, 90])))
    assert ax.get_xlabel() == "x / µm" and ax.title.get_fontsize() == 18
    assert ax.xaxis.label.get_fontsize() == 16  # labels 2 pt smaller
    assert fig.axes[1].get_ylabel() == "phase / rad"  # colour bar
    assert [t.get_text() for t in ax.texts] == ["2 µm"]  # 10 µm × 0.2 → 2 µm


def test_scale_bar_needs_a_pixel_pitch():
    with pytest.raises(ValueError, match="pixel_pitch"):
        plot_image(np.zeros((4, 4)), scale_bar=True)


def test_profile_marks_the_row_it_shows(tmp_path):
    data = np.add.outer(np.arange(20.0), np.zeros(30))  # row i has value i
    result = plot_image_with_profile(data, axis="x", location=7, pixel_pitch=1e-6,
                                     save_path=tmp_path / "sub" / "profile.png")
    assert result.index == 7 and np.all(result.profile == 7.0)
    assert (tmp_path / "sub" / "profile.png").exists()
    line = result.image_ax.lines[0]
    assert line.get_ydata()[0] == pytest.approx(7.5)  # centre of row 7 in µm
    column, index = extract_profile(data, "y")
    assert index == 15 and np.array_equal(column, np.arange(20.0))


def test_height_map_converts_metres_to_the_display_unit():
    height = np.full((8, 8), 250e-9)
    fig = plot_height_map(height, pixel_pitch=1e-6, height_unit="nm")
    assert fig.axes[0].images[0].get_array().max() == pytest.approx(250.0)
    assert fig.axes[1].get_ylabel() == "height / nm"
    fig3d = plot_height_map(height, kind="3d", height_unit="µm", max_points=4)
    assert fig3d.axes[0].get_zlabel() == "height / µm"
    with pytest.raises(ValueError, match="kind"):
        plot_height_map(height, kind="contour")


def test_debug_plot_shows_every_step_and_the_parameters(processor, tmp_path):
    path = tmp_path / "debug.png"
    fig = plot_reconstruction_debug(processor, fontsize=9, cmaps={"spectrum": "gray"},
                                    save_path=path)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    for title in PANEL_TITLES:
        assert any(t.startswith(title) for t in titles), title
    assert path.exists()
    spectrum_ax = next(ax for ax in fig.axes if ax.get_title() == PANEL_TITLES[1])
    circles = [p for p in spectrum_ax.patches if isinstance(p, plt.Circle)]
    fx, fy = processor.hologram.first_diffraction_order_pos
    assert [c.get_center() for c in circles] == [(fx, fy), (0, 0)]
    assert circles[0].get_radius() == processor.hologram.radius_mask
    assert spectrum_ax.images[0].get_cmap().name == "gray"
    background_ax = next(ax for ax in fig.axes if ax.get_title() == PANEL_TITLES[4])
    assert background_ax.images[0].get_clim() == pytest.approx((-np.pi, np.pi))
    parameters = next(ax for ax in fig.axes if ax.get_title() == "parameters")
    text = parameters.texts[0].get_text()
    assert f"({fx}, {fy}) px" in text and "height peak-to-valley" in text
    with pytest.raises(TypeError, match="cmaps"):
        plot_reconstruction_debug(processor, cmaps={"phse": "gray"})


def test_debug_plot_without_background_keeps_the_layout():
    from offaxisholo.single_functions import reconstruct_single_hologram

    holo, _ = synthetic_inputs()
    single = reconstruct_single_hologram(
        holo, dhm_dictionary=DHM, material_dictionary=MATERIAL
    )
    fig = plot_reconstruction_debug(single)
    notes = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "no background hologram" in notes and "no compensation" in notes


def test_processor_debug_mode_saves_into_the_plotter_path(processor, tmp_path):
    processor.plotter.set_save_path(str(tmp_path))
    processor.plot_reconstruction(mode="debug", title="run1", fontsize=8)
    assert (tmp_path / "Reconstruction_debug_run1.png").exists()
    with pytest.raises(TypeError, match="only used by mode='debug'"):
        processor.plot_reconstruction(mode="short", fontsize=8)
