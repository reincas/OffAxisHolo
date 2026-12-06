"""
Single-image, profile and height plots (P6).

Combines the strengths of the former ``DHMPlotter`` single plots and of
``mira.visualization.plotter_2d``: physical axes, scale bar, percentile colour
limits, a colour bar with label, a profile panel and one font size hierarchy;
every setting can be changed per call (see :mod:`.style`).

Conventions of this package: lengths and pixel pitches in metres, a pixel pitch
is one value or ``(x pitch, y pitch)`` like the DHM parameter ``pixelPitch``;
rows are drawn as stored (row 0 at the top, axis 0 = y, axis 1 = x). ``unit``
only chooses the display unit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib import pyplot as plt

from ..backend import to_numpy
from .style import (
    PlotStyle,
    add_scale_bar,
    color_limits,
    finish_figure,
    length_factor,
    resolve_style,
    style_axes,
    style_colorbar,
)


def as_image(data) -> np.ndarray:
    """2D NumPy array of ``data`` (CuPy arrays copied, masked values → NaN)."""
    if np.ma.isMaskedArray(data):
        data = np.ma.filled(data.astype(float), np.nan)
    array = np.asarray(to_numpy(data))
    if np.iscomplexobj(array):
        raise TypeError("complex data: plot its phase or intensity instead")
    if array.ndim != 2:
        raise ValueError(f"2D image required, got shape {array.shape}")
    return array


def pitch_xy(pixel_pitch) -> tuple[float, float] | None:
    """``(x pitch, y pitch)`` in metres from one value or a pair (None stays None)."""
    if pixel_pitch is None:
        return None
    if np.ndim(pixel_pitch) == 0:
        return float(pixel_pitch), float(pixel_pitch)
    x, y = (float(v) for v in pixel_pitch)
    return x, y


def _new_axes(style: PlotStyle, default_size):
    return plt.subplots(figsize=style.figsize or default_size)


def draw_image(ax, data, style: PlotStyle, *, pixel_pitch=None, unit="µm",
               extent=None):
    """
    Draw one image panel on ``ax`` (no saving or showing).

    Returns
    -------
    (AxesImage, Colorbar or None)
    """
    data = as_image(data)
    pitch = pitch_xy(pixel_pitch)
    ny, nx = data.shape
    physical = style.physical_axes and pitch is not None and extent is None
    if physical:
        factor = length_factor(unit)
        extent = [0, nx * pitch[0] * factor, ny * pitch[1] * factor, 0]
    vmin, vmax = color_limits(data, style)
    image = ax.imshow(data, cmap=style.cmap, vmin=vmin, vmax=vmax, extent=extent,
                      interpolation=style.interpolation)
    if style.title is not None:
        ax.set_title(style.title)
    if style.xlabel is not None:
        ax.set_xlabel(style.xlabel)
    elif physical:
        ax.set_xlabel(f"x / {unit}")
    if style.ylabel is not None:
        ax.set_ylabel(style.ylabel)
    elif physical:
        ax.set_ylabel(f"y / {unit}")
    colorbar = None
    if style.colorbar:
        colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        style_colorbar(colorbar, style.fontsize, style.colorbar_label)
    if style.scale_bar:
        if pitch is None:
            raise ValueError("scale_bar=True needs pixel_pitch")
        add_scale_bar(ax, nx * pitch[0] * length_factor(unit), unit, style)
    style_axes(ax, style.fontsize)
    return image, colorbar


def plot_image(data, *, pixel_pitch=None, unit: str = "µm", ax=None,
               style: PlotStyle | None = None, **settings):
    """
    Plot one 2D map (phase, intensity, height, hologram, ...).

    Parameters
    ----------
    data : array_like
        2D real array (NumPy, CuPy or masked array; masked pixels are blank).
    pixel_pitch : float or (float, float), optional
        Pixel pitch in metres, one value or ``(x, y)``. Needed for physical
        axes and the scale bar.
    unit : str
        Display length unit ("m", "mm", "µm", "nm").
    ax : matplotlib Axes, optional
        Draw into an existing panel (then nothing is saved or shown).
    style : PlotStyle, optional
        Settings; any field can also be given as keyword (``cmap``,
        ``fontsize``, ``title``, ``scale_bar``, ``clip_percentile``, ``vmin``,
        ``save_path``, ``show``, ...).

    Returns
    -------
    matplotlib.figure.Figure
    """
    style = resolve_style(style, **settings)
    if ax is not None:
        draw_image(ax, data, style, pixel_pitch=pixel_pitch, unit=unit)
        return ax.figure
    fig, ax = _new_axes(style, (8, 6))
    draw_image(ax, data, style, pixel_pitch=pixel_pitch, unit=unit)
    fig.tight_layout()
    return finish_figure(fig, style)


@dataclass
class ProfilePlot:
    """
    Result of :func:`plot_image_with_profile`.

    Attributes
    ----------
    figure, image_ax, profile_ax
        The figure and its two panels.
    profile : ndarray
        The extracted profile (values as in the image).
    positions : ndarray
        Position of every profile sample (display unit or pixel index).
    index : int
        Row ("x" profile) or column ("y" profile) of the profile.
    axis : str
        "x" or "y".
    """

    figure: object
    image_ax: object
    profile_ax: object
    profile: np.ndarray
    positions: np.ndarray
    index: int
    axis: str


def extract_profile(data: np.ndarray, axis: str = "x", location="mid"):
    """
    One row ("x": varies along x) or column ("y") of ``data``.

    Returns
    -------
    (ndarray, int)
        Profile and the row / column index ("mid" → the centre).
    """
    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y', not {axis!r}")
    n = data.shape[0] if axis == "x" else data.shape[1]
    index = n // 2 if location == "mid" else int(location)
    if not 0 <= index < n:
        raise IndexError(f"profile index {index} outside 0 .. {n - 1}")
    profile = data[index, :] if axis == "x" else data[:, index]
    return np.array(profile, dtype=float), index


def plot_image_with_profile(data, *, axis: str = "x", location="mid",
                            pixel_pitch=None, unit: str = "µm",
                            profile_label: str | None = None,
                            profile_color: str = "tab:blue",
                            line_color: str = "red", line_style: str = "--",
                            style: PlotStyle | None = None, **settings) -> ProfilePlot:
    """
    Map with a marked row / column and its profile in a panel below.

    Parameters
    ----------
    axis : "x" or "y"
        "x": profile along a row; "y": along a column.
    location : int or "mid"
        Row / column index of the profile.
    profile_label : str, optional
        y label of the profile panel (default: the colour bar label).
    profile_color, line_color, line_style
        Colour of the profile curve; colour and style of the marker line.

    Notes
    -----
    Other parameters as in :func:`plot_image`.
    """
    style = resolve_style(style, **settings)
    image = as_image(data)
    profile, index = extract_profile(image, axis, location)
    pitch = pitch_xy(pixel_pitch)
    physical = style.physical_axes and pitch is not None
    factor = length_factor(unit)

    fig, (ax_image, ax_profile) = plt.subplots(
        2, 1, figsize=style.figsize or (8, 9),
        gridspec_kw={"height_ratios": (3, 1.3)},
    )
    draw_image(ax_image, image, style, pixel_pitch=pixel_pitch, unit=unit)
    step = (pitch[0] if axis == "x" else pitch[1]) * factor if physical else 1.0
    cross = (pitch[1] if axis == "x" else pitch[0]) * factor if physical else 1.0
    position = (index + 0.5) * cross if physical else index
    marker = ax_image.axhline if axis == "x" else ax_image.axvline
    marker(position, color=line_color, linestyle=line_style, linewidth=style.linewidth)

    positions = (np.arange(profile.size) + 0.5) * step if physical else np.arange(profile.size)
    ax_profile.plot(positions, profile, color=profile_color, linewidth=style.linewidth)
    ax_profile.set_xlim(positions[0], positions[-1])
    if physical:
        ax_profile.set_xlabel(f"{axis} / {unit}")
    else:
        ax_profile.set_xlabel("column index" if axis == "x" else "row index")
    label = profile_label if profile_label is not None else style.colorbar_label
    if label is not None:
        ax_profile.set_ylabel(label)
    kind = "row" if axis == "x" else "column"
    ax_profile.set_title(f"profile at {kind} {index}")
    if style.grid:
        ax_profile.grid(True, alpha=0.3, linestyle=":")
    style_axes(ax_profile, max(style.fontsize - 2, 1))
    fig.tight_layout()
    finish_figure(fig, style)
    return ProfilePlot(fig, ax_image, ax_profile, profile, positions, index, axis)


def plot_height_map(height, *, pixel_pitch=None, unit: str = "µm",
                    height_unit: str = "nm", kind: str = "2d", max_points: int = 200,
                    ax=None, style: PlotStyle | None = None, **settings):
    """
    Height map in metres, drawn as map ("2d") or surface ("3d").

    Parameters
    ----------
    height : array_like
        Height in metres (e.g. ``HologramProcessor.height_profile``).
    height_unit : str
        Display unit of the height ("nm", "µm", ...).
    kind : "2d" or "3d"
        Map with colour bar or 3D surface.
    max_points : int
        3D only: the surface is subsampled to at most this many points per
        axis (drawing speed); the 2D map always shows every pixel.

    Notes
    -----
    Other parameters as in :func:`plot_image`.
    """
    defaults = {"colorbar_label": f"height / {height_unit}"}
    style = resolve_style(style, defaults, **settings)
    if style.colorbar_label is None:
        style = resolve_style(style, colorbar_label=f"height / {height_unit}")
    values = as_image(height) * length_factor(height_unit)
    if kind == "2d":
        return plot_image(values, pixel_pitch=pixel_pitch, unit=unit, ax=ax, style=style)
    if kind != "3d":
        raise ValueError(f"kind must be '2d' or '3d', not {kind!r}")

    pitch = pitch_xy(pixel_pitch) or (1.0, 1.0)
    physical = pixel_pitch is not None
    factor = length_factor(unit) if physical else 1.0
    ny, nx = values.shape
    step = max(1, int(np.ceil(max(ny, nx) / max_points)))
    rows, cols = np.arange(0, ny, step), np.arange(0, nx, step)
    x, y = np.meshgrid(cols * pitch[0] * factor, rows * pitch[1] * factor)
    z = values[np.ix_(rows, cols)]
    if ax is None:
        fig, ax = plt.subplots(figsize=style.figsize or (9, 7),
                               subplot_kw={"projection": "3d"})
    else:
        fig = ax.figure
    vmin, vmax = color_limits(values, style)
    surface = ax.plot_surface(x, y, z, cmap=style.cmap, vmin=vmin, vmax=vmax,
                              linewidth=0, antialiased=False)
    xlabel = f"x / {unit}" if physical else "x / px"
    ylabel = f"y / {unit}" if physical else "y / px"
    ax.set_xlabel(style.xlabel or xlabel)
    ax.set_ylabel(style.ylabel or ylabel)
    ax.set_zlabel(f"height / {height_unit}")
    if style.title is not None:
        ax.set_title(style.title)
    if style.colorbar:
        colorbar = fig.colorbar(surface, ax=ax, shrink=0.6, aspect=12)
        style_colorbar(colorbar, style.fontsize, style.colorbar_label)
    style_axes(ax, style.fontsize)
    return finish_figure(fig, style)
