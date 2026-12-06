"""
Plot style shared by every plot function of ``offaxisholo.visualization`` (P6).

Every plot function takes ``style=`` (a :class:`PlotStyle`) and any field of
:class:`PlotStyle` as keyword argument, e.g. ``plot_image(phase, cmap="gray",
fontsize=18, scale_bar=True)``. Priority: keyword argument > ``style`` > the
defaults of the plot function (used only when no ``style`` is given) > the
defaults of :class:`PlotStyle`.

The same field names are used by ``mira.visualization.style.PlotStyle``, so one
set of settings works for both libraries (the two classes are kept in step by
hand; neither library depends on the other for plotting).

Font sizes follow one hierarchy: titles at ``fontsize``, axis and colour bar
labels two points smaller, tick labels four points smaller.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Factor from metres to a display length unit.
LENGTH_UNITS = {"m": 1.0, "mm": 1e3, "µm": 1e6, "um": 1e6, "nm": 1e9}

SCALE_BAR_LOCATIONS = ("upper left", "upper right", "lower left", "lower right")


@dataclass(frozen=True)
class PlotStyle:
    """
    Settings of a plot. Every field can also be given as keyword argument of a
    plot function.

    Attributes
    ----------
    cmap : str
        Colour map of image panels.
    fontsize : float
        Title font size; axis labels are 2 pt, tick labels 4 pt smaller.
    figsize : tuple of float or None
        Figure size in inches; None takes the default of the plot function.
    dpi : int
        Resolution when the figure is saved.
    title : str or None
        Title of the plot (None: the default title of the plot function).
    colorbar : bool
        Draw a colour bar next to image panels.
    colorbar_label : str or None
        Label of the colour bar (None: the default of the plot function).
    scale_bar : bool
        Draw a scale bar (needs a pixel pitch).
    scale_bar_color : str
        Colour of the scale bar and its label.
    scale_bar_location : str
        One of "upper left", "upper right", "lower left", "lower right".
    scale_bar_fraction : float
        Target length of the scale bar as a fraction of the image width; the
        length is rounded to 1, 2 or 5 times a power of ten.
    physical_axes : bool
        Axis ticks in physical units (needs a pixel pitch); False: pixel indices.
    clip_percentile : bool or tuple of float
        Colour limits from percentiles of the data: True = (1, 99), a tuple sets
        the percentiles, False = full range. vmin / vmax win over it.
    vmin, vmax : float or None
        Explicit colour limits.
    interpolation : str
        Interpolation of ``imshow`` ("nearest" shows the pixels as they are).
    xlabel, ylabel : str or None
        Axis labels (None: the default of the plot function).
    grid : bool
        Grid lines in line plots (profiles).
    linewidth : float
        Line width of line plots (profiles).
    facecolor : str
        Background colour of saved figures.
    save_path : str, Path or None
        File the figure is saved to (folders are created).
    show : bool
        Call ``plt.show()`` at the end.
    close : bool
        Close the figure after saving when it is not shown (saves memory in
        batch runs; the returned figure can then no longer be drawn).
    """

    cmap: str = "viridis"
    fontsize: float = 14.0
    figsize: tuple | None = None
    dpi: int = 300
    title: str | None = None
    colorbar: bool = True
    colorbar_label: str | None = None
    scale_bar: bool = False
    scale_bar_color: str = "white"
    scale_bar_location: str = "upper left"
    scale_bar_fraction: float = 0.2
    physical_axes: bool = True
    clip_percentile: bool | tuple = False
    vmin: float | None = None
    vmax: float | None = None
    interpolation: str = "nearest"
    xlabel: str | None = None
    ylabel: str | None = None
    grid: bool = True
    linewidth: float = 1.5
    facecolor: str = "white"
    save_path: str | Path | None = None
    show: bool = False
    close: bool = False

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return tuple(f.name for f in dataclasses.fields(cls))


def resolve_style(style: PlotStyle | None = None, defaults: dict | None = None,
                  **overrides) -> PlotStyle:
    """
    Combine the settings of one call.

    Parameters
    ----------
    style : PlotStyle or None
        Style given by the caller; None: ``PlotStyle(**defaults)``.
    defaults : dict or None
        Defaults of the plot function, used only when ``style`` is None.
    **overrides
        Fields of :class:`PlotStyle`; win over everything else. ``None`` values
        are ignored, so a plot function can pass its optional arguments through.

    Raises
    ------
    TypeError
        For a keyword that is not a field of :class:`PlotStyle`.
    """
    names = PlotStyle.field_names()
    unknown = sorted(set(overrides) - set(names))
    if unknown:
        raise TypeError(
            f"unknown plot setting(s) {unknown}; valid settings: {', '.join(names)}"
        )
    base = style if style is not None else PlotStyle(**(defaults or {}))
    changes = {k: v for k, v in overrides.items() if v is not None}
    style = dataclasses.replace(base, **changes) if changes else base
    if style.scale_bar_location not in SCALE_BAR_LOCATIONS:
        raise ValueError(
            f"scale_bar_location must be one of {SCALE_BAR_LOCATIONS}, "
            f"not {style.scale_bar_location!r}"
        )
    return style


def length_factor(unit: str) -> float:
    """Factor from metres to ``unit``."""
    try:
        return LENGTH_UNITS[unit]
    except KeyError:
        raise ValueError(
            f"unknown length unit {unit!r}; use one of {', '.join(LENGTH_UNITS)}"
        ) from None


def color_limits(data: np.ndarray, style: PlotStyle) -> tuple:
    """Colour limits of ``data`` from vmin / vmax or the percentile setting."""
    vmin, vmax = style.vmin, style.vmax
    clip = style.clip_percentile
    if clip is not False and clip is not None and (vmin is None or vmax is None):
        low, high = (1.0, 99.0) if clip is True else clip
        finite = np.asarray(data, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            if vmin is None:
                vmin = float(np.percentile(finite, low))
            if vmax is None:
                vmax = float(np.percentile(finite, high))
    return vmin, vmax


def style_axes(ax, fontsize: float) -> None:
    """Apply the font size hierarchy to the title, labels and ticks of ``ax``."""
    ax.set_title(ax.get_title(), fontsize=fontsize)
    ax.xaxis.label.set_fontsize(max(fontsize - 2, 1))
    ax.yaxis.label.set_fontsize(max(fontsize - 2, 1))
    ax.tick_params(axis="both", labelsize=max(fontsize - 4, 1))
    if hasattr(ax, "zaxis"):  # 3D axes
        ax.zaxis.label.set_fontsize(max(fontsize - 2, 1))


def style_colorbar(colorbar, fontsize: float, label: str | None = None) -> None:
    """Label and font sizes of a colour bar."""
    if label is not None:
        colorbar.set_label(label)
    colorbar.ax.yaxis.label.set_fontsize(max(fontsize - 2, 1))
    colorbar.ax.tick_params(labelsize=max(fontsize - 4, 1))


def nice_length(length: float) -> float:
    """Round ``length`` down to 1, 2 or 5 times a power of ten."""
    if not np.isfinite(length) or length <= 0:
        raise ValueError(f"scale bar length must be positive, not {length}")
    magnitude = 10 ** np.floor(np.log10(length))
    for step in (5, 2, 1):
        if step * magnitude <= length:
            return float(step * magnitude)
    return float(magnitude)


def format_length(length: float, unit: str) -> str:
    return f"{length:g} {unit}"


def add_scale_bar(ax, image_width: float, unit: str, style: PlotStyle):
    """
    Draw a scale bar on an image panel.

    Parameters
    ----------
    image_width : float
        Width of the image in ``unit``.

    Returns
    -------
    float
        The length of the bar in ``unit``.
    """
    from matplotlib import patches

    length = nice_length(image_width * style.scale_bar_fraction)
    fraction = length / image_width
    vertical, horizontal = style.scale_bar_location.split()
    x0 = 0.05 if horizontal == "left" else 0.95 - fraction
    y_bar = 0.93 if vertical == "upper" else 0.05
    bar = patches.Rectangle(
        (x0, y_bar), fraction, 0.012, transform=ax.transAxes, linewidth=0,
        facecolor=style.scale_bar_color, zorder=5,
    )
    ax.add_patch(bar)
    text_y, va = (y_bar - 0.01, "top") if vertical == "upper" else (y_bar + 0.025, "bottom")
    ax.text(
        x0 + fraction / 2, text_y, format_length(length, unit),
        color=style.scale_bar_color, transform=ax.transAxes, ha="center", va=va,
        fontsize=max(style.fontsize - 2, 1), zorder=6,
    )
    return length


def finish_figure(fig, style: PlotStyle):
    """Save (if ``style.save_path``), then show or close the figure."""
    from matplotlib import pyplot as plt

    if style.save_path is not None:
        path = Path(style.save_path)
        if path.parent and not path.parent.exists():
            os.makedirs(path.parent, exist_ok=True)
        fig.savefig(path, dpi=style.dpi, bbox_inches="tight",
                    facecolor=style.facecolor)
    if style.show:
        plt.show()
    elif style.close and style.save_path is not None:
        plt.close(fig)
    return fig
