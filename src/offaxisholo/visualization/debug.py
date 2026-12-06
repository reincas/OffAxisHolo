"""
Debug plot of one offline reconstruction (P6): every step of
``HologramProcessor.run`` in processing order, with the filter geometry drawn
into the spectrum and the parameters that were used.

Panels (row by row)::

    1 hologram            2 spectrum (dB) with DC and order circles
    3 filtered spectrum   4 object phase (hologram plane, wrapped)
    5 background phase    6 compensated phase (wrapped)
    7 propagated phase    8 unwrapped phase
    9 height              parameters

Steps that were not performed (no background, no compensation) are drawn as an
empty panel with a note, so the layout never changes.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from ..backend import to_numpy
from .plots import draw_image
from .style import PlotStyle, finish_figure, length_factor, resolve_style

#: Default colour maps of the panel kinds; override with ``cmaps={...}``.
DEBUG_CMAPS = {
    "hologram": "gray",
    "spectrum": "magma",
    "phase_wrapped": "twilight",  # cyclic: -pi and pi look the same
    "phase": None,  # None: style.cmap
    "height": None,  # None: style.cmap
}

PANEL_TITLES = (
    "1 hologram",
    "2 spectrum (dB)",
    "3 filtered spectrum (dB)",
    "4 object phase, hologram plane",
    "5 background phase",
    "6 compensated phase",
    "7 propagated phase",
    "8 unwrapped phase",
    "9 height",
    "parameters",
)


def _ensure_run(processor) -> None:
    if getattr(processor, "phase_map", None) is None:
        processor.run()


def _empty(ax, title, note, fontsize):
    ax.set_title(title, fontsize=fontsize)
    ax.text(0.5, 0.5, note, ha="center", va="center", transform=ax.transAxes,
            fontsize=max(fontsize - 2, 1), color="0.4")
    ax.set_xticks([])
    ax.set_yticks([])


def _fmt(value, unit="", scale=1.0, digits=4):
    if value is None:
        return "–"
    try:
        return f"{float(value) * scale:.{digits}g} {unit}".strip()
    except (TypeError, ValueError):
        return str(value)


def reconstruction_parameters(processor, height_unit: str = "nm") -> list[tuple[str, str]]:
    """Name / value pairs shown in the parameter panel."""
    hologram = processor.hologram
    params = processor.params
    used = processor.reconstruction_dict or {}
    pitch = params.get("pixelPitch")
    if pitch is not None and np.ndim(pitch) > 0:
        pitch_text = " × ".join(_fmt(p, "µm", 1e6) for p in pitch)
    else:
        pitch_text = _fmt(pitch, "µm", 1e6)
    order = hologram.first_diffraction_order_pos
    height = np.asarray(to_numpy(processor.height_profile), dtype=float)
    finite = height[np.isfinite(height)]
    factor = length_factor(height_unit)
    rows = [
        ("preset", str(params.get("name", "–"))),
        ("hologram", f"{hologram.data.shape[1]} × {hologram.data.shape[0]} px"),
        ("pixel pitch (x × y)", pitch_text),
        ("wavelength", _fmt(params.get("wavelength"), "nm", 1e9)),
        ("order (x, y) from centre", f"({order[0]}, {order[1]}) px"),
        ("mask radius", _fmt(hologram.radius_mask, "px")),
        ("DC radius", _fmt(params.get("dcRadius"), "px")),
        ("compensation", str(used.get("Compensation method", "–"))),
        ("propagation", f"{used.get('propagationMethod', '–')}, "
                        f"z = {_fmt(used.get('propagationDistance'), 'µm', 1e6)}"),
        ("padding", str(used.get("propagationPadding", "–"))),
        ("unwrapping", str(used.get("phaseUnwrappingMethod", "–"))),
        ("n structure / medium", f"{_fmt(used.get('refractiveIndex_used'))} / "
                                 f"{_fmt(used.get('refractiveIndexMedium_used'))}"),
    ]
    if finite.size:
        rows.append(("height min / max",
                     f"{finite.min() * factor:.4g} / {finite.max() * factor:.4g} "
                     f"{height_unit}"))
        rows.append(("height peak-to-valley",
                     f"{np.ptp(finite) * factor:.4g} {height_unit}"))
    return rows


def plot_reconstruction_debug(processor, *, unit: str = "µm", height_unit: str = "nm",
                              cmaps: dict | None = None, show_parameters: bool = True,
                              style: PlotStyle | None = None, **settings):
    """
    All steps of a ``HologramProcessor`` reconstruction in one figure.

    Runs ``processor.run()`` first if the processor has no result yet.

    Parameters
    ----------
    processor : HologramProcessor
    unit : str
        Display length unit of the image axes.
    height_unit : str
        Display unit of the height panel.
    cmaps : dict, optional
        Colour map per panel kind, keys of ``DEBUG_CMAPS`` ("hologram",
        "spectrum", "phase_wrapped", "phase", "height"). "phase" and "height"
        default to ``style.cmap``.
    show_parameters : bool
        Fill the last panel with the parameters that were used.
    style : PlotStyle, optional
        Settings (also as keywords: ``fontsize``, ``figsize``, ``dpi``,
        ``title``, ``colorbar``, ``scale_bar``, ``clip_percentile``,
        ``save_path``, ``show``, ...). ``vmin`` / ``vmax`` are ignored here
        because the panels show different quantities; wrapped phases always
        span -pi .. pi.

    Returns
    -------
    matplotlib.figure.Figure
    """
    defaults = {"fontsize": 11.0, "figsize": (24, 10)}
    style = resolve_style(style, defaults, **settings)
    unknown = sorted(set(cmaps or {}) - set(DEBUG_CMAPS))
    if unknown:
        raise TypeError(f"unknown cmaps key(s) {unknown}; valid: {list(DEBUG_CMAPS)}")
    maps = {**DEBUG_CMAPS, **(cmaps or {})}
    maps = {k: (v if v is not None else style.cmap) for k, v in maps.items()}
    _ensure_run(processor)

    hologram = processor.hologram
    pitch = processor.params.get("pixelPitch")
    used = processor.reconstruction_dict or {}
    background = getattr(processor, "background", None) if processor.background_available else None
    compensated = bool(used.get("Field compensated")) and processor.field_compensated is not None
    fontsize = style.fontsize

    fig, axes = plt.subplots(2, 5, figsize=style.figsize or defaults["figsize"])
    axes = axes.ravel()
    panel = resolve_style(style, title=None, vmin=None, vmax=None, save_path=None,
                          show=False)

    def image(index, data, cmap, label, physical=True, extent=None, **extra):
        local = resolve_style(panel, cmap=cmap, colorbar_label=label, **extra)
        local = local if physical else resolve_style(local, scale_bar=False)
        draw_image(axes[index], data, local, pixel_pitch=pitch if physical else None,
                   unit=unit, extent=extent)
        axes[index].set_title(PANEL_TITLES[index], fontsize=fontsize)

    phase_label = "phase / rad"
    wrapped = {"clip_percentile": False, "vmin": -np.pi, "vmax": np.pi}  # cyclic map over one period
    image(0, hologram.data, maps["hologram"], "counts")

    # Spectrum panels: frequency bins relative to the centre (the order position
    # of locate_order uses the same origin).
    n_y, n_x = hologram.spectrum.shape
    extent = [-n_x / 2, n_x / 2, n_y / 2, -n_y / 2]
    spectrum_settings = {"xlabel": "fx / bins", "ylabel": "fy / bins", "scale_bar": False}
    image(1, hologram.intensity(hologram.spectrum), maps["spectrum"], "dB",
          physical=False, extent=extent, **spectrum_settings)
    fx, fy = hologram.first_diffraction_order_pos
    radius = hologram.radius_mask
    dc = processor.params.get("dcRadius")
    ax = axes[1]
    if radius is not None:
        ax.add_patch(plt.Circle((fx, fy), radius, fill=False, color="cyan", lw=1.2))
        ax.plot([fx], [fy], "+", color="cyan", markersize=10)
    if dc is not None:
        ax.add_patch(plt.Circle((0, 0), dc, fill=False, color="white", lw=1.0, ls="--"))
    image(2, hologram.intensity(hologram.spectrum_masked), maps["spectrum"], "dB",
          physical=False, extent=extent, **spectrum_settings)
    image(3, hologram.reconstructed_phase, maps["phase_wrapped"], phase_label, **wrapped)

    background_phase = getattr(background, "reconstructed_phase", None) if background is not None else None
    if background_phase is not None:
        image(4, background_phase, maps["phase_wrapped"], phase_label, **wrapped)
    else:
        _empty(axes[4], PANEL_TITLES[4], "no background hologram", fontsize)
    if compensated:
        image(5, processor.phase_compensated, maps["phase_wrapped"], phase_label, **wrapped)
    else:
        _empty(axes[5], PANEL_TITLES[5], "no compensation", fontsize)

    image(6, processor.phase(processor.field_propagated), maps["phase_wrapped"],
          phase_label, **wrapped)
    z = used.get("propagationDistance")
    if used.get("Field propagated") and z is not None:
        axes[6].set_title(f"{PANEL_TITLES[6]}\nz = {float(z) * 1e6:.4g} µm", fontsize=fontsize)
    elif not used.get("Field propagated", True):
        axes[6].set_title(f"{PANEL_TITLES[6]}\n(not propagated)", fontsize=fontsize)
    image(7, processor.phase_map, maps["phase"], phase_label)
    height = np.asarray(to_numpy(processor.height_profile), dtype=float) * length_factor(height_unit)
    image(8, height, maps["height"], f"height / {height_unit}")

    ax = axes[9]
    ax.axis("off")
    ax.set_title(PANEL_TITLES[9], fontsize=fontsize)
    if show_parameters:
        rows = reconstruction_parameters(processor, height_unit)
        text = "\n".join(f"{name}: {value}" for name, value in rows)
        ax.text(0.0, 1.0, text, ha="left", va="top", transform=ax.transAxes,
                fontsize=max(fontsize - 2, 1), family="monospace")

    fig.suptitle(style.title or "Reconstruction debug", fontsize=fontsize + 4)
    fig.tight_layout()
    return finish_figure(fig, style)
