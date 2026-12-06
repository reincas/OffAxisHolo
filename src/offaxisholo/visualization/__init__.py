"""
Plotting of holograms and reconstruction results (P6, matplotlib).

- :mod:`.style`: :class:`PlotStyle`, the settings every plot takes per call
  (``cmap``, ``fontsize``, ``figsize``, ``dpi``, colour bar, scale bar,
  percentile limits, saving, ...); same field names as
  ``mira.visualization.style.PlotStyle``.
- :mod:`.plots`: :func:`plot_image`, :func:`plot_image_with_profile`,
  :func:`plot_height_map` (2D map or 3D surface).
- :mod:`.debug`: :func:`plot_reconstruction_debug`, every step of a
  ``HologramProcessor`` reconstruction in one figure.

Importing this package loads matplotlib; the core (``offaxisholo``,
``offaxisholo.realtime``) never imports it.
"""

from .debug import DEBUG_CMAPS, plot_reconstruction_debug, reconstruction_parameters
from .plots import (
    ProfilePlot,
    extract_profile,
    plot_height_map,
    plot_image,
    plot_image_with_profile,
)
from .style import PlotStyle, resolve_style

__all__ = [
    "DEBUG_CMAPS",
    "PlotStyle",
    "ProfilePlot",
    "extract_profile",
    "plot_height_map",
    "plot_image",
    "plot_image_with_profile",
    "plot_reconstruction_debug",
    "reconstruction_parameters",
    "resolve_style",
]
