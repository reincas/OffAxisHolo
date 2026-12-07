"""Export of the shown reconstruction (L3; colleague practice C1, design §5.6).

Writes a new bundle folder through ``nfqt.export.export_bundle``: the arrays of the four
views, the complex field, and ``meta.json`` with the configuration and its
``config_hash``, the parameter-set id, source, frame, z, unwrapping method, operator,
versions and the mandatory ``method`` / ``limitations`` texts. No Qt.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["UNWRAP_LIMITATIONS", "export_reconstruction"]

UNWRAP_LIMITATIONS = {
    "none": "Wrapped phase: values are known only modulo 2π.",
    "fast2d": (
        "Spatial unwrapping (scikit-image, Herráez): unreliable where neighbouring "
        "pixels differ by more than π (steep walls, noise, invalid regions); the "
        "result has an arbitrary global offset of 2πk."
    ),
    "least_squares": (
        "Least-squares unwrapping (DCT): smooths true phase jumps and spreads "
        "local errors; arbitrary global offset; not validated on DHM data."
    ),
}


def export_reconstruction(
    folder: str | Path,
    controller: Any,
    *,
    operator: str,
    parameter_set_id: str = "",
    extra: dict | None = None,
) -> Path:
    """Export the controller's last result; returns the bundle folder.

    Raises
    ------
    ValueError
        When nothing has been computed yet.
    """
    from .. import __version__

    display, preview, config = (
        controller.last_display,
        controller.last_preview,
        controller.config,
    )
    if display is None or preview is None or config is None:
        raise ValueError(
            "nothing to export yet: open a hologram and compute a reconstruction"
        )
    method_unwrap = (
        controller.unwrap_method if controller.phase_mode != "wrapped" else "none"
    )
    frame = controller.frames[controller.frame_index]
    arrays = {
        "hologram": display.hologram.data,
        "log_spectrum": display.spectrum.data,
        "sideband_filter": display.mask,
        "phase_view": display.phase.data,
        "phase_wrapped_rad": np.asarray(preview.phase, dtype=np.float32),
        "intensity_rel": display.intensity.data,
        "field": np.asarray(preview.field, dtype=np.complex64),
    }
    meta = {
        "method": (
            f"offaxisholo realtime kernel via demod_preview (K23): sideband filter "
            f"'{config.demod.mask}' at order {tuple(config.demod.order)}, crop "
            f"{config.demod.n} px, compensation eps_rel={config.compensation.eps_rel}, "
            f"piston={config.compensation.piston}, propagation z={preview.z:.4g} m "
            f"(index {preview.propagation_index:.4g}); "
            f"phase view: {display.phase.title}, "
            f"unwrapping '{method_unwrap}'"
        ),
        "limitations": " ".join(
            filter(
                None,
                [
                    UNWRAP_LIMITATIONS.get(method_unwrap, ""),
                    "Single frame (no averaging) as shown in the GUI.",
                    (
                        "Height only as valid as the given refractive-index difference."
                        if display.phase.unit == "µm"
                        else ""
                    ),
                ],
            )
        ),
        "config_hash": config.config_hash(),
        "config": config.to_dict(),
        "parameter_set_id": parameter_set_id,
        "operator": operator,
        "source": (
            dict(controller.source.describe()) if controller.source is not None else {}
        ),
        "frame_index": int(frame.index),
        "z_m": float(preview.z),
        "phase_view": {
            "title": display.phase.title,
            "unit": display.phase.unit,
            "pixel_um": list(display.phase.pixel),
        },
        "versions": {"offaxisholo": __version__},
        **(extra or {}),
    }
    from nfqt.export import export_bundle

    return export_bundle(folder, "RECONSTRUCTION", arrays, meta)
