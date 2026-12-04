"""
Intermediate stages of one hologram for the GUI (K23).

``demod_preview`` reconstructs one object frame with the realtime kernel
(``OffAxisPipeline``) and returns every stage a GUI shows: the windowed
hologram, the log spectrum with the sideband filter, the cropped sideband, the
demodulated field before and after piston correction and background
compensation, and the propagated field with phase and intensity. Every stage
comes from the kernel's own methods (``_demodulate_parts``, ``_piston``,
``push``, ``result``); there is no second implementation, so the final phase is
the phase of ``reconstruct_frames`` for the same frame.

    from offaxisholo.realtime import demod_preview
    preview = demod_preview(hologram, background_frames, config, z=-2.6e-6)
    preview.log_spectrum, preview.mask, preview.phase

Runs on the CPU (NumPy) without Qt; all returned arrays are host (NumPy)
arrays. Spectral images (``log_spectrum``, ``mask``, ``sideband``) are
centred (``fftshift``) for display; ``order_px`` is the sideband centre in
those centred coordinates as ``(y, x)``.

``filter_mask`` (K30) replaces the circle or Tukey window of the configuration
by a drawn filter for this call only: an ``(N, N)`` array on the centred
spectrum grid (as ``DemodPreview.mask`` shows it), weights in [0, 1] (``uint8``
masks with values above 1 are read as 0…255). Only its part inside the
``n x n`` crop around the order is used. The background is demodulated with the
same filter, so a custom filter needs raw background frames, not a stored
``BackgroundModel``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .. import backend
from .background import BackgroundModel
from .config import RealtimeConfig
from .core import OffAxisPipeline

__all__ = ["DemodPreview", "demod_preview"]


@dataclass
class DemodPreview:
    """Intermediate stages of one hologram (host arrays).

    Attributes
    ----------
    hologram : ndarray (N, N)
        The frame as reconstructed (edge window applied when configured).
    log_spectrum : ndarray (N, N)
        ``log10(|FFT(hologram)| + 1e-12)``, centred.
    mask : ndarray (N, N)
        Sideband filter at its position in the centred spectrum (circle: 0 / 1,
        Tukey window: its weights).
    order_px : tuple of int
        Sideband centre ``(y, x)`` in the centred spectrum.
    sideband : ndarray (n, n), complex
        Cropped and filtered sideband, centred.
    field_raw : ndarray (n, n), complex
        Demodulated field (inverse FFT of the crop).
    field_piston : ndarray (n, n), complex
        Field after the piston correction against the background (equal to
        ``field_raw`` when the piston correction is off).
    field_compensated : ndarray (n, n), complex
        Field after the background compensation ``U * K`` (hologram plane).
    field : ndarray (n, n), complex
        Field propagated to ``z``.
    phase : ndarray (n, n)
        Wrapped phase in rad of ``field``.
    intensity : ndarray (n, n)
        ``|field|^2``.
    z : float
        Propagation distance in metres.
    propagation_index : float
        Refractive index of the propagation medium.
    meta : dict
        Metadata of the kernel result (config hash, reference source, …).
    """

    hologram: np.ndarray
    log_spectrum: np.ndarray
    mask: np.ndarray
    order_px: tuple
    sideband: np.ndarray
    field_raw: np.ndarray
    field_piston: np.ndarray
    field_compensated: np.ndarray
    field: np.ndarray
    phase: np.ndarray
    intensity: np.ndarray
    z: float
    propagation_index: float
    meta: dict = field(default_factory=dict)


def _host(array):
    return np.asarray(backend.to_numpy(array))


def _use_filter(pipe: OffAxisPipeline, filter_mask) -> None:
    """Replace the sideband filter of ``pipe`` by a centred (N, N) weight mask."""
    mask = np.asarray(filter_mask, dtype=float)
    if mask.shape != (pipe.size, pipe.size):
        raise ValueError(
            f"filter_mask must be ({pipe.size}, {pipe.size}), not {mask.shape}."
        )
    if mask.max(initial=0.0) > 1.0:
        mask = mask / 255.0  # uint8 weights 0...255
    if not np.all((mask >= 0.0) & (mask <= 1.0)):
        raise ValueError("filter_mask weights must lie in [0, 1].")
    full = np.fft.ifftshift(mask)  # back to FFT order, as the kernel indexes it
    window = full[np.ix_(_host(pipe._rows), _host(pipe._cols))]
    if not window.any():
        raise ValueError("filter_mask passes nothing inside the sideband crop.")
    pipe._mask = None
    pipe._sideband_window = pipe.xp.asarray(window, dtype=pipe.rdtype)
    pipe._sideband_pixels = float((window * window).sum())


def _filter_image(pipe: OffAxisPipeline) -> np.ndarray:
    """The sideband filter on the full (N, N) spectrum grid, centred."""
    if pipe._mask is not None:
        crop = _host(pipe._mask).astype(float)
    else:
        crop = _host(pipe._sideband_window).astype(float)
    full = np.zeros((pipe.size, pipe.size))
    rows, cols = _host(pipe._rows), _host(pipe._cols)
    full[np.ix_(rows, cols)] = crop
    return np.fft.fftshift(full)


def demod_preview(
    hologram,
    background,
    config: RealtimeConfig,
    *,
    z: float | None = None,
    propagation_index: float | None = None,
    reference_mask=None,
    filter_mask=None,
    xp=None,
) -> DemodPreview:
    """Reconstruct one hologram and return all intermediate stages.

    Parameters
    ----------
    hologram : array (N, N)
        Raw object frame.
    background : iterable of array or BackgroundModel
        Raw background frames (N, N), or a stored background model (K7).
    config : RealtimeConfig
        Kernel configuration with the calibrated order. The averaging is set
        to ``block`` with one frame, as ``reconstruct_frames`` does.
    z : float, optional
        Propagation distance in metres; default from the configuration (the
        single configured z, or the hologram plane).
    propagation_index : float, optional
        Refractive index that belongs to ``z``; default
        ``config.propagation.n_medium``.
    reference_mask : array_like of bool, optional
        A-priori reference mask on the reconstruction grid (as in
        ``reconstruct_frames``).
    filter_mask : array_like, optional
        Custom sideband filter (N, N) on the centred spectrum grid, weights in
        [0, 1] (K30, see the module doc); needs raw background frames.
    xp : module, optional
        Array namespace; default from ``config.backend``.

    Returns
    -------
    DemodPreview

    Raises
    ------
    ValueError
        A ``filter_mask`` of another shape, with weights outside [0, 1], that
        passes nothing inside the crop, or given with a stored background model.
    """
    averaging = replace(config.averaging, mode="block", n_obj=1)
    pipe = OffAxisPipeline(replace(config, averaging=averaging), xp=xp)
    if filter_mask is not None:
        if isinstance(background, BackgroundModel):
            raise ValueError(
                "A custom filter_mask needs the raw background frames, not a stored "
                "BackgroundModel (its fields were demodulated with another filter)."
            )
        _use_filter(pipe, filter_mask)
    if reference_mask is not None:
        pipe.set_reference_mask(reference_mask)
    if isinstance(background, BackgroundModel):
        pipe.use_background(background)
    else:
        pipe.set_background(background)

    frame = pipe.xp.asarray(hologram)
    windowed, crop, field_raw, spectrum = pipe._demodulate_parts(frame)
    field_piston = field_raw
    if pipe.config.compensation.piston:
        _, correction = pipe._piston(field_raw, pipe.Ub, pipe._ref_weight)
        field_piston = field_raw * correction

    pipe.push(hologram)
    compensated = pipe.compensated_field()
    result = pipe.result(z, propagation_index)

    fx, fy = pipe.config.demod.order
    center = pipe.size // 2
    order_px = (int((fy + center) % pipe.size), int((fx + center) % pipe.size))
    return DemodPreview(
        hologram=_host(windowed),
        log_spectrum=np.fft.fftshift(np.log10(np.abs(_host(spectrum)) + 1e-12)),
        mask=_filter_image(pipe),
        order_px=order_px,
        sideband=np.fft.fftshift(_host(crop)),
        field_raw=_host(field_raw),
        field_piston=_host(field_piston),
        field_compensated=_host(compensated),
        field=_host(result.field),
        phase=_host(result.phase),
        intensity=_host(result.intensity("linear")),
        z=float(result.z),
        propagation_index=float(
            result.meta.get("propagation_index", pipe.config.propagation.n_medium)
        ),
        meta=dict(result.meta),
    )
