"""
Hologram-domain quality methods (P4, decided 2026-12-06).

Methods that improve the raw hologram before the spatial filtering of the first
diffraction order: denoising filters, later the combination of holograms taken
at several positions (needed for inline holograms). They belong to the core of
``offaxisholo`` (no matplotlib, no MIRA): MIRA may import a numeric kernel from
here (pattern of ``reconstruction.fieldops``), never the reverse. Stitching and
fusion of reconstructed products stay in MIRA.

A filter is a function ``f(data, **options) -> array`` on a 2D real hologram;
it must keep the shape and work with NumPy and CuPy arrays (use
:func:`offaxisholo.backend.get_namespace`). Filters are registered by name with
:func:`register_filter` and applied in order by :func:`apply_filters`.

Built-in filters (P21, maintainer decision 2026-12-06; :mod:`.filters`):
``"median"`` (``size``), ``"gaussian"`` (``sigma``) and ``"hot_pixel"``
(``mask`` from :func:`.filters.hot_pixel_map`, or ``threshold``; ``size``). They run only when selected, so the default
reconstruction (no filter) is unchanged. The speckle reduction over several
positions works on reconstructed fields:
:mod:`offaxisholo.reconstruction.speckle_fusion` (P22).
"""

from __future__ import annotations

from typing import Callable, Iterable

from .. import backend

#: Registered hologram filters, name -> function(data, **options).
_FILTERS: dict[str, Callable] = {}


def register_filter(name: str, func: Callable, *, replace: bool = False) -> None:
    """
    Register a hologram filter under ``name``.

    Raises
    ------
    ValueError
        If ``name`` is already registered and ``replace`` is False.
    """
    if not callable(func):
        raise TypeError(f"filter {name!r} must be callable")
    if name in _FILTERS and not replace:
        raise ValueError(f"filter {name!r} is already registered")
    _FILTERS[name] = func


def unregister_filter(name: str) -> None:
    """Remove a registered filter (no error if it is unknown)."""
    _FILTERS.pop(name, None)


def available_filters() -> tuple[str, ...]:
    """Names of the registered filters, sorted."""
    return tuple(sorted(_FILTERS))


def _normalise(spec) -> tuple[str, dict]:
    """``"name"`` or ``("name", {options})`` -> (name, options)."""
    if isinstance(spec, str):
        return spec, {}
    try:
        name, options = spec
    except (TypeError, ValueError):
        raise TypeError(
            f"filter must be a name or (name, options), not {spec!r}"
        ) from None
    return name, dict(options or {})


def _plain(value):
    """Option value for the metadata: arrays (e.g. a hot-pixel mask) as a summary."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        summary = {"array_shape": list(value.shape), "dtype": str(value.dtype)}
        if str(value.dtype) == "bool":
            summary["count"] = int(backend.to_numpy(value).sum())
        return summary
    return value


def describe_filters(filters: Iterable | None) -> list:
    """Filters as plain data for the metadata: ``[{"name": ..., "options": {...}}]``
    (array options are summarised by shape, dtype and, for masks, the count)."""
    return [
        {"name": name, "options": {k: _plain(v) for k, v in options.items()}}
        for name, options in (_normalise(s) for s in (filters or []))
    ]


def apply_filters(data, filters: Iterable | None):
    """
    Apply hologram filters in order.

    Parameters
    ----------
    data : array_like
        2D real hologram (NumPy or CuPy); it is not modified.
    filters : iterable or None
        Filter names or ``(name, options)`` pairs; None or empty returns
        ``data`` itself (no copy, the default reconstruction is unchanged).

    Raises
    ------
    NotImplementedError
        For a filter name that is not registered.
    ValueError
        If a filter changes the shape of the hologram.
    """
    specs = [_normalise(s) for s in (filters or [])]
    for name, _ in specs:
        if name not in _FILTERS:
            known = ", ".join(available_filters()) or "none registered"
            raise NotImplementedError(f"filter {name!r} not implemented ({known})")
    if not specs:
        return data
    result = data
    for name, options in specs:
        filtered = _FILTERS[name](result, **options)
        if filtered.shape != result.shape:
            raise ValueError(
                f"filter {name!r} changed the hologram shape "
                f"{result.shape} -> {filtered.shape}"
            )
        result = filtered
    xp = backend.get_namespace(data)
    return xp.asarray(result)


from .filters import BUILTIN_FILTERS as _BUILTIN  # noqa: E402

for _name, _func in _BUILTIN.items():
    register_filter(_name, _func)
del _name, _func

__all__ = [
    "apply_filters",
    "available_filters",
    "describe_filters",
    "register_filter",
    "unregister_filter",
]
