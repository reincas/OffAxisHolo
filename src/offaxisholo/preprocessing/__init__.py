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

Which filters are built in is still open (maintainer); the registry starts
empty, so the default reconstruction (no filter) is unchanged.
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


def describe_filters(filters: Iterable | None) -> list:
    """Filters as plain data for the metadata: ``[{"name": ..., "options": {...}}]``."""
    return [
        {"name": name, "options": options}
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


__all__ = [
    "apply_filters",
    "available_filters",
    "describe_filters",
    "register_filter",
    "unregister_filter",
]
