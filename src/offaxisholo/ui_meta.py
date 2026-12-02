"""
Form metadata for configuration dataclasses (K26, GUI-E4).

A GUI builds its forms from the dataclass fields: ``ui_field`` stores label,
unit, limits, step, decimals, help text, section, an "advanced" flag and the
allowed choices under ``metadata["ui"]`` of a field; ``field_ui`` reads them.
The metadata changes no behaviour (defaults, validation, serialisation and
hashes stay as they are).

    @dataclass
    class PropagationConfig:
        z_m: tuple = ui_field((), label="Distances", unit="m", section="Propagation")

    field_ui(PropagationConfig)["z_m"]["unit"]   # 'm'

Field names carry their physical unit (``UNIT_SUFFIXES``, checked by
``tests/realtime/test_ui_meta.py``). Counting units (``px``, ``frames``,
``counts``) and dimensionless values need no suffix.

``renamed_fields`` keeps an old field name working (constructor keyword,
``dataclasses.replace``, attribute, ``from_dict`` key) with a
``DeprecationWarning``.

The keys are the same as in nanofactorysystem ``ui_meta`` (T186), so one GUI
form builder serves both packages.
"""

from __future__ import annotations

import warnings
from dataclasses import MISSING, field, fields

__all__ = [
    "UI_KEYS",
    "UNIT_SUFFIXES",
    "COUNT_UNITS",
    "ui",
    "ui_field",
    "field_ui",
    "renamed_fields",
]

#: Keys a field's ``metadata["ui"]`` may hold (GUI-E4).
UI_KEYS = (
    "label",
    "unit",
    "min",
    "max",
    "step",
    "decimals",
    "help",
    "section",
    "advanced",
    "choices",
)

#: Physical unit -> suffix the field name must end with.
UNIT_SUFFIXES = {
    "m": "_m",
    "µm": "_um",
    "nm": "_nm",
    "rad": "_rad",
    "s": "_s",
    "deg": "_deg",
}

#: Units that count things; a field name needs no suffix for them.
COUNT_UNITS = ("px", "frames", "counts")


def ui(**values) -> dict:
    """Checked UI metadata dict (unknown keys raise ``KeyError``)."""
    unknown = set(values) - set(UI_KEYS)
    if unknown:
        raise KeyError(
            f"Unknown UI metadata keys {sorted(unknown)}; allowed: {UI_KEYS}"
        )
    unit = values.get("unit")
    if unit is not None and unit not in UNIT_SUFFIXES and unit not in COUNT_UNITS:
        allowed = sorted(UNIT_SUFFIXES) + list(COUNT_UNITS)
        raise ValueError(f"Unknown unit {unit!r}; allowed: {allowed}")
    return {key: value for key, value in values.items() if value is not None}


def ui_field(default=MISSING, *, default_factory=MISSING, metadata=None, **ui_values):
    """A ``dataclasses.field`` with UI metadata under ``metadata["ui"]``.

    Parameters
    ----------
    default, default_factory
        As in ``dataclasses.field``.
    metadata : dict, optional
        Further metadata kept next to ``"ui"``.
    **ui_values
        Keys of ``UI_KEYS``.
    """
    meta = dict(metadata or {})
    meta["ui"] = ui(**ui_values)
    if default_factory is not MISSING:
        return field(default_factory=default_factory, metadata=meta)
    if default is MISSING:
        return field(metadata=meta)
    return field(default=default, metadata=meta)


def field_ui(cls) -> dict:
    """``{field name: UI metadata}`` of a dataclass (empty dict for fields without)."""
    return {f.name: dict(f.metadata.get("ui", {})) for f in fields(cls)}


def renamed_fields(**old_to_new):
    """Class decorator (after ``@dataclass``): accept old field names.

    The old name works as constructor keyword (also through
    ``dataclasses.replace``; it wins over the new name there) and as
    attribute, each with a ``DeprecationWarning``. ``cls._renamed_fields``
    maps old to new names for ``from_dict``.
    """

    def decorate(cls):
        names = {f.name for f in fields(cls)}
        for new in old_to_new.values():
            if new not in names:
                raise ValueError(f"{cls.__name__} has no field {new!r}")
        original_init = cls.__init__

        def __init__(self, *args, **kwargs):
            for old, new in old_to_new.items():
                if old in kwargs:
                    _warn(cls, old, new, stacklevel=3)
                    kwargs[new] = kwargs.pop(old)
            original_init(self, *args, **kwargs)

        __init__.__doc__ = original_init.__doc__
        __init__.__wrapped__ = original_init
        cls.__init__ = __init__
        for old, new in old_to_new.items():
            setattr(cls, old, _alias(cls, old, new))
        cls._renamed_fields = dict(old_to_new)
        return cls

    return decorate


def _warn(cls, old, new, stacklevel=2):
    warnings.warn(
        f"{cls.__name__}.{old} is deprecated; use {new} (unit in the name, K26).",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def _alias(cls, old, new):
    def getter(self):
        _warn(cls, old, new, stacklevel=3)
        return getattr(self, new)

    def setter(self, value):
        _warn(cls, old, new, stacklevel=3)
        setattr(self, new, value)

    return property(getter, setter, doc=f"Deprecated alias of ``{new}``.")
