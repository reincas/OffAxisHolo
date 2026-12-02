"""UI metadata and units in the configuration classes (K26, GUI-E4)."""

import dataclasses
import typing

import pytest
from synthetic_dhm import make_config

from offaxisholo.realtime import (
    AutofocusConfig,
    AveragingConfig,
    CompensationConfig,
    DemodConfig,
    DHMConfig,
    MetricsConfig,
    PropagationConfig,
    RealtimeConfig,
    SelectionPolicy,
)
from offaxisholo.realtime.config import AVERAGING_MODES, BACKENDS, MASKS, PRECISIONS
from offaxisholo.realtime.focus import AUTOFOCUS_ROIS
from offaxisholo.realtime.selection import POLICIES
from offaxisholo.ui_meta import (
    COUNT_UNITS,
    UI_KEYS,
    UNIT_SUFFIXES,
    field_ui,
    renamed_fields,
    ui,
    ui_field,
)

CLASSES = (
    DHMConfig,
    DemodConfig,
    CompensationConfig,
    AveragingConfig,
    PropagationConfig,
    MetricsConfig,
    RealtimeConfig,
    AutofocusConfig,
    SelectionPolicy,
)

#: Float fields that are dimensionless (no unit, no suffix).
DIMENSIONLESS = {
    "sideband_alpha",
    "edge_alpha",
    "eps_rel",
    "ema_alpha",
    "n_medium",
    "propagation_index",
    "robust_k",
}


def _is_float(annotation) -> bool:
    text = str(annotation)
    return "float" in text and "dict" not in text


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_every_field_has_a_label_and_only_known_keys(cls):
    for name, meta in field_ui(cls).items():
        assert meta.get("label"), f"{cls.__name__}.{name} has no label"
        assert meta.get("section"), f"{cls.__name__}.{name} has no section"
        assert set(meta) <= set(UI_KEYS), f"{cls.__name__}.{name}: {set(meta)}"


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_field_names_carry_their_unit(cls):
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        unit = f.metadata.get("ui", {}).get("unit")
        where = f"{cls.__name__}.{f.name}"
        if unit in UNIT_SUFFIXES:
            assert f.name.endswith(UNIT_SUFFIXES[unit]), f"{where} ({unit})"
        elif unit is None and _is_float(hints[f.name]):
            assert f.name in DIMENSIONLESS, f"{where} is a float without a unit"
        else:
            assert unit is None or unit in COUNT_UNITS, where
    # a name with a unit suffix declares that unit
    for f in dataclasses.fields(cls):
        for unit, suffix in UNIT_SUFFIXES.items():
            if f.name.endswith(suffix):
                assert f.metadata["ui"].get("unit") == unit, f.name


def test_choices_are_the_validated_values():
    assert field_ui(DemodConfig)["mask"]["choices"] == MASKS
    assert field_ui(AveragingConfig)["mode"]["choices"] == AVERAGING_MODES
    assert field_ui(RealtimeConfig)["precision"]["choices"] == PRECISIONS
    assert field_ui(RealtimeConfig)["backend"]["choices"] == BACKENDS
    assert field_ui(AutofocusConfig)["roi"]["choices"] == AUTOFOCUS_ROIS
    assert field_ui(SelectionPolicy)["policy"]["choices"] == POLICIES


def test_ranges_agree_with_the_validation():
    config = make_config()
    for name in ("sideband_alpha", "edge_alpha"):
        meta = field_ui(DemodConfig)[name]
        assert (meta["min"], meta["max"]) == (0.0, 1.0)
        with pytest.raises(ValueError):
            dataclasses.replace(
                config, demod=dataclasses.replace(config.demod, **{name: 1.5})
            ).validate()
    assert field_ui(AveragingConfig)["ema_alpha"]["max"] == 1.0
    assert field_ui(AveragingConfig)["n_obj"]["min"] == 1


def test_metadata_changes_no_defaults():
    p = PropagationConfig()
    assert p.z_m == () and p.padding is False and p.band_limit is True
    assert p.n_medium == 1.0
    a = AveragingConfig()
    assert (a.mode, a.n_obj, a.n_bg, a.window, a.ema_alpha) == (
        "block",
        16,
        64,
        16,
        0.05,
    )
    assert a.gate == {} and AveragingConfig().gate is not a.gate
    assert CompensationConfig().eps_rel == 1e-3
    assert MetricsConfig().saturation_level == 255.0
    assert SelectionPolicy().robust_k == 3.5
    assert RealtimeConfig.__dataclass_fields__["precision"].default == "single"


# ---------------------------------------------------------- deprecation path
def test_old_names_still_work_with_a_warning():
    with pytest.warns(DeprecationWarning, match="z_m"):
        p = PropagationConfig(z=(1e-6,))
    assert p.z_m == (1e-6,)
    with pytest.warns(DeprecationWarning, match="z_m"):
        assert p.z == (1e-6,)
    with pytest.warns(DeprecationWarning):
        q = dataclasses.replace(p, z=(2e-6,))
    assert q.z_m == (2e-6,)

    with pytest.warns(DeprecationWarning, match="deprecated"):
        dhm = DHMConfig(wavelength=0.675e-6, pixel_pitch=(1e-7, 1e-7), dc_radius=10)
    assert dhm.wavelength_m == 0.675e-6 and dhm.pixel_pitch_m == (1e-7, 1e-7)


def test_old_json_keys_load_and_new_keys_are_written():
    config = make_config(propagation={"z_m": (-2.6e-6,)})
    data = config.to_dict()
    assert "z_m" in data["propagation"] and "z" not in data["propagation"]
    assert "wavelength_m" in data["dhm"] and "pixel_pitch_m" in data["dhm"]

    old = {**data}
    old["propagation"] = {**data["propagation"]}
    old["propagation"]["z"] = old["propagation"].pop("z_m")
    old["dhm"] = {**data["dhm"]}
    old["dhm"]["wavelength"] = old["dhm"].pop("wavelength_m")
    old["dhm"]["pixel_pitch"] = old["dhm"].pop("pixel_pitch_m")
    with pytest.warns(DeprecationWarning):
        loaded = RealtimeConfig.from_dict(old)
    assert loaded == RealtimeConfig.from_dict(data) == config
    assert loaded.config_hash() == config.config_hash()


# ------------------------------------------------------------- the helpers
def test_ui_helpers_refuse_unknown_keys_and_units():
    with pytest.raises(KeyError):
        ui(colour="red")
    with pytest.raises(ValueError):
        ui(unit="furlong")
    assert ui(label="x", unit=None) == {"label": "x"}


def test_ui_field_keeps_other_metadata_and_defaults():
    @dataclasses.dataclass
    class Example:
        a_um: float = ui_field(1.0, label="A", unit="µm", metadata={"x": 1})
        b: list = ui_field(default_factory=list, label="B")

    f = {f.name: f for f in dataclasses.fields(Example)}
    assert f["a_um"].metadata["x"] == 1 and f["a_um"].metadata["ui"]["unit"] == "µm"
    assert Example().a_um == 1.0 and Example().b == []


def test_renamed_fields_refuses_an_unknown_target():
    with pytest.raises(ValueError):

        @renamed_fields(old="missing")
        @dataclasses.dataclass
        class Bad:
            value: int = 0
