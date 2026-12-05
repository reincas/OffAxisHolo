"""GUI models without Qt (L1, L7)."""

from offaxisholo.gui.models import AppState, default_operator


def test_default_operator_is_not_empty():
    assert default_operator()


def test_recent_files_order_and_limit():
    state = AppState(operator="HR")
    for i in range(12):
        state.add_recent(f"f{i}.tif")
    state.add_recent("f5.tif")
    assert state.recent_files[0] == "f5.tif" and len(state.recent_files) == 10
    assert state.recent_files.count("f5.tif") == 1


def test_json_round_trip_ignores_unknown_and_fills_defaults():
    state = AppState(operator="HR", recent_files=["a"], parameter_set_path="p.json")
    data = state.to_json() | {"unknown": 1}
    assert AppState.from_json(data) == state
    restored = AppState.from_json({"operator": "", "recent_files": "bad"})
    assert restored.operator and restored.recent_files == []
