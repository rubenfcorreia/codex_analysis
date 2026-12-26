from __future__ import annotations

import json
from pathlib import Path

from analysis.shared.analysis_families.mixed_model import (
    order_mixed_model_states,
    run_mixed_model_family,
)


def _rows(states):
    rows = []
    for animal in ("a1", "a2", "a3"):
        for unit in ("u1", "u2"):
            for index, state in enumerate(states):
                rows.append({
                    "animal_id": animal,
                    "day_id": f"{animal}_day",
                    "unit_id": f"{animal}_{unit}",
                    "state": state,
                    "mean_activity": float(index + 1),
                })
    return rows


def test_mixed_model_baseline_priority_matches_presets():
    assert order_mixed_model_states(["quiet_awake_movies", "nrem_movies"]) == [
        "quiet_awake_movies", "nrem_movies"
    ]
    assert order_mixed_model_states(["nrem", "quiet_awake", "rem"]) == [
        "quiet_awake", "nrem", "rem"
    ]
    assert order_mixed_model_states(["nrem_blank", "quiet_awake_blank", "rem_blank"]) == [
        "quiet_awake_blank", "nrem_blank", "rem_blank"
    ]


def test_configured_presets_select_expected_mixed_model_baselines():
    presets = json.loads(Path("analysis/comparison_presets.json").read_text())["presets"]
    expected = {
        "movies_state_comparisons": "quiet_awake_movies",
        "blank_state_comparisons": "quiet_awake_blank",
        "all_states": "quiet_awake_blank",
        "nrem_substates_vs_sleep": "quiet_awake",
        "quiet_blank_movies_sleep_states": "quiet_awake_blank",
    }
    for name, baseline in expected.items():
        states = presets[name]["state_comparison_states"]
        assert order_mixed_model_states(states)[0] == baseline


def test_mixed_model_uses_selected_state_as_categorical_reference():
    result = run_mixed_model_family(
        _rows(["nrem_movies", "quiet_awake_movies"]),
        "mean_activity",
        "selected_state",
        [{"kind": "state_pair", "state_a": "nrem_movies", "state_b": "quiet_awake_movies"}],
        0,
        state_order=["nrem_movies", "quiet_awake_movies"],
    )
    design = result["design"]
    assert design["state_reference"] == "quiet_awake_movies"
    assert design["state_levels"][:2] == ["quiet_awake_movies", "nrem_movies"]
    assert all("quiet_awake_movies" not in row["term"] for row in result["summary_rows"])
