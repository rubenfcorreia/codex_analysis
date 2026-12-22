from pathlib import Path
import json

from analysis.multi_dendrites_pipeline.analysis_families.core import (
    ANALYSIS_FAMILIES,
    STATE_METRIC_NAMES,
    normalize_analysis_families,
)
from analysis.shared.plots.dendrite_plot_support import ALL_REQUESTED_STATES


def test_multi_launcher_uses_shared_runtime_not_dendrites_launcher():
    source = Path("analysis/multi_dendrites_pipeline/multi_dendrites_pipeline.py").read_text()
    assert "dendrites_impl" not in source
    assert "analysis.dendrites_pipeline" not in source
    assert "shared_pipeline_main" in source


def test_multi_family_registry_is_dendrite_only():
    config = json.loads(Path("analysis/multi_dendrites_pipeline/analysis_families.json").read_text())
    enabled = set(config["families"])
    assert "spine_coactivity" not in enabled
    assert "spine_coactivity" not in ANALYSIS_FAMILIES
    assert "spine_coactivity" not in normalize_analysis_families(None)


def test_multi_state_metrics_are_dendrite_only():
    assert STATE_METRIC_NAMES == (
        "dendrite_mean",
        "dendrite_event_frequency_per_min",
    )


def test_all_states_preset_retains_rem():
    presets = json.loads(Path("analysis/comparison_presets.json").read_text())["presets"]
    assert "rem" in presets["all_states"]["state_comparison_states"]


def test_enabled_presets_use_known_state_labels():
    presets = json.loads(Path("analysis/comparison_presets.json").read_text())["presets"]
    allowed = set(ALL_REQUESTED_STATES)
    for preset in presets.values():
        if preset.get("enabled", True):
            assert set(preset["state_comparison_states"]).issubset(allowed)


def test_empty_basal_apical_selection_does_not_clear_state_selection():
    from analysis.shared.plots.dendrite_plot_support import resolve_analysis_state_selections

    states, basal_apical, _ = resolve_analysis_state_selections(
        {
            "state_mode": "quiet",
            "movie_trial_types": ["blank", "movies"],
            "basal_apical_states": [],
        },
        movie_expids=["2026-11-25_01_ESRC039"],
        sleep_expids=["2026-11-25_02_ESRC039"],
    )
    assert "quiet_awake_blank" in states
    assert "nrem_movies" in states
    assert basal_apical == []


def test_multi_cli_exposes_poster_family_selection():
    from analysis.shared.plots.dendrite_plot_support import build_arg_parser

    args = build_arg_parser().parse_args(["--poster-families", "mixed_model"])
    assert args.poster_families == ["mixed_model"]
