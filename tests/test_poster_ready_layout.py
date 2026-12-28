from pathlib import Path

from analysis.shared.plots.poster_ready import write_combined_state_mixed_model_poster_figure


def test_combined_poster_keeps_boxplots_without_mixed_model_fit(tmp_path: Path):
    path = write_combined_state_mixed_model_poster_figure(
        output_dir=tmp_path,
        entity_label="dendrite",
        dff_mixed_model_rows={"responsive": {}, "nonresponsive": {}},
        frequency_mixed_model_rows={"responsive": {}, "nonresponsive": {}},
        state_order=["quiet_awake", "nrem", "rem"],
        dff_state_values={
            "responsive": {"quiet_awake": [0.1, 0.2], "nrem": [0.3]},
            "nonresponsive": {"quiet_awake": [0.05], "nrem": [0.1]},
        },
        frequency_state_values={
            "responsive": {"quiet_awake": [1.0, 2.0], "nrem": [3.0]},
            "nonresponsive": {"quiet_awake": [0.5], "nrem": [1.5]},
        },
        output_stem="combined",
    )
    assert path is not None
    svg = Path(path).read_text()
    assert "dF/F distributions" in svg
    assert "Frequency distributions" in svg
    assert svg.count("Mixed-model forest unavailable") == 2


def test_combined_multi_dendrites_is_apical_only_and_has_no_forest_legend(monkeypatch, tmp_path: Path):
    captured_orders = []
    from analysis.shared import plots as _plots
    monkeypatch.setattr(_plots.poster_ready, "_boxplot", lambda ax, values, order, **kwargs: captured_orders.append(tuple(order)))

    state_order = ["quiet_awake", "nrem", "rem"]
    apical_values = {
        "responsive": {f"apical_{state}": [1.0, 1.2] for state in state_order},
        "nonresponsive": {f"apical_{state}": [0.5, 0.7] for state in state_order},
    }
    rows = {
        "responsive": {
            "summary_rows": {
                "mean": [
                    {"term": "state[apical_quiet_awake]", "estimate": 0.1, "p_value": 0.2},
                    {"term": "state[apical_nrem]", "estimate": 0.2, "p_value": 0.01},
                    {"term": "compartment[Basal]", "estimate": 0.3, "p_value": 0.2},
                    {"term": "state[Basal NREM]", "estimate": 0.4, "p_value": 0.2},
                ]
            }
        },
        "nonresponsive": {
            "summary_rows": {
                "mean": [
                    {"term": "state[apical_quiet_awake]", "estimate": 0.1, "p_value": 0.2},
                    {"term": "state[apical_nrem]", "estimate": 0.2, "p_value": 0.01},
                    {"term": "compartment[Apical]", "estimate": 0.3, "p_value": 0.2},
                    {"term": "state[Basal NREM]", "estimate": 0.4, "p_value": 0.2},
                ]
            }
        },
    }
    combined = write_combined_state_mixed_model_poster_figure(
        output_dir=tmp_path,
        entity_label="dendrite",
        dff_mixed_model_rows=rows,
        frequency_mixed_model_rows=rows,
        state_order=state_order,
        dff_state_values=apical_values,
        frequency_state_values=apical_values,
        compartments=("apical",),
        dff_preferred_response_keys=("mean",),
        frequency_preferred_response_keys=("mean",),
        output_stem="combined_apical",
    )
    assert combined is not None
    svg = Path(combined).read_text()
    assert "Basal" not in svg
    assert "Apical" not in svg
    assert "estimate" not in svg
    assert "p &lt; 0.05" not in svg
    assert captured_orders == [tuple(state_order), tuple(state_order)]


def test_frequency_mixed_model_can_suppress_forest_legend(tmp_path: Path):
    from analysis.shared.plots.poster_ready import write_state_mixed_model_poster_figure

    rows = {
        "responsive": {"summary_rows": {"frequency": [
            {"term": "state[quiet_awake]", "estimate": 0.1, "p_value": 0.2},
        ]}},
        "nonresponsive": {"summary_rows": {"frequency": [
            {"term": "state[quiet_awake]", "estimate": 0.1, "p_value": 0.2},
        ]}},
    }
    output = write_state_mixed_model_poster_figure(
        output_dir=tmp_path,
        entity_label="dendrite",
        responsive_state_values={"quiet_awake": [1.0, 1.2]},
        nonresponsive_state_values={"quiet_awake": [0.5, 0.7]},
        mixed_model_rows=rows,
        state_order=["quiet_awake"],
        preferred_response_keys=("frequency",),
        show_forest_legend=False,
        output_stem="frequency",
    )
    assert output is not None
    svg = Path(output).read_text()
    assert "estimate" not in svg
    assert "p &lt; 0.05" not in svg


def test_combined_multi_dendrites_collapses_prefixed_cached_state_order(tmp_path: Path):
    state_order = [
        "basal_quiet_awake_blank",
        "basal_nrem",
        "basal_rem",
        "apical_quiet_awake_blank",
        "apical_nrem",
        "apical_rem",
    ]
    values = {
        "responsive": {state: [1.0, 1.2] for state in state_order},
        "nonresponsive": {state: [0.5, 0.7] for state in state_order},
    }
    path = write_combined_state_mixed_model_poster_figure(
        output_dir=tmp_path,
        entity_label="dendrite",
        dff_mixed_model_rows={"responsive": {}, "nonresponsive": {}},
        frequency_mixed_model_rows={"responsive": {}, "nonresponsive": {}},
        state_order=state_order,
        dff_state_values=values,
        frequency_state_values=values,
        compartments=("apical",),
        output_stem="collapsed",
    )
    assert path is not None
    svg = Path(path).read_text()
    assert svg.count("Quiet Awake Blank") == 2
    assert svg.count("NREM") == 2
    assert svg.count(">REM</text>") == 2
    assert "Basal" not in svg
    assert "Apical" not in svg



def test_spine_blank_movie_poster_renders_basal_and_apical_series(tmp_path: Path):
    from analysis.shared.plots.poster_ready import write_blank_movie_state_boxplot_figure

    values = {
        "basal_quiet_awake_blank": [0.1, 0.2],
        "basal_quiet_awake_movies": [0.3, 0.4],
        "apical_quiet_awake_blank": [0.5, 0.6],
        "apical_quiet_awake_movies": [0.7, 0.8],
    }
    path = write_blank_movie_state_boxplot_figure(
        output_dir=tmp_path,
        entity_label="spine",
        responsive_blank_values={key: value for key, value in values.items() if key.endswith("_blank")},
        responsive_movie_values={key: value for key, value in values.items() if key.endswith("_movies")},
        nonresponsive_blank_values={},
        nonresponsive_movie_values={},
        blank_state_order=["quiet_awake_blank"],
        movie_state_order=["quiet_awake_movies"],
        output_stem="spine_compartments",
    )
    assert path is not None
    svg = Path(path).read_text()
    assert "Basal" in svg
    assert "Apical" in svg
