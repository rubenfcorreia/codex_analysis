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
