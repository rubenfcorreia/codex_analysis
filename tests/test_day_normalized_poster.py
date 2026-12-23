from pathlib import Path

from analysis.shared.analysis_families.day_normalized import plot_summary


def test_day_normalized_poster_writes_combined_boxplot_lines(tmp_path: Path):
    rows = [
        {"day_id": "mouse1_2024-01-01", "unit_id": "d1", "state": "quiet_awake", "difference": 0.1, "visual_response_cohort": "all", "anatomical_compartment": "apical"},
        {"day_id": "mouse1_2024-01-01", "unit_id": "d1", "state": "nrem", "difference": -0.2, "visual_response_cohort": "all", "anatomical_compartment": "apical"},
        {"day_id": "mouse1_2024-01-01", "unit_id": "d2", "state": "quiet_awake", "difference": 0.3, "visual_response_cohort": "all", "anatomical_compartment": "apical"},
    ]
    paths = plot_summary(
        {"metrics": {"activity": {"roi_rows": rows, "summary_rows": []}}},
        tmp_path / "figures",
        poster_output_dir=tmp_path / "poster",
    )
    names = {path.name for path in paths}
    assert "day_normalized_activity_boxplot_lines.svg" in names
    assert "day_normalized_activity_boxplot_lines.png" in names
    assert not any(name.endswith("_line.svg") for name in names)
    svg = (tmp_path / "poster" / "day_normalized" / "activity" / "apical" / "day_normalized_activity_boxplot_lines.svg").read_text()
    assert "#f58518" in svg
    assert "#54a24b" in svg
