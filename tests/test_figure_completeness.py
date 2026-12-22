from pathlib import Path

from analysis.shared.figure_completeness import build_figure_completeness_report

def test_completeness_reports_missing_families(tmp_path: Path):
    path = tmp_path / "mixed_model_result.svg"
    path.write_text("svg")
    report = build_figure_completeness_report(
        tmp_path, [path], expected_families=["mixed_model", "state"]
    )
    assert report["status"] == "partial"
    assert report["missing_families"] == ["state"]


def test_completeness_accepts_relative_paths(tmp_path: Path):
    (tmp_path / "visual_response.svg").write_text("svg")
    report = build_figure_completeness_report(
        tmp_path, ["visual_response.svg"], expected_families=["visual_response"]
    )
    assert report["status"] == "complete"
    assert report["generated_file_count"] == 1


def test_empty_explicit_output_is_not_all_families(tmp_path: Path):
    report = build_figure_completeness_report(tmp_path, [], expected_families=[])
    assert report["status"] == "disabled"


def test_explicit_figure_family_selection_is_independent_of_analysis_selection():
    from analysis.shared.plots.dendrite_plot_support import write_poster_ready_figures
    import inspect
    assert "figure_families" in inspect.signature(write_poster_ready_figures).parameters


def test_poster_family_tokens_are_classified(tmp_path: Path):
    (tmp_path / "poster_ready.svg").write_text("svg")
    (tmp_path / "poster_4square.svg").write_text("svg")
    report = build_figure_completeness_report(
        tmp_path, ["poster_ready.svg", "poster_4square.svg"],
        expected_families=["poster_ready", "poster_4square"],
    )
    assert report["status"] == "complete"


def test_pca_family_filter_selects_cached_labels():
    from analysis.pca_pipeline.pca_pipeline import _select_pca_figure_payloads
    payloads = [("day_soma", {}, []), ("day_bouton", {}, []), ("day_spine", {}, [])]
    selected = _select_pca_figure_payloads(payloads, ["soma", "spine"])
    assert [item[0] for item in selected] == ["day_soma", "day_spine"]
