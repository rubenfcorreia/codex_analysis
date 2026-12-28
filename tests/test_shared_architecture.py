from __future__ import annotations

import ast
from pathlib import Path

from analysis.shared.analysis_families import require_split_groups, scope_split_rows
from analysis.shared.analysis_families.common_helpers import build_state_masks_movie, classify_movie_name, movie_trial_type_suffix
from analysis.shared.state_utils import resolve_analysis_state_selections
from analysis.shared.figure_paths import (
    comparison_leaf_figure_root,
    poster_ready_root,
    poster_pipeline_token,
    prefix_poster_artifacts,
    shared_figure_root,
    standalone_figure_root,
)
from analysis.shared.result_manifest import write_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_shared_figure_roots_are_canonical() -> None:
    assert comparison_leaf_figure_root({"branch_first_output_root": "/tmp/preset"}, branch="activity_split", basis="nrem") == Path("/tmp/preset/activity_split/nrem")
    assert shared_figure_root("/tmp/pipeline") == Path("/tmp/pipeline/figures/general")
    assert standalone_figure_root("/tmp/run") == Path("/tmp/run/figures")
    assert poster_ready_root("/tmp/repo", "multi_dendrites_pipeline") == Path("/tmp/repo/results/poster_ready/multi_dendrites_pipeline")


def test_poster_artifact_names_identify_pipeline_and_preset(tmp_path: Path) -> None:
    path = tmp_path / "dendrite_state_mixed_model_poster_ready.svg"
    path.write_text("<svg />")
    renamed = prefix_poster_artifacts(tmp_path, "multi_dendrites_pipeline", "nrem_substates_vs_sleep")
    assert renamed == [tmp_path / "multi_dendrite__nrem_substates_vs_sleep__multi_dendrite_state_mixed_model_poster_ready.svg"]
    assert poster_pipeline_token("multi_dendrites_pipeline") == "multi_dendrite"


def test_dendrite_poster_imports_shared_compartment_palette() -> None:
    """The poster module must use the canonical shared palette helpers."""
    from analysis.shared import state_utils
    from analysis.shared.plots import dendrite_poster

    assert callable(state_utils.compartment_display_color)
    assert callable(state_utils.compartment_hatch)
    assert dendrite_poster.compartment_hatch("apical") == "///"


def test_soma_poster_preset_fallback_filters_state_families() -> None:
    from analysis.soma_bouton_pipeline.soma_bouton_pipeline import _filter_poster_preset_rows

    activity_rows = [
        {"state": "quiet_awake_blank", "mean": 1.0},
        {"state": "nrem_movies", "mean": 2.0},
        {"state": "rem", "mean": 3.0},
    ]
    assert _filter_poster_preset_rows(
        activity_rows, "blank_state_comparisons", "state_activity_by_experiment.csv"
    ) == [activity_rows[0]]
    assert _filter_poster_preset_rows(
        activity_rows, "movies_state_comparisons", "state_activity_by_experiment.csv"
    ) == [activity_rows[1]]

    comparison_rows = [
        {"state_a": "quiet_awake_blank", "state_b": "nrem_blank"},
        {"state_a": "quiet_awake_blank", "state_b": "nrem_movies"},
    ]
    assert _filter_poster_preset_rows(
        comparison_rows, "blank_state_comparisons", "state_comparisons_movie.csv"
    ) == [comparison_rows[0]]


def test_split_rows_are_scoped_and_require_two_groups() -> None:
    rows = [
        {"state": "nrem", "split_group": "more_active", "analysis_branch_name": "activity_split", "analysis_basis_name": "nrem"},
        {"state": "nrem", "split_group": "less_active", "analysis_branch_name": "activity_split", "analysis_basis_name": "nrem"},
        {"state": "rem", "split_group": "wrong_state", "analysis_branch_name": "activity_split", "analysis_basis_name": "rem"},
    ]
    scoped = scope_split_rows(rows, branch="activity_split", basis="nrem", selected_states=["nrem"])
    assert {row["split_group"] for row in scoped} == {"more_active", "less_active"}
    assert require_split_groups(scoped, branch="activity_split", basis="nrem") == ("more_active", "less_active")


def test_movie_masks_accept_time_duration_and_f1_type() -> None:
    import numpy as np

    masks, metadata, _ = build_state_masks_movie(
        np.arange(0.0, 40.0, 1.0),
        [{"time": "10", "duration": "5", "F1_type": "movie"}],
        ["time", "duration", "F1_type"],
        None,
        None,
        {"state_10hz_t": np.array([0.0, 40.0]), "state_10hz": np.array([1.0, 1.0])},
        0.0,
    )
    assert metadata[0]["state_label"] == "quiet_awake_movies"
    assert masks["quiet_awake_movies"].sum() == 5


def test_split_rows_normalize_roi_membership_group() -> None:
    rows = [
        {"state": "nrem", "group": "more_active", "branch_name": "activity_split", "basis_name": "nrem"},
        {"state": "nrem", "group": "less_active", "branch_name": "activity_split", "basis_name": "nrem"},
    ]
    scoped = scope_split_rows(rows, branch="activity_split", basis="nrem", selected_states=["nrem"])
    assert {row["split_group"] for row in scoped} == {"more_active", "less_active"}
    assert require_split_groups(scoped, branch="activity_split", basis="nrem") == ("more_active", "less_active")


def test_split_rows_reject_missing_group() -> None:
    try:
        require_split_groups([{"split_group": "only"}], branch="frequency_split", basis="nrem")
    except ValueError as exc:
        assert "at least 2 split groups" in str(exc)
    else:
        raise AssertionError("one split group must fail")


def test_manifest_write_is_atomic_and_rejects_missing_artifacts(tmp_path: Path) -> None:
    root = tmp_path / "leaf"
    artifact = root / "state" / "figure.svg"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("<svg />")
    path = write_manifest(root, {"output_root": str(root), "output_artifacts": ["state/figure.svg"]})
    assert path.exists()
    try:
        write_manifest(root, {"output_root": str(root), "output_artifacts": ["missing.svg"]})
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing artifact must prevent manifest publication")


def test_soma_plot_module_is_compatibility_only() -> None:
    tree = ast.parse((ROOT / "analysis/soma_bouton_pipeline/plots.py").read_text())
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "savefig" for node in ast.walk(tree))


def test_soma_analysis_family_modules_are_compatibility_only() -> None:
    for name in ("core.py", "state.py", "correlation.py", "lag.py", "transitions.py"):
        tree = ast.parse((ROOT / "analysis/soma_bouton_pipeline/analysis_families" / name).read_text())
        assert not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in tree.body if getattr(node, "name", "") != "__all__")


def test_active_pipeline_modules_do_not_save_figures_directly() -> None:
    for directory in (ROOT / "analysis/dendrites_pipeline", ROOT / "analysis/soma_bouton_pipeline"):
        for path in directory.rglob("*.py"):
            if "/shared/" in str(path):
                continue
            assert "savefig(" not in path.read_text(), path


def test_shared_layer_does_not_import_pipeline_modules() -> None:
    for path in (ROOT / "analysis/shared").rglob("*.py"):
        text = path.read_text()
        assert "analysis.dendrites_pipeline" not in text, path
        assert "analysis.soma_bouton_pipeline" not in text, path


def test_analysis_family_dispatch_preserves_scope() -> None:
    from analysis.shared.analysis_families import AnalysisScope, run_analysis_family
    scope = AnalysisScope("dendrites", "preset", "activity_split", "nrem", ("nrem",), "activity")
    result = run_analysis_family("calcium_events", [], scope, {})
    assert result.family == "calcium_events"
    assert result.scope == scope
    assert result.metadata["contract_version"]


def test_dendrites_accept_activity_probability_family() -> None:
    from analysis.dendrites_pipeline.analysis_families.core import normalize_analysis_families

    assert normalize_analysis_families(["activity_probability"]) == ["activity_probability"]


def test_movie_name_categories_and_suffixes() -> None:
    assert classify_movie_name(r"D:\bonsai_resources\all_movie_clips_bv_sets\007\00000") == "blank"
    assert classify_movie_name(r"D:\bonsai_resources\all_movie_clips_bv_sets\007\01007") == "grating"
    assert classify_movie_name(r"D:\bonsai_resources\all_movie_clips_bv_sets\007\02001") == "zebra"
    assert classify_movie_name(r"D:\bonsai_resources\all_movie_clips_bv_sets\007\00303") == "movies"
    assert movie_trial_type_suffix("grating") == "gratings"
    assert movie_trial_type_suffix("zebra") == "zebras"


def test_movie_masks_assign_wheel_based_quiet_and_active_labels() -> None:
    import numpy as np

    rows = [
        {"time": 0, "duration": 4, "F1_type": "movie", "F1_name": r"D:\bonsai_resources\all_movie_clips_bv_sets\007\00000"},
        {"time": 5, "duration": 4, "F1_type": "movie", "F1_name": r"D:\bonsai_resources\all_movie_clips_bv_sets\007\02001"},
    ]
    masks, metadata, _ = build_state_masks_movie(
        np.arange(0.0, 10.0),
        rows,
        list(rows[0]),
        np.arange(0.0, 10.0),
        np.array([0.1, 0.1, 0.1, 0.1, 0.1, 2.0, 2.0, 2.0, 2.0, 0.1]),
        None,
        1.0,
    )
    assert metadata[0]["state_label"] == "quiet_awake_blank"
    assert metadata[1]["state_label"] == "active_awake_zebras"
    assert masks["quiet_awake_blank"].sum() == 4
    assert masks["active_awake_zebras"].sum() == 4


def test_default_sleep_state_selection_uses_canonical_labels() -> None:
    assert resolve_analysis_state_selections({}, "sleep") == ["nrem", "rem", "quiet_awake", "active_awake", "all"]


def test_movie_trial_is_split_at_sleep_state_boundary() -> None:
    import numpy as np

    masks, metadata, _ = build_state_masks_movie(
        np.arange(5.0),
        [{"time": 0, "duration": 4, "F1_type": "movie", "F1_name": r"D:\bonsai_resources\all_movie_clips_bv_sets\007\00303"}],
        ["time", "duration", "F1_type", "F1_name"],
        None,
        None,
        {"state_10hz_t": np.array([0.0, 2.0, 4.0]), "state_10hz": np.array([1.0, 2.0, 2.0])},
        0.0,
    )
    assert [row["sleep_state_label"] for row in metadata] == ["quiet_awake", "nrem"]
    assert [row["parent_trial_index"] for row in metadata] == [0, 0]
    assert masks["quiet_awake_movies"].sum() == 1
    assert masks["nrem_movies"].sum() == 3


def test_movie_trial_omits_unassigned_sleep_state_segments() -> None:
    import numpy as np

    masks, metadata, _ = build_state_masks_movie(
        np.arange(6.0),
        [{"time": 0, "duration": 6, "F1_type": "movie", "F1_name": r"D:\bonsai_resources\all_movie_clips_bv_sets\007\00303"}],
        ["time", "duration", "F1_type", "F1_name"],
        np.arange(6.0),
        np.full(6, 0.1),
        {"state_10hz_t": np.arange(6.0), "state_10hz": np.array([-1, -1, 1, 1, 2, 2])},
        0.0,
    )

    assert [row["sleep_state_label"] for row in metadata] == ["quiet_awake", "nrem"]
    assert [row["sleep_code"] for row in metadata] == [1, 2]
    assert masks["quiet_awake_movies"].sum() == 2
    assert masks["nrem_movies"].sum() == 2
    assert not any("active_awake" in key for key in masks)


def test_all_unassigned_movie_trial_is_omitted() -> None:
    import numpy as np

    masks, metadata, _ = build_state_masks_movie(
        np.arange(4.0),
        [{"time": 0, "duration": 4, "F1_type": "movie", "F1_name": r"D:\bonsai_resources\all_movie_clips_bv_sets\007\00303"}],
        ["time", "duration", "F1_type", "F1_name"],
        np.arange(4.0),
        np.full(4, 0.1),
        {"state_10hz_t": np.arange(4.0), "state_10hz": np.full(4, -1)},
        0.0,
    )

    assert metadata == []
    assert list(masks) == ["all"]
    assert masks["all"].sum() == 4


def test_sleep_masks_include_saved_pupil_nrem_substates(tmp_path: Path) -> None:
    import pickle
    import numpy as np

    from analysis.shared.plots.dendrite_plot_support import build_state_masks_sleep

    recordings = tmp_path / "recordings"
    recordings.mkdir()
    with (recordings / "dlcEyeLeft_resampled.pickle").open("wb") as handle:
        pickle.dump({"frame": np.arange(5.0)}, handle)

    sleep_state = {
        "state_10hz_t": np.arange(5.0),
        "state_10hz": np.full(5, 2),
        "pupil_nrem_category": np.arange(5, dtype=np.int8),
        "pupil_nrem_category_labels": {
            0: "extra-small pupil NREM",
            1: "small pupil NREM",
            2: "medium pupil NREM",
            3: "big pupil NREM",
            4: "extra-big pupil NREM",
        },
    }

    masks, metadata = build_state_masks_sleep(np.arange(5.0), sleep_state, exp_root=tmp_path)

    assert sum(masks[f"nrem_pupil_{slug}"].sum() for slug in ("extra_small", "small", "medium", "big", "extra_big")) == 5
    assert metadata["pupil_nrem_mapping_status"] == "mapped"


def test_result_layout_uses_sibling_analysis_and_figures_roots(tmp_path: Path):
    from analysis.shared.result_layout import resolve_result_layout
    layout = resolve_result_layout({"output_dir": str(tmp_path / "run")})
    assert layout.analysis_root == tmp_path / "run" / "analysis"
    assert layout.figure_root == tmp_path / "run" / "figures"
    assert layout.analysis_root != layout.figure_root


def test_cache_isolation_rejects_external_rebuild_path(tmp_path: Path):
    from analysis.dendrites_pipeline.dendrites_pipeline import validate_cache_location
    try:
        validate_cache_location(tmp_path / "outside.npz", tmp_path / "run" / "analysis", {"rebuild": True}, "cache")
    except ValueError as exc:
        assert "must be under analysis root" in str(exc)
    else:
        raise AssertionError("external rebuild cache must be rejected")


def test_figure_export_closes_on_save_failure(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt
    import analysis.shared.plots.day_detail as day_detail

    fig = plt.figure()
    monkeypatch.setattr(day_detail, "save_figure", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("save failed")))
    try:
        day_detail._save_and_close_figure(fig, tmp_path / "failed.svg")
    except OSError:
        pass
    else:
        raise AssertionError("save failure must propagate")
    assert fig.number not in plt.get_fignums()


def test_mixed_model_fallback_is_descriptive_and_non_inferential():
    import numpy as np
    from analysis.shared.plots.dendrite_plot_support import (
        build_fixed_effect_fallback_result,
        mixed_model_fit_metadata,
        summarize_mixed_model_result,
    )

    design = {
        "X": np.asarray([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0]]),
        "y": np.asarray([1.0, 2.0, 1.5]),
        "groups": np.asarray(["a", "a", "b"], dtype=object),
        "fixed_effect_names": ["Intercept", "state[nrem]"],
        "response": "mean_activity", "scope": "selected_state",
        "n_obs": 3, "n_animals": 2, "n_sessions": 2, "n_dendrites": 1,
    }
    fit = build_fixed_effect_fallback_result(design, "singular test")
    assert mixed_model_fit_metadata(fit)["inferential_valid"] is False
    rows = summarize_mixed_model_result(fit, design)
    assert rows and rows[0]["fit_status"] == "fallback_descriptive"
    assert rows[0]["inferential_valid"] is False
    assert np.isnan(rows[0]["p_value"])


def test_audit_filesystem_validator_separates_analysis_and_figures(tmp_path):
    from analysis.shared.audit_validation import validate_audit_filesystem
    analysis_root = tmp_path / "analysis"
    figure_root = tmp_path / "figures"
    (figure_root / "general").mkdir(parents=True)
    (analysis_root / "general").mkdir(parents=True)
    artifact = figure_root / "general" / "figure.svg"
    artifact.write_text("<svg />")
    (analysis_root / "general" / "bad.png").write_bytes(b"x")
    manifest = analysis_root / "manifest.json"
    manifest.write_text(__import__("json").dumps({"output_root": str(tmp_path), "output_artifacts": [str(artifact)]}))
    summary = validate_audit_filesystem(tmp_path)
    assert summary["analysis_image_count"] == 1
    assert summary["figure_image_count"] == 1
    assert not summary["missing_manifest_artifacts"]
    assert not summary["manifest_artifacts_outside_root"]
