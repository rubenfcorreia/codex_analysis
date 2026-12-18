from pathlib import Path

import numpy as np

from analysis.multi_dendrites_pipeline.multi_dendrites_pipeline import (
    _correlation,
    _duplicate_rows,
    _null_diagnostic,
    _select_duplicate_edges,
    _write_identity_report,
    run_grouping_families,
)
from analysis.shared.cache_utils import load_npz_cache


def _source(tmp_path: Path) -> dict:
    exp_id = "2026-11-25_01_ESRC039"
    sleep_id = "2026-11-25_02_ESRC039"
    root = tmp_path / "suite2p"
    for plane in (1, 2):
        plane_root = root / f"plane{plane}"
        plane_root.mkdir(parents=True)
        stats = np.empty(2, dtype=object)
        for index in range(2):
            stats[index] = {"xpix": np.array([10 + index, 11 + index]), "ypix": np.array([20, 21])}
        np.save(plane_root / "stat.npy", stats)
    trace = np.sin(np.linspace(0, 20, 500))
    return {
        "experiments": {
            exp_id: {"date": "2026-11-25", "source_signature": "source", "source_paths": {"suite2p_root": str(root)}},
            sleep_id: {"date": "2026-11-25", "source_signature": "source", "source_paths": {"suite2p_root": str(root)}},
        },
        "animals": {"A": {"dendrites": {
            "d1": {"observations": {
                exp_id: {"trace": trace, "local_ids": {"plane": 1, "plane_roi_id": 0}},
                sleep_id: {"trace": trace, "local_ids": {"plane": 1, "plane_roi_id": 0}},
            }},
            "d2": {"observations": {
                exp_id: {"trace": trace.copy(), "local_ids": {"plane": 2, "plane_roi_id": 0}},
                sleep_id: {"trace": trace.copy(), "local_ids": {"plane": 2, "plane_roi_id": 0}},
            }},
        }}},
    }


def test_correlation_requires_finite_support() -> None:
    value, count = _correlation(np.arange(20, dtype=float), np.arange(20, dtype=float), 10)
    assert value > 0.99
    assert count == 20


def test_null_diagnostic_is_deterministic() -> None:
    time = np.arange(500, dtype=float)
    left = {"trace": np.sin(time / 10.0), "time": time}
    right = {"trace": np.sin(time / 10.0), "time": time}
    first = _null_diagnostic(left, right, 100, 25, 12345, "pair")
    second = _null_diagnostic(left, right, 100, 25, 12345, "pair")
    assert first == second
    assert first["null_shift_count"] == 25
    assert 0.0 <= first["null_pvalue"] <= 1.0


def test_duplicate_family_detects_adjacent_plane_match(tmp_path: Path) -> None:
    source = _source(tmp_path)
    rows = _duplicate_rows(source, "2026-11-25_01_ESRC039", {"duplicate_min_valid_frames": 10, "duplicate_correlation_threshold": 0.8, "duplicate_centroid_distance_px": 40})
    assert len(rows) == 1
    assert rows[0]["duplicate_status"] == "duplicate_supported"


def test_grouping_family_reuses_scope_cache(tmp_path: Path) -> None:
    source = _source(tmp_path)
    source_path = tmp_path / "source.npz"
    family_path = tmp_path / "families.npz"
    from analysis.shared.cache_utils import save_npz_cache
    save_npz_cache(source_path, source)
    config = {"multi_plane": {"duplicate_min_valid_frames": 10, "grouping_min_valid_frames": 10}}
    first = run_grouping_families(config, source_path, family_path)
    second = run_grouping_families(config, source_path, family_path)
    assert first["recomputed"]
    assert second["reused"] == first["recomputed"]
    cache = load_npz_cache(family_path)
    assert cache["schema_version"] == "multi_dendrites_families_v4"
    scope = next(iter(cache["scopes"].values()))
    assert scope["n_unique_rois"] == 2
    assert scope["n_recording_observations"] == 4
    assert scope["duplicates"][0]["recording_count"] == 2
    report_paths = _write_identity_report(family_path, cache)
    assert Path(report_paths["json"]).exists()
    assert Path(report_paths["duplicates_csv"]).exists()
    assert Path(report_paths["groups_csv"]).exists()


def test_duplicate_matching_enforces_one_to_one_adjacent_plane_edges() -> None:
    rows = [
        {"roi_a": "a", "roi_b": "b", "plane_a": 1, "plane_b": 2, "mean_trace_correlation": 0.95, "duplicate_status": "duplicate_supported"},
        {"roi_a": "a", "roi_b": "c", "plane_a": 1, "plane_b": 2, "mean_trace_correlation": 0.90, "duplicate_status": "duplicate_supported"},
        {"roi_a": "d", "roi_b": "c", "plane_a": 1, "plane_b": 2, "mean_trace_correlation": 0.85, "duplicate_status": "duplicate_supported"},
    ]
    selected = _select_duplicate_edges(rows)
    assert [row["identity_match_status"] for row in selected] == ["confirmed_duplicate", "duplicate_candidate", "confirmed_duplicate"]
