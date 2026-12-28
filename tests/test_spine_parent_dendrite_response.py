from __future__ import annotations

from analysis.dendrites_pipeline.analysis_families.spine_parent_dendrite_response import (
    build_parent_dendrite_response_rows,
    run_family,
)


def _cache():
    return {
        "experiments": {
            "day1": {"state_masks": {"quiet_awake": [True, True], "nrem": [True, True]}},
            "day2": {"state_masks": {"quiet_awake": [True, True], "nrem": [True, True]}},
        },
        "animals": {
            "animal1": {
                "dendrites": {
                    "d1": {
                        "observations": {"day1": {"day_id": "day1", "compartment": "basal", "spine_ids": ["s1"]}},
                        "spines": {"s1": {"observations": {"day1": {"compartment": "basal", "state_activity_means": {"quiet_awake": 1.0, "nrem": 2.0}, "trace": [1.0, 2.0], "time": [0.0, 1.0], "event_info": {}}}}},
                    }
                }
            },
            "animal2": {
                "dendrites": {
                    "d2": {
                        "observations": {"day2": {"day_id": "day2", "compartment": "apical", "spine_ids": ["s2"]}},
                        "spines": {"s2": {"observations": {"day2": {"compartment": "apical", "state_activity_means": {"quiet_awake": 3.0, "nrem": 4.0}, "trace": [3.0, 4.0], "time": [0.0, 1.0], "event_info": {}}}}},
                    }
                }
            },
        },
    }


def test_parent_response_rows_keep_compartment_and_parent_cohort():
    cache = _cache()
    rows = build_parent_dendrite_response_rows(
        cache,
        {"rows": [{"global_dendrite_id": "d1", "cohort": "responsive"}, {"global_dendrite_id": "d2", "cohort": "nonresponsive"}]},
        {"rows": [{"global_spine_id": "s1", "compartment": "basal"}, {"global_spine_id": "s2", "compartment": "apical"}]},
        ["quiet_awake", "nrem"],
    )
    assert {(row["compartment"], row["parent_dendrite_response_cohort"]) for row in rows} == {
        ("basal", "responsive"),
        ("apical", "nonresponsive"),
    }


def test_family_fits_parent_response_factor_and_reports_counts():
    cache = _cache()
    result = run_family(
        cache,
        dendrite_response={"rows": [{"global_dendrite_id": "d1", "cohort": "responsive"}, {"global_dendrite_id": "d2", "cohort": "nonresponsive"}]},
        spine_response={"rows": [{"global_spine_id": "s1", "compartment": "basal", "cohort": "responsive", "available": True}, {"global_spine_id": "s2", "compartment": "apical", "cohort": "nonresponsive", "available": True}]},
        state_comparison_states=["quiet_awake", "nrem"],
    )
    basal_row = next(row for row in result["responsive_spine_count_rows"] if row["compartment"] == "basal")
    assert basal_row["available"] == 1
    assert basal_row["responsive_percentage"] == 100.0
    assert result["mixed_model"]["spine_specific_mean"]["cohort_variable"] == "parent_dendrite_response_cohort"
    assert "C(visual_response_cohort)" in result["mixed_model"]["spine_specific_mean"]["equation"]

