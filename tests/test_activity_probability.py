import numpy as np

from analysis.shared.analysis_families.activity_probability import run_family
from analysis.shared.plots import dendrite_plot_support as support


def test_activity_probability_bounds_and_roi_pairing():
    rows = [
        {"day_id": "d1", "mode": "sleep", "state": "nrem", "compartment": "soma", "unit_id": "r1", "n": 4, "event_active_frame_count": 2},
        {"day_id": "d1", "mode": "sleep", "state": "rem", "compartment": "soma", "unit_id": "r1", "n": 4, "event_active_frame_count": 1},
        {"day_id": "d1", "mode": "sleep", "state": "nrem", "compartment": "soma", "unit_id": "r2", "n": 4, "event_active_frame_count": 0},
        {"day_id": "d1", "mode": "sleep", "state": "rem", "compartment": "soma", "unit_id": "r2", "n": 4, "event_active_frame_count": 4},
    ]
    result = run_family(rows, selected_states=["nrem", "rem"], shuffle_n=0)
    assert [row["event_probability"] for row in result["rows"]] == [0.5, 0.25, 0.0, 1.0]
    soma_comparison = next(row for row in result["comparison_rows"] if row["compartment"] == "soma")
    assert soma_comparison["paired"] is True
    assert soma_comparison["n_subjects"] == 2


def test_activity_probability_returns_nan_without_valid_frames():
    result = run_family(
        [{"day_id": "d1", "state": "nrem", "compartment": "bouton", "unit_id": "r1", "n": 0, "event_active_frame_count": 0}],
        selected_states=["nrem"],
    )
    assert result["rows"][0]["event_probability"] != result["rows"][0]["event_probability"]


def test_dendrite_probability_metrics_are_supported_by_state_collector(monkeypatch):
    def masked_event_info(trace, time, mask, full_event_info):
        return {"event_active_frame_count": 2}

    monkeypatch.setattr(support, "build_state_masked_event_info", masked_event_info)
    cache = {
        "experiments": {
            "exp1": {
                "compartment": "basal",
                "state_masks": {
                    "nrem": np.asarray([True, True, True, True]),
                    "rem": np.asarray([True, True, True, True]),
                },
            }
        },
        "animals": {
            "animal1": {
                "dendrites": {
                    "d1": {
                        "observations": {
                            "exp1": {
                                "day_id": "day1",
                                "compartment": "basal",
                                "trace": np.asarray([1.0, np.nan, 1.0, 1.0]),
                                "time": np.arange(4, dtype=float),
                                "spine_ids": ["s1"],
                                "event_info": {},
                            }
                        },
                        "spines": {
                            "s1": {
                                "observations": {
                                    "exp1": {
                                        "trace": np.asarray([1.0, 1.0, 1.0, 1.0]),
                                        "time": np.arange(4, dtype=float),
                                        "event_info": {},
                                    }
                                }
                            }
                        },
                    }
                }
            }
        },
    }

    dendrite_values = support.summarize_state_values(
        cache, "dendrite_event_probability", ["nrem"]
    )
    spine_values = support.summarize_state_values(
        cache, "spine_event_probability", ["nrem"]
    )

    assert dendrite_values["nrem"]["day1"] == [2.0 / 3.0]
    assert spine_values["nrem"]["day1"] == [0.5]

    dendrite_by_dendrite = support.summarize_state_values_by_dendrite(
        cache, "dendrite_event_probability", ["nrem"]
    )
    spine_by_dendrite = support.summarize_state_values_by_dendrite(
        cache, "spine_event_probability", ["nrem"]
    )
    comparisons = support.pairwise_state_comparisons(
        cache, "dendrite_event_probability", ["nrem", "rem"], shuffle_n=0
    )

    assert dendrite_by_dendrite["nrem"]["exp1"] == [2.0 / 3.0]
    assert spine_by_dendrite["nrem"]["exp1"] == [0.5]
    assert len(comparisons) == 1
    assert support.state_summary_metric_family("dendrite_event_probability") == "dendrites"
    assert support.state_summary_metric_family("spine_event_probability") == "spines"
