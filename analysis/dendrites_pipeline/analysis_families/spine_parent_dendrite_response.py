"""Spine activity analysis split by the visual response of the parent dendrite."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from analysis.shared.analysis_families.mixed_model import run_mixed_model_family
from analysis.shared.plots.dendrite_plot_support import (
    DEFAULT_BASAL_APICAL_STATES,
    ALL_REQUESTED_STATES,
    as_float,
    build_state_masked_event_info,
    ensure_dir,
    observation_compartment,
    step_message,
    values_from_observation,
)
from analysis.shared.plots.parent_dendrite_response import _boxplot, write_parent_dendrite_response_figures


FAMILY_NAME = "spine_parent_dendrite_response"
RESPONSE_NAMES = ("spine_specific_mean", "spine_event_frequency_per_min")
PARENT_COHORTS = ("responsive", "nonresponsive")


def _cohort_lookup(summary: Mapping[str, Any]) -> Dict[str, str]:
    return {
        str(row.get("global_dendrite_id")): str(row.get("cohort") or "nonresponsive")
        for row in summary.get("rows", [])
        if isinstance(row, Mapping) and row.get("global_dendrite_id")
    }


def _spine_lookup(summary: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {
        str(row.get("global_spine_id")): row
        for row in summary.get("rows", [])
        if isinstance(row, Mapping) and row.get("global_spine_id")
    }


def _state_activity_value(s_obs: Mapping[str, Any], state: str, mask: Any) -> Optional[float]:
    for key in ("cut_state_means", "state_activity_means"):
        values = s_obs.get(key)
        if isinstance(values, Mapping) and state in values:
            value = as_float(values.get(state))
            if value is not None and np.isfinite(value):
                return float(value)
    if mask is None:
        return None
    values = values_from_observation(s_obs.get("spine_specific"), mask)
    return float(np.nanmean(values)) if values.size else None


def _state_frequency_value(s_obs: Mapping[str, Any], state: str, mask: Any) -> Optional[float]:
    if mask is None or not np.any(mask):
        return None
    info = build_state_masked_event_info(
        s_obs.get("trace"), s_obs.get("time"), mask, s_obs.get("event_info") or {}
    )
    value = as_float(info.get("spine_event_frequency_per_min", info.get("event_frequency_per_min")))
    return float(value) if value is not None and np.isfinite(value) else None


def build_parent_dendrite_response_rows(
    cache: Mapping[str, Any],
    dendrite_response: Mapping[str, Any],
    spine_response: Mapping[str, Any],
    states: Sequence[str],
) -> List[Dict[str, Any]]:
    """Build one row per parent dendrite/day/state, averaging its spines."""
    parent_lookup = _cohort_lookup(dendrite_response)
    spine_lookup = _spine_lookup(spine_response)
    rows: List[Dict[str, Any]] = []
    experiments = cache.get("experiments", {})
    for animal_id, animal_entry in cache.get("animals", {}).items():
        for dendrite_id, dendrite_record in animal_entry.get("dendrites", {}).items():
            parent_cohort = parent_lookup.get(str(dendrite_id), "nonresponsive")
            for day_id, d_obs in dendrite_record.get("observations", {}).items():
                exp_meta = experiments.get(day_id, {})
                state_masks = exp_meta.get("state_masks", {}) if isinstance(exp_meta, Mapping) else {}
                compartment = observation_compartment(cache, day_id, d_obs)
                if compartment not in {"basal", "apical"}:
                    continue
                spine_values: Dict[str, Dict[str, List[float]]] = {
                    response: {state: [] for state in states} for response in RESPONSE_NAMES
                }
                for spine_id in d_obs.get("spine_ids", []):
                    spine_meta = spine_lookup.get(str(spine_id), {})
                    if str(spine_meta.get("compartment") or compartment) != compartment:
                        continue
                    s_obs = (
                        dendrite_record.get("spines", {})
                        .get(spine_id, {})
                        .get("observations", {})
                        .get(day_id)
                    )
                    if not isinstance(s_obs, Mapping):
                        continue
                    for state in states:
                        mask = state_masks.get(state) if isinstance(state_masks, Mapping) else None
                        activity = _state_activity_value(s_obs, state, mask)
                        frequency = _state_frequency_value(s_obs, state, mask)
                        if activity is not None:
                            spine_values["spine_specific_mean"][state].append(activity)
                        if frequency is not None:
                            spine_values["spine_event_frequency_per_min"][state].append(frequency)
                for state in states:
                    for response in RESPONSE_NAMES:
                        values = spine_values[response][state]
                        if not values:
                            continue
                        rows.append(
                            {
                                "animal_id": str(animal_id),
                                "day_id": str(d_obs.get("day_id") or day_id),
                                "expid": str(day_id),
                                "unit_id": str(dendrite_id),
                                "global_dendrite_id": str(dendrite_id),
                                "compartment": str(compartment),
                                "state": str(state),
                                "response": response,
                                "value": float(np.nanmean(values)),
                                response: float(np.nanmean(values)),
                                "parent_dendrite_response_cohort": parent_cohort,
                                # The canonical model uses this field for its generic cohort factor.
                                "visual_response_cohort": parent_cohort,
                                "spine_n": int(len(values)),
                            }
                        )
    return rows


def _count_rows_from_hierarchy(
    cache: Mapping[str, Any], dendrite_response: Mapping[str, Any], spine_response: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    parent_lookup = _cohort_lookup(dendrite_response)
    spine_lookup = _spine_lookup(spine_response)
    counts: Dict[Tuple[str, str, str], Dict[str, int]] = defaultdict(lambda: {"tested": 0, "available": 0, "responsive": 0, "nonresponsive": 0})
    seen: set[Tuple[str, str, str]] = set()
    for animal_entry in cache.get("animals", {}).values():
        for dendrite_id, dendrite_record in animal_entry.get("dendrites", {}).items():
            parent_cohort = parent_lookup.get(str(dendrite_id), "nonresponsive")
            for spine_id, spine_record in dendrite_record.get("spines", {}).items():
                response = spine_lookup.get(str(spine_id))
                if not response:
                    continue
                compartment = str(response.get("compartment") or "")
                spine_cohort = str(response.get("cohort") or "nonresponsive")
                if compartment not in {"basal", "apical"}:
                    continue
                key = (compartment, parent_cohort, str(spine_id))
                if key in seen:
                    continue
                seen.add(key)
                entry = counts[(compartment, parent_cohort, "all")]
                entry["tested"] += 1
                if response.get("available"):
                    entry["available"] += 1
                entry[spine_cohort] += 1
    output: List[Dict[str, Any]] = []
    for (compartment, parent_cohort, _), values in sorted(counts.items()):
        available = values["available"]
        output.append(
            {
                "compartment": compartment,
                "parent_dendrite_response_cohort": parent_cohort,
                **values,
                "responsive_fraction": float(values["responsive"] / available) if available else float("nan"),
                "responsive_percentage": float(100.0 * values["responsive"] / available) if available else float("nan"),
            }
        )
    return output



def run_family(
    cache: Mapping[str, Any],
    *,
    dendrite_response: Mapping[str, Any],
    spine_response: Mapping[str, Any],
    state_comparison_states: Sequence[str],
    basal_apical_states: Sequence[str] = DEFAULT_BASAL_APICAL_STATES,
    shuffle_n: int = 0,
    mixed_model_contrast_p_source: str = "classical",
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
) -> Dict[str, Any]:
    states = [str(state) for state in state_comparison_states if str(state) in ALL_REQUESTED_STATES]
    rows = build_parent_dendrite_response_rows(cache, dendrite_response, spine_response, states)
    count_rows = _count_rows_from_hierarchy(cache, dendrite_response, spine_response)
    contrast_specs = [{"kind": "state_pair", "state_a": a, "state_b": b} for i, a in enumerate(states) for b in states[i + 1 :]]
    contrast_specs.extend({"kind": "basal_apical", "state": state} for state in basal_apical_states if state in states)
    contrast_specs.append({"kind": "visual_response_cohort"})
    model_results: Dict[str, Any] = {}
    for response in RESPONSE_NAMES:
        response_rows = [dict(row) for row in rows if row.get("response") == response]
        model_results[response] = run_mixed_model_family(
            response_rows,
            response,
            "selected_state",
            contrast_specs,
            shuffle_n,
            state_order=states,
            p_value_source=mixed_model_contrast_p_source,
        )
        model_results[response]["cohort_variable"] = "parent_dendrite_response_cohort"
    figure_paths: List[str] = []
    if output_dir is not None or figure_root is not None:
        root = Path(figure_root) if figure_root is not None else Path(output_dir) / "figures"
        family_dir = ensure_dir(root / FAMILY_NAME)
        for response in RESPONSE_NAMES:
            path = _boxplot(rows, family_dir, response, states)
            if path:
                figure_paths.append(path)
    step_message(f"{FAMILY_NAME}: rows={len(rows)}, count groups={len(count_rows)}")
    return {
        "available": bool(rows),
        "table_rows": rows,
        "responsive_spine_count_rows": count_rows,
        "mixed_model": model_results,
        "figure_paths": figure_paths,
        "selection": {"state_comparison_states": states, "cohort_variable": "parent_dendrite_response_cohort"},
    }

