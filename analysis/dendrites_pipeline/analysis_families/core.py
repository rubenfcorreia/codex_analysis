from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from analysis.shared.analysis_families.registry import analysis_families_to_text as _shared_analysis_families_to_text
from analysis.shared.analysis_families.registry import normalize_analysis_families as _shared_normalize_analysis_families
from analysis.shared.classification_cache import load_cached_visual_response_summary, load_classification_records
from analysis.shared.classification_summary import apply_summary
from analysis.shared.cache_utils import family_results_cache_path, family_scope_reuse_report, load_family_results_cache, load_reusable_family_scope_rows
from analysis.shared.analysis_families.correlation import correlation_analysis_for_batch, validate_correlation_settings
from analysis.shared.analysis_families.common_helpers import build_event_info
from analysis.shared.analysis_families.day_normalized import plot_summary as plot_day_normalized, run_family as run_day_normalized_family
from analysis.shared.analysis_families.core import make_global_roi_id
from analysis.shared.statistics import apply_bh_fdr_rows
from analysis.shared.figure_paths import poster_ready_root
from analysis.shared.plots.dendrite_plot_support import (
    ALL_REQUESTED_STATES,
    DEFAULT_BASAL_APICAL_STATES,
    DENDRITE_RESPONSE_COHORTS,
    DEFAULT_SPINE_COACTIVITY_ABS_THRESHOLD,
    PRIMARY_QUIET_STATES,
    analysis_cache_meta_hash,
    as_float,
    basal_apical_comparison,
    build_shared_shuffle_cache_key,
    build_state_summary_gallery_results,
    build_visual_response_dendrite_summary_results,
    build_visual_response_spine_summary_results,
    build_visual_response_spine_state_summary_results,
    build_visual_response_spine_state_summary_results,
    classify_visual_responsive_dendrites,
    classify_visual_responsive_spines,
    plot_state_summary_figure,
    plot_visual_response_boxplot_figure,
    plot_visual_response_entity_figure,
    cleanup_stale_state_coverage_artifacts,
    correlation_analysis_for_observation,
    derive_animal_id,
    derive_date,
    estimate_sampling_rate,
    format_dendrite_display_name,
    is_significant_row,
    load_cached_analysis_table,
    make_day_id,
    observation_compartment,
    interpolate_series,
    make_day_id,
    shuffle_matrix_similarity,
    derive_animal_id,
    derive_date,
    pairwise_state_comparisons,
    render_analysis_family_figures,
    save_family_results_cache,
    run_direct_trial_type_comparison,
    run_mixed_model_analysis,
    run_spine_coactivity_analysis,
    selected_basal_apical_state_labels,
    selected_matrix_state_labels,
    shuffle_matrix_similarity,
    spine_coactivity_anchor_selection_text,
    step_message,
    step_progress,
    step_scope,
    summarize_state_values,
    summarize_state_values_by_dendrite,
    summarize_cache,
    selected_matrix_state_labels,
    state_summary_y_limits,
    visual_response_figure_output_dir,
    build_filtered_matrix_similarity_results,
    matrix_similarity_output_compartments,
    build_filtered_spine_coactivity_results,
    spine_coactivity_output_compartments,
    spine_coactivity_anchor_state_compartments,
    visual_response_dendrite_ids,
)
from analysis.shared.analysis_families.dendrite_transitions import run_transition_analysis
from .preferred_state_concordance import run_preferred_state_concordance_analysis
from .spine_parent_dendrite_response import run_family as run_spine_parent_dendrite_response_family

STATE_METRIC_NAMES: Tuple[str, ...] = (
    "dendrite_mean",
    "spine_specific_mean",
    "spine_specific_event_free_mean",
    "dendrite_event_frequency_per_min",
    "spine_event_frequency_per_min",
    "coincident_event_frequency_per_min",
    "noncoincident_event_frequency_per_min",
)


def _state_metric_rows_from_values(values_by_metric: Mapping[str, Mapping[str, Mapping[str, Sequence[float]]]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for metric_name, by_state in values_by_metric.items():
        for state_label, by_subject in by_state.items():
            for subject_id, values in by_subject.items():
                rows.append({
                    "expid": str(subject_id),
                    "day_id": str(subject_id),
                    "metric": str(metric_name),
                    "state": str(state_label),
                    "values": [float(value) for value in values if np.isfinite(value)],
                })
    return rows


def _state_metric_values_from_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Dict[str, List[float]]]]:
    values: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for row in rows:
        metric = str(row.get("metric") or "")
        state = str(row.get("state") or "")
        subject = str(row.get("day_id") or row.get("expid") or "")
        if not metric or not state or not subject:
            continue
        values.setdefault(metric, {}).setdefault(state, {})[subject] = [
            float(value) for value in (row.get("values") or []) if np.isfinite(value)
        ]
    return values


def dendrite_day_activity_rows(cache: Mapping[str, Any], states: Sequence[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    experiments = cache.get("experiments", {})
    for animal_id, animal_entry in (cache.get("animals", {}) or {}).items():
        for dendrite_id, dendrite_record in (animal_entry.get("dendrites", {}) or {}).items():
            for exp_id, d_obs in (dendrite_record.get("observations", {}) or {}).items():
                exp_id = str(d_obs.get("exp_id") or exp_id)
                exp_meta = experiments.get(exp_id, {})
                masks = exp_meta.get("state_masks", {}) or {}
                _append_dendrite_activity_rows(rows, d_obs.get("trace"), masks, states, exp_id, exp_meta, "dendrite_mean", "dendrite", dendrite_id, animal_id, d_obs, observation_compartment(cache, exp_id, d_obs))
                for spine_id in d_obs.get("spine_ids", []):
                    s_obs = (dendrite_record.get("spines", {}).get(spine_id, {}).get("observations", {}) or {}).get(exp_id)
                    if s_obs is not None:
                        _append_dendrite_activity_rows(rows, s_obs.get("spine_specific"), masks, states, exp_id, exp_meta, "spine_specific_mean", "spine", spine_id, animal_id, s_obs, observation_compartment(cache, exp_id, s_obs))
                        _append_dendrite_activity_rows(rows, s_obs.get("spine_specific_parent_dendrite_event_free"), masks, states, exp_id, exp_meta, "spine_specific_event_free_mean", "spine", spine_id, animal_id, s_obs, observation_compartment(cache, exp_id, s_obs))
    return rows


def _append_dendrite_activity_rows(rows, signal, masks, states, exp_id, exp_meta, metric, compartment, roi_id, animal_id, obs, anatomical_compartment=""):
    trace = np.asarray(signal, dtype=float).reshape(-1) if signal is not None else np.array([], dtype=float)
    finite = trace[np.isfinite(trace)]
    if not finite.size:
        return
    full_day_mean = float(np.mean(finite))
    time = np.asarray(exp_meta.get("time"), dtype=float)
    full_day_event_frequency = build_event_info(trace, time, method=str(exp_meta.get("event_detection_method") or "derivative"), include_all_methods=False).get("event_frequency_per_min", float("nan")) if time.size == trace.size else float("nan")
    unit_id = make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment=compartment, roi_id=roi_id, plane=obs.get("plane"))
    for state in states:
        mask = np.asarray(masks.get(state), dtype=bool).reshape(-1) if masks.get(state) is not None else np.zeros(trace.shape, dtype=bool)
        usable = min(trace.size, mask.size)
        values = trace[:usable][mask[:usable]]
        values = values[np.isfinite(values)]
        state_event_frequency = build_event_info(trace[:usable][mask[:usable]], time[:usable][mask[:usable]], method=str(exp_meta.get("event_detection_method") or "derivative"), include_all_methods=False).get("event_frequency_per_min", float("nan")) if time.size >= usable else float("nan")
        if values.size:
            rows.append({"day_id": exp_id, "expid": exp_id, "mode": exp_meta.get("mode", ""), "compartment": compartment, "anatomical_compartment": anatomical_compartment, "metric": metric, "unit_id": unit_id, "roi_id": roi_id, "state": state, "mean": float(np.mean(values)), "n": int(values.size), "full_day_mean": full_day_mean, "event_frequency_per_min": state_event_frequency, "full_day_event_frequency_per_min": full_day_event_frequency})


ANALYSIS_FAMILIES: List[str] = [
    "state",
    "day_normalized",
    "activity_probability",
    "basal_apical",
    "direct_trial_type_comparison",
    "correlation",
    "matrix_similarity",
    "mixed_model",
    "spine_parent_dendrite_response",
    "spine_coactivity",
    "preferred_state_concordance",
]


def normalize_analysis_families(values):
    return _shared_normalize_analysis_families(values, allowed_families=ANALYSIS_FAMILIES)


def analysis_families_to_text(values):
    return _shared_analysis_families_to_text(values, allowed_families=ANALYSIS_FAMILIES)


def _base_results(cache: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "state_comparisons": [],
        "basal_apical_comparisons": [],
        "correlations": [],
        "matrix_similarity": [],
        "state_summaries": {},
        "state_dendrite_summaries": {},
        "demo_validation": [],
        "alerts": list(cache.get("alerts", [])),
        "state_coverage": [],
        "mixed_model": {},
        "mixed_model_selected_state": {},
        "mixed_model_visual_response_responsive": {},
        "mixed_model_visual_response_nonresponsive": {},
        "mixed_model_visual_response_responsive_selected_state": {},
        "mixed_model_visual_response_nonresponsive_selected_state": {},
        "direct_trial_type_comparison": {},
        "spine_coactivity": {},
        "spine_coactivity_model": {},
        "spine_parent_dendrite_response": {},
        "preferred_state_concordance": {},
        "state_transitions": {"event_rows": [], "summary_rows": [], "figure_paths": [], "alerts": []},
        "activity_probability": {},
        "day_normalized": {},

    }


def _visual_response_count_text(summary: Dict[str, Any]) -> str:
    counts = summary.get("counts", {}) if isinstance(summary, dict) else {}
    total_responsive = 0
    total_nonresponsive = 0
    total_tested = 0
    parts: List[str] = []
    for compartment in ("basal", "apical"):
        compartment_counts = counts.get(compartment, {}) if isinstance(counts, dict) else {}
        responsive = int(compartment_counts.get("responsive", 0) or 0)
        nonresponsive = int(compartment_counts.get("nonresponsive", 0) or 0)
        tested = int(compartment_counts.get("tested", 0) or 0)
        total_responsive += responsive
        total_nonresponsive += nonresponsive
        total_tested += tested
        if tested > 0:
            parts.append(f"{compartment}: {responsive}/{tested} responsive")
    if parts:
        return f"{total_responsive}/{total_tested} responsive ({', '.join(parts)})"
    return f"{total_responsive}/{total_tested} responsive"


def prepare_visual_response_cohorts(
    cache: Dict[str, Any],
    *,
    state_comparison_states: Sequence[str],
    source_cache: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
    generate_visual_response_entity_figures: bool = True,
    generate_family_figures: bool = True,
) -> Dict[str, Any]:
    classification_path = cache.get("config", {}).get("classification_cache_path") if isinstance(cache.get("config", {}), dict) else None
    staged_classification = load_classification_records(classification_path)
    dendrite_visual_response = load_cached_visual_response_summary(staged_classification, "dendrite")
    if dendrite_visual_response is None:
        dendrite_visual_response = classify_visual_responsive_dendrites(cache, source_cache=source_cache)
        if staged_classification:
            dendrite_visual_response = apply_summary(dendrite_visual_response, staged_classification)
        step_message("visual response dendrites: legacy cache fallback; recomputed")
    step_message(f"visual response dendrites: {_visual_response_count_text(dendrite_visual_response)}")
    dendrite_visual_response_state_summaries = build_visual_response_dendrite_summary_results(
        cache,
        state_comparison_states,
        dendrite_visual_response,
    )
    spine_visual_response = load_cached_visual_response_summary(staged_classification, "spine")
    if spine_visual_response is None:
        spine_visual_response = classify_visual_responsive_spines(cache, source_cache=source_cache)
        if staged_classification:
            spine_visual_response = apply_summary(spine_visual_response, staged_classification)
        step_message("visual response spines: legacy cache fallback; recomputed")
    step_message(f"visual response spines: {_visual_response_count_text(spine_visual_response)}")
    spine_visual_response_state_summaries = build_visual_response_spine_state_summary_results(
        cache,
        state_comparison_states,
        spine_visual_response,
    )
    if output_dir is not None and generate_family_figures:
        fig_root = Path(figure_root) if figure_root is not None else (Path(output_dir) / "figures")
        fig_root.mkdir(parents=True, exist_ok=True)
        cut_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        with step_scope("visual response figures"):
            for kind, response_summary in (("dendrites", dendrite_visual_response), ("spines", spine_visual_response)):
                if not isinstance(response_summary, dict):
                    continue
                rows = response_summary.get("rows", []) if isinstance(response_summary, dict) else []
                for cohort in DENDRITE_RESPONSE_COHORTS:
                    cohort_rows = rows if cohort == "all" else [row for row in rows if isinstance(row, dict) and str(row.get("cohort") or "all") == cohort]
                    cohort_dir = visual_response_figure_output_dir(fig_root, kind, cohort)
                    entity_dir = cohort_dir / "entities"
                    finite_pairs = 0
                    saved_entities = 0
                    if generate_visual_response_entity_figures:
                        for row in cohort_rows:
                            blank_value = row.get("mean_blank")
                            visual_value = row.get("mean_visual")
                            if blank_value is None or visual_value is None:
                                continue
                            try:
                                blank_value = float(blank_value)
                                visual_value = float(visual_value)
                            except Exception:
                                continue
                            if np.isfinite(blank_value) and np.isfinite(visual_value):
                                finite_pairs += 1
                            output_path = plot_visual_response_entity_figure(
                                row,
                                cache,
                                source_cache,
                                entity_dir,
                                kind=kind[:-1],
                                cohort_label=cohort,
                                cut_cache=cut_cache,
                            )
                            if output_path:
                                saved_entities += 1
                    output_path = plot_visual_response_boxplot_figure(
                        response_summary,
                        cohort_dir,
                        output_name="visual_response_blank_vs_movies.svg",
                        title=f"{kind[:-1].capitalize()} visual response - {cohort.capitalize()}",
                        cohort_label=cohort,
                        kind=kind,
                    )
                    if output_path:
                        pass
                    else:
                        step_message(f"no visual response figure for {kind}/{cohort} (rows={len(cohort_rows)}, finite_pairs={finite_pairs}, entities={saved_entities})")
    return {
        "dendrite_visual_response": dendrite_visual_response,
        "dendrite_visual_response_state_summaries": dendrite_visual_response_state_summaries,
        "spine_visual_response": spine_visual_response,
        "spine_visual_response_state_summaries": spine_visual_response_state_summaries,
    }


def _needs_visual_response_cohorts(selected_families: Sequence[str]) -> bool:
    selected = {str(family) for family in selected_families}
    return bool(selected.intersection({"state", "mixed_model", "day_normalized", "spine_parent_dendrite_response"}))


def run_state_family(
    cache: Dict[str, Any],
    results: Dict[str, Any],
    *,
    state_comparison_states: Sequence[str],
    basal_apical_states: Sequence[str],
    shuffle_n: int,
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
    scope_keys: Optional[Sequence[str]] = None,
    reused_coverage_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    reused_metric_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    reused_dendrite_metric_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    metric_scope_ids: Optional[Sequence[str]] = None,
    generate_family_figures: bool = True,
) -> None:
    experiments = cache.get("experiments", {})
    state_metric_names = list(STATE_METRIC_NAMES)
    with step_scope("state summary metrics"):
        cached_metric_values = _state_metric_values_from_rows(reused_metric_rows or [])
        state_metric_values: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
        for metric_name in state_metric_names:
            if metric_scope_ids is None:
                state_metric_values[metric_name] = summarize_state_values(cache, metric_name, state_comparison_states)
                continue
            merged = {
                state: {subject: list(values) for subject, values in subjects.items()}
                for state, subjects in cached_metric_values.get(metric_name, {}).items()
            }
            scoped_values = summarize_state_values(cache, metric_name, state_comparison_states, scope_ids=metric_scope_ids)
            for state, subjects in scoped_values.items():
                merged.setdefault(state, {}).update({subject: list(values) for subject, values in subjects.items()})
            state_metric_values[metric_name] = merged
        if metric_scope_ids is None:
            state_metric_dendrite_values = {metric_name: summarize_state_values_by_dendrite(cache, metric_name, state_comparison_states) for metric_name in state_metric_names}
        else:
            cached_dendrite_values = _state_metric_values_from_rows(reused_dendrite_metric_rows or [])
            state_metric_dendrite_values = {}
            for metric_name in state_metric_names:
                merged_dendrite = {
                    state: {subject: list(values) for subject, values in subjects.items()}
                    for state, subjects in cached_dendrite_values.get(metric_name, {}).items()
                }
                scoped_dendrite = summarize_state_values_by_dendrite(cache, metric_name, state_comparison_states, scope_ids=metric_scope_ids)
                for state, subjects in scoped_dendrite.items():
                    merged_dendrite.setdefault(state, {}).update({subject: list(values) for subject, values in subjects.items()})
                state_metric_dendrite_values[metric_name] = merged_dendrite
        results["state_metric_rows"] = _state_metric_rows_from_values(state_metric_values)
        results["state_metric_dendrite_rows"] = _state_metric_rows_from_values(state_metric_dendrite_values)
        for metric_name in state_metric_names:
            results["state_summaries"][metric_name] = state_metric_values[metric_name]
            results["state_dendrite_summaries"][metric_name] = state_metric_dendrite_values[metric_name]
    allowed_scopes = {str(value) for value in (scope_keys or [])}
    if reused_coverage_rows:
        results["state_coverage"].extend(dict(row) for row in reused_coverage_rows if isinstance(row, Mapping))
    with step_scope("state coverage"):
        for idx, (exp_id, exp_meta) in enumerate(experiments.items(), start=1):
            scope = f"{exp_id}|{exp_meta.get('date') or exp_id}"
            if allowed_scopes and scope not in allowed_scopes and f"{exp_id}|{exp_id}" not in allowed_scopes:
                continue
            step_progress(idx, len(experiments), label=str(exp_id))
            time = np.asarray(exp_meta.get("time"), dtype=float)
            sampling_rate = estimate_sampling_rate(time)
            coverage: Dict[str, Any] = {
                "exp_id": exp_id,
                "day_id": exp_id,
                "animal_id": exp_meta.get("animal_id"),
                "compartment": exp_meta.get("compartment"),
                "sampling_rate_hz": float(sampling_rate) if sampling_rate is not None else float("nan"),
            }
            for state_label in ALL_REQUESTED_STATES:
                mask = exp_meta.get("state_masks", {}).get(state_label)
                n_frames = int(np.count_nonzero(mask)) if mask is not None else 0
                coverage[f"{state_label}_frames"] = n_frames
                coverage[f"{state_label}_seconds"] = float(n_frames / sampling_rate) if sampling_rate is not None and sampling_rate > 0 else float("nan")
            cut_meta = exp_meta.get("cut", {})
            for state_label, count in cut_meta.get("trial_state_counts", {}).items():
                coverage[f"{state_label}_trials"] = int(count)
            results["state_coverage"].append(coverage)
    with step_scope("pairwise state comparisons", total=6):
        for idx, metric in enumerate(state_metric_names, start=1):
            step_progress(idx, 6, label=str(metric))
            results["state_comparisons"].extend(pairwise_state_comparisons(cache, metric, state_comparison_states, shuffle_n))
    with step_scope("basal/apical comparisons", total=len(basal_apical_states)):
        for idx, state in enumerate(basal_apical_states, start=1):
            step_progress(idx, len(basal_apical_states), label=str(state))
            for metric in state_metric_names:
                results["basal_apical_comparisons"].append(basal_apical_comparison(cache, metric, state, shuffle_n))
    if output_dir is not None and generate_family_figures:
        with step_scope("figure generation: state"):
            render_analysis_family_figures(
                output_dir,
                results,
                cache,
                "state",
                figure_root=figure_root,
            )

        with step_scope("figure generation: visual_response_state_summary"):
            _render_visual_response_state_summary_figures(
                output_dir,
                results,
                cache,
                figure_root=figure_root,
            )

def _render_visual_response_state_summary_figures(
    output_dir: Any,
    results: Dict[str, Any],
    cache: Dict[str, Any],
    *,
    figure_root: Optional[Any] = None,
) -> None:
    fig_root = Path(figure_root) if figure_root is not None else (Path(output_dir) / "figures")
    # The focused dendrite run is configured around the selected comparison
    # states; do not add an unintended all-state summary branch.
    state_groups = (("selected_states", selected_matrix_state_labels(results)),)
    cohort_specs = (
        ("dendrites", "dendrite_visual_response", "global_dendrite_id", "dendrite"),
        ("spines", "spine_visual_response", "global_spine_id", "spine"),
    )

    for state_group, state_labels in state_groups:
        for kind, source_key, entity_id_key, entity_kind in cohort_specs:
            response_summary = results.get(source_key, {})
            if not isinstance(response_summary, dict) or not response_summary:
                step_message(f"no visual-response state summaries found for {kind} ({state_group})")
                continue
            rows = response_summary.get("rows", []) if isinstance(response_summary, dict) else []
            if not isinstance(rows, list) or not rows:
                step_message(f"no visual-response rows found for {kind} ({state_group})")
                continue
            for cohort in ("responsive", "nonresponsive"):
                cohort_rows = [
                    row
                    for row in rows
                    if isinstance(row, dict) and str(row.get("cohort") or "all") == cohort
                ]
                entity_ids = sorted(
                    {
                        str(row.get(entity_id_key))
                        for row in cohort_rows
                        if row.get(entity_id_key) is not None and str(row.get(entity_id_key)).strip()
                    }
                )
                if not entity_ids:
                    step_message(f"no visual-response state boxplots for {kind}/{cohort} ({state_group}): empty cohort")
                    continue
                if kind == "dendrites":
                    cohort_results = build_state_summary_gallery_results(
                        cache,
                        state_labels,
                        None,
                        dendrite_ids_filter=entity_ids,
                    )
                else:
                    cohort_results = build_state_summary_gallery_results(
                        cache,
                        state_labels,
                        None,
                        spine_ids_filter=entity_ids,
                    )
                if not isinstance(cohort_results, dict) or not cohort_results:
                    step_message(f"no visual-response state boxplots for {kind}/{cohort} ({state_group}): empty summary")
                    continue
                output_path = plot_state_summary_figure(
                    cohort_results,
                    fig_root,
                    output_name=f"visual_response_state_summary_{entity_kind}_{cohort}.svg",
                    title=f"Visual response state summary - {kind.capitalize()} ({cohort}, {state_group})",
                    state_labels=state_labels,
                    y_limits=state_summary_y_limits(cache, state_labels),
                    cohort_label=cohort,
                    state_group=state_group,
                )
                if not output_path:
                    step_message(f"no visual-response state boxplots for {kind}/{cohort} ({state_group}): plotter returned no output")

def run_direct_trial_type_family(
    cache: Dict[str, Any],
    results: Dict[str, Any],
    *,
    state_comparison_states: Sequence[str],
    shuffle_n: int,
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
    scope_keys: Optional[Sequence[str]] = None,
    reused_table_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    generate_family_figures: bool = True,
) -> None:
    roi_split = results.get("roi_split", {})
    split_membership_rows = roi_split.get("membership_rows", []) if isinstance(roi_split, dict) else []
    with step_scope("direct trial-type comparison"):
        direct_trial_type_results = run_direct_trial_type_comparison(cache, state_comparison_states, shuffle_n, split_membership_rows, scope_keys=scope_keys, reused_table_rows=reused_table_rows)
    results["direct_trial_type_comparison"] = direct_trial_type_results
    results["alerts"].extend(direct_trial_type_results.get("alerts", []))
    if output_dir is not None and generate_family_figures:
        with step_scope("figure generation: direct_trial_type_comparison"):
            render_analysis_family_figures(output_dir, results, cache, "direct_trial_type_comparison", figure_root=figure_root)

def run_mixed_model_family_block(
    cache: Dict[str, Any],
    results: Dict[str, Any],
    *,
    state_comparison_states: Sequence[str],
    basal_apical_states: Sequence[str],
    shuffle_n: int,
    mixed_model_contrast_p_source: str,
    source_cache: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
    generate_family_figures: bool = True,
) -> None:
    with step_scope("mixed model analysis"):
        mixed_model_results = run_mixed_model_analysis(
            cache,
            shuffle_n=shuffle_n,
            state_comparison_states=state_comparison_states,
            basal_apical_states=basal_apical_states,
            mixed_model_contrast_p_source=mixed_model_contrast_p_source,
            source_cache=source_cache,
        )
    results["mixed_model"] = mixed_model_results.get("all_state", {})
    results["mixed_model_selected_state"] = mixed_model_results.get("selected_state", {})

    for key in (
        "mixed_model_visual_response_responsive",
        "mixed_model_visual_response_nonresponsive",
        "mixed_model_visual_response_responsive_selected_state",
        "mixed_model_visual_response_nonresponsive_selected_state",
    ):
        results[key] = mixed_model_results.get(key, {})

    results.setdefault("cache_summary", {})["mixed_model_table"] = dict(
        mixed_model_results.get("table_cache") or {}
    )
    results.setdefault("cache_summary", {})["mixed_model_statistics"] = dict(
        mixed_model_results.get("model_statistics_cache") or {
            "status": "recomputed",
            "reason": "group-dependent mixed-model fit and contrasts",
        }
    )

    for key in (
        "mixed_model_visual_response_responsive",
        "mixed_model_visual_response_nonresponsive",
        "mixed_model_visual_response_responsive_selected_state",
        "mixed_model_visual_response_nonresponsive_selected_state",
    ):
        value = results.get(key, {})
        if not isinstance(value, dict) or not value:
            step_message(f"{key}: empty")
            continue

        summary_rows = value.get("summary_rows", {})
        contrast_rows = value.get("contrast_rows", [])

        if isinstance(summary_rows, dict):
            n_summary = sum(len(rows) for rows in summary_rows.values())
        elif isinstance(summary_rows, list):
            n_summary = len(summary_rows)
        else:
            n_summary = 0

        n_contrasts = len(contrast_rows) if isinstance(contrast_rows, list) else 0

        step_message(f"{key}: summary_rows={n_summary}, contrast_rows={n_contrasts}")

    results["alerts"].extend(mixed_model_results.get("alerts", []))
    results["demo_validation"].extend(mixed_model_results.get("validation_rows", []))
    if output_dir is not None and generate_family_figures:
        with step_scope("figure generation: mixed_model"):
            render_analysis_family_figures(output_dir, results, cache, "mixed_model", figure_root=figure_root)


def run_spine_coactivity_family_block(
    cache: Dict[str, Any],
    results: Dict[str, Any],
    *,
    state_comparison_states: Sequence[str],
    basal_apical_states: Sequence[str],
    shuffle_n: int,
    shared_shuffle_cache: Optional[Dict[str, Any]],
    fit_spine_coactivity_mixed_model: bool,
    mixed_model_contrast_p_source: str,
    spine_coactivity_abs_threshold: float,
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
    scope_keys: Optional[Sequence[str]] = None,
    reused_table_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    generate_family_figures: bool = True,
) -> None:
    with step_scope("spine coactivity analysis"):
        spine_coactivity_results = run_spine_coactivity_analysis(
            cache,
            shuffle_n=shuffle_n,
            state_comparison_states=state_comparison_states,
            basal_apical_states=basal_apical_states,
            shared_shuffle_cache=shared_shuffle_cache,
            fit_spine_coactivity_mixed_model=fit_spine_coactivity_mixed_model,
            mixed_model_contrast_p_source=mixed_model_contrast_p_source,
            spine_coactivity_abs_threshold=spine_coactivity_abs_threshold,
            scope_keys=scope_keys,
            reused_table_rows=reused_table_rows,
        )
    results["spine_coactivity"] = {k: v for k, v in spine_coactivity_results.items() if k != "model"}
    if isinstance(spine_coactivity_results.get("event_free"), dict):
        results["spine_coactivity_event_free"] = {k: v for k, v in spine_coactivity_results["event_free"].items() if k != "model"}
    results["spine_coactivity_model"] = {
        "available": spine_coactivity_results.get("available", False),
        "enabled": spine_coactivity_results.get("enabled", False),
        "alerts": list(spine_coactivity_results.get("alerts", [])),
        "summary_rows": {"coactivity_r": list(spine_coactivity_results.get("summary_rows", {}).get("coactivity_r", []))},
        "contrast_rows": list(spine_coactivity_results.get("contrast_rows", [])),
        "designs": spine_coactivity_results.get("designs", {}),
        "model_equations": spine_coactivity_results.get("model_equations", {}),
        "tested_terms": spine_coactivity_results.get("tested_terms", {}),
        "tested_contrasts": spine_coactivity_results.get("tested_contrasts", {}),
        "selection": spine_coactivity_results.get("selection", {}),
    }
    results["alerts"].extend(spine_coactivity_results.get("alerts", []))
    if output_dir is not None and generate_family_figures:
        with step_scope("figure generation: spine_coactivity"):
            render_analysis_family_figures(output_dir, results, cache, "spine_coactivity", figure_root=figure_root)


def run_preferred_state_concordance_family_block(cache: Dict[str, Any], results: Dict[str, Any], *, state_comparison_states: Sequence[str], output_dir: Optional[Any] = None, figure_root: Optional[Any] = None, scope_keys: Optional[Sequence[str]] = None) -> None:
    with step_scope("preferred-state concordance analysis"):
        concordance = run_preferred_state_concordance_analysis(cache, state_comparison_states=state_comparison_states, scope_keys=scope_keys)
    results["preferred_state_concordance"] = concordance
    results["alerts"].extend(concordance.get("alerts", []))
    if output_dir is not None:
        with step_scope("figure generation: preferred_state_concordance"):
            render_analysis_family_figures(output_dir, results, cache, "preferred_state_concordance", figure_root=figure_root)


def run_correlation_family(
    cache: Dict[str, Any],
    results: Dict[str, Any],
    *,
    state_comparison_states: Sequence[str],
    shuffle_n: int,
    shared_shuffle_cache: Optional[Dict[str, Any]],
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
    scope_keys: Optional[Sequence[str]] = None,
    generate_family_figures: bool = True,
) -> None:
    experiments = cache.get("experiments", {})
    animals = cache.get("animals", {})
    allowed_scopes = {str(value) for value in (scope_keys or [])}
    analysis_unit = str(cache.get("analysis_unit", "day"))
    correlation_config = cache.get("config", {}) if isinstance(cache.get("config", {}), dict) else {}
    correlation_method, correlation_inference = validate_correlation_settings(
        correlation_config.get("correlation_method", "pearson"),
        correlation_config.get("correlation_inference", "circular_shift"),
    )
    correlation_shuffle_n = int(correlation_config.get("correlation_shuffle_n", shuffle_n))
    correlation_seed = int(correlation_config.get("correlation_shuffle_seed", 12345))
    correlation_min_shift = int(correlation_config.get("correlation_min_shift_frames", 1))
    correlation_batch_size = max(1, int(correlation_config.get("correlation_batch_size", 64)))
    tasks: List[Dict[str, Any]] = []
    for animal_id, animal_entry in animals.items():
        for dendrite_id, dendrite_record in animal_entry["dendrites"].items():
            for exp_id, d_obs in dendrite_record["observations"].items():
                exp_id = str(d_obs.get("exp_id") or exp_id)
                if allowed_scopes and f'{exp_id}|{exp_id}' not in allowed_scopes and f'{exp_id}|{experiments.get(exp_id, {}).get("date") or exp_id}' not in allowed_scopes:
                    continue
                exp_meta = experiments[exp_id]
                wheel = exp_meta["wheel"]
                pupil = exp_meta["pupil"]
                common = {
                    "animal_id": animal_id,
                    "exp_id": exp_id,
                    "day_id": exp_id,
                    "global_dendrite_id": dendrite_id,
                    "compartment": observation_compartment(cache, exp_id, d_obs),
                }
                if wheel["interpolated"] is not None:
                    wheel_key = build_shared_shuffle_cache_key(
                        family="correlation", signal="wheel", analysis_unit=analysis_unit,
                        animal_id=animal_id, day_id=exp_id, source_id=dendrite_id,
                        vector_length=int(np.asarray(d_obs["trace"], dtype=float).size),
                        correlation_method=correlation_method, correlation_inference=correlation_inference,
                        shuffle_n=correlation_shuffle_n, shuffle_seed=correlation_seed,
                        min_shift_frames=correlation_min_shift,
                    )
                    tasks.append({"analysis": "dendrite_wheel", "metadata": dict(common), "a": d_obs["trace"], "b": wheel["interpolated"], "key": wheel_key, "signal_a_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="dendrite", roi_id=dendrite_id, plane=d_obs.get("plane")), "signal_b_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="wheel", roi_id=dendrite_id, plane=d_obs.get("plane"))})
                if pupil["series"] is not None:
                    pupil_interp = pupil["series"]
                    if pupil["time"] is not None and not np.array_equal(pupil["time"], d_obs["time"]):
                        pupil_interp = interpolate_series(d_obs["time"], pupil["time"], pupil["series"])
                    pupil_key = build_shared_shuffle_cache_key(
                        family="correlation", signal="pupil", analysis_unit=analysis_unit,
                        animal_id=animal_id, day_id=exp_id, source_id=dendrite_id,
                        vector_length=int(np.asarray(d_obs["trace"], dtype=float).size),
                        correlation_method=correlation_method, correlation_inference=correlation_inference,
                        shuffle_n=correlation_shuffle_n, shuffle_seed=correlation_seed,
                        min_shift_frames=correlation_min_shift,
                    )
                    tasks.append({"analysis": "dendrite_pupil", "metadata": dict(common), "a": d_obs["trace"], "b": pupil_interp, "key": pupil_key, "signal_a_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="dendrite", roi_id=dendrite_id, plane=d_obs.get("plane")), "signal_b_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="pupil", roi_id=dendrite_id, plane=d_obs.get("plane"))})
                for spine_id in d_obs["spine_ids"]:
                    s_obs = dendrite_record["spines"][spine_id]["observations"].get(exp_id)
                    if s_obs is None:
                        continue
                    spine_common = dict(common)
                    spine_common["global_spine_id"] = spine_id
                    spine_raw_key = build_shared_shuffle_cache_key(
                        family="correlation", signal="spine_raw", analysis_unit=analysis_unit,
                        animal_id=animal_id, day_id=exp_id, source_id=spine_id,
                        vector_length=int(np.asarray(s_obs["trace_hp"], dtype=float).size),
                        correlation_method=correlation_method, correlation_inference=correlation_inference,
                        shuffle_n=correlation_shuffle_n, shuffle_seed=correlation_seed,
                        min_shift_frames=correlation_min_shift,
                    )
                    spine_specific_key = build_shared_shuffle_cache_key(
                        family="correlation", signal="spine_specific", analysis_unit=analysis_unit,
                        animal_id=animal_id, day_id=exp_id, source_id=spine_id,
                        vector_length=int(np.asarray(s_obs["spine_specific"], dtype=float).size),
                        correlation_method=correlation_method, correlation_inference=correlation_inference,
                        shuffle_n=correlation_shuffle_n, shuffle_seed=correlation_seed,
                        min_shift_frames=correlation_min_shift,
                    )
                    spine_event_free = s_obs.get("spine_specific_parent_dendrite_event_free")
                    spine_event_free_key = build_shared_shuffle_cache_key(
                        family="correlation", signal="spine_specific_event_free", analysis_unit=analysis_unit,
                        animal_id=animal_id, day_id=exp_id, source_id=spine_id,
                        vector_length=int(np.asarray(spine_event_free, dtype=float).size),
                        correlation_method=correlation_method, correlation_inference=correlation_inference,
                        shuffle_n=correlation_shuffle_n, shuffle_seed=correlation_seed,
                        min_shift_frames=correlation_min_shift,
                    ) if spine_event_free is not None else None
                    tasks.append({"analysis": "spine_dendrite_raw", "metadata": dict(spine_common), "a": s_obs["trace_hp"], "b": d_obs["trace"], "key": spine_raw_key, "signal_a_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="spine_raw", roi_id=spine_id, plane=s_obs.get("plane", d_obs.get("plane"))), "signal_b_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="dendrite", roi_id=dendrite_id, plane=d_obs.get("plane"))})
                    tasks.append({"analysis": "spine_dendrite_specific", "metadata": dict(spine_common), "a": s_obs["spine_specific"], "b": d_obs["trace"], "key": spine_specific_key, "signal_a_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="spine_specific", roi_id=spine_id, plane=s_obs.get("plane", d_obs.get("plane"))), "signal_b_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="dendrite", roi_id=dendrite_id, plane=d_obs.get("plane"))})
                    if spine_event_free is not None and spine_event_free_key is not None:
                        tasks.append({"analysis": "spine_dendrite_specific_event_free", "metadata": dict(spine_common), "a": spine_event_free, "b": d_obs["trace"], "key": spine_event_free_key, "signal_a_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="spine_specific_event_free", roi_id=spine_id, plane=s_obs.get("plane", d_obs.get("plane"))), "signal_b_key": make_global_roi_id(animal_id=animal_id, expid=exp_id, day_id=exp_id, compartment="dendrite", roi_id=dendrite_id, plane=d_obs.get("plane"))})
    with step_scope("correlations", total=len(tasks)):
        correlations = correlation_analysis_for_batch(
            [(task["a"], task["b"]) for task in tasks],
            correlation_shuffle_n,
            shared_shuffle_cache=shared_shuffle_cache,
            shared_shuffle_keys=[task["key"] for task in tasks],
            signal_keys=[(task.get("signal_a_key"), task.get("signal_b_key")) for task in tasks],
            correlation_method=correlation_method,
            correlation_inference=correlation_inference,
            shuffle_seed=correlation_seed,
            min_shift_frames=correlation_min_shift,
            max_batch_size=correlation_batch_size,
            null_model=str((shared_shuffle_cache or {}).get("null_model", "mask_aware")),
        )
        for index, (task, correlation) in enumerate(zip(tasks, correlations), start=1):
            step_progress(index, len(tasks), label=f"{task['analysis']}:{task['metadata']['global_dendrite_id']}")
            results["correlations"].append({"analysis": task["analysis"], **task["metadata"], **correlation})
    if output_dir is not None and generate_family_figures:
        with step_scope("figure generation: correlation"):
            render_analysis_family_figures(output_dir, results, cache, "correlation", figure_root=figure_root)


def run_matrix_similarity_family(
    cache: Dict[str, Any],
    results: Dict[str, Any],
    *,
    state_comparison_states: Sequence[str],
    shuffle_n: int,
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
    scope_keys: Optional[Sequence[str]] = None,
    generate_family_figures: bool = True,
) -> None:
    experiments = cache.get("experiments", {})
    allowed_scopes = {str(value) for value in (scope_keys or [])}
    animals = cache.get("animals", {})
    matrix_observations: List[Tuple[str, str, Dict[str, Any], Dict[str, Any]]] = []
    for animal_id, animal_entry in animals.items():
        for dendrite_id, dendrite_record in animal_entry["dendrites"].items():
            for exp_id, d_obs in dendrite_record["observations"].items():
                matrix_observations.append((animal_id, dendrite_id, dendrite_record, d_obs))
    with step_scope("matrix similarity", total=len(matrix_observations)):
        for idx, (animal_id, dendrite_id, dendrite_record, d_obs) in enumerate(matrix_observations, start=1):
            step_progress(idx, len(matrix_observations), label=str(dendrite_id))
            exp_id = str(d_obs.get("exp_id") or "")
            if allowed_scopes and f'{exp_id}|{exp_id}' not in allowed_scopes and f'{exp_id}|{experiments.get(exp_id, {}).get("date") or exp_id}' not in allowed_scopes:
                continue
            exp_meta = experiments[exp_id]
            if len(d_obs["spine_ids"]) < 2:
                continue
            for signal_name, signal_key in (("spine_specific", "spine_specific"), ("spine_specific_event_free", "spine_specific_parent_dendrite_event_free")):
                state_vectors: Dict[str, List[np.ndarray]] = {}
                for state_label in [k for k in state_comparison_states if k in exp_meta["state_masks"]]:
                    mask = exp_meta["state_masks"].get(state_label)
                    if mask is None or not np.any(mask):
                        continue
                    vectors = []
                    for spine_id in d_obs["spine_ids"]:
                        s_obs = dendrite_record["spines"][spine_id]["observations"].get(exp_id)
                        if s_obs is None or s_obs.get(signal_key) is None:
                            continue
                        vec = np.asarray(s_obs[signal_key][mask], dtype=float)
                        if vec.size:
                            vectors.append(vec)
                    if len(vectors) >= 2:
                        state_vectors[state_label] = vectors
                for state_a, state_b in combinations(sorted(state_vectors), 2):
                    observed, shuffle_p, null_mean, shuffle_success, n_matrix_pairs, lower_ci, upper_ci = shuffle_matrix_similarity(state_vectors[state_a], state_vectors[state_b], shuffle_n, shuffle_seed=int((cache.get("config", {}) or {}).get("correlation_shuffle_seed", 12345)))
                    results["matrix_similarity"].append({"analysis": f"matrix_similarity_{signal_name}", "signal": signal_name, "animal_id": animal_id, "exp_id": exp_id, "day_id": exp_id, "global_dendrite_id": dendrite_id, "compartment": observation_compartment(cache, exp_id, d_obs), "state_a": state_a, "state_b": state_b, "matrix_similarity_r": observed, "effect_size": observed, "lower_ci": lower_ci, "upper_ci": upper_ci, "classical_p": float("nan"), "shuffle_p": shuffle_p, "p_value": shuffle_p, "p_value_source": "vector_label_permutation", "null_model": "vector_label_permutation", "shuffle_seed": int((cache.get("config", {}) or {}).get("correlation_shuffle_seed", 12345)), "shuffle_n_requested": int(shuffle_n), "shuffle_n_success": int(shuffle_success), "inferential_unit": "dendrite_day", "correction_family": "matrix_similarity_by_state_compartment", "shuffle_null_mean": null_mean, "n_matrix_pairs": int(n_matrix_pairs), "n_spines": int(len(state_vectors[state_a]))})
    apply_bh_fdr_rows(results["matrix_similarity"], p_key="p_value")
    if output_dir is not None and generate_family_figures:
        with step_scope("figure generation: matrix_similarity"):
            render_analysis_family_figures(output_dir, results, cache, "matrix_similarity", figure_root=figure_root)



def _reuse_family_cache(results: Dict[str, Any], family: str, cache_path: Optional[Path], analysis_results_meta: Optional[Dict[str, Any]]) -> bool:
    if cache_path is None or analysis_results_meta is None:
        return False
    expected = dict(analysis_results_meta)
    expected["family_result_stage"] = family
    cached, status = load_family_results_cache(
        family_results_cache_path(cache_path, family),
        expected_meta=expected,
        rebuild=False,
    )
    if status != "ok" or not isinstance(cached, dict):
        return False
    payload = cached.get("analysis_results")
    if not isinstance(payload, dict):
        return False
    results.update(payload)
    cache_summary = results.setdefault("cache_summary", {})
    cache_summary[f"{family}_family_cache_reused"] = True
    cache_summary[f"{family}_scope_reuse"] = family_scope_reuse_report(
        family,
        dict(expected.get("scope_signatures") or {}),
        dict(expected.get("scope_signatures") or {}),
    )
    return True



def run_activity_probability_family(
    cache: Dict[str, Any],
    results: Dict[str, Any],
    *,
    state_comparison_states: Sequence[str],
    shuffle_n: int,
) -> None:
    metric_names = ("dendrite_event_probability", "spine_event_probability")
    payload = {"state_summaries": {}, "state_dendrite_summaries": {}, "state_comparisons": []}
    for metric_name in metric_names:
        payload["state_summaries"][metric_name] = summarize_state_values(cache, metric_name, state_comparison_states)
        payload["state_dendrite_summaries"][metric_name] = summarize_state_values_by_dendrite(cache, metric_name, state_comparison_states)
        payload["state_comparisons"].extend(pairwise_state_comparisons(cache, metric_name, state_comparison_states, shuffle_n))
    results["activity_probability"] = payload


def run_cached_analysis(
    cache: Dict[str, Any],
    shuffle_n: int,
    *,
    state_comparison_states: Optional[Sequence[str]] = None,
    basal_apical_states: Optional[Sequence[str]] = None,
    source_cache: Optional[Dict[str, Any]] = None,
    shared_shuffle_cache: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Any] = None,
    figure_root: Optional[Any] = None,
    fit_spine_coactivity_mixed_model: bool = False,
    mixed_model_contrast_p_source: str = "classical",
    spine_coactivity_abs_threshold: float = DEFAULT_SPINE_COACTIVITY_ABS_THRESHOLD,
    analysis_families: Optional[Sequence[str]] = None,
    analysis_results_meta: Optional[Dict[str, Any]] = None,
    cache_path: Optional[Path] = None,
    generate_visual_response_entity_figures: bool = True,
    generate_family_figures: bool = True,
    transition_analysis: Optional[Mapping[str, Any]] = None,
    transition_output_root: Optional[Any] = None,
) -> Dict[str, Any]:
    selected_families = normalize_analysis_families(analysis_families)
    experiments = cache.get("experiments", {})
    animals = cache.get("animals", {})
    state_comparison_states = list(state_comparison_states) if state_comparison_states is not None else list(PRIMARY_QUIET_STATES)
    basal_apical_states = list(basal_apical_states) if basal_apical_states is not None else list(DEFAULT_BASAL_APICAL_STATES)
    results = _base_results(cache)
    analysis_unit = str(cache.get("analysis_unit", "day"))
    results["analysis_mode"] = ",".join(selected_families) if set(selected_families) != set(ANALYSIS_FAMILIES) else "full"
    if output_dir is not None:
        cleanup_stale_state_coverage_artifacts(output_dir)

    if _needs_visual_response_cohorts(selected_families) and not _reuse_family_cache(results, "visual_response", cache_path, analysis_results_meta):
        # Prepare visual-response cohorts before family dispatch so downstream analyses can reuse
        # all/responsive/nonresponsive splits.
        with step_scope("visual-response preparation"):
            results.update(
                prepare_visual_response_cohorts(
                    cache,
                    state_comparison_states=state_comparison_states,
                    source_cache=source_cache,
                    output_dir=output_dir,
                    figure_root=figure_root,
                    generate_visual_response_entity_figures=generate_visual_response_entity_figures,
                    generate_family_figures=generate_family_figures,
                )
            )
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "visual_response", results, base_meta=analysis_results_meta)

        for key in (
            "dendrite_visual_response_state_summaries",
            "spine_visual_response_state_summaries",
        ):
            value = results.get(key, {})
            if not isinstance(value, dict) or not value:
                step_message(f"{key}: empty")
                continue

            step_message(f"{key}: top-level keys={list(value.keys())[:10]}")
    if "state" in selected_families and not _reuse_family_cache(results, "state", cache_path, analysis_results_meta):
        scope_signatures = dict((analysis_results_meta or {}).get("scope_signatures") or {})
        reusable = load_reusable_family_scope_rows(
            cache_path, "state", scope_signatures, table_name="state_coverage",
            expected_family_meta=analysis_results_meta,
        ) if cache_path is not None else {}
        reused_rows = [row for rows in reusable.values() for row in rows]
        changed_scopes = [scope for scope in scope_signatures if scope not in reusable] if reusable else None
        reusable_metric = load_reusable_family_scope_rows(
            cache_path, "state", scope_signatures, table_name="state_metric_rows",
            expected_family_meta=analysis_results_meta,
        ) if cache_path is not None else {}
        reused_metric_rows = [row for rows in reusable_metric.values() for row in rows]
        reusable_dendrite_metric = load_reusable_family_scope_rows(
            cache_path, "state", scope_signatures, table_name="state_metric_dendrite_rows",
            expected_family_meta=analysis_results_meta,
        ) if cache_path is not None else {}
        reused_dendrite_metric_rows = [row for rows in reusable_dendrite_metric.values() for row in rows]
        metric_scope_ids = [str(scope).split("|", 1)[0] for scope in changed_scopes] if reusable_metric and reusable_dendrite_metric else None
        results.setdefault("cache_summary", {})["state_scope_reuse"] = family_scope_reuse_report("state", scope_signatures, reusable)
        results.setdefault("cache_summary", {})["state_metric_scope_reuse"] = family_scope_reuse_report("state_metric_rows", scope_signatures, reusable_metric)
        results.setdefault("cache_summary", {})["state_metric_dendrite_scope_reuse"] = family_scope_reuse_report("state_metric_dendrite_rows", scope_signatures, reusable_dendrite_metric)
        run_state_family(
            cache, results, state_comparison_states=state_comparison_states,
            basal_apical_states=basal_apical_states, shuffle_n=shuffle_n,
            output_dir=output_dir, figure_root=figure_root, scope_keys=changed_scopes,
            reused_coverage_rows=reused_rows,
            reused_metric_rows=reused_metric_rows,
            reused_dendrite_metric_rows=reused_dendrite_metric_rows,
            metric_scope_ids=metric_scope_ids,
            generate_family_figures=generate_family_figures,
        )
        results.setdefault("cache_summary", {})["state_global_aggregation"] = {
            "status": "recomputed",
            "reason": "cohort_wide_state_statistics",
        }
        if cache_path is not None and analysis_results_meta is not None:
            with step_scope("save family cache: state"):
                save_family_results_cache(cache_path, "state", results, base_meta=analysis_results_meta)

    if "day_normalized" in selected_families and not _reuse_family_cache(results, "day_normalized", cache_path, analysis_results_meta):
        with step_scope("day-normalized activity family"):
            day_rows = dendrite_day_activity_rows(cache, state_comparison_states)
            visual_summary = results.get("dendrite_visual_response", {})
            cohort_lookup = {str(row.get("global_dendrite_id")): str(row.get("cohort") or "nonresponsive") for row in (visual_summary.get("rows", []) if isinstance(visual_summary, dict) else [])}
            for row in day_rows:
                row["visual_response_cohort"] = cohort_lookup.get(str(row.get("roi_id")), cohort_lookup.get(str(row.get("unit_id")), "all"))
            day_result = run_day_normalized_family(day_rows, shuffle_n=shuffle_n, state_order=state_comparison_states)
            results["day_normalized"] = day_result
            if output_dir is not None and generate_family_figures:
                plot_day_normalized(
                    day_result,
                    ((Path(figure_root) if figure_root is not None else (Path(output_dir) / "figures")) / "day_normalized"),
                    poster_output_dir=(
                        poster_ready_root(Path(__file__).resolve().parents[3], "dendrites_pipeline")
                        / str(Path(output_dir).name)
                    ),
                )
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "day_normalized", results, base_meta=analysis_results_meta)

    if "activity_probability" in selected_families and not _reuse_family_cache(results, "activity_probability", cache_path, analysis_results_meta):
        with step_scope("activity probability family"):
            run_activity_probability_family(
                cache,
                results,
                state_comparison_states=state_comparison_states,
                shuffle_n=shuffle_n,
            )

            if cache_path is not None and analysis_results_meta is not None:
                save_family_results_cache(cache_path, "activity_probability", results, base_meta=analysis_results_meta)

    if transition_analysis and bool(transition_analysis.get("enabled", False)) and not _reuse_family_cache(results, "state_transitions", cache_path, analysis_results_meta):
        scope_signatures = dict((analysis_results_meta or {}).get("scope_signatures") or {})
        reusable_events = load_reusable_family_scope_rows(
            cache_path,
            "state_transitions",
            scope_signatures,
            table_name="state_transitions.event_rows",
            expected_family_meta=analysis_results_meta,
        ) if cache_path is not None else {}
        reusable_traces = load_reusable_family_scope_rows(
            cache_path,
            "state_transitions",
            scope_signatures,
            table_name="state_transitions.trace_segments",
            expected_family_meta=analysis_results_meta,
        ) if cache_path is not None else {}
        reused_event_rows = [row for rows in reusable_events.values() for row in rows]
        reused_trace_segments = [row for rows in reusable_traces.values() for row in rows]
        changed_scopes = [scope for scope in scope_signatures if scope not in reusable_events] if reusable_events else None
        results.setdefault("cache_summary", {})["state_transitions_scope_reuse"] = family_scope_reuse_report(
            "state_transitions",
            scope_signatures,
            reusable_events,
        )
        with step_scope("state transitions"):
            results["state_transitions"] = run_transition_analysis(
                cache,
                state_comparison_states,
                transition_analysis,
                output_root=(Path(transition_output_root) if transition_output_root is not None else (Path(figure_root) if figure_root is not None else (Path(output_dir) if output_dir is not None else None))),
                scope_keys=changed_scopes,
                reused_event_rows=reused_event_rows,
                reused_trace_segments=reused_trace_segments,
            )
            results["alerts"].extend(results["state_transitions"].get("alerts", []))
        results.setdefault("cache_summary", {})["state_transitions_statistics"] = {
            "status": "recomputed",
            "reason": "merged experiment-day rows and transition summaries",
        }
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "state_transitions", results, base_meta=analysis_results_meta)

    if "spine_parent_dendrite_response" in selected_families and not _reuse_family_cache(results, "spine_parent_dendrite_response", cache_path, analysis_results_meta):
        with step_scope("spine parent-dendrite response analysis"):
            results["spine_parent_dendrite_response"] = run_spine_parent_dendrite_response_family(
                cache,
                dendrite_response=results.get("dendrite_visual_response", {}),
                spine_response=results.get("spine_visual_response", {}),
                state_comparison_states=state_comparison_states,
                basal_apical_states=basal_apical_states,
                shuffle_n=shuffle_n,
                mixed_model_contrast_p_source=mixed_model_contrast_p_source,
                output_dir=output_dir,
                figure_root=figure_root,
            )
        results.setdefault("cache_summary", {})["spine_parent_dendrite_response_global_aggregation"] = {
            "status": "recomputed",
            "reason": "parent-dendrite response cohort model and summaries",
        }
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "spine_parent_dendrite_response", results, base_meta=analysis_results_meta)

    if "mixed_model" in selected_families and not _reuse_family_cache(results, "mixed_model", cache_path, analysis_results_meta):
        run_mixed_model_family_block(cache, results, state_comparison_states=state_comparison_states, basal_apical_states=basal_apical_states, shuffle_n=shuffle_n, mixed_model_contrast_p_source=mixed_model_contrast_p_source, source_cache=source_cache, output_dir=output_dir, figure_root=figure_root, generate_family_figures=generate_family_figures)
        results.setdefault("cache_summary", {})["mixed_model_global_aggregation"] = {
            "status": "recomputed",
            "reason": "cohort_wide_model_fit",
        }
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "mixed_model", results, base_meta=analysis_results_meta)
    if "direct_trial_type_comparison" in selected_families and not _reuse_family_cache(results, "direct_trial_type_comparison", cache_path, analysis_results_meta):
        scope_signatures = dict((analysis_results_meta or {}).get("scope_signatures") or {})
        reusable = load_reusable_family_scope_rows(cache_path, "direct_trial_type_comparison", scope_signatures, table_name="direct_trial_type_comparison.table_rows", expected_family_meta=analysis_results_meta) if cache_path is not None else {}
        reused_rows = [row for rows in reusable.values() for row in rows]
        changed_scopes = [scope for scope in scope_signatures if scope not in reusable] if reusable else None
        results.setdefault("cache_summary", {})["direct_trial_type_comparison_scope_reuse"] = family_scope_reuse_report("direct_trial_type_comparison", scope_signatures, reusable)
        run_direct_trial_type_family(cache, results, state_comparison_states=state_comparison_states, shuffle_n=shuffle_n, output_dir=output_dir, figure_root=figure_root, scope_keys=changed_scopes, reused_table_rows=reused_rows, generate_family_figures=generate_family_figures)
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "direct_trial_type_comparison", results, base_meta=analysis_results_meta)
    if "spine_coactivity" in selected_families and not _reuse_family_cache(results, "spine_coactivity", cache_path, analysis_results_meta):
        scope_signatures = dict((analysis_results_meta or {}).get("scope_signatures") or {})
        reusable = load_reusable_family_scope_rows(cache_path, "spine_coactivity", scope_signatures, table_name="spine_coactivity.table_rows", expected_family_meta=analysis_results_meta) if cache_path is not None else {}
        reused_rows = [row for rows in reusable.values() for row in rows]
        changed_scopes = [scope for scope in scope_signatures if scope not in reusable] if reusable else None
        results.setdefault("cache_summary", {})["spine_coactivity_scope_reuse"] = family_scope_reuse_report("spine_coactivity", scope_signatures, reusable)
        run_spine_coactivity_family_block(cache, results, state_comparison_states=state_comparison_states, basal_apical_states=basal_apical_states, shuffle_n=shuffle_n, shared_shuffle_cache=shared_shuffle_cache, fit_spine_coactivity_mixed_model=fit_spine_coactivity_mixed_model, mixed_model_contrast_p_source=mixed_model_contrast_p_source, spine_coactivity_abs_threshold=spine_coactivity_abs_threshold, output_dir=output_dir, figure_root=figure_root, scope_keys=changed_scopes, reused_table_rows=reused_rows, generate_family_figures=generate_family_figures)
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "spine_coactivity", results, base_meta=analysis_results_meta)
    if "preferred_state_concordance" in selected_families and not _reuse_family_cache(results, "preferred_state_concordance", cache_path, analysis_results_meta):
        scope_signatures = dict((analysis_results_meta or {}).get("scope_signatures") or {})
        changed_scopes = list(scope_signatures) if scope_signatures else None
        run_preferred_state_concordance_family_block(cache, results, state_comparison_states=state_comparison_states, output_dir=output_dir, figure_root=figure_root, scope_keys=changed_scopes)
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "preferred_state_concordance", results, base_meta=analysis_results_meta)
    if "correlation" in selected_families and not _reuse_family_cache(results, "correlation", cache_path, analysis_results_meta):
        scope_signatures = dict((analysis_results_meta or {}).get("scope_signatures") or {})
        reusable = load_reusable_family_scope_rows(cache_path, "correlation", scope_signatures, expected_family_meta=analysis_results_meta) if cache_path is not None else {}
        if reusable:
            results["correlations"] = [row for rows in reusable.values() for row in rows]
        changed_scopes = [scope for scope in scope_signatures if scope not in reusable] if reusable else None
        results.setdefault("cache_summary", {})["correlation_scope_reuse"] = family_scope_reuse_report("correlation", scope_signatures, reusable)
        run_correlation_family(cache, results, state_comparison_states=state_comparison_states, shuffle_n=shuffle_n, shared_shuffle_cache=shared_shuffle_cache, output_dir=output_dir, figure_root=figure_root, scope_keys=changed_scopes, generate_family_figures=generate_family_figures)
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "correlation", results, base_meta=analysis_results_meta)
    if "matrix_similarity" in selected_families and not _reuse_family_cache(results, "matrix_similarity", cache_path, analysis_results_meta):
        scope_signatures = dict((analysis_results_meta or {}).get("scope_signatures") or {})
        reusable = load_reusable_family_scope_rows(cache_path, "matrix_similarity", scope_signatures, expected_family_meta=analysis_results_meta) if cache_path is not None else {}
        if reusable:
            results["matrix_similarity"] = [row for rows in reusable.values() for row in rows]
        changed_scopes = [scope for scope in scope_signatures if scope not in reusable] if reusable else None
        results.setdefault("cache_summary", {})["matrix_similarity_scope_reuse"] = family_scope_reuse_report("matrix_similarity", scope_signatures, reusable)
        run_matrix_similarity_family(cache, results, state_comparison_states=state_comparison_states, shuffle_n=shuffle_n, output_dir=output_dir, figure_root=figure_root, scope_keys=changed_scopes, generate_family_figures=generate_family_figures)
        if cache_path is not None and analysis_results_meta is not None:
            save_family_results_cache(cache_path, "matrix_similarity", results, base_meta=analysis_results_meta)
    if source_cache is not None:
        demo_truth = cache.get("demo_truth")
        if demo_truth:
            source_experiments = source_cache.get("experiments", {})
            for expected in demo_truth.get("expected_alphas", []):
                g_spine_id = expected["global_spine_id"]
                exp_id = expected["exp_id"]
                source_exp_meta = source_experiments.get(exp_id)
                observed = None
                if source_exp_meta is not None:
                    animal_id = str(source_exp_meta.get("animal_id") or derive_animal_id(exp_id))
                    date = str(source_exp_meta.get("date") or derive_date(exp_id))
                    compartment = str(source_exp_meta.get("compartment") or "other")
                    day_id = make_day_id(animal_id, date, compartment)
                else:
                    day_id = exp_id
                for animal_id, animal_entry in animals.items():
                    for dendrite_id, dendrite_record in animal_entry["dendrites"].items():
                        if g_spine_id not in dendrite_record["spines"]:
                            continue
                        spine_record = dendrite_record["spines"][g_spine_id]
                        if day_id not in spine_record["observations"]:
                            continue
                        observed = spine_record["observations"][day_id]["alpha"]
                        break
                if observed is not None:
                    results["demo_validation"].append({"exp_id": exp_id, "global_spine_id": g_spine_id, "expected_alpha": float(expected["alpha"]), "observed_alpha": float(observed), "abs_error": float(abs(observed - expected["alpha"]))})
    return results
