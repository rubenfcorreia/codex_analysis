from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

CPU_THREAD_LIMIT_ENV_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
)
for _thread_env_var in CPU_THREAD_LIMIT_ENV_VARS:
    os.environ[_thread_env_var] = "1"

import numpy as np
try:
    from threadpoolctl import threadpool_limits
except Exception:
    threadpool_limits = None

_CPU_THREAD_LIMIT_CONTROLLER = None

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.compartment_common import (
    ensure_dir,
    normalize_comparison_presets,
    read_csv_rows,
    resolve_repo_root,
    write_csv_rows,
)
from analysis.shared.comparison_preset_flow import (
    POSTER_REFERENCE_COMPARISON_PRESETS,
    POSTER_REQUIRED_COMPARISON_PRESETS,
    build_comparison_preset_batch_plan,
    load_all_state_comparison_rows,
    load_comparison_preset_csv_rows,
)
from analysis.shared.result_manifest import AnalysisJobSpec, collect_output_artifacts, write_manifest
from analysis.shared.run_timing import RunTimer, attach_timing_to_outputs, write_timing_report
from analysis.shared.result_layout import resolve_result_layout
from analysis.shared.figure_paths import poster_ready_root, poster_pipeline_token, prefix_poster_artifacts
from analysis.shared.branch_tree import ANALYSIS_BASES, ANALYSIS_BRANCHES, branch_leaf_root, comparison_leaf_root, iter_branch_basis_leaves, scope_rows_for_basis, scoped_branch_results, validate_pooled_analysis_layout
from analysis.shared.state_utils import canonical_state_label, resolve_analysis_state_selections, resolve_repo_path, safe_filename_component, state_display_color, state_display_label
from analysis.shared.union_rows import filter_rows_by_states, load_union_rows_cache, save_union_rows_cache, union_rows_meta, union_state_labels
from analysis.shared.roi_split import annotate_rows_with_split_group, build_roi_split_results
from analysis.shared.analysis_families.core import ExperimentContext, build_experiment_context, experiment_summary_row, make_global_bouton_id, make_global_roi_id, make_global_soma_id, shared_time_axis
from analysis.shared.analysis_families.pairwise import pairwise_correlation_summary_rows
from analysis.shared.analysis_families.mixed_model import run_family as run_mixed_model_family, run_split_family
from analysis.shared.analysis_families.splits import SPLIT_BRANCHES, require_split_groups
from analysis.shared.analysis_families.state import (
    activity_rows_for_context,
    build_state_comparison_row_groups,
    state_comparison_rows,
    state_masks_for_context,
    state_summary_rows,
)
from analysis.shared.analysis_families.visual_response import apply_visual_response_fdr, run_family as run_visual_response_family, visual_response_day_rows as shared_visual_response_day_rows
from analysis.shared.shared_calcium_response import (
    DEFAULT_VISUAL_RESPONSE_COHORT,
    VISUAL_RESPONSE_BLANK_TRIAL_TYPE,
    VISUAL_RESPONSE_COHORTS,
    VISUAL_RESPONSE_VISUAL_TRIAL_TYPES,
    build_masked_event_summary,
    set_active_combined_event_window_frames,
    load_visual_response_cut_data,
    set_active_event_detection_method,
    set_active_visual_response_metric,
    summarize_visual_response_entity_rows,
    visual_response_trial_rows,
)
from analysis.shared.analysis_families.soma_correlation import bouton_pairwise_correlation_rows, bouton_soma_correlation_rows, correlation_summary_rows, population_average_correlation_rows, soma_pairwise_correlation_rows
from analysis.shared.analysis_families.soma_lag import lag_scan_rows, lag_summary_rows
from analysis.shared.analysis_families.soma_transitions import run_transition_analysis
from analysis.shared.state_transitions import aggregate_transition_rows_expday, paired_transition_summaries, plot_transition_summaries
from analysis.shared.plots.state import plot_lag_heatmap, plot_state_activity, plot_state_activity_probability, plot_state_correlation, plot_state_event_frequency
from analysis.shared.plots.mixed_model import (
    plot_mixed_model_contrasts_checkpoint,
    plot_mixed_model_forest_figure,
    plot_mixed_model_predicted_means_figure,
)
from analysis.shared.plots.poster_ready import (
    _assign_visual_response_cohorts,
    _poster_mixed_model_significant_states,
    _select_mixed_model_rows,
    _significant_state_labels_from_comparison_rows,
    assign_pairwise_visual_response_cohorts,
    split_rows_by_cohort,
    write_blank_movie_and_correlation_poster_figure,
    paired_state_values_from_rows,
    write_blank_movie_state_boxplot_figure,
    write_paired_state_summary_figure,
    write_correlation_poster_figure,
    write_state_mixed_model_poster_figure,
    write_combined_state_mixed_model_poster_figure,
    write_visual_response_poster_figure,
)
from analysis.shared.analysis_families.coincidence import build_bidirectional_coincidence_metrics, prepare_event_info, run_family as run_coincidence_family
from analysis.shared.analysis_families.activity_probability import run_family as run_activity_probability_family
from analysis.shared.analysis_families.day_normalized import plot_summary as plot_day_normalized, run_family as run_day_normalized_family
from analysis.shared.plots.coincidence import build_coincidence_example_figure_path, plot_coincidence_event_example_figure
from analysis.shared.plots.visual_response import plot_visual_response_boxplot_figure, render_visual_response_entity_figures
from analysis.shared.plots.dff_heatmaps import records_from_soma_contexts, render_dff_heatmaps
from analysis.shared.plots.figure_io import save_figure
from analysis.shared.analysis_cache import (
    ANALYSIS_RESULTS_CACHE_SCHEMA_VERSION,
    ANALYSIS_TABLE_CACHE_SCHEMA_VERSION,
    analysis_cache_meta_hash,
    analysis_results_cache_payload,
    load_analysis_results_cache,
    save_analysis_results_cache,
    save_analysis_tables_cache,
)
from analysis.shared.cache_context import PipelineCacheContext
from analysis.shared.cache_utils import METHODOLOGY_VERSION, array_signature, family_results_cache_path, family_scope_reuse_report, load_family_results_cache, load_reusable_family_scope_rows, load_npz_cache, save_family_results_cache, save_npz_cache, source_cache_signature
from analysis.shared.cache_config import normalize_staged_config
from analysis.cache_builders.incremental_soma_shuffle import load_or_build as load_or_build_soma_shuffle_incremental
from analysis.shared.classification_cache import apply_cached_visual_classification, load_cached_visual_response_rows, load_classification_records
from analysis.shared.progression import run_soma_bouton_progression
from analysis.shared.plot_profiles import apply_plot_profile
from analysis.shared.family_planner import resolve_family_plan
from analysis.shared.figure_completeness import build_figure_completeness_report
from analysis.shared.runtime_diagnostics import annotate_cache_records, finish as finish_runtime_diagnostics, snapshot as snapshot_runtime_diagnostics, summarize_stage_groups
from analysis.shared.resource_monitor import monitor_resources
from analysis.shared.serialization_diagnostics import SerializationCollector, set_active_collector
from analysis.shared.shuffle_dataset import build_mask_aware_shuffle_dataset_once, build_shuffle_dataset_once, mask_aware_entry_key, validate_shuffle_preset_overrides
from analysis.shared.pipeline_logging import (
    get_stage_timings,
    reset_stage_timings,
    step_message,
    step_progress,
    step_scope,
    configure_run_logging,
    log_exception,
    log_path,
)


logger = logging.getLogger(__name__)


def _apply_cpu_thread_limit(thread_limit: Any = 1) -> int:
    global _CPU_THREAD_LIMIT_CONTROLLER
    # Pipelines are intentionally single-CPU; retain the argument for config compatibility.
    limit = 1
    for env_var in CPU_THREAD_LIMIT_ENV_VARS:
        os.environ[env_var] = str(limit)
    if threadpool_limits is not None:
        if _CPU_THREAD_LIMIT_CONTROLLER is not None:
            try:
                _CPU_THREAD_LIMIT_CONTROLLER.__exit__(None, None, None)
            except Exception:
                pass
        _CPU_THREAD_LIMIT_CONTROLLER = threadpool_limits(limits=limit)
        _CPU_THREAD_LIMIT_CONTROLLER.__enter__()
    return limit


def _stage(label: str, detail: str | None = None) -> None:
    # CSV output is intentionally summarized once; detailed filenames remain in
    # the manifest and report instead of flooding the terminal.
    if label == "writing csv":
        detail = None
    message = f"TASK {label}"
    if detail:
        message = f"{message}: {detail}"
    step_message(message)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


SOMA_STATE_MASK_SCHEMA_VERSION = 2

DEFAULT_CONFIG = {
    "analysis_name": "soma_bouton_pipeline",
    "cpu_thread_limit": 1,
    "result_root": "results/soma_bouton_pipeline",
    "cache_root": "results/soma_bouton_pipeline/analysis/cache",
    "movie_expids": [],
    "sleep_expids": [],
    "soma_channel": 1,
    "bouton_channel": 0,
    "lag_window_s": 2.0,
    "lag_step_s": 0.1,
    "shuffle_n": 100,
    "correlation_method": "pearson",
    "correlation_inference": "circular_shift",
    "null_model": "mask_aware",
    "correlation_shuffle_n": 100,
    "correlation_shuffle_seed": 12345,
    "correlation_min_shift_frames": 1,
    "pairwise_correlation_inference": "circular_shift",
    "pairwise_correlation_null_model": "mask_aware",
    "pairwise_correlation_shuffle_n": 100,
    "pairwise_correlation_batch_size": 64,
    "pairwise_correlation_shift_block_size": 8,
    "correlation_types": None,
    "skip_shuffle_dataset": False,
    "rebuild": False,
    "cache_path": None,
    "analysis_results_cache_path": None,
    "analysis_tables_cache_path": None,
    "analysis_run_cache_path": None,
    "analysis_results_rebuild": False,
    "analysis_tables_rebuild": False,
    "source_cache_rebuild": False,
    "shared_shuffle_cache_rebuild": False,
    "general_output_root": None,
    "generate_shared_general_outputs": False,
    "shared_union_rows_cache_path": None,
    "union_state_labels_by_mode": None,
    "generate_shared_general_figures": False,
    "generate_dff_heatmaps": True,
    "dff_heatmap_max_rois_per_class": 10,
    "dff_heatmap_max_trace_points": None,
    "dff_heatmap_output_formats": ["svg", "png"],
    "write_detailed_csv": False,
    "progression_analysis": {
        "enabled": False,
        "blank_bin_s": 1.0,
        "sleep_time_step_s": 1.0,
        "max_sleep_duration_s": None,
        "max_blank_duration_s": None,
        "spine_signals": ["raw", "spine_specific"],
    },
    "generate_visual_response_entity_figures": False,
    "visual_response_entity_max_trace_points": None,
    "visual_response_entity_max_figures": 25,
    "plots_only": False,
    "figures_only": False,
    "poster_ready_only": False,
    "comparison_presets": None,
    "comparison_preset_name": None,
    "comparison_preset_names": None,
    "event_detection_method": "amplitude",
    "transition_analysis": {
        "enabled": True,
        "window_s": 60,
        "window_modes": ["strict", "max_available"],
        "scopes": ["all_states", "sleep_states"],
        "metrics": ["activity", "event_frequency"],
    },
    "visual_response_metric": "mean",
    "visual_response_cohort": DEFAULT_VISUAL_RESPONSE_COHORT,
    "visual_response_trial_types": list(VISUAL_RESPONSE_VISUAL_TRIAL_TYPES),
    "coincidence_example_top_n": 5,
    "coincidence_example_max_total": 5,
    "visual_response_blank_trial_type": VISUAL_RESPONSE_BLANK_TRIAL_TYPE,
    "state_comparison_states": [
        "quiet_awake_blank",
        "nrem_blank",
        "rem_blank",
        "quiet_awake_movies",
        "nrem_movies",
        "rem_movies",
        "quiet_awake",
        "nrem",
        "rem",
    ],
    "compartment_states": [
        "quiet_awake_blank",
        "nrem_blank",
        "rem_blank",
        "quiet_awake_movies",
        "nrem_movies",
        "rem_movies",
        "quiet_awake",
        "nrem",
        "rem",
    ],
}


def _analysis_family_enabled(config: Mapping[str, Any], name: str, default: bool = True) -> bool:
    settings = config.get("analysis_family_settings") or {}
    family = settings.get(name) if isinstance(settings, Mapping) else None
    if isinstance(family, Mapping) and "enabled" in family:
        return bool(family.get("enabled"))
    return default


SOMA_ANALYSIS_FAMILIES = (
    "state",
    "day_normalized",
    "activity_probability",
    "calcium_events",
    "visual_response",
    "coincidence",
    "correlation",
    "lag",
    "mixed_model",
    "transitions",
)


def _apply_soma_family_plan(config: Mapping[str, Any]) -> Dict[str, Any]:
    planned = dict(config)
    poster_mode = bool(planned.get("poster_ready_only"))
    configured = (
        None
        if poster_mode and bool(planned.get("_analysis_families_default_selection"))
        else planned.get("analysis_families")
    )
    plan = resolve_family_plan(
        pipeline="soma_bouton",
        available_families=SOMA_ANALYSIS_FAMILIES,
        configured_families=configured,
        family_settings=planned.get("analysis_family_settings"),
        profile=("poster_only" if poster_mode else str(planned.get("plot_profile") or "full")),
    )
    settings = copy.deepcopy(dict(planned.get("analysis_family_settings") or {}))
    for family in SOMA_ANALYSIS_FAMILIES:
        entry = dict(settings.get(family) or {})
        entry["enabled"] = family in plan.selected
        settings[family] = entry
    planned["analysis_families"] = list(plan.selected)
    planned["analysis_family_settings"] = settings
    planned["family_plan"] = plan.as_dict()
    return planned


def load_config_mapping(cfg: Mapping[str, Any], *, base_dir: Path) -> Dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    return normalize_staged_config(merged, pipeline="soma_bouton", base_dir=base_dir)


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return normalize_staged_config(dict(DEFAULT_CONFIG), pipeline="soma_bouton")
    with path.open() as fh:
        cfg = json.load(fh)
    return load_config_mapping(cfg, base_dir=path.parent)


def _preset_selection_names(value: Any) -> List[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        names = [part.strip() for part in value.split(",") if part.strip()]
        return names or None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        names = [str(item).strip() for item in value if str(item).strip()]
        return names or None
    text = str(value).strip()
    return [text] if text else None


def _build_soma_mask_aware_shuffle_dataset(config: Mapping[str, Any], repo_root: Path, result_root: Path, expids_by_mode: Mapping[str, Sequence[str]], states_by_mode: Mapping[str, Sequence[str]]) -> Dict[str, Any]:
    entries: Dict[str, np.ndarray] = {}
    for mode in ("movie", "sleep"):
        for expid in dict.fromkeys(str(value) for value in expids_by_mode.get(mode, []) if str(value)):
            ctx = build_experiment_context(expid=expid, mode=mode, soma_channel=int(config.get("soma_channel", 1)), bouton_channel=int(config.get("bouton_channel", 0)), repo_root=repo_root)
            masks = state_masks_for_context(ctx, states_by_mode.get(mode, []))
            for compartment, entity, channel in (("soma", ctx.soma, ctx.soma_channel), ("bouton", ctx.bouton, ctx.bouton_channel)):
                matrix = np.asarray(entity.matrix(), dtype=float)
                roi_ids = list(entity.roi_ids()) if hasattr(entity, "roi_ids") else list(range(matrix.shape[0]))
                planes = list(entity.roi_plane_ids()) if hasattr(entity, "roi_plane_ids") else [None] * matrix.shape[0]
                for index, trace in enumerate(matrix):
                    roi_id = roi_ids[index] if index < len(roi_ids) else index; plane = planes[index] if index < len(planes) else None
                    base_key = make_global_roi_id(animal_id=ctx.animal_id, expid=ctx.expid, day_id=ctx.day_id, compartment=compartment, channel=channel, roi_id=roi_id, plane=plane, roi_index=None if plane is not None else index)
                    for state, mask in masks.items():
                        mask = np.asarray(mask, dtype=bool); signature = array_signature(mask)
                        if mask.size == trace.size and np.any(mask): entries[mask_aware_entry_key(base_key, signature)] = np.asarray(trace[mask], dtype=float)
                # Population-average correlations use the scoped population
                # mean key rather than an individual ROI key. Include the
                # same state-masked mean signals in the shared inventory.
                population_key = f"{ctx.day_id}|{compartment}|population_mean"
                population_trace = np.nanmean(matrix, axis=0) if matrix.size else np.empty(0, dtype=float)
                for state, mask in masks.items():
                    mask = np.asarray(mask, dtype=bool); signature = array_signature(mask)
                    if mask.size == population_trace.size and np.any(mask):
                        entries[mask_aware_entry_key(population_key, signature)] = np.asarray(population_trace[mask], dtype=float)
    path = result_root / "analysis" / "cache" / "soma_bouton_mask_aware_shuffle_dataset.h5"
    return build_mask_aware_shuffle_dataset_once(path, {"pipeline": "soma_bouton_pipeline", "states_by_mode": {k: list(v) for k, v in states_by_mode.items()}}, entries, shuffle_n=int(config.get("pairwise_correlation_shuffle_n", 100)), seed=int(config.get("correlation_shuffle_seed", 12345)), min_shift_frames=int(config.get("correlation_min_shift_frames", 1)), pipeline="soma_bouton_pipeline", log=lambda message: print(message, file=sys.stderr))

def _build_soma_shuffle_dataset(config: Mapping[str, Any], repo_root: Path, result_root: Path, expids_by_mode: Mapping[str, Sequence[str]], preset_count: int) -> Dict[str, Any]:
    signals: Dict[str, np.ndarray] = {}

    def add_signal(key: str, trace: np.ndarray) -> None:
        value = np.asarray(trace, dtype=float).reshape(-1)
        existing = signals.get(key)
        if existing is not None:
            if existing.shape != value.shape or not np.array_equal(existing, value, equal_nan=True):
                raise ValueError(f"conflicting canonical soma shuffle signal: {key}")
            return
        signals[key] = value

    for mode in ("movie", "sleep"):
        for expid in dict.fromkeys(str(value) for value in expids_by_mode.get(mode, []) if str(value)):
            ctx = build_experiment_context(
                expid=expid,
                mode=mode,
                soma_channel=int(config.get("soma_channel", 1)),
                bouton_channel=int(config.get("bouton_channel", 0)),
                repo_root=repo_root,
            )
            for compartment, entity, channel in (("soma", ctx.soma, ctx.soma_channel), ("bouton", ctx.bouton, ctx.bouton_channel)):
                matrix = np.asarray(entity.matrix(), dtype=float)
                roi_ids = list(entity.roi_ids()) if hasattr(entity, "roi_ids") else list(range(matrix.shape[0]))
                planes = list(entity.roi_plane_ids()) if hasattr(entity, "roi_plane_ids") else [None] * matrix.shape[0]
                for index, trace in enumerate(matrix):
                    roi_id = roi_ids[index] if index < len(roi_ids) else index
                    plane = planes[index] if index < len(planes) else None
                    key = make_global_roi_id(
                        animal_id=ctx.animal_id,
                        expid=ctx.expid,
                        day_id=ctx.day_id,
                        compartment=compartment,
                        channel=channel,
                        roi_id=roi_id,
                        plane=plane,
                        roi_index=None if plane is not None else index,
                    )
                    add_signal(key, np.asarray(trace, dtype=float))
    shuffle_n = int(config.get("pairwise_correlation_shuffle_n", config.get("correlation_shuffle_n", 100)))
    seed = int(config.get("correlation_shuffle_seed", 12345))
    path = result_root / "analysis" / "cache" / "soma_bouton_roi_shuffle_dataset.h5"
    metadata = {"soma_channel": int(config.get("soma_channel", 1)), "bouton_channel": int(config.get("bouton_channel", 0)), "expids_by_mode": {mode: list(values) for mode, values in expids_by_mode.items()}, "null_model": "full_trace"}
    return build_shuffle_dataset_once(path, metadata, signals, shuffle_n=shuffle_n, seed=seed, min_shift_frames=int(config.get("correlation_min_shift_frames", 1)), pipeline="soma_bouton_pipeline", preset_count=preset_count, log=lambda message: print(message, file=sys.stderr))

def _build_soma_source_cache(
    config: Mapping[str, Any],
    repo_root: Path,
    source_cache_path: Path,
    expids_by_mode: Mapping[str, Sequence[str]],
) -> Dict[str, Any]:
    """Build one pipeline-wide source inventory before shuffle generation."""
    records: List[Dict[str, Any]] = []
    requests = [
        (mode, str(expid))
        for mode in ("movie", "sleep")
        for expid in dict.fromkeys(str(value) for value in expids_by_mode.get(mode, []) if str(value))
    ]
    _stage("source experiments", "rebuilding cache from source experiments")
    for index, (mode, expid) in enumerate(requests, start=1):
        step_progress(index, len(requests), label=expid)
        ctx = build_experiment_context(
            expid=expid,
            mode=mode,
            soma_channel=int(config.get("soma_channel", 1)),
            bouton_channel=int(config.get("bouton_channel", 0)),
            repo_root=repo_root,
        )
        row = experiment_summary_row(ctx)
        row.update(
            {
                "mode": str(mode),
                "soma_source_path": str(ctx.soma.path),
                "bouton_source_path": str(ctx.bouton.path),
                "soma_source_mtime_ns": int(ctx.soma.path.stat().st_mtime_ns),
                "bouton_source_mtime_ns": int(ctx.bouton.path.stat().st_mtime_ns),
            }
        )
        records.append(row)
    metadata = {
        "schema_version": 1,
        "pipeline": "soma_bouton_pipeline",
        "soma_channel": int(config.get("soma_channel", 1)),
        "bouton_channel": int(config.get("bouton_channel", 0)),
        "expids_by_mode": {mode: list(values) for mode, values in expids_by_mode.items()},
        "complete": True,
    }
    payload = {
        "metadata": metadata,
        "experiments": records,
        "source_signature": analysis_cache_meta_hash({"metadata": metadata, "experiments": records}),
        "complete": True,
    }
    save_npz_cache(source_cache_path, payload)
    _stage("source experiments", f"cache complete: {source_cache_path}")
    return payload


def _requires_full_trace_shuffle_dataset(config: Mapping[str, Any], presets: Sequence[tuple[str, Mapping[str, Any]]]) -> bool:
    default_model = str(config.get('pairwise_correlation_null_model', config.get('null_model', 'mask_aware'))).strip().lower()
    if default_model == "full_trace":
        return True
    for _preset_name, overrides in presets:
        model = str(overrides.get("pairwise_correlation_null_model", default_model)).strip().lower()
        if model == "full_trace":
            return True
    return False

def _run_comparison_preset_runs(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    preset_names = _preset_selection_names(config.get("comparison_preset_names"))
    presets = normalize_comparison_presets(config.get("comparison_presets"))
    poster_mode = bool(config.get("poster_ready_only")) and not bool(preset_names)
    poster_required_names = POSTER_REQUIRED_COMPARISON_PRESETS
    poster_reference_names = None
    if poster_mode:
        quiet_preset_name = "quiet_vs_sleep_blank_movies"
        poster_required_names = tuple(dict.fromkeys((*POSTER_REQUIRED_COMPARISON_PRESETS, quiet_preset_name)))
        poster_reference_names = (quiet_preset_name, *POSTER_REFERENCE_COMPARISON_PRESETS)
    plan_kwargs = {
        "selected_names": preset_names,
        "poster_ready_only": poster_mode,
        "poster_required_names": poster_required_names,
    }
    if poster_reference_names is not None:
        plan_kwargs["poster_reference_names"] = poster_reference_names
    plan = build_comparison_preset_batch_plan(presets, **plan_kwargs)
    if not plan.presets:
        return []
    if config.get("_comparison_preset_library_selection") and not set(POSTER_REQUIRED_COMPARISON_PRESETS).issubset({name for name, _ in plan.presets}):
        missing = sorted(set(POSTER_REQUIRED_COMPARISON_PRESETS) - {name for name, _ in plan.presets})
        raise RuntimeError(f"Poster generation requires enabled comparison presets: {missing}")
    resolved_names = [name for name, _ in plan.presets]
    if preset_names and set(resolved_names) != set(preset_names):
        raise RuntimeError(
            f"resolved comparison preset set {resolved_names} does not match explicit selection {preset_names}"
        )
    if isinstance(config, dict):
        config["_resolved_preset_names"] = list(resolved_names)
    print(f"PRESET PLAN pipeline=soma_bouton_pipeline names={resolved_names}", file=sys.stderr)
    validate_shuffle_preset_overrides(plan.presets, log=lambda message: print(message, file=sys.stderr))

    configured_repo_root = config.get("repo_root") or config.get("repo_base")
    repo_root = resolve_repo_path(configured_repo_root, resolve_repo_root(Path(__file__))) if configured_repo_root else resolve_repo_root(Path(__file__))
    base_result_root = resolve_repo_path(
        config.get("comparison_output_root") or config.get("result_root") or DEFAULT_CONFIG["result_root"],
        repo_root,
    )
    base_cache_root = resolve_repo_path(config.get("cache_root") or DEFAULT_CONFIG["cache_root"], repo_root)
    shared_source_cache_path = resolve_repo_path(config.get("cache_path") or (base_cache_root / "source_cache.npz"), repo_root)
    _stage("comparison presets", f"running {len(plan.presets)} preset(s)")
    manifests: List[Dict[str, Any]] = []
    preset_configs: Dict[str, Dict[str, Any]] = {}
    preset_state_maps = []
    for preset_name, overrides in plan.presets:
        probe_config = copy.deepcopy(dict(config))
        probe_config.update(overrides)
        probe_state_map = {}
        for mode in ("movie", "sleep"):
            if probe_config.get(f"{mode}_expids"):
                probe_state_map[mode] = resolve_analysis_state_selections(probe_config, mode)
        preset_state_maps.append(probe_state_map)
    union_states_by_mode = union_state_labels(preset_state_maps)
    shared_union_rows_cache_path = base_result_root / "analysis" / "general" / "cache" / "soma_bouton_union_rows_cache.npz"
    all_expids_by_mode = {mode: list(dict.fromkeys([*config.get(f"{mode}_expids", []), *[expid for _, overrides in plan.presets for expid in overrides.get(f"{mode}_expids", [])]])) for mode in ("movie", "sleep")}
    skip_shuffle_dataset = bool(config.get("skip_shuffle_dataset", False))
    requires_shuffle_dataset = not skip_shuffle_dataset and _requires_full_trace_shuffle_dataset(config, plan.presets)
    shared_source_cache = None
    try:
        if not bool(config.get("plots_only")):
            shared_source_cache = _build_soma_source_cache(
                config,
                repo_root,
                shared_source_cache_path,
                all_expids_by_mode,
            )
        else:
            shared_source_cache = load_npz_cache(shared_source_cache_path)
            if not isinstance(shared_source_cache, dict):
                raise TypeError(f"Expected source cache dictionary at {shared_source_cache_path}")
        if skip_shuffle_dataset:
            print("SHUFFLE DATASET: creation skipped | reason=explicit_config", file=sys.stderr)
            mask_aware_dataset_info = {"path": "", "sha256": "", "replicates": 0, "source_signature": ""}
        else:
            mask_aware_dataset_info = _build_soma_mask_aware_shuffle_dataset(
                config, repo_root, base_result_root, all_expids_by_mode, union_states_by_mode
            )
        if requires_shuffle_dataset:
            shuffle_dataset_info = _build_soma_shuffle_dataset(
                config, repo_root, base_result_root, all_expids_by_mode, len(plan.presets)
            )
        else:
            print("SHUFFLE DATASET: creation skipped | reason=no_full_trace_consumer | null_model=mask_aware", file=sys.stderr)
            shuffle_dataset_info = {"path": "", "sha256": "", "replicates": 0, "source_signature": ""}
    except FileNotFoundError as exc:
        if config.get("user_id") or config.get("repo_root") or config.get("repo_base") or bool(config.get("plots_only")):
            raise
        print(f"SOURCE PRECOMPUTE: deferred until preset execution | reason=source_unavailable | detail={exc}", file=sys.stderr)
        mask_aware_dataset_info = {
            "path": str(base_result_root / "analysis" / "cache" / "soma_bouton_mask_aware_shuffle_dataset.h5"),
        }
        shuffle_dataset_info = {
            "path": str(base_result_root / "analysis" / "cache" / "soma_bouton_roi_shuffle_dataset.h5"),
            "sha256": "",
            "replicates": int(config.get("correlation_shuffle_n", 100)),
            "source_signature": "",
        }
    for preset_index, (preset_name, overrides) in enumerate(plan.presets):
        safe_name = safe_filename_component(preset_name)
        preset_config = copy.deepcopy(dict(config))
        preset_config.pop("comparison_presets", None)
        preset_config.pop("comparison_preset_names", None)
        preset_config.pop("comparison_preset_name", None)
        preset_config.update(overrides)
        preset_config["comparison_preset_name"] = preset_name
        preset_result_root = base_result_root / "analysis" / safe_name
        preset_figure_root = base_result_root / "figures" / safe_name
        preset_config["result_root"] = str(preset_result_root)
        preset_config["analysis_output_dir"] = str(preset_result_root)
        preset_cache_root = preset_result_root / "cache"
        preset_run_cache_path = preset_cache_root / "analysis_run_cache.npz"
        preset_results_cache_path = preset_cache_root / "analysis_results_cache.npz"
        preset_tables_cache_path = preset_cache_root / "analysis_tables_cache.npz"
        preset_config["cache_path"] = str(shared_source_cache_path)
        preset_config["analysis_run_cache_path"] = str(preset_run_cache_path)
        preset_config["analysis_tables_cache_path"] = str(preset_tables_cache_path)
        preset_config["analysis_results_cache_path"] = str(preset_results_cache_path)
        preset_rebuild = bool(config.get("rebuild")) if preset_index == 0 else False
        preset_config["rebuild"] = preset_rebuild
        preset_config["source_cache_rebuild"] = preset_rebuild
        preset_config["analysis_tables_rebuild"] = preset_rebuild
        preset_config["analysis_results_rebuild"] = False if bool(config.get("plots_only")) else preset_rebuild
        preset_config["shared_shuffle_cache_rebuild"] = preset_rebuild
        preset_config["general_output_root"] = str(base_result_root / "analysis" / "general")
        preset_config["general_figure_root"] = str(base_result_root / "figures" / "general")
        preset_config["shuffle_dataset_path"] = str(shuffle_dataset_info["path"])
        preset_config["shuffle_dataset_sha256"] = str(shuffle_dataset_info["sha256"])
        preset_config["shuffle_dataset_replicates"] = int(shuffle_dataset_info["replicates"])
        preset_config["shuffle_dataset_source_signature"] = str(shuffle_dataset_info.get("source_signature", ""))
        preset_config["mask_aware_shuffle_dataset_path"] = str(mask_aware_dataset_info.get("path", ""))
        preset_config["shared_union_rows_cache_path"] = str(shared_union_rows_cache_path)
        preset_config["union_state_labels_by_mode"] = union_states_by_mode
        preset_config["union_rows_cache_builder"] = preset_index == 0 and not bool(config.get("plots_only"))
        preset_config["generate_shared_general_outputs"] = preset_index == 0
        preset_config["generate_shared_general_figures"] = preset_index == 0
        preset_config["source_cache_validate"] = False if preset_index else config.get("source_cache_validate", True)
        # Branch-first plotting writes figures below this root. Keep the
        # statistical/cache root separate so plotters cannot create figures
        # under analysis/<preset>.
        preset_config["branch_first_output_root"] = str(preset_result_root)
        preset_config["branch_first_figures"] = True
        preset_config["figure_output_dir"] = str(preset_figure_root / "pooled" / "all")
        preset_config["generate_visual_response_entity_figures"] = preset_index == 0 and bool(config.get("generate_visual_response_entity_figures", True))
        preset_config["generate_poster_ready_figures"] = False
        _stage("comparison preset", f"{preset_name} -> {preset_result_root}")
        run_kwargs = {}
        if shared_source_cache is not None:
            run_kwargs["cache_context"] = PipelineCacheContext(
                source_cache=shared_source_cache,
                source_path=shared_source_cache_path,
            )
        manifests.append(run_pipeline(preset_config, **run_kwargs))
        preset_configs[preset_name] = preset_config

    if plan.reference_preset_name in preset_configs and (preset_names is None or bool(config.get("poster_ready_only")) or bool(config.get("_comparison_preset_library_selection"))):
        final_config = copy.deepcopy(preset_configs[plan.reference_preset_name])
        final_config["plots_only"] = True
        final_config["poster_ready_only"] = True
        final_config["generate_poster_ready_figures"] = True
        final_config["plots_only_include_supporting_figures"] = False
        # Poster readback needs the common preset parent so it can resolve
        # blank_state_comparisons and movies_state_comparisons alongside the
        # reference preset. Keep result_root unchanged for cache/manifest
        # ownership of the reference preset itself.
        final_config["comparison_output_root"] = str(base_result_root)
        _stage("comparison poster readback", f"{plan.reference_preset_name} -> {base_result_root}")
        run_kwargs = {}
        if shared_source_cache is not None:
            run_kwargs["cache_context"] = PipelineCacheContext(
                source_cache=shared_source_cache,
                source_path=shared_source_cache_path,
            )
        manifests.append(run_pipeline(final_config, **run_kwargs))
    if bool(config.get("poster_ready_only")):
        for poster_preset_name, _overrides in plan.presets:
            if poster_preset_name == plan.reference_preset_name or poster_preset_name not in preset_configs:
                continue
            preset_poster_config = copy.deepcopy(preset_configs[poster_preset_name])
            preset_poster_config["plots_only"] = True
            preset_poster_config["poster_ready_only"] = True
            preset_poster_config["generate_poster_ready_figures"] = True
            preset_poster_config["plots_only_include_supporting_figures"] = False
            preset_poster_config["comparison_output_root"] = str(base_result_root)
            _stage("comparison poster readback", f"{poster_preset_name} -> {base_result_root}")
            preset_run_kwargs = {}
            if shared_source_cache is not None:
                preset_run_kwargs["cache_context"] = PipelineCacheContext(
                    source_cache=shared_source_cache,
                    source_path=shared_source_cache_path,
                )
            manifests.append(run_pipeline(preset_poster_config, **preset_run_kwargs))
    return manifests


def build_day_groups(expids_by_mode: Mapping[str, Sequence[str]]) -> Dict[str, Dict[str, List[str]]]:
    from analysis.compartment_common import grouped_experiments_by_day

    grouped: Dict[str, Dict[str, List[str]]] = {}
    for mode, expids in expids_by_mode.items():
        mode_groups = grouped_experiments_by_day(expids)
        for day_id, members in mode_groups.items():
            grouped.setdefault(day_id, {})[mode] = list(members)
    return grouped


def _visual_response_entity_rows(
    ctx: ExperimentContext,
    *,
    compartment: str,
    channel: int,
    response_metric: str,
    event_detection_method: str,
    locomotion_threshold: float | None,
) -> List[Dict[str, Any]]:
    if ctx.mode != "movie":
        return []
    trial_rows = ctx.state_bundle.get("rows", []) if isinstance(ctx.state_bundle, Mapping) else []
    cut_data = load_visual_response_cut_data(
        ctx.exp_root,
        channel,
        trial_rows,
        locomotion_threshold=locomotion_threshold,
    )
    if not cut_data:
        return []
    cut_neural = cut_data["cut_neural"]
    cut_time = cut_data["cut_time"]
    trial_meta = cut_data.get("trial_meta", []) if isinstance(cut_data, dict) else []
    if not isinstance(trial_meta, list) or cut_neural.size == 0 or cut_time.size == 0:
        return []
    roi_ids = list(ctx.soma.roi_ids()) if compartment == "soma" else list(ctx.bouton.roi_ids())
    rows: List[Dict[str, Any]] = []
    for roi_index in range(cut_neural.shape[0]):
        trace = np.asarray(cut_neural[roi_index], dtype=float)
        trial_rows = visual_response_trial_rows(
            trace,
            cut_time,
            trial_meta,
            response_metric=response_metric,
            event_detection_method=event_detection_method,
        )
        summary = summarize_visual_response_entity_rows(trial_rows)
        roi_id = roi_ids[roi_index] if roi_index < len(roi_ids) else roi_index
        global_soma_id = make_global_soma_id(animal_id=ctx.animal_id, day_id=ctx.day_id, channel=channel, roi_id=roi_id)
        global_bouton_id = make_global_bouton_id(animal_id=ctx.animal_id, day_id=ctx.day_id, channel=channel, roi_id=roi_id)
        unit_id = global_soma_id if compartment == "soma" else global_bouton_id if compartment == "bouton" else ""
        row = {
            "expid": ctx.expid,
            "mode": ctx.mode,
            "animal_id": ctx.animal_id,
            "date": ctx.date,
            "day_id": ctx.day_id,
            "channel": int(channel),
            "compartment": compartment,
            "roi_index": int(roi_index),
            "roi_id": roi_id,
            "unit_id": unit_id,
            "roi_key": unit_id,
            "soma_id": roi_id if compartment == "soma" else None,
            "bouton_id": roi_id if compartment == "bouton" else None,
            "global_soma_id": global_soma_id if compartment == "soma" else None,
            "global_bouton_id": global_bouton_id if compartment == "bouton" else None,
            "response_metric": summary.get(response_metric, response_metric),
            "event_detection_method": event_detection_method,
            "source_label": cut_data.get("source_label"),
            "source_path": cut_data.get("source_path"),
            "available": bool(summary.get("available", False)),
            "comparison": summary.get("comparison", "visual_response_movie_vs_blank"),
            "statistic": float(summary.get("statistic", float("nan"))),
            "test_choice": str(summary.get("test_choice", "unknown")),
            "effect_size": float(summary.get("effect_size", summary.get("delta", float("nan")))),
            "lower_ci": float(summary.get("lower_ci", float("nan"))),
            "upper_ci": float(summary.get("upper_ci", float("nan"))),
            "raw_pvalue": float(summary.get("raw_pvalue", float("nan"))),
            "adjusted_pvalue": float(summary.get("adjusted_pvalue", float("nan"))),
            "n_visual_values": int(summary.get("n_visual_values", 0)),
            "n_blank_values": int(summary.get("n_blank_values", 0)),
            "mean_visual": float(summary.get("mean_visual", float("nan"))),
            "mean_blank": float(summary.get("mean_blank", float("nan"))),
            "delta": float(summary.get("delta", float("nan"))),
            "paired_stimulus_values": list(summary.get("paired_stimulus_values", [])) if isinstance(summary.get("paired_stimulus_values"), list) else [],
            "blank_reference_values": list(summary.get("blank_reference_values", [])) if isinstance(summary.get("blank_reference_values"), list) else [],
            "visual_trial_labels": list(dict.fromkeys(summary.get("visual_trial_labels", []))) if isinstance(summary.get("visual_trial_labels"), list) else [],
            "blank_trial_labels": list(dict.fromkeys(summary.get("blank_trial_labels", []))) if isinstance(summary.get("blank_trial_labels"), list) else [],
            "significant": bool(summary.get("significant", False)),
            "star": str(summary.get("star", "")),
            "responsive": bool(summary.get("responsive", False)),
            "cohort": str(summary.get("cohort", "nonresponsive")),
            "cohort_requested": str(DEFAULT_VISUAL_RESPONSE_COHORT),
        }
        rows.append(row)
    return rows


def _row_roi_lookup_key(row: Mapping[str, Any]) -> tuple[str, str]:
    compartment = str(row.get("compartment") or "").strip().lower()
    unit_id = row.get("global_soma_id") if compartment == "soma" else row.get("global_bouton_id") if compartment == "bouton" else None
    return compartment, str(unit_id).strip() if unit_id is not None else ""


def _coerce_visual_response_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float, np.bool_)):
        try:
            return bool(int(value))
        except Exception:
            return bool(value)
    text = str(value).strip().lower()
    return text in {"1", "true", "t", "yes", "y", "on"}


def _canonical_visual_response_cohort_map(rows: Sequence[Mapping[str, Any]]) -> Dict[tuple[str, str], str]:
    cohort_by_key: Dict[tuple[str, str], str] = {}
    for row in rows:
        key = _row_roi_lookup_key(row)
        if _coerce_visual_response_bool(row.get("responsive", False)) or str(row.get("cohort") or "").strip().lower() == "responsive":
            cohort_by_key[key] = "responsive"
        elif key not in cohort_by_key:
            cohort_by_key[key] = "nonresponsive"
    return cohort_by_key


def _assign_visual_response_cohorts(rows: Sequence[Mapping[str, Any]], visual_response_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    lookup = _canonical_visual_response_cohort_map(visual_response_rows)
    assigned: List[Dict[str, Any]] = []
    for row in rows:
        row_copy = dict(row)
        row_copy["cohort"] = lookup.get(_row_roi_lookup_key(row_copy), "nonresponsive")
        assigned.append(row_copy)
    return assigned


def _normalize_scoped_unit_ids(
    rows: Sequence[Mapping[str, Any]],
    *,
    soma_channel: int,
    bouton_channel: int,
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for row in rows:
        row_copy = dict(row)
        compartment = str(row_copy.get("compartment") or "").strip().lower()
        animal_id = row_copy.get("animal_id")
        day_id = row_copy.get("day_id")
        roi_id = row_copy.get("roi_id")
        if compartment == "soma":
            channel = int(row_copy.get("channel") or soma_channel)
            global_soma_id = make_global_soma_id(animal_id=animal_id, day_id=day_id, channel=channel, roi_id=roi_id)
            unit_id = str(global_soma_id)
            row_copy["channel"] = int(channel)
            row_copy["unit_id"] = unit_id
            row_copy["roi_key"] = unit_id
            row_copy["global_soma_id"] = global_soma_id
            row_copy["global_bouton_id"] = None
            if row_copy.get("soma_id") in (None, "") and roi_id is not None:
                row_copy["soma_id"] = roi_id
            row_copy["bouton_id"] = None
        elif compartment == "bouton":
            channel = int(row_copy.get("channel") or bouton_channel)
            global_bouton_id = make_global_bouton_id(animal_id=animal_id, day_id=day_id, channel=channel, roi_id=roi_id)
            unit_id = str(global_bouton_id)
            row_copy["channel"] = int(channel)
            row_copy["unit_id"] = unit_id
            row_copy["roi_key"] = unit_id
            row_copy["global_soma_id"] = None
            row_copy["global_bouton_id"] = global_bouton_id
            if row_copy.get("bouton_id") in (None, "") and roi_id is not None:
                row_copy["bouton_id"] = roi_id
            row_copy["soma_id"] = None
        else:
            unit_id = str(
                row_copy.get("unit_id")
                or row_copy.get("global_soma_id")
                or row_copy.get("global_bouton_id")
                or row_copy.get("roi_key")
                or ""
            ).strip()
            if unit_id:
                row_copy["unit_id"] = unit_id
                row_copy["roi_key"] = str(row_copy.get("roi_key") or unit_id).strip()
        normalized.append(row_copy)
    return normalized




def _reload_plot_rows_from_csv(
    result_root: Path,
    preset_name: str,
    *,
    plots_only: bool,
    fallback_csv_root: Path | None = None,
    activity_rows: List[Dict[str, Any]],
    correlation_rows: List[Dict[str, Any]],
    soma_pairwise_rows: List[Dict[str, Any]],
    bouton_pairwise_rows: List[Dict[str, Any]],
    lag_rows: List[Dict[str, Any]],
    visual_response_rows: List[Dict[str, Any]],
    coincidence_rows: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not plots_only:
        return activity_rows, correlation_rows, soma_pairwise_rows, bouton_pairwise_rows, lag_rows, visual_response_rows, coincidence_rows

    def _load_csv_rows(csv_name: str) -> List[Dict[str, Any]]:
        rows = load_comparison_preset_csv_rows(result_root, preset_name, csv_name, logger=logger)
        if not rows and fallback_csv_root is not None and csv_name == "visual_response_by_roi.csv":
            fallback_path = fallback_csv_root / csv_name
            if fallback_path.exists():
                rows = read_csv_rows(fallback_path)
                logger.info("plot-only source: csv=%s source=general_csv rows=%d path=%s", csv_name, len(rows), fallback_path)
        return rows

    if not activity_rows:
        activity_rows = _load_csv_rows("state_activity_by_experiment.csv")
    if not correlation_rows:
        correlation_rows = _load_csv_rows("bouton_soma_correlation_by_roi.csv")
    if not soma_pairwise_rows:
        soma_pairwise_rows = _load_csv_rows("soma_pairwise_correlation_by_roi.csv")
    if not bouton_pairwise_rows:
        bouton_pairwise_rows = _load_csv_rows("bouton_pairwise_correlation_by_roi.csv")
    if not lag_rows:
        lag_rows = _load_csv_rows("bouton_soma_lag_scan_by_roi.csv")
    if not visual_response_rows:
        visual_response_rows = _load_csv_rows("visual_response_by_roi.csv")
    if not coincidence_rows:
        coincidence_rows = _load_csv_rows("soma_bouton_coincidence_by_roi.csv")
    return activity_rows, correlation_rows, soma_pairwise_rows, bouton_pairwise_rows, lag_rows, visual_response_rows, coincidence_rows



def _coincidence_row_sort_key(row: Mapping[str, Any]) -> tuple[float, int, float, str]:
    strength = row.get("pair_coincidence_strength")
    fraction = row.get("pair_coincident_event_fraction")
    count = row.get("pair_coincident_event_count")
    try:
        strength_f = float(strength)
    except Exception:
        strength_f = float("nan")
    try:
        fraction_f = float(fraction)
    except Exception:
        fraction_f = float("nan")
    try:
        count_i = int(count)
    except Exception:
        count_i = 0
    if not np.isfinite(strength_f):
        strength_f = 0.0
    if not np.isfinite(fraction_f):
        fraction_f = 0.0
    return (-strength_f, -count_i, -fraction_f, str(row.get("pair_unit_id") or row.get("left_unit_id") or ""))



def _strip_coincidence_event_run_fields(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in dict(row).items() if not key.endswith("_event_runs")}



def _masked_event_summary_for_trace(
    trace: Sequence[float] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    mask: Sequence[bool] | np.ndarray,
    *,
    event_detection_method: str,
) -> Dict[str, Any]:
    trace_array = np.asarray(trace, dtype=float).reshape(-1)
    time_array = np.asarray(time, dtype=float).reshape(-1)
    mask_array = np.asarray(mask, dtype=bool).reshape(-1)
    usable = min(trace_array.size, time_array.size, mask_array.size)
    if usable <= 0:
        return build_masked_event_summary(np.asarray([], dtype=float), np.asarray([], dtype=float), np.asarray([], dtype=bool), method=event_detection_method)
    return build_masked_event_summary(
        trace_array[:usable],
        time_array[:usable],
        mask_array[:usable],
        method=event_detection_method,
    )



def _build_coincidence_rows_for_context(
    ctx: ExperimentContext,
    selected_states: Sequence[str],
    state_masks: Mapping[str, np.ndarray] | None,
    *,
    event_detection_method: str,
) -> List[Dict[str, Any]]:
    masks = state_masks if state_masks is not None else state_masks_for_context(ctx, selected_states)
    soma_matrix = np.asarray(ctx.soma.matrix(), dtype=float)
    bouton_matrix = np.asarray(ctx.bouton.matrix(), dtype=float)
    if soma_matrix.size == 0 or bouton_matrix.size == 0:
        return []
    if soma_matrix.ndim != 2 or bouton_matrix.ndim != 2:
        return []
    shared_time = np.asarray(shared_time_axis(ctx), dtype=float).reshape(-1)
    soma_roi_ids = list(ctx.soma.roi_ids()) if hasattr(ctx.soma, "roi_ids") else list(range(soma_matrix.shape[0]))
    bouton_roi_ids = list(ctx.bouton.roi_ids()) if hasattr(ctx.bouton, "roi_ids") else list(range(bouton_matrix.shape[0]))
    rows: List[Dict[str, Any]] = []
    for state, mask in masks.items():
        state_key = canonical_state_label(state)
        if not state_key:
            continue
        mask_array = np.asarray(mask, dtype=bool).reshape(-1)
        usable = min(shared_time.size, mask_array.size, soma_matrix.shape[1], bouton_matrix.shape[1])
        if usable <= 0:
            state_time = np.asarray([], dtype=float)
            state_mask = np.asarray([], dtype=bool)
        else:
            state_time = shared_time[:usable]
            state_mask = mask_array[:usable]
        soma_event_infos = [
            prepare_event_info(_masked_event_summary_for_trace(trace[:usable], state_time, state_mask, event_detection_method=event_detection_method))
            for trace in soma_matrix
        ]
        bouton_event_infos = [
            prepare_event_info(_masked_event_summary_for_trace(trace[:usable], state_time, state_mask, event_detection_method=event_detection_method))
            for trace in bouton_matrix
        ]
        for soma_index, soma_event_info in enumerate(soma_event_infos):
            soma_roi_id = soma_roi_ids[soma_index] if soma_index < len(soma_roi_ids) else soma_index
            soma_unit_id = make_global_soma_id(
                animal_id=ctx.animal_id,
                day_id=ctx.day_id,
                channel=ctx.soma_channel,
                roi_id=soma_roi_id,
            )
            for bouton_index, bouton_event_info in enumerate(bouton_event_infos):
                bouton_roi_id = bouton_roi_ids[bouton_index] if bouton_index < len(bouton_roi_ids) else bouton_index
                bouton_unit_id = make_global_bouton_id(
                    animal_id=ctx.animal_id,
                    day_id=ctx.day_id,
                    channel=ctx.bouton_channel,
                    roi_id=bouton_roi_id,
                )
                coincidence_row = _strip_coincidence_event_run_fields(
                    build_bidirectional_coincidence_metrics(
                        soma_event_info,
                        bouton_event_info,
                        first_name="soma",
                        second_name="bouton",
                    )
                )
                coincidence_row.update(
                    {
                        "expid": ctx.expid,
                        "mode": ctx.mode,
                        "animal_id": ctx.animal_id,
                        "date": ctx.date,
                        "day_id": ctx.day_id,
                        "analysis_unit": "day",
                        "comparison_name": "soma_bouton_coincidence",
                        "pair_mode": "cross_compartment",
                        "compartment": "soma_vs_bouton",
                        "left_compartment": "soma",
                        "left_channel": int(ctx.soma_channel),
                        "left_roi_index": int(soma_index),
                        "left_roi_id": soma_roi_id,
                        "left_unit_id": soma_unit_id,
                        "right_compartment": "bouton",
                        "right_channel": int(ctx.bouton_channel),
                        "right_roi_index": int(bouton_index),
                        "right_roi_id": bouton_roi_id,
                        "right_unit_id": bouton_unit_id,
                        "pair_unit_id": "|".join(
                            [
                                str(ctx.day_id),
                                "soma_bouton_coincidence",
                                *sorted([str(soma_unit_id), str(bouton_unit_id)]),
                            ]
                        ),
                        "state": state_key,
                        "state_display": state_display_label(state_key),
                        "state_color": state_display_color(state_key),
                        "event_detection_method": str(event_detection_method),
                        "soma_channel": int(ctx.soma_channel),
                        "bouton_channel": int(ctx.bouton_channel),
                    }
                )
                rows.append(coincidence_row)
    return rows



def _coincidence_example_payload_for_row(
    ctx: ExperimentContext,
    row: Mapping[str, Any],
    *,
    event_detection_method: str,
) -> Dict[str, Any] | None:
    state_key = canonical_state_label(row.get("state"))
    if not state_key:
        return None
    masks = state_masks_for_context(ctx, [state_key])
    mask: np.ndarray | None = None
    for state_name, state_mask in masks.items():
        if canonical_state_label(state_name) == state_key:
            mask = np.asarray(state_mask, dtype=bool).reshape(-1)
            break
    if mask is None and masks:
        mask = np.asarray(next(iter(masks.values())), dtype=bool).reshape(-1)
    if mask is None:
        mask = np.asarray([], dtype=bool)
    time = np.asarray(shared_time_axis(ctx), dtype=float).reshape(-1)
    soma_matrix = np.asarray(ctx.soma.matrix(), dtype=float)
    bouton_matrix = np.asarray(ctx.bouton.matrix(), dtype=float)
    if soma_matrix.ndim != 2 or bouton_matrix.ndim != 2:
        return None
    left_index = int(row.get("left_roi_index", -1))
    right_index = int(row.get("right_roi_index", -1))
    if left_index < 0 or right_index < 0:
        return None
    if left_index >= soma_matrix.shape[0] or right_index >= bouton_matrix.shape[0]:
        return None
    usable = min(time.size, mask.size, soma_matrix.shape[1], bouton_matrix.shape[1])
    if usable <= 0:
        time_slice = np.asarray([], dtype=float)
        mask_slice = np.asarray([], dtype=bool)
    else:
        time_slice = time[:usable]
        mask_slice = mask[:usable]
    soma_trace = np.asarray(soma_matrix[left_index], dtype=float)[:usable]
    bouton_trace = np.asarray(bouton_matrix[right_index], dtype=float)[:usable]
    return {
        "time": time_slice,
        "soma_trace": soma_trace,
        "bouton_trace": bouton_trace,
        "soma_event_info": _masked_event_summary_for_trace(soma_trace, time_slice, mask_slice, event_detection_method=event_detection_method),
        "bouton_event_info": _masked_event_summary_for_trace(bouton_trace, time_slice, mask_slice, event_detection_method=event_detection_method),
    }


def _generate_coincidence_example_figures(
    coincidence_rows: Sequence[Mapping[str, Any]],
    *,
    result_root: Path,
    repo_root: Path,
    coincidence_example_top_n: int,
    coincidence_example_max_total: int,
    soma_channel: int,
    bouton_channel: int,
    default_event_detection_method: str,
) -> List[str]:
    if coincidence_example_top_n <= 0 or coincidence_example_max_total <= 0 or not coincidence_rows:
        return []
    saved: List[str] = []
    context_cache: Dict[tuple[str, str, int, int], ExperimentContext] = {}
    grouped: Dict[tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    for row in coincidence_rows:
        key = (
            str(row.get("mode") or ""),
            str(row.get("day_id") or ""),
            str(row.get("state") or ""),
            str(row.get("event_detection_method") or default_event_detection_method or "amplitude"),
        )
        grouped.setdefault(key, []).append(dict(row))
    for mode, day_id, state, event_detection_method in sorted(grouped):
        if len(saved) >= coincidence_example_max_total:
            break
        group_rows = sorted(grouped[(mode, day_id, state, event_detection_method)], key=_coincidence_row_sort_key)
        written = 0
        for row in group_rows:
            if written >= coincidence_example_top_n or len(saved) >= coincidence_example_max_total:
                break
            expid = str(row.get("expid") or "").strip()
            if not expid:
                continue
            row_mode = str(row.get("mode") or mode or "").strip() or mode or "movie"
            row_soma_channel = int(row.get("soma_channel", soma_channel))
            row_bouton_channel = int(row.get("bouton_channel", bouton_channel))
            context_key = (expid, row_mode, row_soma_channel, row_bouton_channel)
            ctx = context_cache.get(context_key)
            if ctx is None:
                try:
                    ctx = build_experiment_context(
                        expid=expid,
                        mode=row_mode,
                        soma_channel=row_soma_channel,
                        bouton_channel=row_bouton_channel,
                        repo_root=repo_root,
                    )
                except Exception:
                    continue
                context_cache[context_key] = ctx
            payload = _coincidence_example_payload_for_row(ctx, row, event_detection_method=event_detection_method)
            if not payload:
                continue
            pair_unit_id = str(row.get("pair_unit_id") or "pair")
            path = build_coincidence_example_figure_path(
                result_root,
                expid=expid,
                mode=row_mode,
                day_id=day_id,
                state=state,
                pair_unit_id=pair_unit_id,
                rank=written + 1,
                event_detection_method=event_detection_method,
            )
            title = (
                f"{state_display_label(state)} coincidence example - {expid} | {pair_unit_id} | "
                f"score={float(row.get('pair_coincidence_strength', 0.0) or 0.0):.3f} | "
                f"coincident={int(row.get('pair_coincident_event_count', 0) or 0)}"
            )
            saved_path = plot_coincidence_event_example_figure(
                output_path=path,
                time=np.asarray(payload["time"], dtype=float),
                focus_trace=np.asarray(payload["soma_trace"], dtype=float),
                reference_trace=np.asarray(payload["bouton_trace"], dtype=float),
                focus_event_info=dict(payload["soma_event_info"] or {}),
                reference_event_info=dict(payload["bouton_event_info"] or {}),
                title=title,
                focus_label="Soma dF/F",
                reference_label="Bouton dF/F",
                max_examples=10,
            )
            if saved_path:
                saved.append(saved_path)
                written += 1
    return saved


def _family_scope_signatures(rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        expid = row.get("expid") or row.get("exp_id")
        if expid is None:
            continue
        day_id = row.get("day_id") or row.get("date") or expid
        scope = f"{expid}|{day_id}"
        grouped.setdefault(scope, []).append(dict(row))
    return {scope: analysis_cache_meta_hash(sorted(values, key=lambda value: json.dumps(value, sort_keys=True, default=str))) for scope, values in grouped.items()}


def _merge_reusable_family_rows(rows: Sequence[Mapping[str, Any]], reusable: Mapping[str, Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    reusable_scopes = set(reusable)
    merged = [dict(row) for scope_rows in reusable.values() for row in scope_rows]
    for row in rows or []:
        expid = row.get("expid") or row.get("exp_id")
        day_id = row.get("day_id") or row.get("date") or expid
        if expid is None or f"{expid}|{day_id}" not in reusable_scopes:
            merged.append(dict(row))
    return merged


def _soma_poster_ready_root(config: Mapping[str, Any], repo_root: Path) -> Path:
    """Resolve poster output from the configured analysis workspace, not raw data."""
    configured = config.get("poster_ready_output_root")
    if configured:
        return resolve_repo_path(configured, repo_root)
    output_root = config.get("comparison_output_root") or config.get("result_root")
    if output_root:
        resolved = resolve_repo_path(output_root, repo_root)
        parts = resolved.parts
        if "results" in parts:
            results_index = parts.index("results")
            workspace_root = Path(*parts[:results_index])
            return poster_ready_root(workspace_root, "soma_bouton_pipeline")
    return poster_ready_root(REPO_ROOT, "soma_bouton_pipeline")


def _soma_analysis_results_meta(config: Mapping[str, Any], selected_states_by_mode: Mapping[str, Sequence[str]], state_modes: Sequence[str], visual_response_cohort: str, event_detection_method: str, visual_response_metric: str, coincidence_example_top_n: int, source_signature: str = "") -> Dict[str, Any]:
    return {
        "methodology_version": METHODOLOGY_VERSION,
        "state_mask_schema_version": SOMA_STATE_MASK_SCHEMA_VERSION,
        "source_cache_signature": str(source_signature),
        "analysis_name": str(config.get("analysis_name") or "soma_bouton_pipeline"),
        "comparison_preset_name": str(config.get("comparison_preset_name") or "default"),
        "state_modes": list(state_modes),
        "selected_states_by_mode": {mode: list(states) for mode, states in selected_states_by_mode.items()},
        "shuffle_n": int(config.get("shuffle_n", 100)),
        "correlation_method": str(config.get("correlation_method", "pearson")),
        "correlation_inference": str(config.get("correlation_inference", "circular_shift")),
        "correlation_shuffle_n": int(config.get("correlation_shuffle_n", 100)),
        "correlation_shuffle_seed": int(config.get("correlation_shuffle_seed", 12345)),
        "correlation_min_shift_frames": int(config.get("correlation_min_shift_frames", 1)),
        "pairwise_correlation_inference": str(config.get("pairwise_correlation_inference", config.get("correlation_inference", "circular_shift"))),
        "pairwise_correlation_shuffle_n": int(config.get("pairwise_correlation_shuffle_n", config.get("correlation_shuffle_n", 100))),
        "pairwise_correlation_batch_size": int(config.get("pairwise_correlation_batch_size", 64)),
        "pairwise_correlation_shift_block_size": int(config.get("pairwise_correlation_shift_block_size", 8)),
        "event_detection_method": str(event_detection_method),
        "transition_analysis": dict(config.get("transition_analysis") or {}),
        "visual_response_metric": str(visual_response_metric),
        "visual_response_cohort": str(visual_response_cohort),
        "visual_response_trial_types": list(VISUAL_RESPONSE_VISUAL_TRIAL_TYPES),
        "visual_response_blank_trial_type": VISUAL_RESPONSE_BLANK_TRIAL_TYPE,
        "state_comparison_states": list(config.get("state_comparison_states") or []),
        "compartment_states": list(config.get("compartment_states") or config.get("basal_apical_states") or []),
        "movie_expids": list(config.get("movie_expids") or []),
        "sleep_expids": list(config.get("sleep_expids") or []),
        "soma_channel": int(config.get("soma_channel", 1)),
        "bouton_channel": int(config.get("bouton_channel", 0)),
        "pairwise_correlation_schema_version": 3,
        "correlation_types": sorted(set(config.get("correlation_types") or ("population_average", "soma_bouton", "soma_pairwise", "bouton_pairwise"))),
        "analysis_family_settings": dict(config.get("analysis_family_settings") or {}),
        "family_plan": dict(config.get("family_plan") or {}),
        "correlation_family_enabled": _analysis_family_enabled(config, "correlation"),
        "activity_probability_family_enabled": _analysis_family_enabled(config, "activity_probability"),
        "lag_family_enabled": _analysis_family_enabled(config, "lag"),
        "coincidence_family_schema_version": 1,
        "coincidence_example_top_n": int(coincidence_example_top_n),
        "null_model": str(config.get("null_model", config.get("pairwise_correlation_null_model", "mask_aware"))),
        "shuffle_parameters": {
            "shuffle_n": int(config.get("shuffle_n", 100)),
            "correlation_shuffle_n": int(config.get("correlation_shuffle_n", 100)),
            "correlation_shuffle_seed": int(config.get("correlation_shuffle_seed", 12345)),
        },
        "roi_split_definitions": config.get("roi_split_definitions", config.get("roi_split_specs", config.get("roi_splits", {}))),
        "mixed_model_parameters": {
            "contrast_p_source": str(config.get("mixed_model_contrast_p_source", "classical")),
            "formula": config.get("mixed_model_formula"),
            "vc_level_keys": list(config.get("mixed_model_vc_level_keys", ["unit_id"])),
        },
        "analysis_results_schema_version": int(ANALYSIS_RESULTS_CACHE_SCHEMA_VERSION),
        "analysis_tables_schema_version": int(ANALYSIS_TABLE_CACHE_SCHEMA_VERSION),
    }


def _source_cache_path(config: Mapping[str, Any], repo_root: Path, result_root: Path) -> Path:
    if config.get("cache_path"):
        return resolve_repo_path(config["cache_path"], repo_root)
    cache_root = resolve_repo_path(config.get("cache_root") or (result_root / "cache"), repo_root)
    return cache_root / "source_cache.npz"


def _analysis_run_cache_path(config: Mapping[str, Any], repo_root: Path, result_root: Path) -> Path:
    if config.get("analysis_run_cache_path"):
        return resolve_repo_path(config["analysis_run_cache_path"], repo_root)
    cache_root = resolve_repo_path(config.get("cache_root") or (result_root / "cache"), repo_root)
    preset_name = safe_filename_component(str(config.get("comparison_preset_name") or "default"))
    return cache_root / f"{preset_name}_analysis_run_cache.npz"


def _analysis_tables_cache_path(config: Mapping[str, Any], repo_root: Path, result_root: Path) -> Path:
    if config.get("analysis_tables_cache_path"):
        return resolve_repo_path(config["analysis_tables_cache_path"], repo_root)
    analysis_run_cache_file = _analysis_run_cache_path(config, repo_root, result_root)
    return analysis_run_cache_file.with_name(f"{analysis_run_cache_file.stem}_analysis_tables_cache.npz")


def _analysis_results_cache_path(config: Mapping[str, Any], repo_root: Path, result_root: Path) -> Path:
    if config.get("analysis_results_cache_path"):
        return resolve_repo_path(config["analysis_results_cache_path"], repo_root)
    analysis_run_cache_file = _analysis_run_cache_path(config, repo_root, result_root)
    return analysis_run_cache_file.with_name(f"{analysis_run_cache_file.stem}_analysis_results_cache.npz")


def _shared_shuffle_cache_path(source_cache_file: Path, null_model: str = "mask_aware") -> Path:
    return source_cache_file.with_name(f"{source_cache_file.stem}_shuffle_cache_{str(null_model)}.npz")


def _shuffle_dataset_path(source_cache_file: Path) -> Path:
    return source_cache_file.with_name(f"{source_cache_file.stem}_shuffle_dataset.h5")


def _load_or_build_shared_permutation_cache(
    path: Path,
    *,
    metadata: Dict[str, Any],
    rebuild: bool,
) -> tuple[Dict[str, Any], bool, str]:
    if rebuild:
        status = "rebuild_requested"
    elif not path.exists():
        status = "missing"
    else:
        try:
            payload = load_npz_cache(path)
            if payload.get("schema_version") != 1:
                status = "schema_mismatch"
            elif not Path(str(metadata.get("source_cache_path") or "")).exists():
                status = "source_cache_missing"
            elif payload.get("meta_hash") != analysis_cache_meta_hash(metadata):
                status = "meta_mismatch"
            else:
                return payload, False, "reused"
        except Exception:
            status = "unreadable"
    payload = {"schema_version": 1, "meta": metadata, "meta_hash": analysis_cache_meta_hash(metadata), "entries": {}}
    save_npz_cache(path, payload)
    return payload, True, status


def _comparison_figure_root(config: Mapping[str, Any], repo_root: Path, result_root: Path) -> Path:
    """Return the canonical figure root for comparison-preset runs.

    Comparison presets use a flat branch-first `pooled` leaf, so the
    shared summary figures can live there instead of creating a separate
    top-level `figures/` tree that mirrors the same content.
    """

    configured = config.get("figure_output_dir")
    if configured:
        return resolve_repo_path(configured, repo_root)
    branch_root_value = config.get("branch_first_output_root")
    return comparison_leaf_root(
        result_root,
        branch_root=resolve_repo_path(branch_root_value, repo_root) if branch_root_value else None,
    )


def _validate_figure_root(path: Path, figure_root: Path, *, label: str) -> Path:
    """Reject figure roots that resolve inside the analysis tree."""
    resolved = Path(path).resolve()
    canonical = Path(figure_root).resolve()
    try:
        resolved.relative_to(canonical)
    except ValueError as exc:
        raise ValueError(
            f"{label} must be below the canonical figure root {canonical}, got {resolved}"
        ) from exc
    if "analysis" in resolved.parts:
        raise ValueError(f"{label} may not contain an analysis path: {resolved}")
    return resolved


def _mixed_model_branch_validation_issues(branch_name: str, branch_data: Mapping[str, Any]) -> List[str]:
    issues: List[str] = []
    if not isinstance(branch_data, Mapping) or not branch_data:
        return [f"{branch_name}: branch is empty"]
    designs = branch_data.get("designs", {})
    summary_rows = branch_data.get("summary_rows", {})
    contrast_rows = branch_data.get("contrast_rows", [])
    if not isinstance(designs, Mapping) or not designs:
        issues.append(f"{branch_name}: missing designs")
        designs = {}
    if not isinstance(summary_rows, Mapping):
        issues.append(f"{branch_name}: summary_rows is invalid")
        summary_rows = {}
    for response, design in designs.items():
        rows = summary_rows.get(response, []) if isinstance(summary_rows, Mapping) else []
        if not isinstance(design, Mapping):
            issues.append(f"{branch_name}/{response}: invalid design")
            continue
        if not isinstance(rows, list) or not rows:
            issues.append(f"{branch_name}/{response}: no summary rows")
            continue
        terms = {str(term) for term in design.get("fixed_effect_names", []) if str(term)}
        row_terms = {str(row.get("term")) for row in rows if isinstance(row, Mapping)}
        missing = sorted(terms - row_terms)
        if missing:
            issues.append(f"{branch_name}/{response}: missing fixed effects {missing}")
        for row in rows:
            if isinstance(row, Mapping):
                try:
                    estimate = float(row.get("estimate"))
                except (TypeError, ValueError):
                    estimate = float("nan")
                if not np.isfinite(estimate):
                    issues.append(f"{branch_name}/{response}: non-finite estimate for {row.get('term', 'unknown')}")
                    break
        if bool(design.get("include_compartment")) and len(design.get("compartment_levels", [])) < 2:
            issues.append(f"{branch_name}/{response}: fewer than two compartment levels")
    if not isinstance(contrast_rows, list):
        issues.append(f"{branch_name}: contrast_rows is invalid")
    return issues


def _write_soma_roi_split_metrics(rows: Sequence[Mapping[str, Any]], output_root: Path) -> Dict[str, Any]:
    output_root = Path(output_root)
    if not rows:
        return {"status": "skipped", "reason": "no ROI-split membership rows", "figure_paths": [], "csv_path": None, "row_count": 0}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import defaultdict
    grouped = defaultdict(set)
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        group = str(row.get("split_group") or row.get("group") or "unassigned")
        cohort = str(row.get("cohort") or "all").strip().lower()
        if cohort not in {"all", "responsive", "nonresponsive"}:
            cohort = "all"
        branch = str(row.get("branch_name") or row.get("split_name") or "split")
        basis = str(row.get("basis_name") or "all")
        roi_type = str(row.get("roi_type") or "roi")
        compartment = str(row.get("compartment") or "all")
        subject = str(row.get("roi_key") or row.get("subject_id") or row.get("unit_id") or row.get("roi_id") or "")
        if subject:
            grouped[(branch, basis, roi_type, compartment, cohort, group)].add(subject)
    metrics = []
    totals = defaultdict(int)
    for key, subjects in sorted(grouped.items()):
        branch, basis, roi_type, compartment, cohort, group = key
        count = len(subjects)
        totals[(branch, basis, roi_type, compartment, cohort)] += count
        metrics.append({"branch_name": branch, "basis_name": basis, "roi_type": roi_type, "compartment": compartment, "cohort": cohort, "split_group": group, "n_rois": count})
    for row in metrics:
        total = totals[(row["branch_name"], row["basis_name"], row["roi_type"], row["compartment"], row["cohort"])]
        row["fraction"] = float(row["n_rois"] / total) if total else float("nan")
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "roi_split_metrics.csv"
    write_csv_rows(csv_path, metrics, sorted({key for row in metrics for key in row}))
    fig_path = output_root / "roi_split_metrics.svg"
    labels = [f"{r['branch_name']}:{r['split_group']}\n{r['cohort']}" for r in metrics]
    values = [r["n_rois"] for r in metrics]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.35), 5), constrained_layout=True)
    ax.bar(range(len(values)), values, color="#4c78a8")
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_ylabel("Unique ROI count")
    ax.set_title("Soma/bouton ROI split metrics")
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, fig_path, extra_formats=(), format="svg")
    plt.close(fig)
    return {"status": "written", "figure_paths": [str(fig_path)], "csv_path": str(csv_path), "row_count": len(metrics), "total_rois": int(sum(values))}


def _figure_inventory(root: Path) -> Dict[str, Any]:
    """Return a compact manifest-safe inventory of generated figure files."""
    root = Path(root)
    if not root.exists():
        return {"root": str(root), "file_count": 0, "bytes": 0, "families": {}}
    families: Dict[str, Dict[str, int]] = {}
    total_bytes = 0
    total_files = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".svg", ".png", ".pdf"}:
            continue
        relative = path.relative_to(root)
        family = relative.parts[0] if relative.parts else "root"
        size = int(path.stat().st_size)
        payload = families.setdefault(family, {"file_count": 0, "bytes": 0})
        payload["file_count"] += 1
        payload["bytes"] += size
        total_files += 1
        total_bytes += size
    return {
        "root": str(root),
        "file_count": total_files,
        "bytes": total_bytes,
        "families": families,
    }



def _ungrouped_state_plot_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Remove ROI-split annotations from pooled state plots."""
    split_keys = {
        "split_group",
        "split_group_display",
        "split_group_color",
        "split_group_rank",
        "split_name",
        "split_mode",
        "branch_name",
        "basis_name",
        "roi_type",
    }
    return [
        {key: value for key, value in dict(row).items() if key not in split_keys}
        for row in rows
        if isinstance(row, Mapping)
    ]


def _state_plot_rows_for_branch(
    leaf_roi_split: Mapping[str, Any] | None,
    fallback_rows: Sequence[Mapping[str, Any]],
    cohort_name: str,
    *,
    prefer_subject_rows: bool = True,
    require_split: bool = False,
) -> List[Dict[str, Any]]:
    """Return state rows with split membership attached for every cohort."""
    split_rows = [
        dict(row)
        for row in (leaf_roi_split or {}).get("subject_state_rows", [])
        if isinstance(row, Mapping)
    ]
    if require_split:
        require_split_groups(split_rows, branch=str((leaf_roi_split or {}).get("branch_name") or "split"), basis=str((leaf_roi_split or {}).get("basis_name") or "all"))
    if prefer_subject_rows and cohort_name == "all" and any(str(row.get("split_group") or "").strip() for row in split_rows):
        return split_rows
    rows = [dict(row) for row in fallback_rows if isinstance(row, Mapping)]
    membership_rows = (leaf_roi_split or {}).get("membership_rows", [])
    if not rows or not membership_rows:
        return rows
    context = {
        "roi_type": str((leaf_roi_split or {}).get("roi_type") or "").strip(),
        "branch_name": str((leaf_roi_split or {}).get("branch_name") or "").strip(),
        "basis_name": str((leaf_roi_split or {}).get("basis_name") or "").strip(),
        "split_name": str((leaf_roi_split or {}).get("split_name") or "").strip(),
        "split_mode": str((leaf_roi_split or {}).get("split_mode") or "").strip(),
    }
    scoped_rows = []
    for row in rows:
        payload = dict(row)
        for key, value in context.items():
            if value and not str(payload.get(key) or "").strip():
                payload[key] = value
        scoped_rows.append(payload)
    return annotate_rows_with_split_group(scoped_rows, membership_rows)


def _filter_poster_preset_rows(
    rows: Sequence[Mapping[str, Any]],
    preset_name: str,
    csv_name: str,
) -> List[Dict[str, Any]]:
    """Filter canonical all-state tables to one poster preset's state family."""
    preset_key = str(preset_name).strip().lower()
    if preset_key not in {"blank_state_comparisons", "movies_state_comparisons"}:
        return [dict(row) for row in rows if isinstance(row, Mapping)]
    suffix = "_blank" if preset_key == "blank_state_comparisons" else "_movies"

    filtered: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        state_keys = [
            canonical_state_label(row.get(key))
            for key in ("state", "state_a", "state_b", "state_label", "state_display")
            if row.get(key) is not None
        ]
        if csv_name == "state_activity_by_experiment.csv":
            keep = bool(state_keys) and state_keys[0].endswith(suffix)
        elif csv_name == "state_comparisons_movie.csv":
            keep = len(state_keys) >= 2 and all(key.endswith(suffix) for key in state_keys[:2])
        else:
            keep = True
        if keep:
            filtered.append(dict(row))
    return filtered

def run_comparison_preset_runs(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    preset_names = _preset_selection_names(config.get("comparison_preset_names"))
    repo_root = resolve_repo_root(Path(__file__))
    root = resolve_repo_path(config.get("comparison_output_root") or config.get("result_root") or DEFAULT_CONFIG["result_root"], repo_root)
    timer = RunTimer(
        "soma_bouton_pipeline",
        config_path=str(config.get("_config_path") or ""),
        output_root=str(root),
        mode="plots_only" if bool(config.get("plots_only")) else "full",
        preset_names=list(preset_names or []),
    )
    try:
        result = _run_comparison_preset_runs(config)
        payload = timer.finish(exit_status="completed")
        payload["scope"] = "preset_batch"
        payload["resolved_preset_names"] = list(config.get("_resolved_preset_names") or preset_names or [])
        write_timing_report(root / "batch_timing_report.json", payload)
        attach_timing_to_outputs(root, payload)
        return result
    except BaseException as exc:
        payload = timer.finish(exit_status="failed", error=exc)
        payload["scope"] = "preset_batch"
        payload["resolved_preset_names"] = list(config.get("_resolved_preset_names") or preset_names or [])
        write_timing_report(root / "batch_timing_report.json", payload)
        attach_timing_to_outputs(root, payload)
        raise


def _run_pipeline(config: Mapping[str, Any], *, cache_context: PipelineCacheContext | None = None) -> Dict[str, Any]:
    configured_repo_root = config.get("repo_root") or config.get("repo_base")
    repo_root = resolve_repo_path(configured_repo_root, resolve_repo_root(Path(__file__))) if configured_repo_root else resolve_repo_root(Path(__file__))
    pipeline_started = time.perf_counter()
    layout = resolve_result_layout(config, root_key="result_root", legacy_root_key="result_root", repo_root=repo_root)
    result_root = layout.analysis_root
    # ResultLayout keeps analysis and figures as siblings for normal runs.
    # Comparison batches pass a figure branch root explicitly because their
    # analysis root is nested below analysis/<preset>.
    branch_root_config = config.get("branch_first_output_root")
    if branch_root_config:
        branch_root_path = resolve_repo_path(branch_root_config, repo_root)
        if branch_root_path.name == "figures":
            canonical_figure_root = branch_root_path
        elif config.get("figure_output_dir"):
            configured_figure_root = resolve_repo_path(config["figure_output_dir"], repo_root)
            figure_parts = configured_figure_root.parts
            try:
                figures_index = figure_parts.index("figures")
            except ValueError:
                canonical_figure_root = configured_figure_root.parent
            else:
                canonical_figure_root = Path(*figure_parts[: figures_index + 1])
        else:
            canonical_figure_root = branch_root_path.parent
    else:
        canonical_figure_root = layout.run_root / "figures"
    runtime_diagnostics_start = snapshot_runtime_diagnostics(result_root)
    preset_name = str(config.get("comparison_preset_name") or "default")
    if config.get("branch_first_figures"):
        # Comparison presets use the explicit canonical pooled figure leaf.
        figure_root = _comparison_figure_root(config, repo_root, result_root)
    else:
        figure_root = resolve_repo_path(config["figure_output_dir"], repo_root) if config.get("figure_output_dir") else layout.figure_root
    generate_shared_general_outputs = bool(config.get("generate_shared_general_outputs", False))
    generate_shared_general_figures = bool(config.get("generate_shared_general_figures", False))
    figure_root = _validate_figure_root(figure_root, canonical_figure_root, label="figure_root")
    general_output_root = resolve_repo_path(config.get("general_output_root"), repo_root) if config.get("general_output_root") else None
    general_figure_root = resolve_repo_path(config.get("general_figure_root"), repo_root) if config.get("general_figure_root") else (canonical_figure_root / "general" if generate_shared_general_figures else None)
    if general_figure_root is not None:
        general_figure_root = _validate_figure_root(general_figure_root, canonical_figure_root, label="general_figure_root")
    shared_general_root = general_figure_root if generate_shared_general_figures else None
    general_csv_root = (general_output_root / "csv") if general_output_root is not None else (result_root / "csv")
    write_general_tables = general_output_root is None or generate_shared_general_outputs
    if general_output_root is not None and write_general_tables:
        ensure_dir(general_csv_root)
    _stage("run preset", f"{preset_name} -> {result_root}")
    ensure_dir(result_root)
    ensure_dir(result_root / "csv")
    ensure_dir(figure_root)
    ensure_dir(result_root / "cache")
    ensure_dir(result_root / "summary")

    expids_by_mode = {
        "movie": list(config.get("movie_expids", [])),
        "sleep": list(config.get("sleep_expids", [])),
    }
    state_modes = [mode for mode in ("movie", "sleep") if expids_by_mode.get(mode)]
    if config.get("state_mode") in {"movie", "sleep"}:
        state_modes = [str(config["state_mode"])]
    _stage("input selection", f"modes={','.join(state_modes) if state_modes else 'none'}")

    event_detection_method = set_active_event_detection_method(config.get("event_detection_method"))
    set_active_combined_event_window_frames(config.get("combined_event_window_frames", 2))
    visual_response_metric = set_active_visual_response_metric(config.get("visual_response_metric"))
    visual_response_cohort = str(config.get("visual_response_cohort") or DEFAULT_VISUAL_RESPONSE_COHORT)
    _stage(
        "config knobs",
        f"event_detection_method={event_detection_method}, visual_response_metric={visual_response_metric}, visual_response_cohort={visual_response_cohort}, pairwise_null_model={str(config.get('pairwise_correlation_null_model', config.get('null_model', 'mask_aware'))).strip().lower()}",
    )

    shuffle_n = int(config.get("shuffle_n", 100))
    correlation_shuffle_n = int(config.get("correlation_shuffle_n", 100))
    correlation_method = str(config.get("correlation_method", "pearson"))
    correlation_inference = str(config.get("correlation_inference", "circular_shift"))
    pairwise_correlation_shuffle_n = int(config.get("pairwise_correlation_shuffle_n", correlation_shuffle_n))
    pairwise_correlation_inference = str(config.get("pairwise_correlation_inference", correlation_inference))
    pairwise_correlation_batch_size = max(1, int(config.get("pairwise_correlation_batch_size", 64)))
    pairwise_correlation_shift_block_size = max(1, int(config.get("pairwise_correlation_shift_block_size", 8)))
    configured_correlation_types = config.get("correlation_types")
    correlation_types = set(configured_correlation_types or ("population_average", "soma_bouton", "soma_pairwise", "bouton_pairwise"))
    correlation_family_enabled = _analysis_family_enabled(config, "correlation")
    lag_family_enabled = _analysis_family_enabled(config, "lag")
    activity_probability_family_enabled = _analysis_family_enabled(config, "activity_probability")
    day_normalized_family_enabled = _analysis_family_enabled(config, "day_normalized")
    mixed_model_family_enabled = _analysis_family_enabled(config, "mixed_model")
    transition_family_enabled = _analysis_family_enabled(config, "transitions")
    visual_family_enabled = _analysis_family_enabled(config, "visual_response") or bool(
        config.get("poster_ready_only") and config.get("generate_poster_ready_figures", True)
    )
    coincidence_family_enabled = _analysis_family_enabled(config, "coincidence")
    if not correlation_family_enabled:
        correlation_types.clear()
    correlation_shuffle_seed = int(config.get("correlation_shuffle_seed", 12345))
    correlation_min_shift_frames = int(config.get("correlation_min_shift_frames", 1))
    analysis_run_cache_file = _analysis_run_cache_path(config, repo_root, result_root)
    analysis_results_cache_file = _analysis_results_cache_path(config, repo_root, result_root)
    analysis_tables_cache_file = _analysis_tables_cache_path(config, repo_root, result_root)
    source_cache_file = _source_cache_path(config, repo_root, result_root)
    if config.get("figures_only"):
        required = [source_cache_file, analysis_tables_cache_file, _analysis_results_cache_path(config, repo_root, result_root)]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise SystemExit("figures_only requires new-layout analysis artifacts; missing: " + ", ".join(missing))
    shared_shuffle_cache_file = _shared_shuffle_cache_path(source_cache_file, str(config.get("pairwise_correlation_null_model", config.get("null_model", "mask_aware"))))
    pairwise_null_model = str(config.get("pairwise_correlation_null_model", config.get("null_model", "mask_aware"))).strip().lower()
    skip_shuffle_dataset = bool(config.get("skip_shuffle_dataset", False))
    requires_shuffle_dataset = correlation_family_enabled and not skip_shuffle_dataset and pairwise_null_model == "full_trace"
    configured_shuffle_dataset = config.get("shuffle_dataset_path") if requires_shuffle_dataset else None
    shuffle_dataset_file = (resolve_repo_path(configured_shuffle_dataset, repo_root) if configured_shuffle_dataset else _shuffle_dataset_path(source_cache_file)) if requires_shuffle_dataset else None
    expected_shuffle_sha256 = str(config.get("shuffle_dataset_sha256") or "") if requires_shuffle_dataset else ""
    shared_shuffle_metadata = {
        "methodology_version": METHODOLOGY_VERSION,
        "source_cache_path": str(source_cache_file),
        "null_model": str(config.get("pairwise_correlation_null_model", config.get("null_model", "mask_aware"))),
        "movie_expids": list(expids_by_mode.get("movie", [])),
        "sleep_expids": list(expids_by_mode.get("sleep", [])),
        "soma_channel": int(config.get("soma_channel", 1)),
        "bouton_channel": int(config.get("bouton_channel", 0)),
        "shuffle_n": int(shuffle_n),
        "state_modes": list(state_modes),
        "union_state_labels_by_mode": dict(config.get("union_state_labels_by_mode") or {}),
        "correlation_method": str(config.get("correlation_method", "pearson")),
        "correlation_inference": str(config.get("correlation_inference", "circular_shift")),
        "correlation_shuffle_n": int(config.get("correlation_shuffle_n", 100)),
        "correlation_shuffle_seed": int(config.get("correlation_shuffle_seed", 12345)),
        "pairwise_correlation_inference": pairwise_correlation_inference,
        "pairwise_correlation_null_model": str(config.get("pairwise_correlation_null_model", config.get("null_model", "mask_aware"))),
        "pairwise_correlation_shuffle_n": pairwise_correlation_shuffle_n,
        "pairwise_correlation_batch_size": pairwise_correlation_batch_size,
        "pairwise_correlation_shift_block_size": pairwise_correlation_shift_block_size,
        "shuffle_dataset_schema_version": 1,
        "shuffle_dataset_path": str(shuffle_dataset_file) if shuffle_dataset_file is not None else "",
    }
    cache_timings: Dict[str, float] = {}
    cache_started = time.perf_counter()
    if skip_shuffle_dataset or not correlation_family_enabled:
        shared_shuffle_cache = {}
        shared_shuffle_cache_rebuilt = False
        shared_shuffle_cache_status = "disabled"
        cache_timings["shared_shuffle"] = 0.0
        reason = "explicit_config" if skip_shuffle_dataset else "correlation_family_disabled"
        print(f"SHUFFLE DATASET: consumer disabled | reason={reason}", file=sys.stderr)
    else:
        shared_shuffle_cache, shared_shuffle_cache_rebuilt, shared_shuffle_cache_status = load_or_build_soma_shuffle_incremental(_load_or_build_shared_permutation_cache,
            shared_shuffle_cache_file,
            metadata=shared_shuffle_metadata,
            rebuild=bool(config.get("shared_shuffle_cache_rebuild")),
            metadata_hash=analysis_cache_meta_hash,
        )
    cache_timings["shared_shuffle"] = time.perf_counter() - cache_started
    if requires_shuffle_dataset:
        if not shuffle_dataset_file.exists() and not configured_shuffle_dataset:
            print("SHUFFLE DATASET: fallback build | reason=missing | scope=direct_run", file=sys.stderr)
            single_run_info = _build_soma_shuffle_dataset(config, repo_root, result_root, expids_by_mode, 1)
            shuffle_dataset_file = Path(str(single_run_info["path"]))
        if not shuffle_dataset_file.exists():
            raise FileNotFoundError(
                f"SHUFFLE DATASET: validation failure | reason=missing | action=reject | path={shuffle_dataset_file}"
            )
    else:
        print("SHUFFLE DATASET: consumer disabled | null_model=mask_aware", file=sys.stderr)
    if expected_shuffle_sha256:
        import hashlib
        digest = hashlib.sha256()
        with shuffle_dataset_file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_shuffle_sha256 = digest.hexdigest()
        if actual_shuffle_sha256 != expected_shuffle_sha256:
            raise ValueError(
                f"SHUFFLE DATASET: validation failure | reason=hash_mismatch | action=reject | path={shuffle_dataset_file}"
            )
        print(
            f"SHUFFLE DATASET: preset reuse | preset={preset_name} | path={shuffle_dataset_file} | sha256={actual_shuffle_sha256} | status=reused",
            file=sys.stderr,
        )
    shared_shuffle_cache["null_model"] = pairwise_null_model
    if config.get("mask_aware_shuffle_dataset_path"):
        shared_shuffle_cache["mask_aware_shuffle_dataset_path"] = str(resolve_repo_path(config["mask_aware_shuffle_dataset_path"], repo_root))
    if requires_shuffle_dataset:
        shared_shuffle_cache["shuffle_dataset_path"] = str(shuffle_dataset_file)
    else:
        shared_shuffle_cache.pop("shuffle_dataset_path", None)
    # The HDF5 artifact owns its provenance. Per-preset state/cohort metadata
    # must not invalidate the pipeline-wide dataset.
    shared_shuffle_cache["shuffle_dataset_metadata"] = {}
    shared_shuffle_cache["source_cache_available"] = bool(source_cache_file.exists())
    if not source_cache_file.exists():
        shared_shuffle_cache["source_cache_status"] = "missing_external_source_cache"
    experiment_rows: List[Dict[str, Any]] = []
    activity_rows: List[Dict[str, Any]] = []
    correlation_rows: List[Dict[str, Any]] = []
    population_average_rows: List[Dict[str, Any]] = []
    soma_pairwise_rows: List[Dict[str, Any]] = []
    bouton_pairwise_rows: List[Dict[str, Any]] = []
    lag_rows: List[Dict[str, Any]] = []
    visual_response_rows: List[Dict[str, Any]] = []
    coincidence_rows: List[Dict[str, Any]] = []
    transition_contexts: List[ExperimentContext] = []
    transition_results: Dict[str, Any] = {"event_rows": [], "summary_rows": [], "figure_paths": [], "alerts": []}
    coincidence_example_figures: List[str] = []
    dff_heatmap_files: List[str] = []
    scope_reuse_summary: Dict[str, Any] = {}
    selected_states_by_mode: Dict[str, List[str]] = {mode: list(resolve_analysis_state_selections(config, mode)) for mode in state_modes}
    selected_states_by_mode_payload = {mode: list(states) for mode, states in selected_states_by_mode.items()}
    day_groups = build_day_groups(expids_by_mode)
    coincidence_example_top_n = int(config.get("coincidence_example_top_n", DEFAULT_CONFIG["coincidence_example_top_n"]))
    coincidence_example_max_total = int(config.get("coincidence_example_max_total", DEFAULT_CONFIG["coincidence_example_max_total"]))
    source_cache_payload: Dict[str, Any] = {}
    if cache_context is not None:
        source_cache_payload = dict(cache_context.source_cache)
    elif source_cache_file.exists():
        try:
            loaded_source_cache = load_npz_cache(source_cache_file)
            if isinstance(loaded_source_cache, dict):
                source_cache_payload = loaded_source_cache
        except Exception:
            source_cache_payload = {}
    run_source_signature = source_cache_signature(source_cache_payload) if source_cache_payload else analysis_cache_meta_hash({
        "movie_expids": list(expids_by_mode.get("movie", [])),
        "sleep_expids": list(expids_by_mode.get("sleep", [])),
        "soma_channel": int(config.get("soma_channel", 1)),
        "bouton_channel": int(config.get("bouton_channel", 0)),
    })
    analysis_results_meta = _soma_analysis_results_meta(
        config,
        selected_states_by_mode,
        state_modes,
        visual_response_cohort,
        event_detection_method,
        visual_response_metric,
        coincidence_example_top_n,
        source_signature=run_source_signature,
    )
    family_source_signature = analysis_cache_meta_hash({
        "source_cache_signature": run_source_signature,
        "movie_expids": list(expids_by_mode.get("movie", [])),
        "sleep_expids": list(expids_by_mode.get("sleep", [])),
        "soma_channel": int(config.get("soma_channel", 1)),
        "bouton_channel": int(config.get("bouton_channel", 0)),
    })
    visual_family_cache_file = family_results_cache_path(analysis_results_cache_file, "visual_response")
    visual_family_meta = dict(analysis_results_meta)
    visual_family_meta["source_signature"] = family_source_signature
    visual_family_meta["family_result_stage"] = "visual_response"
    pairwise_family_cache_file = family_results_cache_path(analysis_results_cache_file, "pairwise_correlation")
    pairwise_family_meta = {
        "analysis_name": str(config.get("analysis_name") or "soma_bouton_pipeline"),
        "comparison_preset_name": str(config.get("comparison_preset_name") or "default"),
        "state_modes": list(state_modes),
        "selected_states_by_mode": {mode: list(states) for mode, states in selected_states_by_mode.items()},
        "soma_channel": int(config.get("soma_channel", 1)),
        "bouton_channel": int(config.get("bouton_channel", 0)),
        "pairwise_correlation_schema_version": 3,
        "family_result_stage": "pairwise_correlation",
        "source_signature": family_source_signature,
        "analysis_family_settings": dict(config.get("analysis_family_settings") or {}),
        "correlation_types": sorted(correlation_types),
        "correlation_family_enabled": correlation_family_enabled,
        "lag_family_enabled": lag_family_enabled,
    }
    lag_family_cache_file = family_results_cache_path(analysis_results_cache_file, "lag")
    lag_family_meta = {
        "analysis_name": str(config.get("analysis_name") or "soma_bouton_pipeline"),
        "comparison_preset_name": str(config.get("comparison_preset_name") or "default"),
        "state_modes": list(state_modes),
        "selected_states_by_mode": {mode: list(states) for mode, states in selected_states_by_mode.items()},
        "soma_channel": int(config.get("soma_channel", 1)),
        "bouton_channel": int(config.get("bouton_channel", 0)),
        "lag_window_s": float(config.get("lag_window_s", 2.0)),
        "lag_step_s": float(config.get("lag_step_s", 0.1)),
        "family_result_stage": "lag",
        "source_signature": family_source_signature,
        "analysis_family_settings": dict(config.get("analysis_family_settings") or {}),
    }
    coincidence_family_cache_file = family_results_cache_path(analysis_results_cache_file, "coincidence")
    coincidence_family_meta = {
        "analysis_name": str(config.get("analysis_name") or "soma_bouton_pipeline"),
        "comparison_preset_name": str(config.get("comparison_preset_name") or "default"),
        "state_modes": list(state_modes),
        "selected_states_by_mode": {mode: list(states) for mode, states in selected_states_by_mode.items()},
        "soma_channel": int(config.get("soma_channel", 1)),
        "bouton_channel": int(config.get("bouton_channel", 0)),
        "event_detection_method": str(event_detection_method),
        "coincidence_family_schema_version": 1,
        "family_result_stage": "coincidence",
        "source_signature": family_source_signature,
        "analysis_family_settings": dict(config.get("analysis_family_settings") or {}),
    }
    pairwise_family_cache: Dict[str, Any] | None = None
    pairwise_family_rows: Dict[str, List[Dict[str, Any]]] | None = None
    pairwise_family_cache_status = "not_checked"
    analysis_results_cache_status = "not_checked"
    analysis_tables_cache_status = "not_checked"
    if not bool(config.get("rebuild")):
        cache_started = time.perf_counter()
        pairwise_family_cache, pairwise_family_status = load_family_results_cache(
            pairwise_family_cache_file,
            expected_meta=pairwise_family_meta,
            rebuild=bool(config.get("analysis_results_rebuild")),
        )
        pairwise_family_cache_status = pairwise_family_status
        cache_timings["pairwise_family"] = time.perf_counter() - cache_started
        if pairwise_family_status == "ok" and isinstance(pairwise_family_cache, dict):
            pairwise_family_rows = dict(pairwise_family_cache.get("analysis_results", {}))
            correlation_rows = list(pairwise_family_rows.get("correlation_rows", []))
            population_average_rows = list(pairwise_family_rows.get("population_average_rows", []))
            soma_pairwise_rows = list(pairwise_family_rows.get("soma_pairwise_rows", []))
            bouton_pairwise_rows = list(pairwise_family_rows.get("bouton_pairwise_rows", []))
    if not bool(config.get("rebuild")):
        cache_started = time.perf_counter()
        cached_results, cached_status = load_analysis_results_cache(
            analysis_results_cache_file,
            expected_meta=analysis_results_meta,
            rebuild=bool(config.get("analysis_results_rebuild")),
        )
        analysis_results_cache_status = cached_status
        cache_timings["analysis_results"] = time.perf_counter() - cache_started
        if cached_status == "ok" and isinstance(cached_results, dict):
            manifest = dict(cached_results.get("analysis_results", {}))
            manifest.setdefault("cache_summary", {})
            manifest["cache_summary"].update(
                {
                    "analysis_run_cache_path": str(analysis_run_cache_file),
                    "analysis_results_cache_path": str(analysis_results_cache_file),
                    "analysis_results_cache_reused": True,
                    "analysis_tables_cache_path": str(analysis_tables_cache_file),
                    "analysis_tables_cache_reused": True,
                    "source_cache_path": str(source_cache_file),
                }
            )
            manifest.setdefault("run_parameters", {})
            manifest["run_parameters"].update(
                {
                    "analysis_run_cache_path": str(analysis_run_cache_file),
                    "analysis_results_cache_path": str(analysis_results_cache_file),
                    "analysis_tables_cache_path": str(analysis_tables_cache_file),
                    "cache_path": str(source_cache_file),
                    "analysis_results_cache_reused": True,
                }
            )
            _stage("cache load", f"reused analysis-results cache at {analysis_results_cache_file}")
            if bool(config.get("plots_only")):
                table_cache = load_npz_cache(analysis_tables_cache_file) if analysis_tables_cache_file.exists() else {}
                table_rows = table_cache.get("analysis_tables", {}) if isinstance(table_cache, dict) else {}
                if isinstance(table_rows, dict):
                    experiment_rows = list(table_rows.get("experiment_rows", []))
                    activity_rows = list(table_rows.get("activity_rows", []))
                    day_normalized_result = dict(table_rows.get("day_normalized", {}))
                    correlation_rows = list(table_rows.get("correlation_rows", []))
                    population_average_rows = list(table_rows.get("population_average_rows", []))
                    soma_pairwise_rows = list(table_rows.get("soma_pairwise_rows", []))
                    bouton_pairwise_rows = list(table_rows.get("bouton_pairwise_rows", []))
                    lag_rows = list(table_rows.get("lag_rows", []))
                    visual_response_rows = list(table_rows.get("visual_response_rows", []))
                    coincidence_rows = list(table_rows.get("coincidence_rows", []))
                    cached_transition_events = list(table_rows.get("state_transition_event_rows", []))
                    cached_transition_trace_segments = list(table_rows.get("state_transition_trace_segments", []))
                    transition_results = {"event_rows": cached_transition_events, "trace_segments": cached_transition_trace_segments, "pooled_summary_rows": paired_transition_summaries(cached_transition_events), "summary_rows": paired_transition_summaries(aggregate_transition_rows_expday(cached_transition_events)), "figure_paths": [], "alerts": []}
                    if not cached_transition_events:
                        transition_results["alerts"].append("No valid within-experiment state transitions were found in the cached analysis tables.")
                    elif not cached_transition_trace_segments:
                        transition_results["alerts"].append("Cached transition rows contain no aligned trace segments; rerun the analysis pass before regenerating trace figures.")
                    if cached_transition_events:
                        transition_figure_root = (general_figure_root if general_figure_root is not None and generate_shared_general_figures else figure_root)
                        transition_results["figure_paths"] = plot_transition_summaries(
                            cached_transition_events,
                            Path(transition_figure_root),
                            pipeline_name="soma_bouton",
                            trace_segments=cached_transition_trace_segments,
                        )
                    selected_states_by_mode = dict(table_rows.get("selected_states_by_mode", selected_states_by_mode))
                    state_modes = list(table_rows.get("state_modes", state_modes))
            if bool(config.get("poster_ready_only")):
                config = dict(config)
                config["plots_only"] = True
            def _load_pairwise_family_rows_from_csv(root: Path) -> Dict[str, List[Dict[str, Any]]] | None:
                csv_root = root / "csv"
                sources = {
                    "correlation_rows": csv_root / "bouton_soma_correlation_by_roi.csv",
                    "population_average_rows": csv_root / "population_average_correlation_by_experiment.csv",
                    "soma_pairwise_rows": csv_root / "soma_pairwise_correlation_by_roi.csv",
                    "bouton_pairwise_rows": csv_root / "bouton_pairwise_correlation_by_roi.csv",
                }
                loaded: Dict[str, List[Dict[str, Any]]] = {}
                found_any = False
                for key, csv_path in sources.items():
                    if csv_path.exists():
                        loaded[key] = read_csv_rows(csv_path)
                        found_any = True
                    else:
                        loaded[key] = []
                return loaded if found_any else None

            if not bool(config.get("plots_only")) and pairwise_family_rows is None:
                pairwise_family_rows = _load_pairwise_family_rows_from_csv(result_root)
                if pairwise_family_rows is not None:
                    correlation_rows = list(pairwise_family_rows.get("correlation_rows", []))
                    population_average_rows = list(pairwise_family_rows.get("population_average_rows", []))
                    soma_pairwise_rows = list(pairwise_family_rows.get("soma_pairwise_rows", []))
                    bouton_pairwise_rows = list(pairwise_family_rows.get("bouton_pairwise_rows", []))
                    save_family_results_cache(
                        analysis_results_cache_file,
                        "pairwise_correlation",
                        pairwise_family_rows,
                        base_meta=pairwise_family_meta,
                    )
            if not bool(config.get("plots_only")) and pairwise_family_rows is not None:
                return manifest

    union_cache_path = resolve_repo_path(config.get("shared_union_rows_cache_path"), repo_root) if config.get("shared_union_rows_cache_path") else None
    union_cache_enabled = union_cache_path is not None and bool(config.get("union_state_labels_by_mode"))
    union_states_by_mode = {
        str(mode): list(states)
        for mode, states in (config.get("union_state_labels_by_mode") or {}).items()
    }
    union_rows_meta_payload = union_rows_meta(
        source_signature=analysis_cache_meta_hash({
            "movie_expids": list(expids_by_mode.get("movie", [])),
            "sleep_expids": list(expids_by_mode.get("sleep", [])),
            "state_mask_schema_version": SOMA_STATE_MASK_SCHEMA_VERSION,
            "soma_channel": int(config.get("soma_channel", 1)),
            "bouton_channel": int(config.get("bouton_channel", 0)),
        }),
        union_states_by_mode=union_states_by_mode,
        parameters={
            "soma_channel": int(config.get("soma_channel", 1)),
            "bouton_channel": int(config.get("bouton_channel", 0)),
            "event_detection_method": event_detection_method,
            "visual_response_metric": visual_response_metric,
            "lag_window_s": float(config.get("lag_window_s", 2.0)),
            "lag_step_s": float(config.get("lag_step_s", 0.1)),
        },
    )
    union_rows_payload = None
    union_rows_cache_status = "disabled"
    union_rows_cache_elapsed_s = 0.0
    if union_cache_enabled and not bool(config.get("union_rows_cache_builder")):
        union_rows_payload, union_rows_cache_status, union_rows_cache_elapsed_s = load_union_rows_cache(
            union_cache_path,
            expected_meta=union_rows_meta_payload,
        )
        if isinstance(union_rows_payload, dict):
            activity_rows = list(union_rows_payload.get("activity_rows", []))
            correlation_rows = list(union_rows_payload.get("correlation_rows", []))
            soma_pairwise_rows = list(union_rows_payload.get("soma_pairwise_rows", []))
            bouton_pairwise_rows = list(union_rows_payload.get("bouton_pairwise_rows", []))
            lag_rows = list(union_rows_payload.get("lag_rows", []))
            coincidence_rows = list(union_rows_payload.get("coincidence_rows", []))
            visual_response_rows = list(union_rows_payload.get("visual_response_rows", []))
            transition_results = dict(union_rows_payload.get("transition_results", transition_results))
            cached_transition_events = list(transition_results.get("event_rows", []))
            if cached_transition_events:
                transition_results["pooled_summary_rows"] = paired_transition_summaries(cached_transition_events)
                transition_results["summary_rows"] = paired_transition_summaries(aggregate_transition_rows_expday(cached_transition_events))
    checkpoint_interval = max(1, int(config.get("cache_checkpoint_interval", 1) or 1))
    for mode in state_modes:
        selected_states = list(selected_states_by_mode.get(mode, []))
        row_states = list(union_states_by_mode.get(mode, selected_states)) if union_cache_enabled else selected_states
        _stage("state selection", f"{mode}: {', '.join(selected_states) if selected_states else 'none'}")
        mode_expids = list(expids_by_mode.get(mode, []))
        for exp_idx, expid in enumerate(mode_expids, start=1):
            step_progress(exp_idx, len(mode_expids), label=f"{mode} | {expid}")
            # Figure-only runs consume the validated analysis-results cache;
            # constructing raw experiment contexts here can unnecessarily
            # deserialize incompatible legacy source pickles.
            if config.get("plots_only"):
                continue
            step_message(f"START experiment context: {mode} | {expid}")
            ctx = build_experiment_context(
                expid=expid,
                mode=mode,
                soma_channel=int(config["soma_channel"]),
                bouton_channel=int(config["bouton_channel"]),
                repo_root=repo_root,
            )
            experiment_rows.append(experiment_summary_row(ctx))
            transition_contexts.append(ctx)
            if config.get("plots_only") or isinstance(union_rows_payload, dict):
                step_message(f"DONE experiment context: {mode} | {expid}")
                continue
            step_message(f"PROCESS activity/events: {mode} | {expid}")
            state_masks = state_masks_for_context(ctx, row_states)
            with step_scope("activity/event extraction", task="activity", metadata={"mode": mode, "expid": expid}):
                activity_rows.extend(
                    activity_rows_for_context(
                        ctx, row_states, state_masks=state_masks,
                        active_roi_filter=config.get("active_roi_filter"),
                        event_detection_method=event_detection_method,
                    )
                )
                coincidence_rows.extend(
                    _build_coincidence_rows_for_context(
                        ctx,
                        row_states,
                        state_masks,
                        event_detection_method=event_detection_method,
                    )
                )
            if mode == "movie":
                step_message(f"PROCESS visual response: {mode} | {expid}")
                with step_scope("visual-response analysis", task="visual_response", metadata={"mode": mode, "expid": expid}):
                    visual_response_rows.extend(
                        _visual_response_entity_rows(
                            ctx,
                            compartment="soma",
                            channel=int(config["soma_channel"]),
                            response_metric=visual_response_metric,
                            event_detection_method=event_detection_method,
                            locomotion_threshold=float(config.get("locomotion_threshold", 0.0)) if config.get("locomotion_threshold") is not None else None,
                        )
                    )
                    visual_response_rows.extend(
                        _visual_response_entity_rows(
                            ctx,
                            compartment="bouton",
                            channel=int(config["bouton_channel"]),
                            response_metric=visual_response_metric,
                            event_detection_method=event_detection_method,
                            locomotion_threshold=float(config.get("locomotion_threshold", 0.0)) if config.get("locomotion_threshold") is not None else None,
                        )
                    )
            step_message(f"DONE experiment: {mode} | {expid}")
            if isinstance(shared_shuffle_cache, dict):
                checkpoint_key = f"{mode}|{expid}"
                checkpoints = shared_shuffle_cache.setdefault("experiment_checkpoints", {})
                checkpoints[checkpoint_key] = {
                    "mode": str(mode),
                    "expid": str(expid),
                    "experiment_index": int(exp_idx),
                    "completed_at": datetime.now().isoformat(timespec="seconds"),
                    "activity_rows": int(len(activity_rows)),
                    "correlation_rows": int(len(correlation_rows)),
                    "soma_pairwise_rows": int(len(soma_pairwise_rows)),
                    "bouton_pairwise_rows": int(len(bouton_pairwise_rows)),
                    "coincidence_rows": int(len(coincidence_rows)),
                    "lag_rows": int(len(lag_rows)),
                    "visual_response_rows": int(len(visual_response_rows)),
                    "schedule_cache_entries": int(len(shared_shuffle_cache.get("entries", {}))),
                    "exact_null_cache_entries": int(len(shared_shuffle_cache.get("null_results", {}))),
                    "pairwise_diagnostics": dict(shared_shuffle_cache.get("pairwise_diagnostics", {})),
                    "null_batch_diagnostics": dict(shared_shuffle_cache.get("null_batch_diagnostics", {})),
                }
            if (
                shared_shuffle_cache_file is not None
                and isinstance(shared_shuffle_cache, dict)
                and exp_idx % checkpoint_interval == 0
            ):
                with step_scope(
                    "shared null cache checkpoint",
                    task="cache",
                    metadata={"mode": mode, "expid": expid, "experiment_index": exp_idx},
                ):
                    save_npz_cache(shared_shuffle_cache_file, shared_shuffle_cache)
            checkpoint_dir = ensure_dir(result_root / "checkpoints")
            checkpoint_payload = {
                "status": "incomplete",
                "mode": str(mode),
                "expid": str(expid),
                "experiment_index": int(exp_idx),
                "completed_at": datetime.now().isoformat(timespec="seconds"),
                "counts": {
                    "experiments": len(experiment_rows),
                    "activity_rows": len(activity_rows),
                    "correlation_rows": len(correlation_rows),
                    "soma_pairwise_rows": len(soma_pairwise_rows),
                    "bouton_pairwise_rows": len(bouton_pairwise_rows),
                },
                "shuffle_dataset_path": str(shuffle_dataset_file) if shuffle_dataset_file is not None else "",
            "shuffle_dataset_sha256": str(config.get("shuffle_dataset_sha256") or ""),
            "shuffle_dataset_replicates": int(config.get("shuffle_dataset_replicates", pairwise_correlation_shuffle_n)),
            "shuffle_dataset_seed": int(correlation_shuffle_seed),
            "shuffle_dataset_source_signature": str(config.get("shuffle_dataset_source_signature") or ""),
                "source_cache_available": bool(source_cache_file.exists()),
            }
            checkpoint_path = checkpoint_dir / f"{safe_filename_component(str(mode))}_{safe_filename_component(str(expid))}.json"
            checkpoint_path.write_text(json.dumps(checkpoint_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (checkpoint_dir / "partial_manifest.json").write_text(json.dumps({"status": "incomplete", "latest_checkpoint": str(checkpoint_path), "output_root": str(result_root)}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _stage(
            "mode complete",
            f"{mode}: experiments={len(expids_by_mode.get(mode, []))}, activity_rows={len(activity_rows)}, correlation_rows={len(correlation_rows)}, soma_pairwise_rows={len(soma_pairwise_rows)}, bouton_pairwise_rows={len(bouton_pairwise_rows)}, coincidence_rows={len(coincidence_rows)}, lag_rows={len(lag_rows)}, visual_response_rows={len(visual_response_rows)}",
        )

    if not lag_family_enabled:
        step_message("ANALYSIS FAMILY lag: skipped")
    else:
        step_message("ANALYSIS FAMILY lag: enabled")
        lag_scope_signatures = _family_scope_signatures(activity_rows)
        lag_family_meta["scope_signatures"] = lag_scope_signatures
        lag_cached, lag_cache_status = load_family_results_cache(
            lag_family_cache_file,
            expected_meta=lag_family_meta,
            rebuild=bool(config.get("rebuild") or config.get("analysis_results_rebuild")),
        )
        if isinstance(lag_cached, dict) and isinstance(lag_cached.get("analysis_results"), dict):
            lag_rows = list(lag_cached["analysis_results"].get("lag_rows", []))
        else:
            reusable_lag = load_reusable_family_scope_rows(
                analysis_results_cache_file,
                "lag",
                lag_scope_signatures,
                table_name="lag_rows",
                rebuild=bool(config.get("rebuild") or config.get("analysis_results_rebuild")),
                expected_family_meta=lag_family_meta,
            )
            lag_rows = [row for rows in reusable_lag.values() for row in rows]
            changed_scopes = set(lag_scope_signatures).difference(reusable_lag)
            scope_reuse_summary["lag"] = family_scope_reuse_report("lag", lag_scope_signatures, reusable_lag)
            for ctx in transition_contexts:
                scope = f"{ctx.expid}|{getattr(ctx, 'day_id', None) or getattr(ctx, 'date', None) or ctx.expid}"
                if lag_scope_signatures and scope not in changed_scopes:
                    continue
                row_states = list(union_states_by_mode.get(ctx.mode, selected_states_by_mode.get(ctx.mode, []))) if union_cache_enabled else list(selected_states_by_mode.get(ctx.mode, []))
                with step_scope("lag scans", task="lag", metadata={"mode": ctx.mode, "expid": ctx.expid, "family": "lag"}):
                    lag_rows.extend(lag_scan_rows(ctx, row_states, lag_window_s=float(config.get("lag_window_s", 2.0)), lag_step_s=float(config.get("lag_step_s", 0.1)), state_masks=state_masks_for_context(ctx, row_states)))
            save_family_results_cache(
                analysis_results_cache_file,
                "lag",
                {"lag_rows": lag_rows},
                base_meta=lag_family_meta,
            )

    movie_activity_count = sum(1 for row in activity_rows if str(row.get("mode") or "") == "movie")
    if expids_by_mode.get("movie") and movie_activity_count == 0:
        logger.error(
            "Movie state selection produced zero movie activity rows for %s; selected states=%s",
            ", ".join(str(expid) for expid in expids_by_mode["movie"]),
            selected_states_by_mode.get("movie", []),
        )

    union_rows_for_shared_output = None
    if union_cache_enabled:
        union_rows_for_shared_output = {
            "activity_rows": list(activity_rows),
            "correlation_rows": list(correlation_rows),
            "population_average_rows": list(population_average_rows),
            "soma_pairwise_rows": list(soma_pairwise_rows),
            "bouton_pairwise_rows": list(bouton_pairwise_rows),
            "lag_rows": list(lag_rows),
            "coincidence_rows": list(coincidence_rows),
            "visual_response_rows": list(visual_response_rows),
        }
        if bool(config.get("union_rows_cache_builder")) and union_cache_path is not None:
            with step_scope("shared union-row cache write", task="cache"):
                union_rows_cache_elapsed_s = save_union_rows_cache(
                    union_cache_path,
                    union_rows_for_shared_output,
                    meta=union_rows_meta_payload,
                )
            union_rows_cache_status = "built"
        selected_state_rows = {
            family: filter_rows_by_states(rows, selected_states_by_mode)
            for family, rows in union_rows_for_shared_output.items()
        }
        activity_rows = selected_state_rows["activity_rows"]
        correlation_rows = selected_state_rows["correlation_rows"]
        population_average_rows = selected_state_rows["population_average_rows"]
        soma_pairwise_rows = selected_state_rows["soma_pairwise_rows"]
        bouton_pairwise_rows = selected_state_rows["bouton_pairwise_rows"]
        lag_rows = selected_state_rows["lag_rows"]
        coincidence_rows = selected_state_rows["coincidence_rows"]
        visual_response_rows = selected_state_rows["visual_response_rows"]
        if not correlation_family_enabled:
            correlation_rows = []
            population_average_rows = []
            soma_pairwise_rows = []
            bouton_pairwise_rows = []
        else:
            if "population_average" not in correlation_types:
                population_average_rows = []
            if "soma_bouton" not in correlation_types:
                correlation_rows = []
            if "soma_pairwise" not in correlation_types:
                soma_pairwise_rows = []
            if "bouton_pairwise" not in correlation_types:
                bouton_pairwise_rows = []
        if not lag_family_enabled:
            lag_rows = []
        if write_general_tables and union_rows_for_shared_output:
            ensure_dir(general_csv_root)
            for filename, family in (
                ("state_activity_by_experiment.csv", "activity_rows"),
                ("bouton_soma_correlation_by_roi.csv", "correlation_rows"),
                ("soma_pairwise_correlation_by_roi.csv", "soma_pairwise_rows"),
                ("bouton_pairwise_correlation_by_roi.csv", "bouton_pairwise_rows"),
                ("bouton_soma_lag_scan_by_roi.csv", "lag_rows"),
                ("soma_bouton_coincidence_by_roi.csv", "coincidence_rows"),
                ("visual_response_by_roi.csv", "visual_response_rows"),
            ):
                if not bool(config.get("write_detailed_csv", DEFAULT_CONFIG["write_detailed_csv"])) and family in {"soma_pairwise_rows", "bouton_pairwise_rows", "lag_rows", "coincidence_rows"}:
                    continue
                rows = union_rows_for_shared_output.get(family, [])
                if rows:
                    write_csv_rows(general_csv_root / filename, rows, sorted({key for row in rows for key in row.keys()}))
            write_csv_rows(
                general_csv_root / "experiments.csv",
                experiment_rows,
                sorted({key for row in experiment_rows for key in row.keys()}) if experiment_rows else ["expid"],
            )
            write_general_tables = False

    if not config.get("plots_only") and transition_family_enabled:
        transition_results = run_transition_analysis(
            transition_contexts,
            selected_states_by_mode,
            config.get("transition_analysis"),
            event_detection_method=event_detection_method,
            output_root=(general_figure_root if general_figure_root is not None and generate_shared_general_outputs else figure_root),
        )

    progression_enabled = bool((config.get("progression_analysis") or {}).get("enabled", False))
    progression_general_root = general_figure_root or (figure_root / "general")
    if progression_enabled and (general_output_root is None or generate_shared_general_outputs or not config.get("comparison_preset_name")):
        _stage("progression analysis", "soma and bouton mean dF/F")
        run_soma_bouton_progression(transition_contexts, progression_general_root / "progression", config.get("progression_analysis"))

    activity_rows, correlation_rows, soma_pairwise_rows, bouton_pairwise_rows, lag_rows, visual_response_rows, coincidence_rows = _reload_plot_rows_from_csv(
        result_root,
        str(config.get("comparison_preset_name") or result_root.name),
        plots_only=bool(config.get("plots_only")),
        fallback_csv_root=general_csv_root,
        activity_rows=activity_rows,
        correlation_rows=correlation_rows,
        soma_pairwise_rows=soma_pairwise_rows,
        bouton_pairwise_rows=bouton_pairwise_rows,
        lag_rows=lag_rows,
        visual_response_rows=visual_response_rows,
        coincidence_rows=coincidence_rows,
    )
    activity_rows = _normalize_scoped_unit_ids(activity_rows, soma_channel=int(config["soma_channel"]), bouton_channel=int(config["bouton_channel"]))
    correlation_rows = _normalize_scoped_unit_ids(correlation_rows, soma_channel=int(config["soma_channel"]), bouton_channel=int(config["bouton_channel"]))
    soma_pairwise_rows = _normalize_scoped_unit_ids(soma_pairwise_rows, soma_channel=int(config["soma_channel"]), bouton_channel=int(config["bouton_channel"]))
    bouton_pairwise_rows = _normalize_scoped_unit_ids(bouton_pairwise_rows, soma_channel=int(config["soma_channel"]), bouton_channel=int(config["bouton_channel"]))
    lag_rows = _normalize_scoped_unit_ids(lag_rows, soma_channel=int(config["soma_channel"]), bouton_channel=int(config["bouton_channel"]))
    visual_response_rows = _normalize_scoped_unit_ids(visual_response_rows, soma_channel=int(config["soma_channel"]), bouton_channel=int(config["bouton_channel"]))
    active_filter = config.get("active_roi_filter") if isinstance(config.get("active_roi_filter"), Mapping) else {}
    if active_filter:
        active_ids = {
            compartment: {str(row.get("unit_id") or row.get(f"global_{compartment}_id") or "") for row in activity_rows if str(row.get("compartment") or "").lower() == compartment and bool(row.get("is_active", False))}
            for compartment in ("soma", "bouton")
        }

        def _roi_row_allowed(row: Mapping[str, Any]) -> bool:
            for prefix in ("left", "right"):
                compartment = str(row.get(f"{prefix}_compartment") or "").lower()
                if compartment in active_ids and bool((active_filter.get(compartment, {}) or {}).get("enabled", False)):
                    unit_id = str(row.get(f"{prefix}_unit_id") or "")
                    if unit_id and unit_id not in active_ids[compartment]:
                        return False
            compartment = str(row.get("compartment") or "").lower()
            if compartment in active_ids and bool((active_filter.get(compartment, {}) or {}).get("enabled", False)):
                unit_id = str(row.get("unit_id") or row.get("global_unit_id") or "")
                if unit_id and unit_id not in active_ids[compartment]:
                    return False
            return True

        correlation_rows = [row for row in correlation_rows if _roi_row_allowed(row)]
        soma_pairwise_rows = [row for row in soma_pairwise_rows if _roi_row_allowed(row)]
        bouton_pairwise_rows = [row for row in bouton_pairwise_rows if _roi_row_allowed(row)]
        lag_rows = [row for row in lag_rows if _roi_row_allowed(row)]
        coincidence_rows = [row for row in coincidence_rows if _roi_row_allowed(row)]
        visual_response_rows = [
            row for row in visual_response_rows
            if _roi_row_allowed(row)
            and (not bool((active_filter.get(str(row.get("compartment") or "").lower(), {}) or {}).get("enabled", False))
                 or (str(row.get("expid") or ""), str(row.get("compartment") or ""), int(row.get("roi_index", -1))) in {(str(item.get("expid") or ""), str(item.get("compartment") or ""), int(item.get("roi_index", -1))) for item in activity_rows if bool(item.get("is_active", False))})
        ]
    staged_classification = load_classification_records(config.get("classification_cache_path"))
    cached_visual_response_rows = load_cached_visual_response_rows(staged_classification)
    if cached_visual_response_rows:
        visual_response_rows = apply_visual_response_fdr(cached_visual_response_rows)
        if staged_classification:
            visual_response_rows = apply_cached_visual_classification(visual_response_rows, staged_classification)
        step_message("visual response: reused staged classification rows")
    else:
        visual_response_rows = apply_visual_response_fdr(visual_response_rows)
        if staged_classification:
            visual_response_rows = apply_cached_visual_classification(visual_response_rows, staged_classification)

    if visual_family_enabled:
        visual_scope_signatures = _family_scope_signatures(visual_response_rows)
        coincidence_scope_signatures = _family_scope_signatures(coincidence_rows)
        visual_family_meta["scope_signatures"] = visual_scope_signatures
        coincidence_family_meta["scope_signatures"] = coincidence_scope_signatures
        visual_family_cache = None
        visual_reusable_rows = load_reusable_family_scope_rows(
            analysis_results_cache_file, "visual_response", visual_scope_signatures,
            table_name="rows",
            rebuild=bool(config.get("rebuild") or config.get("analysis_results_rebuild")),
            expected_family_meta=visual_family_meta,
        )
        if not visual_response_rows and not bool(config.get("rebuild") or config.get("analysis_results_rebuild")):
            # Poster-only runs may inherit an old union cache with no visual rows.
            # Recover the validated per-scope family records before accepting an
            # empty aggregate cache as the result.
            visual_reusable_rows = load_reusable_family_scope_rows(
                analysis_results_cache_file,
                "visual_response",
                {},
                table_name="rows",
                allow_all_scopes=True,
                expected_family_meta=visual_family_meta,
            )
            if visual_reusable_rows:
                visual_response_rows = _merge_reusable_family_rows(visual_response_rows, visual_reusable_rows)
                visual_scope_signatures = _family_scope_signatures(visual_response_rows)
                visual_family_meta["scope_signatures"] = visual_scope_signatures
                step_message(f"visual response: recovered {sum(len(rows) for rows in visual_reusable_rows.values())} rows from {len(visual_reusable_rows)} scope records")
        scope_reuse_summary["visual_response"] = family_scope_reuse_report("visual_response", visual_scope_signatures, visual_reusable_rows)
        if not bool(config.get("rebuild")):
            visual_family_cache, visual_family_status = load_family_results_cache(
                visual_family_cache_file,
                expected_meta=visual_family_meta,
                rebuild=bool(config.get("analysis_results_rebuild")),
            )
        if isinstance(visual_family_cache, dict) and isinstance(visual_family_cache.get("analysis_results"), dict):
            cached_visual_family = dict(visual_family_cache["analysis_results"])
            cached_visual_rows = cached_visual_family.get("rows")
            if isinstance(cached_visual_rows, list) and (cached_visual_rows or not visual_response_rows):
                visual_response_family = cached_visual_family
                visual_response_day_rows = list(visual_response_family.get("day_rows", []))
                visual_response_rows = list(cached_visual_rows)
            else:
                visual_family_cache = None
                visual_response_rows = _merge_reusable_family_rows(visual_response_rows, visual_reusable_rows)
                visual_response_day_rows = shared_visual_response_day_rows(visual_response_rows)
                visual_response_family = run_visual_response_family(
                    visual_response_rows,
                    cohort=visual_response_cohort,
                    response_metric=visual_response_metric,
                )
                visual_response_family["day_rows"] = visual_response_day_rows
        else:
            visual_response_rows = _merge_reusable_family_rows(visual_response_rows, visual_reusable_rows)
            visual_response_day_rows = shared_visual_response_day_rows(visual_response_rows)
            with step_scope("visual-response family aggregation", task="visual_response"):
                visual_response_family = run_visual_response_family(
                    visual_response_rows,
                    cohort=visual_response_cohort,
                    response_metric=visual_response_metric,
                )
            visual_response_family["day_rows"] = visual_response_day_rows

    else:
        visual_response_rows = []
        visual_response_day_rows = []
        visual_response_family = {"rows": [], "day_rows": [], "summary_rows": []}
        visual_family_cache = None
        scope_reuse_summary["visual_response"] = {"status": "disabled", "requested": 0, "reused": 0, "recomputed": 0}

    if coincidence_family_enabled:
        coincidence_scope_signatures = _family_scope_signatures(coincidence_rows)
        coincidence_family_meta["scope_signatures"] = coincidence_scope_signatures
        coincidence_family_cache, coincidence_family_status = (None, "not_checked")
        coincidence_reusable_rows = load_reusable_family_scope_rows(
            analysis_results_cache_file, "coincidence", coincidence_scope_signatures,
            rebuild=bool(config.get("rebuild") or config.get("analysis_results_rebuild")),
            expected_family_meta=coincidence_family_meta,
        )
        scope_reuse_summary["coincidence"] = family_scope_reuse_report("coincidence", coincidence_scope_signatures, coincidence_reusable_rows)
        if not bool(config.get("rebuild")):
            coincidence_family_cache, coincidence_family_status = load_family_results_cache(
                coincidence_family_cache_file,
                expected_meta=coincidence_family_meta,
                rebuild=bool(config.get("analysis_results_rebuild")),
            )
        if isinstance(coincidence_family_cache, dict) and isinstance(coincidence_family_cache.get("analysis_results"), dict):
            coincidence_family_results = dict(coincidence_family_cache["analysis_results"])
        else:
            coincidence_rows = _merge_reusable_family_rows(coincidence_rows, coincidence_reusable_rows)
            with step_scope("coincidence family aggregation", task="coincidence"):
                coincidence_family_results = run_coincidence_family(coincidence_rows)
        coincidence_summary_rows = list(coincidence_family_results.get("summary_rows", []))

    else:
        coincidence_rows = []
        coincidence_summary_rows = []
        coincidence_family_results = {"summary_rows": [], "counts": {}}
        coincidence_family_cache = None
        scope_reuse_summary["coincidence"] = {"status": "disabled", "requested": 0, "reused": 0, "recomputed": 0}

    movie_activity_rows = [row for row in activity_rows if str(row.get("mode") or "") == "movie"]
    sleep_activity_rows = [row for row in activity_rows if str(row.get("mode") or "") == "sleep"]
    movie_state_groups = build_state_comparison_row_groups(movie_activity_rows, selected_states_by_mode.get("movie", []))
    sleep_state_groups = build_state_comparison_row_groups(sleep_activity_rows, selected_states_by_mode.get("sleep", []))
    activity_summary_rows = state_summary_rows(activity_rows)
    state_comparison_summary_rows = state_comparison_rows(
        movie_activity_rows,
        selected_states_by_mode.get("movie", []),
        shuffle_n,
        grouped_rows=movie_state_groups,
        shuffle_cache=shared_shuffle_cache,
    )
    sleep_state_comparison_summary_rows = state_comparison_rows(
        sleep_activity_rows,
        selected_states_by_mode.get("sleep", []),
        shuffle_n,
        grouped_rows=sleep_state_groups,
        shuffle_cache=shared_shuffle_cache,
    )
    state_event_comparison_summary_rows = state_comparison_rows(
        movie_activity_rows,
        selected_states_by_mode.get("movie", []),
        shuffle_n,
        metric_col="event_frequency_per_min",
        grouped_rows=movie_state_groups,
        shuffle_cache=shared_shuffle_cache,
    )
    sleep_state_event_comparison_summary_rows = state_comparison_rows(
        sleep_activity_rows,
        selected_states_by_mode.get("sleep", []),
        shuffle_n,
        metric_col="event_frequency_per_min",
        grouped_rows=sleep_state_groups,
        shuffle_cache=shared_shuffle_cache,
    )
    lag_summary = lag_summary_rows(lag_rows)
    activity_probability_rows = []
    activity_probability_summary_rows = []
    activity_probability_comparison_rows = []
    day_normalized_result = dict(locals().get("day_normalized_result") or {})
    if activity_probability_family_enabled:
        with step_scope("activity-probability family", task="activity_probability"):
            for mode, mode_states in selected_states_by_mode.items():
                mode_rows = [row for row in activity_rows if str(row.get("mode") or "") == str(mode)]
                family_result = run_activity_probability_family(mode_rows, selected_states=mode_states, shuffle_n=shuffle_n)
                activity_probability_rows.extend(family_result.get("activity_probability_rows", []))
                activity_probability_summary_rows.extend(family_result.get("summary_rows", []))
                activity_probability_comparison_rows.extend(family_result.get("comparison_rows", []))
    if pairwise_family_rows is None and correlation_family_enabled:
        step_message(f"ANALYSIS FAMILY correlation: {','.join(sorted(correlation_types)) or 'none'}")
        pairwise_scope_signatures = _family_scope_signatures(activity_rows)
        pairwise_family_meta["scope_signatures"] = pairwise_scope_signatures
        reusable_pairwise: Dict[str, List[Dict[str, Any]]] = {}
        for table_name in ("correlation_rows", "population_average_rows", "soma_pairwise_rows", "bouton_pairwise_rows"):
            scoped = load_reusable_family_scope_rows(
                analysis_results_cache_file,
                "pairwise_correlation",
                pairwise_scope_signatures,
                table_name=table_name,
                rebuild=bool(config.get("rebuild") or config.get("analysis_results_rebuild")),
                expected_family_meta=pairwise_family_meta,
            )
            reusable_pairwise[table_name] = [row for rows in scoped.values() for row in rows]
        reusable_scopes = set()
        for table_name in reusable_pairwise:
            reusable_scopes.update(
                f"{row.get('expid') or row.get('exp_id')}|{row.get('day_id') or row.get('date') or row.get('expid') or row.get('exp_id')}"
                for row in reusable_pairwise[table_name]
                if row.get("expid") is not None or row.get("exp_id") is not None
            )
        correlation_rows.extend(reusable_pairwise["correlation_rows"])
        population_average_rows.extend(reusable_pairwise["population_average_rows"])
        soma_pairwise_rows.extend(reusable_pairwise["soma_pairwise_rows"])
        bouton_pairwise_rows.extend(reusable_pairwise["bouton_pairwise_rows"])
        changed_pairwise_scopes = set(pairwise_scope_signatures).difference(reusable_scopes)
        scope_reuse_summary["pairwise_correlation"] = family_scope_reuse_report("pairwise_correlation", pairwise_scope_signatures, reusable_scopes)
        correlation_contexts = []
        for candidate in transition_contexts:
            candidate_scope = f"{candidate.expid}|{getattr(candidate, 'day_id', None) or getattr(candidate, 'date', None) or candidate.expid}"
            if not pairwise_scope_signatures or candidate_scope in changed_pairwise_scopes:
                correlation_contexts.append(candidate)
        correlation_total = len(correlation_contexts)
        step_message(f"CORRELATION PROGRESS 0/{correlation_total} experiment-days complete; remaining={correlation_total}")
        for correlation_index, ctx in enumerate(correlation_contexts, start=1):
            scope = f"{ctx.expid}|{getattr(ctx, 'day_id', None) or getattr(ctx, 'date', None) or ctx.expid}"
            row_states = list(union_states_by_mode.get(ctx.mode, selected_states_by_mode.get(ctx.mode, []))) if union_cache_enabled else list(selected_states_by_mode.get(ctx.mode, []))
            state_masks = state_masks_for_context(ctx, row_states)
            mode, expid = ctx.mode, ctx.expid
            if "population_average" in correlation_types:
                with step_scope("population-average correlations", task="correlation", metadata={"mode": mode, "expid": expid, "family": "population_average"}):
                    population_average_rows.extend(population_average_correlation_rows(ctx, row_states, state_masks=state_masks, correlation_shuffle_n=pairwise_correlation_shuffle_n, correlation_method=correlation_method, correlation_inference=pairwise_correlation_inference, correlation_batch_size=pairwise_correlation_batch_size, correlation_shift_block_size=pairwise_correlation_shift_block_size, correlation_shuffle_seed=correlation_shuffle_seed, correlation_min_shift_frames=correlation_min_shift_frames, shared_shuffle_cache=shared_shuffle_cache))
            if "soma_bouton" in correlation_types:
                with step_scope("soma-bouton correlations", task="correlation", metadata={"mode": mode, "expid": expid, "family": "soma_bouton"}):
                    correlation_rows.extend(bouton_soma_correlation_rows(ctx, row_states, state_masks=state_masks, correlation_shuffle_n=pairwise_correlation_shuffle_n, correlation_method=correlation_method, correlation_inference=pairwise_correlation_inference, correlation_batch_size=pairwise_correlation_batch_size, correlation_shift_block_size=pairwise_correlation_shift_block_size, correlation_shuffle_seed=correlation_shuffle_seed, correlation_min_shift_frames=correlation_min_shift_frames, shared_shuffle_cache=shared_shuffle_cache))
            if "soma_pairwise" in correlation_types:
                with step_scope("soma-soma correlations", task="correlation", metadata={"mode": mode, "expid": expid, "family": "soma_pairwise"}):
                    soma_pairwise_rows.extend(soma_pairwise_correlation_rows(ctx, row_states, state_masks=state_masks, correlation_shuffle_n=pairwise_correlation_shuffle_n, correlation_method=correlation_method, correlation_inference=pairwise_correlation_inference, correlation_batch_size=pairwise_correlation_batch_size, correlation_shift_block_size=pairwise_correlation_shift_block_size, correlation_shuffle_seed=correlation_shuffle_seed, correlation_min_shift_frames=correlation_min_shift_frames, shared_shuffle_cache=shared_shuffle_cache))
            if "bouton_pairwise" in correlation_types:
                with step_scope("bouton-bouton correlations", task="correlation", metadata={"mode": mode, "expid": expid, "family": "bouton_pairwise"}):
                    bouton_pairwise_rows.extend(bouton_pairwise_correlation_rows(ctx, row_states, state_masks=state_masks, correlation_shuffle_n=pairwise_correlation_shuffle_n, correlation_method=correlation_method, correlation_inference=pairwise_correlation_inference, correlation_batch_size=pairwise_correlation_batch_size, correlation_shift_block_size=pairwise_correlation_shift_block_size, correlation_shuffle_seed=correlation_shuffle_seed, correlation_min_shift_frames=correlation_min_shift_frames, shared_shuffle_cache=shared_shuffle_cache))
            step_message(f"CORRELATION PROGRESS {correlation_index}/{correlation_total} experiment-days complete; remaining={correlation_total - correlation_index}; latest={mode} | {expid}")
    else:
        step_message("ANALYSIS FAMILY correlation: skipped or cached")

    correlation_summary = correlation_summary_rows(correlation_rows)
    population_average_summary = correlation_summary_rows(population_average_rows)
    soma_pairwise_summary = pairwise_correlation_summary_rows(soma_pairwise_rows)
    bouton_pairwise_summary = pairwise_correlation_summary_rows(bouton_pairwise_rows)
    coincidence_counts = dict(coincidence_family_results.get("counts", {}))
    if coincidence_family_cache is None:
        with step_scope("coincidence family cache write", task="cache", metadata={"family": "coincidence"}):
            save_family_results_cache(
                analysis_results_cache_file,
                "coincidence",
                coincidence_family_results,
                base_meta=coincidence_family_meta,
            )
    if visual_family_cache is None:
        with step_scope("visual-response family cache write", task="cache", metadata={"family": "visual_response"}):
            save_family_results_cache(
                analysis_results_cache_file,
                "visual_response",
                visual_response_family,
                base_meta=visual_family_meta,
            )
    if pairwise_family_rows is None:
        with step_scope("pairwise-correlation family cache write", task="cache", metadata={"family": "pairwise_correlation"}):
            save_family_results_cache(
                analysis_results_cache_file,
                "pairwise_correlation",
                {
                    "correlation_rows": correlation_rows,
                    "population_average_rows": population_average_rows,
                    "soma_pairwise_rows": soma_pairwise_rows,
                    "bouton_pairwise_rows": bouton_pairwise_rows,
                    "correlation_summary_rows": correlation_summary,
                    "soma_pairwise_summary_rows": soma_pairwise_summary,
                    "bouton_pairwise_summary_rows": bouton_pairwise_summary,
                },
                base_meta=pairwise_family_meta,
            )

    activity_rows_with_cohort = _assign_visual_response_cohorts(activity_rows, visual_response_rows)
    if day_normalized_family_enabled:
        with step_scope("day-normalized family cohorts", task="day_normalized"):
            day_normalized_result = run_day_normalized_family(activity_rows_with_cohort, shuffle_n=shuffle_n, state_order=list(dict.fromkeys(state for states in selected_states_by_mode.values() for state in states)))
    correlation_rows_with_cohort = _assign_visual_response_cohorts(correlation_rows, visual_response_rows)
    lag_rows_with_cohort = _assign_visual_response_cohorts(lag_rows, visual_response_rows)
    soma_pairwise_rows_with_cohort = assign_pairwise_visual_response_cohorts(soma_pairwise_rows, visual_response_rows)
    bouton_pairwise_rows_with_cohort = assign_pairwise_visual_response_cohorts(bouton_pairwise_rows, visual_response_rows)
    coincidence_rows_with_cohort = assign_pairwise_visual_response_cohorts(coincidence_rows, visual_response_rows)
    analysis_state_order: List[str] = []
    seen_analysis_states: set[str] = set()
    for mode in state_modes:
        for state in selected_states_by_mode.get(mode, []):
            state_key = str(state)
            if state_key and state_key not in seen_analysis_states:
                analysis_state_order.append(state_key)
                seen_analysis_states.add(state_key)


    roi_split_bundles: List[Dict[str, Any]] = []
    split_basis_names = ("all", "nrem", "rem")
    split_specs = (
        ("activity_split", "activity", "binary"),
        ("frequency_split", "frequency", "binary"),
        ("activity_frequency_split", "activity_frequency", "quadrant"),
    )
    for roi_type, compartment, subject_key, response_columns in (
        ("soma", "soma", "global_soma_id", ("mean", "event_frequency_per_min")),
        ("bouton", "bouton", "global_bouton_id", ("mean", "event_frequency_per_min")),
    ):
        compartment_rows = [row for row in activity_rows if str(row.get("compartment") or "") == compartment]
        if not compartment_rows:
            continue
        primary_score_column = response_columns[0]
        secondary_score_column = response_columns[1]
        for branch_name, split_name, split_mode in split_specs:
            score_column = secondary_score_column if branch_name == "frequency_split" else primary_score_column
            split_secondary_score = secondary_score_column if branch_name == "activity_frequency_split" else None
            for basis_name in split_basis_names:
                bundle = build_roi_split_results(
                    compartment_rows,
                    roi_type=roi_type,
                    split_name=split_name,
                    branch_name=branch_name,
                    basis_name=basis_name,
                    score_column=score_column,
                    secondary_score_column=split_secondary_score,
                    response_columns=response_columns,
                    subject_key=subject_key,
                    compartment=compartment,
                    selected_states=analysis_state_order,
                    state_order=analysis_state_order,
                    shuffle_n=shuffle_n,
                    split_mode=split_mode,
                    sleep_expids=config.get("sleep_expids"),
                )
                if bundle.get("counts", {}).get("n_membership_rows", 0):
                    roi_split_bundles.append(bundle)
    roi_split_subject_state_rows: List[Dict[str, Any]] = []
    seen_roi_split_subject_state_keys: set[tuple[str, str, str, str, str, str]] = set()
    for bundle in roi_split_bundles:
        for row in bundle.get("subject_state_rows", []):
            key = (
                str(row.get("branch_name") or ""),
                str(row.get("basis_name") or ""),
                str(row.get("roi_type") or ""),
                str(row.get("compartment") or ""),
                str(row.get("subject_id") or ""),
                str(row.get("state") or ""),
            )
            if key in seen_roi_split_subject_state_keys:
                continue
            seen_roi_split_subject_state_keys.add(key)
            roi_split_subject_state_rows.append(dict(row))
    roi_split_results = {
        "branches": {},
        "bundles": roi_split_bundles,
        "subject_state_rows": roi_split_subject_state_rows,
        "membership_rows": [row for bundle in roi_split_bundles for row in bundle.get("membership_rows", [])],
        "comparison_rows": [row for bundle in roi_split_bundles for row in bundle.get("comparison_rows", [])],
        "summary_rows": [row for bundle in roi_split_bundles for row in bundle.get("summary_rows", [])],
        "counts": {
            "subject_state_rows": int(len(roi_split_subject_state_rows)),
            "membership_rows": int(sum(len(bundle.get("membership_rows", [])) for bundle in roi_split_bundles)),
            "comparison_rows": int(sum(len(bundle.get("comparison_rows", [])) for bundle in roi_split_bundles)),
            "summary_rows": int(sum(len(bundle.get("summary_rows", [])) for bundle in roi_split_bundles)),
            "bundles": int(len(roi_split_bundles)),
            "branches": int(len({str(bundle.get("branch_name") or "") for bundle in roi_split_bundles if str(bundle.get("branch_name") or "")})),
            "basis_leaves": int(len({(str(bundle.get("branch_name") or ""), str(bundle.get("basis_name") or "")) for bundle in roi_split_bundles if str(bundle.get("branch_name") or "") and str(bundle.get("basis_name") or "")})),
        },
    }
    for bundle in roi_split_bundles:
        branch_key = str(bundle.get("branch_name") or bundle.get("split_name") or "").strip() or "split"
        basis_key = str(bundle.get("basis_name") or "all").strip() or "all"
        roi_split_results["branches"].setdefault(branch_key, {})[basis_key] = bundle

    split_membership_rows = roi_split_results.get("membership_rows", []) if isinstance(roi_split_results, dict) else []
    roi_split_metrics = {"status": "not_requested", "figure_paths": [], "csv_path": None, "row_count": 0}
    if shared_general_root is not None:
        roi_split_metrics = _write_soma_roi_split_metrics(split_membership_rows, Path(shared_general_root) / "roi_split")

    if split_membership_rows:
        activity_rows_with_cohort = annotate_rows_with_split_group(activity_rows_with_cohort, split_membership_rows)
        correlation_rows_with_cohort = annotate_rows_with_split_group(correlation_rows_with_cohort, split_membership_rows)
        lag_rows_with_cohort = annotate_rows_with_split_group(lag_rows_with_cohort, split_membership_rows)
        soma_pairwise_rows_with_cohort = annotate_rows_with_split_group(soma_pairwise_rows_with_cohort, split_membership_rows)
        bouton_pairwise_rows_with_cohort = annotate_rows_with_split_group(bouton_pairwise_rows_with_cohort, split_membership_rows)
        coincidence_rows_with_cohort = annotate_rows_with_split_group(coincidence_rows_with_cohort, split_membership_rows)
    correlation_summary = correlation_summary_rows(correlation_rows_with_cohort)
    population_average_summary = correlation_summary_rows(population_average_rows)
    soma_pairwise_summary = pairwise_correlation_summary_rows(soma_pairwise_rows_with_cohort)
    bouton_pairwise_summary = pairwise_correlation_summary_rows(bouton_pairwise_rows_with_cohort)
    lag_summary = lag_summary_rows(lag_rows_with_cohort)
    movie_activity_rows_with_cohort = [row for row in activity_rows_with_cohort if str(row.get("mode") or "") == "movie"]
    sleep_activity_rows_with_cohort = [row for row in activity_rows_with_cohort if str(row.get("mode") or "") == "sleep"]
    movie_state_groups = build_state_comparison_row_groups(movie_activity_rows_with_cohort, selected_states_by_mode.get("movie", []))
    sleep_state_groups = build_state_comparison_row_groups(sleep_activity_rows_with_cohort, selected_states_by_mode.get("sleep", []))
    state_comparison_summary_rows = state_comparison_rows(
        movie_activity_rows_with_cohort,
        selected_states_by_mode.get("movie", []),
        shuffle_n,
        grouped_rows=movie_state_groups,
    )
    sleep_state_comparison_summary_rows = state_comparison_rows(
        sleep_activity_rows_with_cohort,
        selected_states_by_mode.get("sleep", []),
        shuffle_n,
        grouped_rows=sleep_state_groups,
    )
    state_event_comparison_summary_rows = state_comparison_rows(
        movie_activity_rows_with_cohort,
        selected_states_by_mode.get("movie", []),
        shuffle_n,
        metric_col="event_frequency_per_min",
        grouped_rows=movie_state_groups,
    )
    sleep_state_event_comparison_summary_rows = state_comparison_rows(
        sleep_activity_rows_with_cohort,
        selected_states_by_mode.get("sleep", []),
        shuffle_n,
        metric_col="event_frequency_per_min",
        grouped_rows=sleep_state_groups,
    )
    if pairwise_family_rows is None:
        save_family_results_cache(
            analysis_results_cache_file,
            "pairwise_correlation",
            {
                "correlation_rows": correlation_rows_with_cohort,
                "population_average_rows": population_average_rows,
                "soma_pairwise_rows": soma_pairwise_rows_with_cohort,
                "bouton_pairwise_rows": bouton_pairwise_rows_with_cohort,
                "correlation_summary_rows": correlation_summary,
                "soma_pairwise_summary_rows": soma_pairwise_summary,
                "bouton_pairwise_summary_rows": bouton_pairwise_summary,
            },
            base_meta=pairwise_family_meta,
        )

    cohort_activity_rows = split_rows_by_cohort(activity_rows_with_cohort)
    cohort_correlation_rows = split_rows_by_cohort(correlation_rows_with_cohort)
    cohort_soma_pairwise_rows = split_rows_by_cohort(soma_pairwise_rows_with_cohort)
    cohort_bouton_pairwise_rows = split_rows_by_cohort(bouton_pairwise_rows_with_cohort)
    cohort_coincidence_rows = split_rows_by_cohort(coincidence_rows_with_cohort)
    cohort_lag_rows = split_rows_by_cohort(lag_rows_with_cohort)
    cohort_state_comparison_rows: Dict[str, List[Dict[str, Any]]] = {}
    cohort_state_event_comparison_rows: Dict[str, List[Dict[str, Any]]] = {}
    cohort_correlation_summary: Dict[str, List[Dict[str, Any]]] = {}
    cohort_soma_pairwise_summary: Dict[str, List[Dict[str, Any]]] = {}
    cohort_bouton_pairwise_summary: Dict[str, List[Dict[str, Any]]] = {}
    cohort_coincidence_summary: Dict[str, List[Dict[str, Any]]] = {}
    mixed_model_results: Dict[str, Any] = {}
    for cohort_name in ("all", "responsive", "nonresponsive"):
        cohort_rows = cohort_activity_rows.get(cohort_name, [])
        if not cohort_rows:
            continue
        cohort_state_groups = build_state_comparison_row_groups(cohort_rows, analysis_state_order)
        cohort_state_comparison_rows[cohort_name] = state_comparison_rows(
            cohort_rows,
            analysis_state_order,
            shuffle_n,
            grouped_rows=cohort_state_groups,
            shuffle_cache=shared_shuffle_cache,
        )
        cohort_state_event_comparison_rows[cohort_name] = state_comparison_rows(
            cohort_rows,
            analysis_state_order,
            shuffle_n,
            metric_col="event_frequency_per_min",
            grouped_rows=cohort_state_groups,
            shuffle_cache=shared_shuffle_cache,
        )
        cohort_correlation_summary[cohort_name] = correlation_summary_rows(cohort_correlation_rows.get(cohort_name, []))
        cohort_soma_pairwise_summary[cohort_name] = correlation_summary_rows(cohort_soma_pairwise_rows.get(cohort_name, []))
        cohort_bouton_pairwise_summary[cohort_name] = correlation_summary_rows(cohort_bouton_pairwise_rows.get(cohort_name, []))
        cohort_coincidence_summary[cohort_name] = (
            list(run_coincidence_family(cohort_coincidence_rows.get(cohort_name, [])).get("summary_rows", []))
            if coincidence_family_enabled else []
        )
        cohort_state_order = list(analysis_state_order)
        if mixed_model_family_enabled:
            mixed_model_results[cohort_name] = run_mixed_model_family(
                cohort_rows,
                state_comparison_states=cohort_state_order,
                basal_apical_states=cohort_state_order,
                shuffle_n=shuffle_n,
                mixed_model_contrast_p_source=str(config.get("mixed_model_contrast_p_source") or "classical"),
            )
    mixed_model_contrast_count = sum(
        len(branch.get("contrast_rows", []))
        for cohort_results in (mixed_model_results or {}).values()
        if isinstance(cohort_results, dict)
        for compartment_results in cohort_results.values()
        if isinstance(compartment_results, dict)
        for branch in compartment_results.values()
        if isinstance(branch, dict)
    ) if isinstance(mixed_model_results, dict) else 0
    _stage(
        "summary counts",
        f"activity={len(activity_summary_rows)}, transition_events={len(transition_results.get('event_rows', []))}, transition_comparisons={len(transition_results.get('summary_rows', []))}, movie_comparisons={len(state_comparison_summary_rows)}, sleep_comparisons={len(sleep_state_comparison_summary_rows)}, movie_event_comparisons={len(state_event_comparison_summary_rows)}, sleep_event_comparisons={len(sleep_state_event_comparison_summary_rows)}, roi_split={len(roi_split_results.get('comparison_rows', []))}, correlation={len(correlation_summary)}, population_average={len(population_average_summary)}, soma_pairwise={len(soma_pairwise_summary)}, bouton_pairwise={len(bouton_pairwise_summary)}, coincidence={len(coincidence_summary_rows)}, lag={len(lag_summary)}, visual_response={len(visual_response_rows)}, mixed_model={mixed_model_contrast_count}",
    )

    poster_ready_only = bool(config.get("poster_ready_only"))

    if write_general_tables:
        _stage("writing csv", "general experiments")
        write_csv_rows(general_csv_root / "experiments.csv", experiment_rows, list(experiment_rows[0].keys()) if experiment_rows else ["expid"])
    if activity_rows:
        _stage("writing csv", "preset state_activity_by_experiment")
        write_csv_rows(result_root / "csv" / "state_activity_by_experiment.csv", activity_rows, ["expid", "mode", "animal_id", "date", "day_id", "channel", "state", "state_display", "state_color", "state_n_frames", "state_duration_s", "compartment", "split_group", "split_group_display", "split_group_color", "split_group_rank", "roi_index", "roi_id", "unit_id", "roi_key", "soma_id", "bouton_id", "global_soma_id", "global_bouton_id", "n", "mean", "median", "std", "min", "max", "event_count", "event_frequency_per_min"])
        if write_general_tables:
            _stage("writing csv", "general state_activity_by_experiment")
            write_csv_rows(general_csv_root / "state_activity_by_experiment.csv", activity_rows, ["expid", "mode", "animal_id", "date", "day_id", "channel", "state", "state_display", "state_color", "state_n_frames", "state_duration_s", "compartment", "split_group", "split_group_display", "split_group_color", "split_group_rank", "roi_index", "roi_id", "unit_id", "roi_key", "soma_id", "bouton_id", "global_soma_id", "global_bouton_id", "n", "mean", "median", "std", "min", "max", "event_count", "event_frequency_per_min"])
    write_detailed_csv = bool(config.get("write_detailed_csv", DEFAULT_CONFIG["write_detailed_csv"]))
    if correlation_rows and write_general_tables and write_detailed_csv:
        _stage("writing csv", "bouton_soma_correlation_by_roi")
        write_csv_rows(general_csv_root / "bouton_soma_correlation_by_roi.csv", correlation_rows, list(correlation_rows[0].keys()))
    if population_average_rows and write_general_tables and write_detailed_csv:
        _stage("writing csv", "population_average_correlation_by_experiment")
        write_csv_rows(general_csv_root / "population_average_correlation_by_experiment.csv", population_average_rows, list(population_average_rows[0].keys()))
    if soma_pairwise_rows and write_general_tables and write_detailed_csv:
        _stage("writing csv", "soma_pairwise_correlation_by_roi")
        write_csv_rows(general_csv_root / "soma_pairwise_correlation_by_roi.csv", soma_pairwise_rows, list(soma_pairwise_rows[0].keys()))
    if bouton_pairwise_rows and write_general_tables and write_detailed_csv:
        _stage("writing csv", "bouton_pairwise_correlation_by_roi")
        write_csv_rows(general_csv_root / "bouton_pairwise_correlation_by_roi.csv", bouton_pairwise_rows, list(bouton_pairwise_rows[0].keys()))
    if lag_rows and write_general_tables and write_detailed_csv:
        _stage("writing csv", "bouton_soma_lag_scan_by_roi")
        write_csv_rows(general_csv_root / "bouton_soma_lag_scan_by_roi.csv", lag_rows, list(lag_rows[0].keys()))
    for table_name, rows in (("events", transition_results.get("event_rows", [])), ("comparisons", transition_results.get("summary_rows", [])), ("pooled_comparisons", transition_results.get("pooled_summary_rows", []))):
        grouped_rows = {}
        for row in rows:
            key = (str(row.get("scope") or "all_states"), str(row.get("window_mode") or "strict"))
            grouped_rows.setdefault(key, []).append(row)
        for (scope, window_mode), grouped in sorted(grouped_rows.items()):
            _stage("writing csv", f"state_transition_{table_name}_{scope}_{window_mode}")
            transition_root = (general_csv_root / "state_transitions") if general_output_root is not None else (result_root / "csv" / "state_transitions")
            path = transition_root / f"state_transition_{table_name}_{scope}_{window_mode}.csv"
            write_csv_rows(path, grouped, sorted({key for row in grouped for key in row.keys()}))

    if day_normalized_result.get("available"):
        family_root = result_root / "day_normalized"
        for metric, metric_result in (day_normalized_result.get("metrics") or {}).items():
            metric_root = family_root / str(metric)
            for name in ("roi_rows", "summary_rows", "comparison_rows", "omnibus_rows", "posthoc_rows"):
                rows = list(metric_result.get(name, []))
                if rows:
                    _stage("writing csv", f"day_normalized_{metric}_{name}")
                    write_csv_rows(metric_root / f"day_normalized_{metric}_{name}.csv", rows, sorted({key for row in rows for key in row.keys()}))
            mixed = metric_result.get("mixed_model", {})
            if isinstance(mixed, dict):
                summary_rows = mixed.get("summary_rows") or {}
                if isinstance(summary_rows, Mapping):
                    summary_groups = summary_rows.items()
                elif isinstance(summary_rows, list):
                    summary_groups = [("all", summary_rows)]
                else:
                    summary_groups = []
                for response, rows in summary_groups:
                    if rows:
                        write_csv_rows(metric_root / f"mixed_model_summary_{response}.csv", rows, sorted({key for row in rows for key in row.keys()}))
                if mixed.get("contrast_rows"):
                    write_csv_rows(metric_root / "mixed_model_contrasts.csv", mixed["contrast_rows"], sorted({key for row in mixed["contrast_rows"] for key in row.keys()}))
                for cohort, cohort_model in (metric_result.get("cohort_mixed_models") or {}).items():
                    if not isinstance(cohort_model, dict):
                        continue
                    cohort_root = metric_root / str(cohort)
                    for response_name, rows in (cohort_model.get("summary_rows") or {}).items():
                        if rows:
                            write_csv_rows(cohort_root / f"mixed_model_summary_{response_name}.csv", rows, sorted({key for row in rows for key in row.keys()}))
                    if cohort_model.get("contrast_rows"):
                        write_csv_rows(cohort_root / "mixed_model_contrasts.csv", cohort_model["contrast_rows"], sorted({key for row in cohort_model["contrast_rows"] for key in row.keys()}))
        if bool(config.get("generate_figures", True)):
            plot_day_normalized(
                day_normalized_result,
                family_root / "figures",
                poster_output_dir=_soma_poster_ready_root(config, repo_root),
            )
    if activity_summary_rows:
        _stage("writing csv", "state_activity_by_day")
        write_csv_rows(result_root / "csv" / "state_activity_by_day.csv", activity_summary_rows, list(activity_summary_rows[0].keys()))
    if state_comparison_summary_rows:
        _stage("writing csv", "state_comparisons_movie")
        write_csv_rows(result_root / "csv" / "state_comparisons_movie.csv", state_comparison_summary_rows, list(state_comparison_summary_rows[0].keys()))
    if sleep_state_comparison_summary_rows:
        _stage("writing csv", "state_comparisons_sleep")
        write_csv_rows(result_root / "csv" / "state_comparisons_sleep.csv", sleep_state_comparison_summary_rows, list(sleep_state_comparison_summary_rows[0].keys()))
    if state_event_comparison_summary_rows:
        _stage("writing csv", "state_event_comparisons_movie")
        write_csv_rows(result_root / "csv" / "state_event_comparisons_movie.csv", state_event_comparison_summary_rows, list(state_event_comparison_summary_rows[0].keys()))
    if sleep_state_event_comparison_summary_rows:
        _stage("writing csv", "state_event_comparisons_sleep")
        write_csv_rows(result_root / "csv" / "state_event_comparisons_sleep.csv", sleep_state_event_comparison_summary_rows, list(sleep_state_event_comparison_summary_rows[0].keys()))
    if activity_probability_rows:
        _stage("writing csv", "activity_probability_by_experiment")
        write_csv_rows(result_root / "csv" / "activity_probability_by_experiment.csv", activity_probability_rows, list(activity_probability_rows[0].keys()))
    if activity_probability_summary_rows:
        _stage("writing csv", "activity_probability_by_day")
        write_csv_rows(result_root / "csv" / "activity_probability_by_day.csv", activity_probability_summary_rows, list(activity_probability_summary_rows[0].keys()))
    if activity_probability_comparison_rows:
        _stage("writing csv", "activity_probability_comparisons")
        write_csv_rows(result_root / "csv" / "activity_probability_comparisons.csv", activity_probability_comparison_rows, list(activity_probability_comparison_rows[0].keys()))
    if roi_split_results.get("subject_state_rows"):
        _stage("writing csv", "roi_split_subject_state")
        write_csv_rows(result_root / "csv" / "roi_split_subject_state.csv", roi_split_results["subject_state_rows"], list(roi_split_results["subject_state_rows"][0].keys()))
    if roi_split_results.get("membership_rows"):
        _stage("writing csv", "roi_split_membership")
        write_csv_rows(result_root / "csv" / "roi_split_membership.csv", roi_split_results["membership_rows"], list(roi_split_results["membership_rows"][0].keys()))
    if roi_split_results.get("comparison_rows"):
        _stage("writing csv", "roi_split_comparisons")
        write_csv_rows(result_root / "csv" / "roi_split_comparisons.csv", roi_split_results["comparison_rows"], list(roi_split_results["comparison_rows"][0].keys()))
    if roi_split_results.get("summary_rows"):
        _stage("writing csv", "roi_split_summary")
        write_csv_rows(result_root / "csv" / "roi_split_summary.csv", roi_split_results["summary_rows"], list(roi_split_results["summary_rows"][0].keys()))
    if correlation_summary:
        _stage("writing csv", "bouton_soma_correlation_by_day")
        write_csv_rows(result_root / "csv" / "bouton_soma_correlation_by_day.csv", correlation_summary, list(correlation_summary[0].keys()))
        for cohort_name in ("all", "responsive", "nonresponsive"):
            cohort_rows = cohort_correlation_summary.get(cohort_name, [])
            if not cohort_rows:
                continue
            cohort_csv_dir = ensure_dir(result_root / "csv" / "cohort" / cohort_name)
            write_csv_rows(cohort_csv_dir / "bouton_soma_correlation_by_day.csv", cohort_rows, list(cohort_rows[0].keys()))
    if population_average_summary:
        _stage("writing csv", "population_average_correlation_by_day")
        write_csv_rows(result_root / "csv" / "population_average_correlation_by_day.csv", population_average_summary, list(population_average_summary[0].keys()))
    if soma_pairwise_summary:
        _stage("writing csv", "soma_pairwise_correlation_by_day")
        write_csv_rows(result_root / "csv" / "soma_pairwise_correlation_by_day.csv", soma_pairwise_summary, list(soma_pairwise_summary[0].keys()))
        for cohort_name in ("all", "responsive", "nonresponsive"):
            cohort_rows = cohort_soma_pairwise_summary.get(cohort_name, [])
            if not cohort_rows:
                continue
            cohort_csv_dir = ensure_dir(result_root / "csv" / "cohort" / cohort_name)
            write_csv_rows(cohort_csv_dir / "soma_pairwise_correlation_by_day.csv", cohort_rows, list(cohort_rows[0].keys()))
    if bouton_pairwise_summary:
        _stage("writing csv", "bouton_pairwise_correlation_by_day")
        write_csv_rows(result_root / "csv" / "bouton_pairwise_correlation_by_day.csv", bouton_pairwise_summary, list(bouton_pairwise_summary[0].keys()))
        for cohort_name in ("all", "responsive", "nonresponsive"):
            cohort_rows = cohort_bouton_pairwise_summary.get(cohort_name, [])
            if not cohort_rows:
                continue
            cohort_csv_dir = ensure_dir(result_root / "csv" / "cohort" / cohort_name)
            write_csv_rows(cohort_csv_dir / "bouton_pairwise_correlation_by_day.csv", cohort_rows, list(cohort_rows[0].keys()))
    if lag_summary:
        _stage("writing csv", "bouton_soma_lag_summary_by_day")
        write_csv_rows(result_root / "csv" / "bouton_soma_lag_summary_by_day.csv", lag_summary, list(lag_summary[0].keys()))
    if activity_probability_rows:
        _stage("plotting", "activity probability")
        plot_state_activity_probability(
            activity_probability_rows,
            figure_root,
            comparison_rows=activity_probability_comparison_rows,
            cohort_label="all",
            state_order=analysis_state_order,
        )
        for cohort_name in ("all", "responsive", "nonresponsive"):
            cohort_rows = cohort_lag_rows.get(cohort_name, [])
            if not cohort_rows:
                continue
            cohort_csv_dir = ensure_dir(result_root / "csv" / "cohort" / cohort_name)
            if write_detailed_csv:
                write_csv_rows(cohort_csv_dir / "bouton_soma_lag_scan_by_roi.csv", cohort_rows, list(cohort_rows[0].keys()))
            cohort_lag_summary_rows = lag_summary_rows(cohort_rows)
            if cohort_lag_summary_rows:
                write_csv_rows(cohort_csv_dir / "bouton_soma_lag_summary_by_day.csv", cohort_lag_summary_rows, list(cohort_lag_summary_rows[0].keys()))
    if coincidence_rows and write_general_tables and write_detailed_csv:
        _stage("writing csv", "general soma_bouton_coincidence_by_roi")
        write_csv_rows(general_csv_root / "soma_bouton_coincidence_by_roi.csv", coincidence_rows, list(coincidence_rows[0].keys()))
    if coincidence_summary_rows:
        _stage("writing csv", "soma_bouton_coincidence_by_day")
        write_csv_rows(result_root / "csv" / "soma_bouton_coincidence_by_day.csv", coincidence_summary_rows, list(coincidence_summary_rows[0].keys()))
        for cohort_name in ("all", "responsive", "nonresponsive"):
            cohort_rows = cohort_coincidence_summary.get(cohort_name, [])
            if not cohort_rows:
                continue
            cohort_csv_dir = ensure_dir(result_root / "csv" / "cohort" / cohort_name)
            write_csv_rows(cohort_csv_dir / "soma_bouton_coincidence_by_day.csv", cohort_rows, list(cohort_rows[0].keys()))
    if visual_response_rows and write_general_tables:
        _stage("writing csv", "general visual_response_by_roi")
        write_csv_rows(general_csv_root / "visual_response_by_roi.csv", visual_response_rows, ["expid", "mode", "animal_id", "date", "day_id", "channel", "compartment", "roi_index", "roi_id", "unit_id", "roi_key", "soma_id", "bouton_id", "global_soma_id", "global_bouton_id", "response_metric", "event_detection_method", "test_choice", "source_label", "source_path", "available", "comparison", "statistic", "effect_size", "lower_ci", "upper_ci", "raw_pvalue", "adjusted_pvalue", "n_visual_values", "n_blank_values", "mean_visual", "mean_blank", "delta", "paired_stimulus_values", "blank_reference_values", "visual_trial_labels", "blank_trial_labels", "significant", "star", "responsive", "cohort", "cohort_requested"])
    if visual_response_day_rows and write_general_tables:
        _stage("writing csv", "general visual_response_by_day")
        write_csv_rows(general_csv_root / "visual_response_by_day.csv", visual_response_day_rows, list(visual_response_day_rows[0].keys()))

    if not poster_ready_only:
        _stage("plotting", "state activity")
        for cohort_name in ("all", "responsive", "nonresponsive"):
            cohort_rows = cohort_activity_rows.get(cohort_name, [])
            if not cohort_rows:
                continue
            cohort_plot_rows = _ungrouped_state_plot_rows(cohort_rows)
            if not cohort_plot_rows:
                continue
            plot_state_activity(
                cohort_plot_rows,
                figure_root,
                comparison_rows=cohort_state_comparison_rows.get(cohort_name, []),
                cohort_label=cohort_name,
                state_order=analysis_state_order,
            )
            _stage("plotting", f"state event frequency - {cohort_name}")
            plot_state_event_frequency(
                cohort_plot_rows,
                figure_root,
                comparison_rows=cohort_state_event_comparison_rows.get(cohort_name, []),
                cohort_label=cohort_name,
                state_order=analysis_state_order,
            )
            _stage("plotting", f"axon-soma correlation - {cohort_name}")
            plot_state_correlation(
                _state_plot_rows_for_branch(roi_split_results, cohort_correlation_summary.get(cohort_name, []), cohort_name, prefer_subject_rows=False),
                figure_root,
                comparison_rows=cohort_state_comparison_rows.get(cohort_name, []),
                cohort_label=cohort_name,
                state_order=analysis_state_order,
                title="Axon-soma correlation",
                output_stem="axon_soma_state_summary_boxplots_correlation",
            )
            _stage("plotting", f"soma-soma correlation - {cohort_name}")
            plot_state_correlation(
                _state_plot_rows_for_branch(roi_split_results, cohort_soma_pairwise_summary.get(cohort_name, []), cohort_name, prefer_subject_rows=False),
                figure_root,
                cohort_label=cohort_name,
                state_order=analysis_state_order,
                title="Soma-soma correlation",
                output_stem="soma_pairwise_state_summary_boxplots_correlation",
            )
            _stage("plotting", f"axon-axon correlation - {cohort_name}")
            plot_state_correlation(
                _state_plot_rows_for_branch(roi_split_results, cohort_bouton_pairwise_summary.get(cohort_name, []), cohort_name, prefer_subject_rows=False),
                figure_root,
                cohort_label=cohort_name,
                state_order=analysis_state_order,
                title="Axon-axon correlation",
                output_stem="axon_axon_state_summary_boxplots_correlation",
            )
        for cohort_name in ("all", "responsive", "nonresponsive"):
            cohort_rows = cohort_lag_rows.get(cohort_name, [])
            if not cohort_rows:
                continue
            _stage("plotting", f"lag heatmap - {cohort_name}")
            lag_rows = annotate_rows_with_split_group(cohort_rows, roi_split_results.get("membership_rows", []))
            plot_lag_heatmap(lag_rows, figure_root, cohort_label=cohort_name)
        from analysis.shared.plots.roi_split import plot_roi_split_bundle_figure

        roi_split_bundles = roi_split_results.get("bundles", []) if isinstance(roi_split_results, dict) else []
        for plot_idx, bundle in enumerate(roi_split_bundles, start=1):
            if not isinstance(bundle, dict) or not bundle:
                continue
            roi_type = str(bundle.get("roi_type") or "roi").strip().lower() or "roi"
            split_name = str(bundle.get("split_name") or "split").strip().lower() or "split"
            compartment = str(bundle.get("compartment") or "").strip().lower() or "all"
            _stage("plotting", f"roi split figures - {roi_type} - {compartment} - {split_name}")
            try:
                figure_bundle = dict(bundle)
                figure_bundle["compartment"] = ""
                plot_roi_split_bundle_figure(figure_bundle, figure_root)
            except Exception as exc:
                logger.exception("Failed to create roi split figure %s/%s/%s", roi_type, compartment, split_name)
                continue
        if coincidence_rows and (general_output_root is None or generate_shared_general_figures):
            _stage("plotting", "soma-bouton coincidence examples")
            coincidence_example_figures = _generate_coincidence_example_figures(
                coincidence_rows,
                result_root=(shared_general_root or figure_root),
                repo_root=repo_root,
                coincidence_example_top_n=coincidence_example_top_n,
                coincidence_example_max_total=coincidence_example_max_total,
                soma_channel=int(config["soma_channel"]),
                bouton_channel=int(config["bouton_channel"]),
                default_event_detection_method=event_detection_method,
            )
        if visual_response_rows and (general_output_root is None or generate_shared_general_figures):
            visual_response_fig_dir = ensure_dir((shared_general_root or figure_root) / "visual_response")
            for compartment in ("soma", "bouton"):
                compartment_rows = [row for row in visual_response_rows if str(row.get("compartment") or "") == compartment]
                if not compartment_rows:
                    continue
                compartment_dir = ensure_dir(visual_response_fig_dir / compartment)
                for cohort in ("all", "responsive", "nonresponsive"):
                    cohort_rows = compartment_rows if cohort == "all" else [row for row in compartment_rows if str(row.get("cohort") or "nonresponsive") == cohort]
                    cohort_dir = ensure_dir(compartment_dir / cohort)
                    plot_visual_response_boxplot_figure(
                        {"rows": cohort_rows},
                        cohort_dir,
                        output_name="visual_response_movie_vs_blank.svg",
                        title=f"{compartment.capitalize()} visual response - {cohort.capitalize()}",
                        cohort_label=cohort,
                        kind=compartment,
                    )
                    if bool(config.get("generate_visual_response_entity_figures", True)):
                        render_visual_response_entity_figures(
                        cohort_rows,
                        cohort_dir / "entities",
                        cohort_label=cohort,
                        kind=compartment,
                    )
        if bool(config.get("generate_dff_heatmaps", True)) and transition_contexts and (general_output_root is None or generate_shared_general_figures):
            _stage("plotting", "soma/bouton dF/F heatmaps")
            heatmap_records = records_from_soma_contexts(
                transition_contexts,
                [state for states in selected_states_by_mode.values() for state in states],
                [row for bundle in roi_split_bundles if str(bundle.get("branch_name") or "") == "activity_frequency_split" for row in bundle.get("membership_rows", []) if isinstance(row, Mapping)],
                event_detection_method,
            )
            dff_heatmap_files = render_dff_heatmaps(
                heatmap_records,
                (shared_general_root or figure_root) / "dff_heatmaps" / "examples",
                event_detection_method=event_detection_method,
                max_rois_per_class=int(config.get("dff_heatmap_max_rois_per_class", 2)),
                representative_only=True,
                max_trace_points=config.get("dff_heatmap_max_trace_points"),
                output_formats=tuple(config.get("dff_heatmap_output_formats") or ("svg", "png")),
            )
            dff_heatmap_files = list(dff_heatmap_files)
        if not poster_ready_only and mixed_model_results:
            mixed_model_fig_dir = ensure_dir(figure_root / "mixed_model")
            mixed_model_validation = {}
            for cohort_name in ("all", "responsive", "nonresponsive"):
                cohort_results = mixed_model_results.get(cohort_name, {})
                if not isinstance(cohort_results, dict) or not cohort_results:
                    mixed_model_validation[cohort_name] = {"status": "skipped", "reason": "cohort has no model results"}
                    continue
                for compartment_key, compartment_results in cohort_results.items():
                    if not isinstance(compartment_results, dict):
                        mixed_model_validation[f"{cohort_name}/{compartment_key}"] = {"status": "skipped", "reason": "compartment results are invalid"}
                        continue
                    for scope_key in ("selected_state",):
                        branch = compartment_results.get(scope_key, {})
                        branch_name = f"{cohort_name}/{compartment_key}/{scope_key}"
                        issues = _mixed_model_branch_validation_issues(branch_name, branch)
                        mixed_model_validation[branch_name] = {"status": "ok" if not issues else "skipped", "issues": issues}
                        if issues:
                            for issue in issues:
                                _stage("skipped mixed-model figure", issue)
                            continue
                        cohort_dir = ensure_dir(mixed_model_fig_dir / cohort_name)
                        compartment_dir = ensure_dir(cohort_dir / compartment_key)
                        scope_label = scope_key.replace("_", " ")
                        mixed_model_payload = {
                            "analysis_state_selection": {
                                "state_comparison_states": list(analysis_state_order),
                                "compartment_states": list(analysis_state_order),
                            },
                            "analysis_compartment": compartment_key,
                            "mixed_model": branch,
                        }
                        plot_mixed_model_forest_figure(
                            mixed_model_payload,
                            compartment_dir,
                            output_name=f"mixed_model_{cohort_name}_{compartment_key}_{scope_key}_forest.svg",
                            title=f"Mixed-model fixed effects - {cohort_name} - {compartment_key} - {scope_label}",
                            model_key="mixed_model",
                        )
                        plot_mixed_model_predicted_means_figure(
                            mixed_model_payload,
                            compartment_dir,
                            output_name=f"mixed_model_{cohort_name}_{compartment_key}_{scope_key}_predicted_means.svg",
                            title=f"Mixed-model predicted means - {cohort_name} - {compartment_key} - {scope_label}",
                            model_key="mixed_model",
                        )
                        plot_mixed_model_contrasts_checkpoint(
                            mixed_model_payload,
                            compartment_dir,
                            scope=scope_key,
                            output_name=f"mixed_model_{cohort_name}_{compartment_key}_{scope_key}_contrasts.svg",
                            title=f"Mixed-model contrasts - {cohort_name} - {compartment_key} - {scope_label}",
                            model_key="mixed_model",
                        )

    poster_ready_figures: List[str] = []
    poster_ready_errors: List[str] = []
    blank_preset_activity_rows: List[Dict[str, Any]] = []
    movie_preset_activity_rows: List[Dict[str, Any]] = []
    blank_preset_comparison_rows: List[Dict[str, Any]] = []
    movie_preset_comparison_rows: List[Dict[str, Any]] = []
    poster_output_dir = figure_root / "poster_ready"
    if bool(config.get("generate_poster_ready_figures", True)):
        poster_output_dir = _soma_poster_ready_root(config, repo_root)
        preset_name = str(config.get("comparison_preset_name") or "default").strip() or "default"
        if poster_output_dir.name != preset_name:
            poster_output_dir = poster_output_dir / preset_name
        poster_output_dir = ensure_dir(poster_output_dir)
        blank_owner_preset = "blank_state_comparisons"
        blank_owner_dir = poster_output_dir.parent / blank_owner_preset
        combined_output_dir = poster_output_dir.parent / "combined"

        def _state_values_from_rows(rows: Sequence[Dict[str, Any]], value_key: str = "mean") -> Dict[str, List[float]]:
            grouped: Dict[str, Dict[str, List[float]]] = {}
            for row in rows:
                state = canonical_state_label(row.get("state") or row.get("state_label") or row.get("state_display") or "")
                if not state:
                    continue
                value = row.get(value_key)
                try:
                    value_f = float(value)
                except Exception:
                    continue
                if not np.isfinite(value_f):
                    continue
                compartment = str(row.get("compartment") or "").strip().lower()
                if compartment == "soma":
                    unit_id = str(row.get("global_soma_id") or "").strip()
                elif compartment == "bouton":
                    unit_id = str(row.get("global_bouton_id") or "").strip()
                else:
                    unit_id = str(row.get("global_soma_id") or row.get("global_bouton_id") or "").strip()
                if not unit_id:
                    continue
                grouped.setdefault(state, {}).setdefault(unit_id, []).append(value_f)
            return {state: [float(np.nanmean(values)) for values in unit_map.values() if values] for state, unit_map in grouped.items()}

        def _state_sample_sizes_from_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
            grouped: Dict[str, set[str]] = {}
            for row in rows:
                state = canonical_state_label(row.get("state") or row.get("state_label") or row.get("state_display") or "")
                if not state:
                    continue
                compartment = str(row.get("compartment") or "").strip().lower()
                if compartment == "soma":
                    unit_id = str(row.get("global_soma_id") or "").strip()
                elif compartment == "bouton":
                    unit_id = str(row.get("global_bouton_id") or "").strip()
                else:
                    unit_id = str(row.get("global_soma_id") or row.get("global_bouton_id") or "").strip()
                if not unit_id:
                    continue
                grouped.setdefault(state, set()).add(unit_id)
            return {state: len(roi_ids) for state, roi_ids in grouped.items()}

        def _state_row_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            unit_keys = []
            state_keys = []
            cohort_keys = []
            raw_count = 0
            non_nan_count = 0
            for row in rows:
                raw_count += 1
                state = canonical_state_label(row.get("state") or row.get("state_label") or row.get("state_display") or "")
                if state:
                    state_keys.append(state)
                cohort = str(row.get("cohort") or "").strip().lower()
                if cohort:
                    cohort_keys.append(cohort)
                compartment = str(row.get("compartment") or "").strip().lower()
                if compartment == "soma":
                    unit_id = str(row.get("global_soma_id") or "").strip()
                elif compartment == "bouton":
                    unit_id = str(row.get("global_bouton_id") or "").strip()
                else:
                    unit_id = str(row.get("global_soma_id") or row.get("global_bouton_id") or "").strip()
                if unit_id:
                    unit_keys.append(unit_id)
                try:
                    value = float(row.get("mean"))
                except Exception:
                    continue
                if np.isfinite(value):
                    non_nan_count += 1
            return {
                "raw_count": raw_count,
                "non_nan_count": non_nan_count,
                "unique_roi_count": len(set(unit_keys)),
                "states": list(dict.fromkeys(state_keys)),
                "cohorts": list(dict.fromkeys(cohort_keys)),
            }
        poster_state_order = list(analysis_state_order)
        blank_state_order = ["quiet_awake_blank", "nrem_blank", "rem_blank"]
        movie_state_order = ["quiet_awake_movies", "nrem_movies", "rem_movies"]
        mixed_model_contrast_p_source = str(config.get("mixed_model_contrast_p_source") or "classical")
        preset_result_root = resolve_repo_path(config.get("comparison_output_root") or config.get("result_root") or DEFAULT_CONFIG["result_root"], repo_root)

        def _load_preset_csv_rows(preset_name: str, csv_name: str) -> List[Dict[str, Any]]:
            rows = load_comparison_preset_csv_rows(preset_result_root, preset_name, csv_name, logger=logger)
            if rows:
                logger.info(
                    "poster source: preset=%s csv=%s source=preset rows=%d",
                    preset_name,
                    csv_name,
                    len(rows),
                )
                return rows

            # Older and staged soma runs keep the canonical tables in the
            # shared analysis/csv directory rather than duplicating them in
            # every preset directory.  Reuse those rows after restricting
            # them to the requested blank/movie state family.
            fallback_path = general_csv_root / csv_name
            if not fallback_path.exists():
                logger.warning(
                    "poster source unavailable: preset=%s csv=%s fallback=%s",
                    preset_name,
                    csv_name,
                    fallback_path,
                )
                return []
            fallback_rows = _filter_poster_preset_rows(read_csv_rows(fallback_path), preset_name, csv_name)
            logger.info(
                "poster source: preset=%s csv=%s source=general_csv rows=%d path=%s",
                preset_name,
                csv_name,
                len(fallback_rows),
                fallback_path,
            )
            return fallback_rows

        def _load_all_state_comparison_rows(csv_name: str) -> List[Dict[str, Any]]:
            return load_all_state_comparison_rows(preset_result_root, csv_name, logger=logger)

        blank_preset_activity_rows = _assign_visual_response_cohorts(_load_preset_csv_rows("blank_state_comparisons", "state_activity_by_experiment.csv"), visual_response_rows)
        movie_preset_activity_rows = _assign_visual_response_cohorts(_load_preset_csv_rows("movies_state_comparisons", "state_activity_by_experiment.csv"), visual_response_rows)
        blank_preset_comparison_rows = _assign_visual_response_cohorts(_load_preset_csv_rows("blank_state_comparisons", "state_comparisons_movie.csv"), visual_response_rows)
        movie_preset_comparison_rows = _assign_visual_response_cohorts(_load_preset_csv_rows("movies_state_comparisons", "state_comparisons_movie.csv"), visual_response_rows)
        for source_name, source_preset, source_csv, source_rows in (
            ("blank_activity", "blank_state_comparisons", "state_activity_by_experiment.csv", blank_preset_activity_rows),
            ("movie_activity", "movies_state_comparisons", "state_activity_by_experiment.csv", movie_preset_activity_rows),
            ("blank_comparisons", "blank_state_comparisons", "state_comparisons_movie.csv", blank_preset_comparison_rows),
            ("movie_comparisons", "movies_state_comparisons", "state_comparisons_movie.csv", movie_preset_comparison_rows),
        ):
            logger.info(
                "poster source contract: %s preset=%s csv=%s rows=%d",
                source_name,
                source_preset,
                source_csv,
                len(source_rows),
            )
            if not source_rows:
                logger.warning(
                    "poster source contract unavailable: %s preset=%s csv=%s",
                    source_name,
                    source_preset,
                    source_csv,
                )

        for compartment in ("soma", "bouton"):
            compartment_root = ensure_dir(poster_output_dir / compartment)
            visual_dir = ensure_dir(compartment_root / "visual_response")
            mixed_dir = ensure_dir(compartment_root / "mixed_model")
            blank_root = poster_output_dir if preset_name == blank_owner_preset else blank_owner_dir
            blank_dir = ensure_dir(blank_root / compartment / "blank_movie_states")
            paired_dir = ensure_dir(blank_root / compartment / "paired_state_summary")
            if preset_name != blank_owner_preset:
                for stale_dir in (
                    poster_output_dir / compartment / "blank_movie_states",
                    poster_output_dir / compartment / "paired_state_summary",
                ):
                    if stale_dir.exists():
                        shutil.rmtree(stale_dir)
            compartment_visual_rows = [row for row in visual_response_rows if str(row.get("compartment") or "") == compartment]
            if compartment_visual_rows:
                visual_path = write_visual_response_poster_figure(
                    output_dir=visual_dir,
                    entity_label=compartment,
                    visual_response_rows=compartment_visual_rows,
                    output_stem=f"{compartment}_visual_response_poster_ready",
                )
                if visual_path:
                    poster_ready_figures.append(str(visual_path))
            responsive_rows = [row for row in cohort_activity_rows.get("responsive", []) if str(row.get("compartment") or "") == compartment]
            nonresponsive_rows = [row for row in cohort_activity_rows.get("nonresponsive", []) if str(row.get("compartment") or "") == compartment]
            responsive_values = _state_values_from_rows(responsive_rows)
            nonresponsive_values = _state_values_from_rows(nonresponsive_rows)
            responsive_sample_sizes = _state_sample_sizes_from_rows(responsive_rows)
            nonresponsive_sample_sizes = _state_sample_sizes_from_rows(nonresponsive_rows)
            blank_responsive_values = {state: values for state, values in responsive_values.items() if state in blank_state_order}
            blank_nonresponsive_values = {state: values for state, values in nonresponsive_values.items() if state in blank_state_order}
            movie_responsive_values = {state: values for state, values in responsive_values.items() if state in movie_state_order}
            movie_nonresponsive_values = {state: values for state, values in nonresponsive_values.items() if state in movie_state_order}
            blank_responsive_sample_sizes = {state: count for state, count in responsive_sample_sizes.items() if state in blank_state_order}
            blank_nonresponsive_sample_sizes = {state: count for state, count in nonresponsive_sample_sizes.items() if state in blank_state_order}
            movie_responsive_sample_sizes = {state: count for state, count in responsive_sample_sizes.items() if state in movie_state_order}
            movie_nonresponsive_sample_sizes = {state: count for state, count in nonresponsive_sample_sizes.items() if state in movie_state_order}
            if responsive_values or nonresponsive_values:
                print(f"[poster] {compartment} responsive blank/movie n summary = {_state_row_summary([row for row in responsive_rows if canonical_state_label(row.get('state') or row.get('state_label') or row.get('state_display') or '') in blank_state_order + movie_state_order])}", file=sys.stderr)
                print(f"[poster] {compartment} nonresponsive blank/movie n summary = {_state_row_summary([row for row in nonresponsive_rows if canonical_state_label(row.get('state') or row.get('state_label') or row.get('state_display') or '') in blank_state_order + movie_state_order])}", file=sys.stderr)
                mixed_path = write_state_mixed_model_poster_figure(
                    output_dir=mixed_dir,
                    entity_label=compartment,
                    responsive_state_values=responsive_values,
                    nonresponsive_state_values=nonresponsive_values,
                    mixed_model_rows={
                        "responsive": mixed_model_results.get("responsive", {}).get(compartment, {}).get("selected_state", {}),
                        "nonresponsive": mixed_model_results.get("nonresponsive", {}).get(compartment, {}).get("selected_state", {}),
                    },
                    state_order=poster_state_order,
                    output_stem=f"{compartment}_state_mixed_model_poster_ready",
                    title="Quiet blank vs sleep states",
                    preferred_response_keys=("mean_activity", "mean"),
                    mixed_model_contrast_p_source=str(config.get("mixed_model_contrast_p_source") or "classical"),
                )
                if mixed_path:
                    poster_ready_figures.append(str(mixed_path))
                frequency_responsive_values = _state_values_from_rows(responsive_rows, "event_frequency_per_min")
                frequency_nonresponsive_values = _state_values_from_rows(nonresponsive_rows, "event_frequency_per_min")
                if frequency_responsive_values or frequency_nonresponsive_values:
                    frequency_path = write_state_mixed_model_poster_figure(
                        output_dir=mixed_dir,
                        entity_label=compartment,
                        responsive_state_values=frequency_responsive_values,
                        nonresponsive_state_values=frequency_nonresponsive_values,
                        mixed_model_rows={
                            "responsive": mixed_model_results.get("responsive", {}).get(compartment, {}).get("selected_state", {}),
                            "nonresponsive": mixed_model_results.get("nonresponsive", {}).get(compartment, {}).get("selected_state", {}),
                        },
                        state_order=poster_state_order,
                        output_stem=f"{compartment}_frequency_state_mixed_model_poster_ready",
                        title="Quiet blank vs sleep states",
                        preferred_response_keys=("event_frequency_per_min", "frequency"),
                        mixed_model_contrast_p_source=str(config.get("mixed_model_contrast_p_source") or "classical"),
                        response_label="Calcium event frequency (per min)",
                        show_forest_legend=False,
                    )
                    if frequency_path:
                        poster_ready_figures.append(str(frequency_path))
                    combined_path = write_combined_state_mixed_model_poster_figure(
                        output_dir=mixed_dir,
                        entity_label=compartment,
                        dff_mixed_model_rows={
                            "responsive": mixed_model_results.get("responsive", {}).get(compartment, {}).get("selected_state", {}),
                            "nonresponsive": mixed_model_results.get("nonresponsive", {}).get(compartment, {}).get("selected_state", {}),
                        },
                        frequency_mixed_model_rows={
                            "responsive": mixed_model_results.get("responsive", {}).get(compartment, {}).get("selected_state", {}),
                            "nonresponsive": mixed_model_results.get("nonresponsive", {}).get(compartment, {}).get("selected_state", {}),
                        },
                        state_order=poster_state_order,
                        dff_state_values={
                            "responsive": responsive_values,
                            "nonresponsive": nonresponsive_values,
                        },
                        frequency_state_values={
                            "responsive": frequency_responsive_values,
                            "nonresponsive": frequency_nonresponsive_values,
                        },
                        dff_state_sample_sizes={
                            "responsive": responsive_sample_sizes,
                            "nonresponsive": nonresponsive_sample_sizes,
                        },
                        frequency_state_sample_sizes={
                            "responsive": _state_sample_sizes_from_rows(responsive_rows),
                            "nonresponsive": _state_sample_sizes_from_rows(nonresponsive_rows),
                        },
                        output_stem=f"{compartment}_state_mixed_model_side_by_side_poster_ready",
                        mixed_model_contrast_p_source=str(config.get("mixed_model_contrast_p_source") or "classical"),
                        dff_preferred_response_keys=("mean_activity", "mean"),
                        frequency_preferred_response_keys=("event_frequency_per_min", "frequency"),
                    )
                    if combined_path:
                        poster_ready_figures.append(str(combined_path))
            responsive_significant_states = set()
            nonresponsive_significant_states = set()
            for cohort_label, source, target in (
                ("responsive", mixed_model_results.get("responsive", {}).get(compartment, {}).get("selected_state", {}), responsive_significant_states),
                ("nonresponsive", mixed_model_results.get("nonresponsive", {}).get(compartment, {}).get("selected_state", {}), nonresponsive_significant_states),
            ):
                selected_rows = _select_mixed_model_rows(source, preferred_response_keys=("mean_activity", "mean"))
                target.update(_poster_mixed_model_significant_states(selected_rows))
            responsive_comparison_rows = [
                row for row in cohort_state_comparison_rows.get("responsive", [])
                if str(row.get("compartment") or "all").strip().lower() in {"all", compartment}
            ]
            nonresponsive_comparison_rows = [
                row for row in cohort_state_comparison_rows.get("nonresponsive", [])
                if str(row.get("compartment") or "all").strip().lower() in {"all", compartment}
            ]
            blank_comparison_rows = [
                row for row in blank_preset_comparison_rows
                if str(row.get("compartment") or "all").strip().lower() in {"all", compartment}
            ]
            movie_comparison_rows = [
                row for row in movie_preset_comparison_rows
                if str(row.get("compartment") or "all").strip().lower() in {"all", compartment}
            ]
            paired_rows_by_preset = {
                "blank": [row for row in blank_preset_activity_rows if str(row.get("compartment") or "").strip().lower() == compartment],
                "movies": [row for row in movie_preset_activity_rows if str(row.get("compartment") or "").strip().lower() == compartment],
            }
            entity_id_column = "global_soma_id" if compartment == "soma" else "global_bouton_id"
            for preset_label, preset_rows, state_prefix in (
                ("blank", paired_rows_by_preset["blank"], "blank"),
                ("movies", paired_rows_by_preset["movies"], "movies"),
            ):
                for comparison_label, paired_states in (
                    ("quiet_awake_vs_nrem", [f"quiet_awake_{state_prefix}", f"nrem_{state_prefix}"]),
                    ("quiet_awake_nrem_rem", [f"quiet_awake_{state_prefix}", f"nrem_{state_prefix}", f"rem_{state_prefix}"]),
                ):
                    paired_values, paired_sample_sizes = paired_state_values_from_rows(
                        preset_rows,
                        state_order=paired_states,
                        entity_id_column=entity_id_column,
                        value_columns=("mean",),
                    )
                    paired_path = write_paired_state_summary_figure(
                        output_dir=paired_dir,
                        entity_label=compartment,
                        state_values=paired_values,
                        state_order=paired_states,
                        sample_sizes=paired_sample_sizes,
                        output_stem=f"{compartment}_{preset_label}_{comparison_label}_paired_state_summary",
                        title=f"{preset_label.capitalize()} {comparison_label.replace('_', ' ')}",
                    )
                    if paired_path:
                        poster_ready_figures.append(str(paired_path))
            responsive_significant_states.update(_significant_state_labels_from_comparison_rows(responsive_comparison_rows))
            nonresponsive_significant_states.update(_significant_state_labels_from_comparison_rows(nonresponsive_comparison_rows))
            responsive_significant_states.update(_significant_state_labels_from_comparison_rows(blank_comparison_rows))
            responsive_significant_states.update(_significant_state_labels_from_comparison_rows(movie_comparison_rows))
            nonresponsive_significant_states.update(_significant_state_labels_from_comparison_rows(blank_comparison_rows))
            nonresponsive_significant_states.update(_significant_state_labels_from_comparison_rows(movie_comparison_rows))
            blank_path = write_blank_movie_state_boxplot_figure(
                output_dir=blank_dir,
                entity_label=compartment,
                responsive_blank_values=blank_responsive_values,
                responsive_movie_values=movie_responsive_values,
                nonresponsive_blank_values=blank_nonresponsive_values,
                nonresponsive_movie_values=movie_nonresponsive_values,
                blank_state_order=blank_state_order,
                movie_state_order=movie_state_order,
                responsive_blank_sample_sizes=blank_responsive_sample_sizes,
                responsive_movie_sample_sizes=movie_responsive_sample_sizes,
                nonresponsive_blank_sample_sizes=blank_nonresponsive_sample_sizes,
                nonresponsive_movie_sample_sizes=movie_nonresponsive_sample_sizes,
                responsive_significant_states=sorted(responsive_significant_states),
                nonresponsive_significant_states=sorted(nonresponsive_significant_states),
                responsive_comparison_rows=blank_comparison_rows + movie_comparison_rows,
                nonresponsive_comparison_rows=blank_comparison_rows + movie_comparison_rows,
                output_stem=f"{compartment}_blank_movie_states_poster_ready",
                title="Blank vs movie states",
            )
            if blank_path:
                poster_ready_figures.append(str(blank_path))
            frequency_blank_responsive_values = {state: values for state, values in _state_values_from_rows(responsive_rows, "event_frequency_per_min").items() if state in blank_state_order}
            frequency_blank_nonresponsive_values = {state: values for state, values in _state_values_from_rows(nonresponsive_rows, "event_frequency_per_min").items() if state in blank_state_order}
            frequency_movie_responsive_values = {state: values for state, values in _state_values_from_rows(responsive_rows, "event_frequency_per_min").items() if state in movie_state_order}
            frequency_movie_nonresponsive_values = {state: values for state, values in _state_values_from_rows(nonresponsive_rows, "event_frequency_per_min").items() if state in movie_state_order}
            if frequency_blank_responsive_values or frequency_movie_responsive_values or frequency_blank_nonresponsive_values or frequency_movie_nonresponsive_values:
                frequency_blank_path = write_blank_movie_state_boxplot_figure(
                    output_dir=blank_dir,
                    entity_label=compartment,
                    responsive_blank_values=frequency_blank_responsive_values,
                    responsive_movie_values=frequency_movie_responsive_values,
                    nonresponsive_blank_values=frequency_blank_nonresponsive_values,
                    nonresponsive_movie_values=frequency_movie_nonresponsive_values,
                    blank_state_order=blank_state_order,
                    movie_state_order=movie_state_order,
                    output_stem=f"{compartment}_frequency_blank_movie_states_poster_ready",
                    title="Blank vs movie calcium frequency",
                )
                if frequency_blank_path:
                    poster_ready_figures.append(str(frequency_blank_path))
            blank_expected_states = [state for state in blank_state_order if "rem" not in state]
            movie_expected_states = [state for state in movie_state_order if "rem" not in state]
            blank_missing_states = [state for state in blank_expected_states if state not in blank_responsive_values and state not in blank_nonresponsive_values]
            movie_missing_states = [state for state in movie_expected_states if state not in movie_responsive_values and state not in movie_nonresponsive_values]
            if blank_missing_states or movie_missing_states:
                poster_ready_errors.append(
                    f"[ERROR] {compartment} blank/movie poster missing states: blank_missing={blank_missing_states or '[]'}; movie_missing={movie_missing_states or '[]'}"
                )

            correlation_dir = ensure_dir(combined_output_dir / compartment / "correlation")
            stale_correlation_dir = poster_output_dir / compartment / "correlation"
            if stale_correlation_dir.exists():
                shutil.rmtree(stale_correlation_dir)
            all_correlation_path: str | None = None
            for cohort_name in ("all", "responsive", "nonresponsive"):
                if cohort_name == "all":
                    cohort_rows = list(_load_all_state_comparison_rows("cohort/all/bouton_soma_correlation_by_day.csv"))
                    cohort_soma_pairwise_rows = list(_load_all_state_comparison_rows("cohort/all/soma_pairwise_correlation_by_day.csv"))
                    cohort_bouton_pairwise_rows = list(_load_all_state_comparison_rows("cohort/all/bouton_pairwise_correlation_by_day.csv"))
                else:
                    cohort_rows = list(cohort_correlation_rows.get(cohort_name, []))
                    cohort_soma_pairwise_rows = list(cohort_soma_pairwise_summary.get(cohort_name, []))
                    cohort_bouton_pairwise_rows = list(cohort_bouton_pairwise_summary.get(cohort_name, []))
                if cohort_rows:
                    cohort_summary_rows = cohort_rows if cohort_name == "all" else correlation_summary_rows(cohort_rows)
                    if cohort_summary_rows:
                        comparison_rows = [
                            row for row in cohort_state_comparison_rows.get(cohort_name, [])
                            if str(row.get("compartment") or "all").strip().lower() in {"all", compartment}
                        ]
                        correlation_path = write_correlation_poster_figure(
                            output_dir=ensure_dir(correlation_dir / cohort_name),
                            entity_label=compartment,
                            correlation_rows=cohort_summary_rows,
                            comparison_rows=comparison_rows,
                            output_stem=f"{compartment}_state_summary_boxplots_correlation_poster_ready",
                            title="Correlation summaries",
                            figure_label="Axon-soma",
                        )
                        if correlation_path:
                            poster_ready_figures.append(str(correlation_path))
                            if cohort_name == "all":
                                all_correlation_path = str(correlation_path)
                if cohort_soma_pairwise_rows:
                    soma_pairwise_path = write_correlation_poster_figure(
                        output_dir=ensure_dir(correlation_dir / cohort_name / "soma_pairwise"),
                        entity_label="soma",
                        correlation_rows=cohort_soma_pairwise_rows,
                        output_stem="soma_pairwise_state_summary_boxplots_correlation_poster_ready",
                        title="Correlation summaries",
                        figure_label="Soma-soma",
                    )
                    if soma_pairwise_path:
                        poster_ready_figures.append(str(soma_pairwise_path))
                if cohort_bouton_pairwise_rows:
                    bouton_pairwise_path = write_correlation_poster_figure(
                        output_dir=ensure_dir(correlation_dir / cohort_name / "bouton_pairwise"),
                        entity_label="bouton",
                        correlation_rows=cohort_bouton_pairwise_rows,
                        output_stem="axon_axon_state_summary_boxplots_correlation_poster_ready",
                        title="Correlation summaries",
                        figure_label="Axon-axon",
                    )
                    if bouton_pairwise_path:
                        poster_ready_figures.append(str(bouton_pairwise_path))
            if compartment == "bouton":
                combined_path = write_blank_movie_and_correlation_poster_figure(
                    output_dir=blank_dir,
                    entity_label=compartment,
                    responsive_blank_values=blank_responsive_values,
                    responsive_movie_values=movie_responsive_values,
                    nonresponsive_blank_values=blank_nonresponsive_values,
                    nonresponsive_movie_values=movie_nonresponsive_values,
                    blank_state_order=blank_state_order,
                    movie_state_order=movie_state_order,
                    responsive_blank_sample_sizes=blank_responsive_sample_sizes,
                    responsive_movie_sample_sizes=movie_responsive_sample_sizes,
                    nonresponsive_blank_sample_sizes=blank_nonresponsive_sample_sizes,
                    nonresponsive_movie_sample_sizes=movie_nonresponsive_sample_sizes,
                    responsive_significant_states=sorted(responsive_significant_states),
                    nonresponsive_significant_states=sorted(nonresponsive_significant_states),
                    responsive_comparison_rows=blank_comparison_rows + movie_comparison_rows,
                    nonresponsive_comparison_rows=blank_comparison_rows + movie_comparison_rows,
                    responsive_compartment_significant_states=sorted(responsive_significant_states),
                    nonresponsive_compartment_significant_states=sorted(nonresponsive_significant_states),
                    correlation_rows=_load_all_state_comparison_rows("cohort/all/bouton_soma_correlation_by_day.csv"),
                    correlation_comparison_rows=[
                        row for row in cohort_state_comparison_rows.get("all", [])
                        if str(row.get("compartment") or "all").strip().lower() in {"all", compartment}
                    ],
                    output_stem=f"{compartment}_blank_movie_states_with_correlation_poster_ready",
                    title="Blank vs movie states",
                    correlation_title="Axon-soma correlation summaries",
                )
                if combined_path:
                    poster_ready_figures.append(str(combined_path))

    comparison_preset_name = str(config.get("comparison_preset_name") or "default")
    if not poster_ready_only and bool(config.get("branch_first_figures", True)):
        branch_root = Path(config.get("branch_first_output_root") or result_root)
        branch_results_source = {
            "analysis_state_selection": {
                "state_comparison_states": list(analysis_state_order),
                "basal_apical_states": list(analysis_state_order),
                "compartment_states": list(analysis_state_order),
                "comparison_preset_name": comparison_preset_name,
                "state_modes": list(state_modes),
                "selected_states_by_mode": {mode: list(states) for mode, states in selected_states_by_mode.items()},
            },
            "roi_split": roi_split_results,
        }

        def render_branch_first_leaf_figures(branch_name: str, basis_name: str) -> None:
            leaf_root = branch_leaf_root(branch_root, branch_name, basis_name)
            leaf_results = scoped_branch_results(branch_results_source, branch_name=branch_name, basis_name=basis_name, sleep_expids=config.get("sleep_expids"))
            basis_sleep_expids = config.get("sleep_expids")
            basis_activity_rows = {cohort: scope_rows_for_basis(rows, basis_name, sleep_expids=basis_sleep_expids) for cohort, rows in cohort_activity_rows.items()}
            basis_state_comparison_rows = {cohort: scope_rows_for_basis(rows, basis_name, sleep_expids=basis_sleep_expids) for cohort, rows in cohort_state_comparison_rows.items()}
            basis_state_event_rows = {cohort: scope_rows_for_basis(rows, basis_name, sleep_expids=basis_sleep_expids) for cohort, rows in cohort_state_event_comparison_rows.items()}
            basis_correlation_rows = {cohort: scope_rows_for_basis(rows, basis_name, sleep_expids=basis_sleep_expids) for cohort, rows in cohort_correlation_summary.items()}
            basis_soma_pairwise_rows = {cohort: scope_rows_for_basis(rows, basis_name, sleep_expids=basis_sleep_expids) for cohort, rows in cohort_soma_pairwise_summary.items()}
            basis_bouton_pairwise_rows = {cohort: scope_rows_for_basis(rows, basis_name, sleep_expids=basis_sleep_expids) for cohort, rows in cohort_bouton_pairwise_summary.items()}
            basis_lag_rows = {cohort: scope_rows_for_basis(rows, basis_name, sleep_expids=basis_sleep_expids) for cohort, rows in cohort_lag_rows.items()}
            basis_visual_rows = scope_rows_for_basis(visual_response_rows, basis_name, sleep_expids=basis_sleep_expids)
            branch_first_mixed_model_results: Dict[str, Any] = {}
            leaf_roi_split = leaf_results.get("roi_split", {})
            if not isinstance(leaf_roi_split, dict):
                leaf_roi_split = {}
            roi_split_membership_rows = leaf_roi_split.get("membership_rows", [])
            if branch_name in SPLIT_BRANCHES and roi_split_membership_rows:
                require_split_groups(roi_split_membership_rows, branch=branch_name, basis=basis_name)
            leaf_split_metadata = {
                "roi_type": str(leaf_roi_split.get("roi_type") or "").strip(),
                "branch_name": str(leaf_roi_split.get("branch_name") or branch_name).strip(),
                "basis_name": str(leaf_roi_split.get("basis_name") or basis_name).strip(),
                "split_name": str(leaf_roi_split.get("split_name") or "").strip(),
                "split_mode": str(leaf_roi_split.get("split_mode") or "").strip(),
            }

            def _leaf_state_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
                if not rows:
                    return []
                if branch_name in SPLIT_BRANCHES and not roi_split_membership_rows:
                    return []
                if not roi_split_membership_rows:
                    return [dict(row) for row in rows]
                scoped_rows = []
                for row in rows:
                    payload = dict(row)
                    for key, value in leaf_split_metadata.items():
                        if value and not str(payload.get(key) or "").strip():
                            payload[key] = value
                    scoped_rows.append(payload)
                return annotate_rows_with_split_group(scoped_rows, roi_split_membership_rows)

            def _leaf_split_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
                if not rows:
                    return []
                tagged_rows: List[Dict[str, Any]] = []
                for row in rows:
                    payload = dict(row)
                    payload.update(leaf_split_metadata)
                    tagged_rows.append(payload)
                return tagged_rows

            for cohort_name in ("all", "responsive", "nonresponsive"):
                mixed_model_rows = cohort_activity_rows.get(cohort_name, [])
                if not mixed_model_rows:
                    continue
                cohort_results: Dict[str, Any] = {}
                for compartment_key in ("soma", "bouton"):
                    compartment_rows = [row for row in mixed_model_rows if str(row.get("compartment") or "") == compartment_key]
                    if not compartment_rows:
                        continue
                    split_result = run_split_family(
                        _leaf_split_rows(compartment_rows),
                        roi_split_membership_rows,
                        response_columns=("mean_activity", "event_frequency_per_min"),
                        state_comparison_states=list(analysis_state_order),
                        shuffle_n=shuffle_n,
                        mixed_model_contrast_p_source=str(config.get("mixed_model_contrast_p_source") or "classical"),
                        state_filter=list(analysis_state_order),
                        vc_level_keys=("unit_id",),
                    )
                    if split_result.get("available"):
                        cohort_results[compartment_key] = {"selected_state": split_result}
                if cohort_results:
                    branch_first_mixed_model_results[cohort_name] = cohort_results

            for cohort_name in ("all", "responsive", "nonresponsive"):
                cohort_rows = basis_activity_rows.get(cohort_name, [])
                plot_rows = (
                    _ungrouped_state_plot_rows(cohort_rows)
                    if branch_name == "pooled" and basis_name == "all"
                    else _state_plot_rows_for_branch(leaf_roi_split, cohort_rows, cohort_name, require_split=branch_name in SPLIT_BRANCHES)
                )
                if not plot_rows:
                    continue
                plot_state_activity(
                    plot_rows,
                    leaf_root,
                    comparison_rows=basis_state_comparison_rows.get(cohort_name, []),
                    cohort_label=cohort_name,
                    state_order=analysis_state_order,
                )
                plot_state_event_frequency(
                    plot_rows,
                    leaf_root,
                    comparison_rows=basis_state_event_rows.get(cohort_name, []),
                    cohort_label=cohort_name,
                    state_order=analysis_state_order,
                )
                plot_state_correlation(
                    _leaf_state_rows(basis_correlation_rows.get(cohort_name, [])),
                    leaf_root,
                    comparison_rows=basis_state_comparison_rows.get(cohort_name, []),
                    cohort_label=cohort_name,
                    state_order=analysis_state_order,
                    title="Axon-soma correlation",
                    output_stem="axon_soma_state_summary_boxplots_correlation",
                )
                plot_state_correlation(
                    _leaf_state_rows(basis_soma_pairwise_rows.get(cohort_name, [])),
                    leaf_root,
                    cohort_label=cohort_name,
                    state_order=analysis_state_order,
                    title="Soma-soma correlation",
                    output_stem="soma_pairwise_state_summary_boxplots_correlation",
                )
                plot_state_correlation(
                    _leaf_state_rows(basis_bouton_pairwise_rows.get(cohort_name, [])),
                    leaf_root,
                    cohort_label=cohort_name,
                    state_order=analysis_state_order,
                    title="Axon-axon correlation",
                    output_stem="axon_axon_state_summary_boxplots_correlation",
                )
            for cohort_name in ("all", "responsive", "nonresponsive"):
                cohort_rows = basis_lag_rows.get(cohort_name, [])
                if not cohort_rows:
                    continue
                plot_lag_heatmap(_leaf_state_rows(cohort_rows), leaf_root, cohort_label=cohort_name)

            roi_split_bundles = leaf_results.get("roi_split", {}).get("bundles", []) if isinstance(leaf_results.get("roi_split", {}), dict) else []
            for bundle in roi_split_bundles:
                if not isinstance(bundle, dict) or not bundle:
                    continue
                roi_type = str(bundle.get("roi_type") or "roi").strip().lower() or "roi"
                split_name = str(bundle.get("split_name") or "split").strip().lower() or "split"
                compartment = str(bundle.get("compartment") or "").strip().lower() or "all"
                _stage("plotting", f"branch-first roi split figures - {branch_name} - {basis_name} - {roi_type} - {compartment} - {split_name}")
                try:
                    figure_bundle = dict(bundle)
                    figure_bundle["compartment"] = ""
                    plot_roi_split_bundle_figure(figure_bundle, leaf_root)
                except Exception as exc:
                    logger.exception("Failed to create branch-first roi split figure %s/%s/%s/%s/%s", branch_name, basis_name, roi_type, compartment, split_name)
                    continue

            if basis_visual_rows and general_output_root is None:
                visual_response_fig_dir = ensure_dir(leaf_root / "visual_response")
                for compartment in ("soma", "bouton"):
                    compartment_rows = [row for row in basis_visual_rows if str(row.get("compartment") or "") == compartment]
                    if not compartment_rows:
                        continue
                    compartment_dir = ensure_dir(visual_response_fig_dir / compartment)
                    for cohort in ("all", "responsive", "nonresponsive"):
                        cohort_rows = compartment_rows if cohort == "all" else [row for row in compartment_rows if str(row.get("cohort") or "nonresponsive") == cohort]
                        if not cohort_rows:
                            continue
                        cohort_dir = ensure_dir(compartment_dir / cohort)
                        plot_visual_response_boxplot_figure(
                            {"rows": cohort_rows},
                            cohort_dir,
                            output_name="visual_response_movie_vs_blank.svg",
                            title=f"{compartment.capitalize()} visual response - {cohort.capitalize()}",
                            cohort_label=cohort,
                            kind=compartment,
                            max_trace_points=config.get("visual_response_entity_max_trace_points"),
                        )
                        if bool(config.get("generate_visual_response_entity_figures", True)):

                            render_visual_response_entity_figures(
                            cohort_rows,
                            cohort_dir / "entities",
                            cohort_label=cohort,
                            kind=compartment,
                            max_trace_points=config.get("visual_response_entity_max_trace_points"),
                            max_figures=config.get("visual_response_entity_max_figures"),
                        )

            if branch_first_mixed_model_results:
                mixed_model_fig_dir = ensure_dir(leaf_root / "mixed_model")
                for cohort_name, cohort_results in branch_first_mixed_model_results.items():
                    if not isinstance(cohort_results, dict) or not cohort_results:
                        continue
                    cohort_dir = ensure_dir(mixed_model_fig_dir / cohort_name)
                    for compartment_key, compartment_results in cohort_results.items():
                        if not isinstance(compartment_results, dict) or not compartment_results:
                            continue
                        compartment_dir = ensure_dir(cohort_dir / compartment_key)
                        for scope_key in ("selected_state",):
                            branch = compartment_results.get(scope_key, {})
                            scope_label = scope_key.replace("_", " ")
                            if not isinstance(branch, dict) or not branch:
                                continue
                            mixed_model_payload = {
                                "analysis_state_selection": dict(leaf_results.get("analysis_state_selection", {})),
                                "analysis_compartment": compartment_key,
                                "mixed_model": branch,
                            }
                            plot_mixed_model_forest_figure(
                                mixed_model_payload,
                                compartment_dir,
                                output_name=f"mixed_model_{cohort_name}_{compartment_key}_{scope_key}_forest.svg",
                                title=f"Mixed-model fixed effects - {cohort_name} - {compartment_key} - {scope_label}",
                                model_key="mixed_model",
                            )
                            plot_mixed_model_predicted_means_figure(
                                mixed_model_payload,
                                compartment_dir,
                                output_name=f"mixed_model_{cohort_name}_{compartment_key}_{scope_key}_predicted_means.svg",
                                title=f"Mixed-model predicted means - {cohort_name} - {compartment_key} - {scope_label}",
                                model_key="mixed_model",
                            )
                            plot_mixed_model_contrasts_checkpoint(
                                mixed_model_payload,
                                compartment_dir,
                                scope=scope_key,
                                output_name=f"mixed_model_{cohort_name}_{compartment_key}_{scope_key}_contrasts.svg",
                                title=f"Mixed-model contrasts - {cohort_name} - {compartment_key} - {scope_label}",
                                model_key="mixed_model",
                            )

        for branch_name, basis_name in iter_branch_basis_leaves(ANALYSIS_BRANCHES, ANALYSIS_BASES):
            if branch_name == "pooled" and basis_name != "all":
                continue
            if figure_root != result_root and branch_name == "pooled" and basis_name == "all":
                continue
            render_branch_first_leaf_figures(branch_name, basis_name)

    canonical_visual_response_lookup = _canonical_visual_response_cohort_map(visual_response_rows)
    missing_visual_response_global_ids = [
        row for row in visual_response_rows
        if str(row.get("compartment") or "") == "soma" and not str(row.get("global_soma_id") or "").strip()
        or str(row.get("compartment") or "") == "bouton" and not str(row.get("global_bouton_id") or "").strip()
    ]
    if missing_visual_response_global_ids:
        sample_rows = []
        for row in missing_visual_response_global_ids[:20]:
            sample_rows.append(
                "|".join(
                    [
                        f"compartment={row.get('compartment')}",
                        f"expid={row.get('expid')}",
                        f"day_id={row.get('day_id')}",
                        f"channel={row.get('channel')}",
                        f"roi_id={row.get('roi_id')}",
                        f"roi_index={row.get('roi_index')}",
                        f"unit_id={row.get('unit_id')}",
                    ]
                )
            )
        print(
            f"[ERROR] {len(missing_visual_response_global_ids)} visual-response rows are missing global_soma_id/global_bouton_id; samples: "
            + "; ".join(sample_rows),
            file=sys.stderr,
        )

    def _missing_global_id_rows(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
        missing: List[Mapping[str, Any]] = []
        for row in rows:
            compartment = str(row.get("compartment") or "").strip().lower()
            if compartment == "soma":
                if not str(row.get("global_soma_id") or "").strip():
                    missing.append(row)
            elif compartment == "bouton":
                if not str(row.get("global_bouton_id") or "").strip():
                    missing.append(row)
        return missing

    missing_activity_global_ids = _missing_global_id_rows(cohort_activity_rows.get("responsive", []) + cohort_activity_rows.get("nonresponsive", []))
    missing_preset_global_ids = _missing_global_id_rows(blank_preset_activity_rows + movie_preset_activity_rows)
    if missing_activity_global_ids or missing_preset_global_ids:
        for label, rows_with_missing in (("activity", missing_activity_global_ids), ("preset", missing_preset_global_ids)):
            if not rows_with_missing:
                continue
            sample_rows = []
            for row in rows_with_missing[:20]:
                sample_rows.append(
                    "|".join(
                        [
                            f'compartment={row.get("compartment")}',
                            f'expid={row.get("expid")}',
                            f'day_id={row.get("day_id")}',
                            f'channel={row.get("channel")}',
                            f'roi_id={row.get("roi_id")}',
                            f'roi_index={row.get("roi_index")}',
                            f'unit_id={row.get("unit_id")}',
                        ]
                    )
                )
            print(
                f"[ERROR] {len(rows_with_missing)} {label} rows are missing compartment-matched global IDs; samples: "
                + "; ".join(sample_rows),
                file=sys.stderr,
            )

    def _visual_response_unique_count(rows: Sequence[Mapping[str, Any]], *, compartment: str | None = None, responsive: bool | None = None) -> int:
        unique_keys: set[tuple[str, str]] = set()
        for row in rows:
            if compartment is not None and str(row.get("compartment") or "") != compartment:
                continue
            row_responsive = canonical_visual_response_lookup.get(_row_roi_lookup_key(row), "nonresponsive") == "responsive"
            if responsive is True and not row_responsive:
                continue
            if responsive is False and row_responsive:
                continue
            unique_keys.add(_row_roi_lookup_key(row))
        return int(len(unique_keys))

    pipeline_token = poster_pipeline_token(config.get("analysis_name") or "soma_bouton_pipeline")
    if bool(config.get("generate_poster_ready_figures", True)):
        prefix_poster_artifacts(poster_output_dir, pipeline_token, preset_name)
        prefix_poster_artifacts(blank_owner_dir, pipeline_token, blank_owner_preset)
        prefix_poster_artifacts(combined_output_dir, pipeline_token, "combined")
    poster_ready_figures = [
        str(path)
        for path in sorted(poster_output_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".svg", ".png", ".pdf"}
    ]

    visual_response_counts = {
        "all": _visual_response_unique_count(visual_response_rows),
        "responsive": _visual_response_unique_count(visual_response_rows, responsive=True),
        "nonresponsive": _visual_response_unique_count(visual_response_rows, responsive=False),
    }
    poster_figure_completeness = build_figure_completeness_report(
        poster_output_dir if bool(config.get("generate_poster_ready_figures", True)) else (figure_root / "poster_ready"),
        poster_ready_figures,
        expected_families=("visual_response", "mixed_model", "state", "correlation") if bool(config.get("generate_poster_ready_figures", True)) else (),
        errors=poster_ready_errors,
    )
    manifest = {
        "config": dict(config),
        "comparison_preset_name": preset_name,
        "job_spec": AnalysisJobSpec(
            pipeline=str(config.get("analysis_name") or "soma_bouton_pipeline"),
            split_type="batches",
            state_basis="overall",
            analysis_type=preset_name,
            cohort="all",
        ).as_dict(),
        "output_artifacts": collect_output_artifacts(result_root),
        "figure_output_root": str(figure_root),
        "analysis_layout_validation": validate_pooled_analysis_layout(result_root),
        "figure_artifacts": collect_output_artifacts(figure_root),
        "figure_inventory": _figure_inventory(figure_root),
        "general_figure_output_root": str(general_figure_root) if general_figure_root is not None else None,
        "general_figure_inventory": _figure_inventory(general_figure_root) if general_figure_root is not None else None,
        "roi_split_metrics": roi_split_metrics,
        "mixed_model_validation": mixed_model_validation if "mixed_model_validation" in locals() else {},
        "poster_figure_completeness": poster_figure_completeness,
        "family_reports": {
            "mixed_model": {"status": "validated", "cohorts": list((mixed_model_validation if "mixed_model_validation" in locals() else {}).keys())},
            "roi_split": {"status": str(roi_split_metrics.get("status")), "row_count": int(roi_split_metrics.get("row_count", 0))},
            "visual_response": {"status": "shared_general" if shared_general_root is not None else "preset_specific", "row_count": len(visual_response_rows)},
        },
        "selected_states_by_mode": selected_states_by_mode_payload,
        "state_modes": state_modes,
        "day_groups": day_groups,
        "dff_heatmap_files": dff_heatmap_files,
        "counts": {
            "experiments": len(experiment_rows),
            "activity_rows": len(activity_rows),
            "transition_event_rows": len(transition_results.get('event_rows', [])),
            "transition_summary_rows": len(transition_results.get('summary_rows', [])),
            "state_comparison_rows_movie": len(state_comparison_summary_rows),
            "state_comparison_rows_sleep": len(sleep_state_comparison_summary_rows),
            "correlation_rows": len(correlation_rows),
            "soma_pairwise_correlation_rows": len(soma_pairwise_rows),
            "bouton_pairwise_correlation_rows": len(bouton_pairwise_rows),
            "coincidence_rows": len(coincidence_rows),
            "coincidence_summary_rows": len(coincidence_summary_rows),
            "coincidence_example_figures": len(coincidence_example_figures),
            "lag_rows": len(lag_rows),
            "visual_response_rows": len(visual_response_rows),
            "visual_response_responsive_rows": visual_response_counts["responsive"],
            "visual_response_nonresponsive_rows": visual_response_counts["nonresponsive"],
            "cohort_activity_rows": {
                cohort_name: len(rows) for cohort_name, rows in cohort_activity_rows.items()
            },
            "cohort_state_comparison_rows": {
                cohort_name: len(rows) for cohort_name, rows in cohort_state_comparison_rows.items()
            },
            "cohort_state_event_comparison_rows": {
                cohort_name: len(rows) for cohort_name, rows in cohort_state_event_comparison_rows.items()
            },
            "roi_split_subject_state_rows": len(roi_split_results.get("subject_state_rows", [])),
            "roi_split_membership_rows": len(roi_split_results.get("membership_rows", [])),
            "roi_split_comparison_rows": len(roi_split_results.get("comparison_rows", [])),
            "roi_split_summary_rows": len(roi_split_results.get("summary_rows", [])),
            "roi_split_bundles": len(roi_split_results.get("bundles", [])),
            "roi_split_branches": len(roi_split_results.get("branches", {})),
            "cohort_correlation_summary_rows": {
                cohort_name: len(rows) for cohort_name, rows in cohort_correlation_summary.items()
            },
            "cohort_coincidence_summary_rows": {
                cohort_name: len(rows) for cohort_name, rows in cohort_coincidence_summary.items()
            },
            "soma_pairwise_summary_rows": len(soma_pairwise_summary),
            "bouton_pairwise_summary_rows": len(bouton_pairwise_summary),
            "cohort_lag_rows": {
                cohort_name: len(rows) for cohort_name, rows in cohort_lag_rows.items()
            },
            "cohort_mixed_model_contrasts": {
                cohort_name: sum(
                    len(branch.get("contrast_rows", []))
                    for compartment_results in cohort_results.values()
                    if isinstance(compartment_results, dict)
                    for branch in compartment_results.values()
                    if isinstance(branch, dict)
                )
                for cohort_name, cohort_results in mixed_model_results.items()
                if isinstance(cohort_results, dict)
            },
        },
        "event_detection_method": str(config.get("event_detection_method") or "amplitude"),
        "family_plan": dict(config.get("family_plan") or {}),
        "visual_response_metric": str(config.get("visual_response_metric") or "mean"),
        "visual_response_cohort": visual_response_cohort,
        "visual_response_trial_types": list(VISUAL_RESPONSE_VISUAL_TRIAL_TYPES),
        "visual_response_blank_trial_type": VISUAL_RESPONSE_BLANK_TRIAL_TYPE,
        "visual_response_family": visual_response_family,
        "visual_response_cohort_ids": {
            "soma": {
                "responsive": list(dict.fromkeys(key[1] for key, cohort in canonical_visual_response_lookup.items() if key[0] == "soma" and cohort == "responsive")),
                "nonresponsive": list(dict.fromkeys(key[1] for key, cohort in canonical_visual_response_lookup.items() if key[0] == "soma" and cohort != "responsive")),
            },
            "bouton": {
                "responsive": list(dict.fromkeys(key[1] for key, cohort in canonical_visual_response_lookup.items() if key[0] == "bouton" and cohort == "responsive")),
                "nonresponsive": list(dict.fromkeys(key[1] for key, cohort in canonical_visual_response_lookup.items() if key[0] == "bouton" and cohort != "responsive")),
            },
        },
        "mixed_model": mixed_model_results,
        "poster_ready_figures": list(poster_ready_figures),
        "coincidence_example_figures": list(coincidence_example_figures),
        "state_transitions": transition_results,
        "union_rows_cache": {
            "path": str(union_cache_path) if union_cache_path is not None else None,
            "status": union_rows_cache_status,
            "elapsed_s": float(union_rows_cache_elapsed_s),
            "union_state_labels_by_mode": union_states_by_mode,
            "row_counts_before_filter": {
                family: len(rows)
                for family, rows in (union_rows_for_shared_output or {}).items()
            },
            "row_counts_after_filter": {
                "activity_rows": len(activity_rows),
                "correlation_rows": len(correlation_rows),
                "soma_pairwise_rows": len(soma_pairwise_rows),
                "bouton_pairwise_rows": len(bouton_pairwise_rows),
                "lag_rows": len(lag_rows),
                "coincidence_rows": len(coincidence_rows),
                "visual_response_rows": len(visual_response_rows),
            },
        },
        "cache_scopes": {
            "source": "superset_reusable",
            "analysis_tables": "superset_reusable_where_state_filterable",
            "shuffle": "reusable_when_metadata_matches",
            "analysis_results": "preset_specific",
            "figures": "shared_only_when_inputs_match",
        },
        "cache_summary": {
            "analysis_run_cache_path": str(analysis_run_cache_file),
            "analysis_results_cache_path": str(analysis_results_cache_file),
            "analysis_results_cache_reused": False,
            "analysis_results_cache_status": str(analysis_results_cache_status),
            "analysis_results_cache_key": analysis_cache_meta_hash(analysis_results_meta),
            "scope_reuse": scope_reuse_summary,
            "analysis_tables_cache_path": str(analysis_tables_cache_file),
            "analysis_tables_cache_reused": False,
            "analysis_tables_cache_status": str(analysis_tables_cache_status),
            "analysis_tables_cache_key": analysis_cache_meta_hash(analysis_results_meta),
            "pairwise_family_cache_status": str(pairwise_family_cache_status),
            "coincidence_family_cache_path": str(coincidence_family_cache_file),
            "coincidence_family_cache_reused": False,
            "source_cache_path": str(source_cache_file),
            "shared_shuffle_cache_path": str(shared_shuffle_cache_file),
            "shuffle_dataset_path": str(shuffle_dataset_file) if shuffle_dataset_file is not None else "",
            "source_cache_available": bool(source_cache_file.exists()),
            "shared_shuffle_cache_reused": not bool(shared_shuffle_cache_rebuilt),
            "shared_shuffle_cache_status": str(shared_shuffle_cache_status),
            "shared_shuffle_cache_entries": len(shared_shuffle_cache.get("entries", {})),
            "shared_null_result_stats": dict(shared_shuffle_cache.get("null_result_stats", {})),
            "shared_schedule_stats": dict(shared_shuffle_cache.get("schedule_stats", {})),
            "pairwise_diagnostics": dict(shared_shuffle_cache.get("pairwise_diagnostics", {})),
            "null_batch_diagnostics": dict(shared_shuffle_cache.get("null_batch_diagnostics", {})),
            "experiment_checkpoints": dict(shared_shuffle_cache.get("experiment_checkpoints", {})),
        },
        "runtime_diagnostics": finish_runtime_diagnostics(runtime_diagnostics_start, result_root),
        "output_root": str(result_root),
        "pipeline_elapsed_s": float(time.perf_counter() - pipeline_started),
    }
    manifest["cache_summary"]["analysis_tables_cache_status"] = str(analysis_tables_cache_status)
    manifest["cache_summary"]["cache_key_manifest"] = str(result_root / "cache_key_manifest.json")
    manifest["cache_summary"]["cache_records"] = annotate_cache_records(
        manifest["cache_summary"],
        row_counts=manifest.get("counts", {}),
        timings=cache_timings,
    )
    cache_key_manifest = {
        "schema_version": 1,
        "analysis_results": {"path": str(analysis_results_cache_file), "key": analysis_cache_meta_hash(analysis_results_meta), "scope": "preset_specific", "status": str(analysis_results_cache_status)},
        "analysis_tables": {"path": str(analysis_tables_cache_file), "key": analysis_cache_meta_hash(analysis_results_meta), "scope": "state_filterable", "status": str(analysis_tables_cache_status)},
        "pairwise_family": {"path": str(pairwise_family_cache_file), "key": analysis_cache_meta_hash(pairwise_family_meta), "scope": "state_specific", "status": str(pairwise_family_cache_status)},
        "coincidence_family": {"path": str(coincidence_family_cache_file), "key": analysis_cache_meta_hash(coincidence_family_meta), "scope": "state_specific"},
    }
    (result_root / "cache_key_manifest.json").write_text(json.dumps(cache_key_manifest, indent=2, sort_keys=True) + "\n")
    manifest_json = _json_safe(manifest)
    preflight_rows = []

    def _collect_preflight(value, path=()):
        if isinstance(value, dict):
            if "preflight" in value and isinstance(value["preflight"], dict):
                item = dict(value["preflight"])
                item["result_path"] = ".".join(path)
                item["observations_per_animal"] = json.dumps(item.get("observations_per_animal", {}), sort_keys=True)
                item["contrast_status"] = json.dumps(item.get("contrast_status", []), sort_keys=True)
                item["reasons"] = json.dumps(item.get("reasons", []), sort_keys=True)
                preflight_rows.append(item)
            for key, child in value.items():
                _collect_preflight(child, path + (str(key),))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                _collect_preflight(child, path + (str(index),))

    _collect_preflight(manifest_json.get("mixed_model", {}), ("mixed_model",))
    if preflight_rows:
        preflight_path = result_root / "csv" / "mixed_model_preflight.csv"
        write_csv_rows(preflight_path, preflight_rows, sorted({key for row in preflight_rows for key in row}))
        manifest_json.setdefault("diagnostics", {})["mixed_model_preflight_path"] = str(preflight_path)
        manifest_json.setdefault("output_artifacts", []).append(str(preflight_path.relative_to(result_root)))
    timing_report_path = result_root / "timing_report.json"
    timing_report_path.write_text(json.dumps({
        "pipeline": "soma_bouton_pipeline",
        "comparison_preset_name": preset_name,
        "pipeline_elapsed_s": manifest_json.get("pipeline_elapsed_s"),
    }, indent=2, sort_keys=True))
    manifest_json["timing_report_path"] = str(timing_report_path)
    analysis_tables_payload = {
        "schema_version": ANALYSIS_TABLE_CACHE_SCHEMA_VERSION,
        "meta": analysis_results_meta,
        "meta_hash": analysis_cache_meta_hash(analysis_results_meta),
        "analysis_tables": {
            "experiment_rows": experiment_rows,
            "activity_rows": activity_rows,
            "correlation_rows": correlation_rows,
            "population_average_rows": population_average_rows,
            "soma_pairwise_rows": soma_pairwise_rows,
            "bouton_pairwise_rows": bouton_pairwise_rows,
            "lag_rows": lag_rows,
            "visual_response_rows": visual_response_rows,
            "coincidence_rows": coincidence_rows,
            "coincidence_summary_rows": coincidence_summary_rows,
            "state_transition_event_rows": transition_results.get("event_rows", []),
            "state_transition_trace_segments": transition_results.get("trace_segments", []),
            "state_transition_summary_rows": transition_results.get("summary_rows", []),
            "activity_summary_rows": activity_summary_rows,
            "day_normalized": day_normalized_result,
            "state_comparison_summary_rows": state_comparison_summary_rows,
            "sleep_state_comparison_summary_rows": sleep_state_comparison_summary_rows,
            "roi_split_results": roi_split_results,
            "roi_split_subject_state_rows": roi_split_results.get("subject_state_rows", []),
            "roi_split_membership_rows": roi_split_results.get("membership_rows", []),
            "roi_split_comparison_rows": roi_split_results.get("comparison_rows", []),
            "roi_split_summary_rows": roi_split_results.get("summary_rows", []),
            "correlation_summary": correlation_summary,
            "population_average_summary": population_average_summary,
            "lag_summary": lag_summary,
            "visual_response_day_rows": visual_response_day_rows,
            "visual_response_counts": visual_response_counts,
            "coincidence_counts": coincidence_counts,
            "cohort_coincidence_summary_rows": cohort_coincidence_summary,
            "selected_states_by_mode": selected_states_by_mode,
            "state_modes": state_modes,
            "day_groups": day_groups,
        },
    }
    cache_started = time.perf_counter()
    with step_scope("analysis tables cache write", task="cache"):
        save_analysis_tables_cache(analysis_tables_cache_file, analysis_tables_payload)
    cache_timings["analysis_tables"] = time.perf_counter() - cache_started
    analysis_tables_cache_status = "built"
    save_npz_cache(shared_shuffle_cache_file, shared_shuffle_cache)
    write_manifest(result_root, manifest_json)
    if general_output_root is not None and generate_shared_general_figures:
        write_manifest(general_output_root, {
            "pipeline": "soma_bouton_pipeline",
            "generated_by_preset": preset_name,
            "output_root": str(general_output_root),
            "output_artifacts": collect_output_artifacts(general_output_root),
            "figure_output_root": str(general_figure_root) if general_figure_root is not None else None,
            "figure_artifacts": collect_output_artifacts(general_figure_root) if general_figure_root is not None else [],
            "figure_inventory": _figure_inventory(general_figure_root) if general_figure_root is not None else None,
            "roi_split_metrics": roi_split_metrics,
            "mixed_model_validation": mixed_model_validation if "mixed_model_validation" in locals() else {},
        })
    cache_started = time.perf_counter()
    with step_scope("analysis results cache write", task="cache"):
        save_analysis_results_cache(
            analysis_results_cache_file,
            {
                "schema_version": ANALYSIS_RESULTS_CACHE_SCHEMA_VERSION,
                "meta": analysis_results_meta,
                "meta_hash": analysis_cache_meta_hash(analysis_results_meta),
                "analysis_results": analysis_results_cache_payload(manifest_json),
            },
        )
    cache_timings["analysis_results"] = time.perf_counter() - cache_started
    manifest_json["cache_summary"]["analysis_results_cache_status"] = "built"
    manifest_json["cache_summary"]["analysis_tables_cache_status"] = "built"
    manifest_json["cache_summary"]["cache_key_manifest"] = str(result_root / "cache_key_manifest.json")
    manifest_json["cache_summary"]["cache_records"] = annotate_cache_records(
        manifest_json["cache_summary"],
        row_counts=manifest_json.get("counts", {}),
        timings=cache_timings,
    )
    write_manifest(result_root, manifest_json)
    cache_key_manifest["analysis_results"]["status"] = "built"
    cache_key_manifest["analysis_tables"]["status"] = "built"
    (result_root / "cache_key_manifest.json").write_text(json.dumps(cache_key_manifest, indent=2, sort_keys=True) + "\n")
    if poster_ready_errors:
        for error in poster_ready_errors:
            print(error, file=sys.stderr)
    if poster_ready_figures:
        _stage("poster-ready outputs", f"{len(poster_ready_figures)} figures written")
        for figure_path in poster_ready_figures:
            print(f"  - {figure_path}")
    _stage("cache summary", " | ".join([
        f"analysis_results={manifest_json['cache_summary'].get('analysis_results_cache_status', 'unknown')}",
        f"analysis_tables={manifest_json['cache_summary'].get('analysis_tables_cache_status', 'unknown')}",
        f"pairwise_family={manifest_json['cache_summary'].get('pairwise_family_cache_status', 'unknown')}",
        f"shared_shuffle={manifest_json['cache_summary'].get('shared_shuffle_cache_status', 'unknown')}",
        f"union_rows={manifest_json.get('union_rows_cache', {}).get('status', 'unknown')}",
    ]))
    _stage("completed", f"{preset_name} with {len(experiment_rows)} experiments")
    manifest = manifest_json
    return manifest


def run_pipeline(config: Mapping[str, Any], *, cache_context: PipelineCacheContext | None = None) -> Dict[str, Any]:
    """Run one soma preset with isolated task timing and report metadata."""
    config = _apply_soma_family_plan(config)
    preset_name = str(config.get("comparison_preset_name") or "default")
    cpu_thread_limit = _apply_cpu_thread_limit(config.get("cpu_thread_limit", 1))
    reset_stage_timings(pipeline="soma_bouton_pipeline", preset=preset_name)
    step_message(
        f"RUN pipeline=soma_bouton_pipeline preset={preset_name} "
        f"plots_only={bool(config.get('plots_only'))} rebuild={bool(config.get('rebuild'))}"
    )
    collector = SerializationCollector()
    set_active_collector(collector)
    try:
        with step_scope(
            "pipeline run",
            task="soma_bouton_pipeline",
            metadata={"comparison_preset_name": preset_name},
        ):
            manifest = _run_pipeline(config, cache_context=cache_context)
    finally:
        set_active_collector(None)

    manifest["serialization_records"] = list(collector.records)
    stages = get_stage_timings()
    manifest["stage_timings"] = stages
    manifest["stage_group_timings"] = summarize_stage_groups(stages)
    result_root = Path(str(manifest.get("output_root") or config.get("result_root") or DEFAULT_CONFIG["result_root"]))
    if not result_root.is_absolute():
        result_root = REPO_ROOT / result_root
    timing_report_path = result_root / "timing_report.json"
    timing_payload: Dict[str, Any] = {}
    if timing_report_path.exists():
        try:
            timing_payload = json.loads(timing_report_path.read_text())
        except (OSError, TypeError, ValueError):
            timing_payload = {}
    timing_payload.update(
        {
            "pipeline": "soma_bouton_pipeline",
            "comparison_preset_name": preset_name,
            "stages": stages,
            "stage_groups": manifest.get("stage_group_timings", {}),
            "serialization_records": manifest.get("serialization_records", []),
        }
    )
    timing_report_path.write_text(json.dumps(timing_payload, indent=2, sort_keys=True))
    manifest["timing_report_path"] = str(timing_report_path)
    write_manifest(result_root, manifest)
    checkpoint_dir = result_root / "checkpoints"
    if checkpoint_dir.exists():
        (checkpoint_dir / "partial_manifest.json").write_text(json.dumps({"status": "complete", "output_root": str(result_root), "manifest_path": str(result_root / "summary" / "manifest.json")}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    step_message(
        f"SUMMARY pipeline=soma_bouton_pipeline preset={preset_name} "
        f"stages={len(stages)} timing_report={timing_report_path}"
    )
    return manifest


def _main_impl(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Compare soma (ch2) and bouton (ch1) activity across movie and sleep states.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("pipeline_config.json"))
    parser.add_argument("--rebuild", action="store_true", help="Force rebuilding outputs even if caches exist.")
    parser.add_argument("--plots-only", action="store_true", help="Skip metric recomputation and regenerate plots from written CSVs only.")
    parser.add_argument("--figures-only", action="store_true", help="Regenerate only figures from the new-layout analysis caches.")
    parser.add_argument("--plot-profile", choices=("full", "analysis_only", "poster_only"), help="Select full, analysis-only, or poster-only output generation.")
    parser.add_argument("--analysis-output-dir", type=Path, help="Stable analysis/statistics/cache directory override.")
    parser.add_argument("--figure-output-dir", type=Path, help="Disposable figure directory override.")
    parser.add_argument(
        "--poster-ready-only",
        action="store_true",
        help="Compute only the stats needed for poster-ready figures and skip the regular plot pass.",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"), default="INFO")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--comparison-presets",
        nargs="*",
        help="Optional subset of preset names to run from a comparison_presets config block.",
    )
    args = parser.parse_args(argv)
    configure_run_logging("soma_bouton", log_level=args.log_level, quiet=args.quiet, log_root=REPO_ROOT / "logs")
    config = load_config(args.config)
    config["_config_path"] = str(args.config)
    if args.rebuild:
        config["rebuild"] = True
    if args.plots_only or args.figures_only:
        config["plots_only"] = True
    if args.figures_only:
        config["figures_only"] = True
    if args.plot_profile:
        config["plot_profile"] = args.plot_profile
    apply_plot_profile(config)
    if args.analysis_output_dir:
        config["analysis_output_dir"] = str(args.analysis_output_dir)
    if args.figure_output_dir:
        config["figure_output_dir"] = str(args.figure_output_dir)
    if args.poster_ready_only:
        config["poster_ready_only"] = True
    if args.comparison_presets:
        config["comparison_preset_names"] = list(args.comparison_presets)
    if config.get("comparison_presets"):
        run_comparison_preset_runs(config)
        return 0
    run_pipeline(config)
    return 0
    return 0


@monitor_resources("soma_bouton", log_root=REPO_ROOT / "logs", enforce_affinity=True)
def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(argv) if argv is not None else __import__("sys").argv[1:]
    config_path = None
    if "--config" in args_list:
        index = args_list.index("--config")
        if index + 1 < len(args_list):
            config_path = Path(args_list[index + 1])
    config_path = config_path or Path(__file__).with_name("pipeline_config.json")
    file_config = load_config(config_path)
    preset_names = _preset_selection_names(file_config.get("comparison_preset_names"))
    repo_root = resolve_repo_root(Path(__file__))
    output_root = resolve_repo_path(file_config.get("comparison_output_root") or file_config.get("result_root") or DEFAULT_CONFIG["result_root"], repo_root)
    timer = RunTimer(
        "soma_bouton_pipeline",
        config_path=str(config_path),
        output_root=str(output_root),
        mode="plots_only" if bool(file_config.get("plots_only")) else "full",
        preset_names=list(preset_names or []),
    )
    try:
        result = _main_impl(argv)
        payload = timer.finish(exit_status="completed")
        payload["scope"] = "process"
        attach_timing_to_outputs(output_root, payload)
        return result
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            log_exception("run=failed", exc, pipeline="soma_bouton", log=log_path())
        payload = timer.finish(exit_status="failed", error=exc)
        payload["scope"] = "process"
        attach_timing_to_outputs(output_root, payload)
        raise

if __name__ == "__main__":
    raise SystemExit(main())
