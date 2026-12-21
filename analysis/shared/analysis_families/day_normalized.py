"""Shared day-normalized state activity and event-frequency analyses."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
from scipy import stats

from analysis.shared.analysis_families.mixed_model import run_mixed_model_family
from analysis.shared.state_utils import canonical_state_label
from analysis.shared.statistics import apply_bh_fdr_rows

METRIC_SPECS = {
    "activity": {"value": "mean", "reference": "full_day_mean", "difference_label": "dF/F change from full-day mean"},
    "frequency": {"value": "event_frequency_per_min", "reference": "full_day_event_frequency_per_min", "difference_label": "Event-frequency change from full-day mean"},
}


def _float(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value if np.isfinite(value) else float("nan")


def _unit_key(row: Mapping[str, Any]) -> str:
    return str(row.get("unit_id") or row.get("roi_key") or row.get("roi_id") or "").strip()


def _reference_mean(rows: Sequence[Mapping[str, Any]], reference_key: str, value_key: str) -> float:
    explicit = [_float(row.get(reference_key)) for row in rows]
    explicit = [value for value in explicit if np.isfinite(value)]
    if explicit:
        return float(np.median(explicit))
    all_rows = [row for row in rows if canonical_state_label(row.get("state")) == "all"]
    values = [_float(row.get(value_key)) for row in all_rows]
    values = [value for value in values if np.isfinite(value)]
    if values:
        return float(np.median(values))
    weighted = []
    for row in rows:
        value = _float(row.get(value_key))
        n = _float(row.get("n", row.get("n_frames")))
        if np.isfinite(value) and np.isfinite(n) and n > 0:
            weighted.append((value, n))
    return float(sum(value * n for value, n in weighted) / sum(n for _, n in weighted)) if weighted else float("nan")


def normalized_roi_rows(rows: Sequence[Mapping[str, Any]], *, metric: str = "activity") -> List[Dict[str, Any]]:
    metric = str(metric).strip().lower()
    if metric not in METRIC_SPECS:
        raise ValueError(f"Unknown day-normalized metric: {metric!r}")
    spec = METRIC_SPECS[metric]
    grouped: Dict[tuple[str, str, str, str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        unit = _unit_key(row)
        day = str(row.get("day_id") or row.get("expid") or "").strip()
        mode = str(row.get("mode") or "").strip()
        compartment = str(row.get("compartment") or row.get("metric") or "").strip()
        anatomical = str(row.get("anatomical_compartment") or "").strip().lower()
        state = canonical_state_label(row.get("state"))
        cohort = str(row.get("visual_response_cohort") or "all").strip().lower() or "all"
        if unit and day and state:
            grouped[(day, mode, compartment, anatomical, unit)].append(dict(row, _cohort=cohort))

    output: List[Dict[str, Any]] = []
    for (day, mode, compartment, anatomical, unit), unit_rows in grouped.items():
        reference = _reference_mean(unit_rows, spec["reference"], spec["value"])
        for source in unit_rows:
            state = canonical_state_label(source.get("state"))
            if state == "all":
                continue
            value = _float(source.get(spec["value"]))
            if not np.isfinite(value) or not np.isfinite(reference):
                continue
            difference = value - reference
            output.append({
                "day_id": day, "expid": source.get("expid", day), "mode": mode,
                "compartment": compartment, "anatomical_compartment": anatomical,
                "metric": metric, "unit_id": unit, "roi_id": source.get("roi_id"),
                "animal_id": source.get("animal_id"), "state": state,
                "state_display": source.get("state_display") or state,
                "visual_response_cohort": source.get("_cohort", "all"),
                "full_day_value": reference, "substate_value": value,
                "difference": difference,
                "percent_change": float(100.0 * difference / reference) if reference != 0 else float("nan"),
                "n_frames": source.get("n", source.get("n_frames")),
                "reference_key": spec["reference"], "value_key": spec["value"],
            })
    return output


def _wilcoxon(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float); arr = arr[np.isfinite(arr)]
    if arr.size < 2 or np.allclose(arr, 0):
        return float("nan"), 1.0 if arr.size else float("nan")
    result = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided", method="auto")
    return float(result.statistic), float(result.pvalue)


def _bootstrap_ci(values: Sequence[float], seed: int, n_boot: int = 1000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float); arr = arr[np.isfinite(arr)]
    if not arr.size:
        return float("nan"), float("nan")
    sample = np.random.default_rng(seed).choice(arr, size=(min(n_boot, 2000), arr.size), replace=True)
    return tuple(float(value) for value in np.quantile(np.mean(sample, axis=1), [0.025, 0.975]))


def _omnibus_permutation(values_by_state: Mapping[str, Sequence[float]], shuffle_n: int, seed: int) -> tuple[float, float, int]:
    arrays = {state: np.asarray(values, dtype=float) for state, values in values_by_state.items()}
    arrays = {state: arr[np.isfinite(arr)] for state, arr in arrays.items() if np.isfinite(arr).sum() >= 2}
    if len(arrays) < 2:
        return float("nan"), float("nan"), 0
    observed = float(np.var([np.mean(arr) for arr in arrays.values()]))
    rng = np.random.default_rng(seed); exceed = 0; success = 0; n = min(arr.size for arr in arrays.values())
    for _ in range(max(1, int(shuffle_n))):
        pooled = np.concatenate([arr[:n] for arr in arrays.values()]); rng.shuffle(pooled)
        null = float(np.var([np.mean(pooled[index * n:(index + 1) * n]) for index in range(len(arrays))]))
        exceed += int(null >= observed); success += 1
    return observed, float((exceed + 1) / (success + 1)), success


def _metric_result(rows: Sequence[Mapping[str, Any]], *, metric: str, shuffle_n: int, seed: int, state_order: Sequence[str] | None = None) -> Dict[str, Any]:
    roi_rows = normalized_roi_rows(rows, metric=metric)
    grouped: Dict[tuple[str, str, str, str, str], Dict[str, List[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in roi_rows:
        grouped[(row["day_id"], row["mode"], row["compartment"], row.get("anatomical_compartment", ""), row.get("visual_response_cohort", "all"))][row["state"]].append(row)
    summary_rows: List[Dict[str, Any]] = []; comparison_rows: List[Dict[str, Any]] = []; omnibus_rows: List[Dict[str, Any]] = []; posthoc_rows: List[Dict[str, Any]] = []
    for (day, mode, compartment, anatomical, cohort), states in grouped.items():
        for state, members in states.items():
            differences = [float(row["difference"]) for row in members]; ci_low, ci_high = _bootstrap_ci(differences, seed + len(summary_rows)); statistic, p_value = _wilcoxon(differences)
            base = {"day_id": day, "mode": mode, "compartment": compartment, "anatomical_compartment": anatomical, "visual_response_cohort": cohort, "state": state, "metric": metric}
            summary_rows.append({**base, "n_rois": len(differences), "mean_difference": float(np.mean(differences)), "median_difference": float(np.median(differences)), "mean_percent_change": float(np.nanmean([row["percent_change"] for row in members])), "ci_low": ci_low, "ci_high": ci_high})
            comparison_rows.append({**base, "n_rois": len(differences), "statistic": statistic, "p_value": p_value, "test": "wilcoxon_signed_rank", "p_value_source": "classical_nonparametric"})
        statistic, p_value, n_success = _omnibus_permutation({state: [float(row["difference"]) for row in members] for state, members in states.items()}, shuffle_n, seed + len(omnibus_rows))
        omnibus_rows.append({"day_id": day, "mode": mode, "compartment": compartment, "anatomical_compartment": anatomical, "visual_response_cohort": cohort, "metric": metric, "n_states": len(states), "statistic": statistic, "p_value": p_value, "shuffle_n_success": n_success, "test": "within_roi_state_label_permutation"})
        for state_a, state_b in combinations(sorted(states), 2):
            a = {_unit_key(row): float(row["difference"]) for row in states[state_a]}; b = {_unit_key(row): float(row["difference"]) for row in states[state_b]}; matched = sorted(set(a) & set(b)); statistic, p_value = _wilcoxon([a[key] - b[key] for key in matched])
            posthoc_rows.append({"day_id": day, "mode": mode, "compartment": compartment, "anatomical_compartment": anatomical, "visual_response_cohort": cohort, "metric": metric, "state_a": state_a, "state_b": state_b, "n_rois": len(matched), "statistic": statistic, "p_value": p_value, "test": "paired_wilcoxon_signed_rank"})
    for table in (comparison_rows, omnibus_rows, posthoc_rows):
        apply_bh_fdr_rows(table, p_key="p_value", adjusted_key="q_value")

    model_rows = [dict(row, normalized_difference=row["difference"], compartment=row.get("anatomical_compartment") or row.get("compartment") or "all") for row in roi_rows]
    states = list(state_order or sorted({str(row.get("state")) for row in model_rows if row.get("state")})); pairs = [{"kind": "state_pair", "state_a": a, "state_b": b} for a, b in combinations(states, 2)]
    if {str(row.get("compartment")) for row in model_rows} >= {"basal", "apical"}:
        pairs.extend({"kind": "basal_apical", "state": state} for state in states)
    mixed = run_mixed_model_family(model_rows, "normalized_difference", f"day_normalized/{metric}", pairs, shuffle_n, state_order=states)
    cohort_models = {}
    for cohort in ("responsive", "nonresponsive"):
        cohort_rows = [row for row in model_rows if str(row.get("visual_response_cohort")) == cohort]
        if cohort_rows:
            cohort_models[cohort] = run_mixed_model_family(cohort_rows, "normalized_difference", f"day_normalized/{metric}/{cohort}", pairs, shuffle_n, state_order=states)
    return {"available": bool(roi_rows), "metric": metric, "roi_rows": roi_rows, "summary_rows": summary_rows, "comparison_rows": comparison_rows, "omnibus_rows": omnibus_rows, "posthoc_rows": posthoc_rows, "mixed_model": mixed, "cohort_mixed_models": cohort_models, "method": "day_normalized_nonparametric_with_mixed_model"}


def run_family(rows: Sequence[Mapping[str, Any]], *, shuffle_n: int = 1000, seed: int = 12345, state_order: Sequence[str] | None = None) -> Dict[str, Any]:
    metrics = {metric: _metric_result(rows, metric=metric, shuffle_n=shuffle_n, seed=seed + index * 10000, state_order=state_order) for index, metric in enumerate(METRIC_SPECS)}
    return {"available": any(result["available"] for result in metrics.values()), "metrics": metrics, "activity": metrics["activity"], "frequency": metrics["frequency"], "method": "shared_day_normalized_family"}


def plot_summary(
    result: Mapping[str, Any],
    output_dir: Path,
    *,
    metric: str | None = None,
    poster_output_dir: Path | None = None,
) -> List[Path]:
    import matplotlib.pyplot as plt

    metric_results = result.get("metrics", result) if metric is None else {metric: result.get(metric, result)}
    paths: List[Path] = []
    for metric_name, metric_result in metric_results.items():
        if metric_name not in METRIC_SPECS or not isinstance(metric_result, Mapping):
            continue
        rows = list(metric_result.get("summary_rows") or [])
        for cohort in ("all", "responsive", "nonresponsive"):
            cohort_rows = [row for row in rows if cohort == "all" or str(row.get("visual_response_cohort")) == cohort]
            anatomy_values = list(dict.fromkeys(str(row.get("anatomical_compartment") or "all") for row in cohort_rows))
            for anatomy in anatomy_values:
                anatomy_rows = [row for row in cohort_rows if anatomy == "all" or str(row.get("anatomical_compartment") or "all") == anatomy]
                if not anatomy_rows:
                    continue
                states = list(dict.fromkeys(str(row["state"]) for row in anatomy_rows))
                grouped = {state: [row for row in anatomy_rows if str(row["state"]) == state] for state in states}
                x = np.arange(len(states), dtype=float)
                means = np.asarray([np.nanmean([row["mean_difference"] for row in grouped[state]]) for state in states], dtype=float)
                lows = np.asarray([np.nanmean([row["ci_low"] for row in grouped[state]]) for state in states], dtype=float)
                highs = np.asarray([np.nanmean([row["ci_high"] for row in grouped[state]]) for state in states], dtype=float)
                fig, ax = plt.subplots(figsize=(180 / 25.4, 100 / 25.4))
                ax.errorbar(x, means, yerr=[np.maximum(0, means - lows), np.maximum(0, highs - means)], fmt="o", color="#1f4e79", capsize=4)
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set_xticks(x, states, rotation=35, ha="right")
                ax.set_ylabel(METRIC_SPECS[metric_name]["difference_label"])
                ax.set_title(f"Day-normalized {metric_name} ({cohort}, {anatomy})")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout()
                folder = Path(output_dir) / metric_name / cohort / anatomy
                folder.mkdir(parents=True, exist_ok=True)
                for suffix, kwargs in (("svg", {"format": "svg"}), ("png", {"format": "png", "dpi": 300})):
                    path = folder / f"day_normalized_{metric_name}.{suffix}"
                    fig.savefig(path, bbox_inches="tight", **kwargs)
                    paths.append(path)
                plt.close(fig)

        if poster_output_dir is None:
            continue
        roi_rows = [row for row in metric_result.get("roi_rows", []) if isinstance(row, Mapping)]
        anatomy_values = list(dict.fromkeys(str(row.get("anatomical_compartment") or row.get("compartment") or "all") for row in roi_rows))
        for anatomy in anatomy_values:
            anatomy_rows = [
                row for row in roi_rows
                if anatomy == "all" or str(row.get("anatomical_compartment") or row.get("compartment") or "all") == anatomy
            ]
            if not anatomy_rows:
                continue
            states = list(dict.fromkeys(str(row.get("state")) for row in anatomy_rows if row.get("state")))
            cohorts = [
                cohort for cohort in ("responsive", "nonresponsive")
                if any(str(row.get("visual_response_cohort") or "all") == cohort for row in anatomy_rows)
            ] or ["all"]
            colors = {"responsive": "#1f77b4", "nonresponsive": "#d95f02", "all": "#444444"}
            labels = {"responsive": "Responsive", "nonresponsive": "Nonresponsive", "all": "All"}
            poster_folder = Path(poster_output_dir) / "day_normalized" / metric_name / anatomy
            poster_folder.mkdir(parents=True, exist_ok=True)

            line_fig, line_ax = plt.subplots(figsize=(180 / 25.4, 105 / 25.4))
            for cohort in cohorts:
                cohort_rows = [
                    row for row in anatomy_rows
                    if cohort == "all" or str(row.get("visual_response_cohort") or "all") == cohort
                ]
                means = []
                lows = []
                highs = []
                for index, state in enumerate(states):
                    values = np.asarray([
                        _float(row.get("difference"))
                        for row in cohort_rows
                        if str(row.get("state")) == state
                    ], dtype=float)
                    values = values[np.isfinite(values)]
                    means.append(float(np.mean(values)) if values.size else np.nan)
                    low, high = _bootstrap_ci(values, 12345 + index) if values.size else (np.nan, np.nan)
                    lows.append(low)
                    highs.append(high)
                x = np.arange(len(states), dtype=float)
                means_a = np.asarray(means, dtype=float)
                lows_a = np.asarray(lows, dtype=float)
                highs_a = np.asarray(highs, dtype=float)
                valid = np.isfinite(means_a)
                if not np.any(valid):
                    continue
                line_ax.plot(x[valid], means_a[valid], marker="o", linewidth=2.0, color=colors[cohort], label=labels[cohort])
                line_ax.fill_between(x[valid], lows_a[valid], highs_a[valid], color=colors[cohort], alpha=0.16, linewidth=0)
            line_ax.axhline(0, color="black", linewidth=0.8)
            line_ax.set_xticks(np.arange(len(states)), states, rotation=35, ha="right")
            line_ax.set_ylabel(METRIC_SPECS[metric_name]["difference_label"])
            line_ax.set_xlabel("State")
            line_ax.set_title(f"Day-normalized {metric_name}: {anatomy} trajectory")
            line_ax.legend(frameon=False)
            line_ax.spines["top"].set_visible(False)
            line_ax.spines["right"].set_visible(False)
            line_fig.tight_layout()
            for suffix, kwargs in (("svg", {"format": "svg"}), ("png", {"format": "png", "dpi": 300})):
                path = poster_folder / f"day_normalized_{metric_name}_line.{suffix}"
                line_fig.savefig(path, bbox_inches="tight", **kwargs)
                paths.append(path)
            plt.close(line_fig)

            box_fig, box_ax = plt.subplots(figsize=(180 / 25.4, 105 / 25.4))
            box_data = []
            positions = []
            box_colors = []
            for state_index, state in enumerate(states):
                for offset, cohort in enumerate(cohorts):
                    values = np.asarray([
                        _float(row.get("difference"))
                        for row in anatomy_rows
                        if str(row.get("state")) == state
                        and (cohort == "all" or str(row.get("visual_response_cohort") or "all") == cohort)
                    ], dtype=float)
                    values = values[np.isfinite(values)]
                    if values.size:
                        position = float(state_index + 1)
                        if len(cohorts) > 1:
                            position += -0.18 if offset == 0 else 0.18
                        box_data.append(values)
                        positions.append(position)
                        box_colors.append(colors[cohort])
            if box_data:
                box = box_ax.boxplot(box_data, positions=positions, widths=0.28, patch_artist=True, showfliers=False)
                for patch, color in zip(box["boxes"], box_colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.75)
                rng = np.random.default_rng(7)
                for values, position, color in zip(box_data, positions, box_colors):
                    jitter = rng.uniform(-0.06, 0.06, values.size)
                    box_ax.scatter(np.full(values.size, position) + jitter, values, s=12, alpha=0.38, color=color, edgecolor="none")
            box_ax.axhline(0, color="black", linewidth=0.8)
            box_ax.set_xticks(np.arange(1, len(states) + 1), states, rotation=35, ha="right")
            box_ax.set_ylabel(METRIC_SPECS[metric_name]["difference_label"])
            box_ax.set_xlabel("State")
            box_ax.set_title(f"Day-normalized {metric_name}: {anatomy} by state")
            box_ax.legend(
                handles=[
                    plt.Line2D([0], [0], color=colors[cohort], marker="s", linestyle="", label=labels[cohort])
                    for cohort in cohorts
                ],
                frameon=False,
            )
            box_ax.spines["top"].set_visible(False)
            box_ax.spines["right"].set_visible(False)
            box_fig.tight_layout()
            for suffix, kwargs in (("svg", {"format": "svg"}), ("png", {"format": "png", "dpi": 300})):
                path = poster_folder / f"day_normalized_{metric_name}_state_boxplot.{suffix}"
                box_fig.savefig(path, bbox_inches="tight", **kwargs)
                paths.append(path)
            plt.close(box_fig)
    return paths


__all__ = ["METRIC_SPECS", "normalized_roi_rows", "plot_summary", "run_family"]
