"""Compare substate ROI activity with each ROI's experimental-day activity."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
from scipy import stats

from analysis.shared.statistics import apply_bh_fdr_rows
from analysis.shared.state_utils import canonical_state_label


def _float(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value if np.isfinite(value) else float("nan")


def _unit_key(row: Mapping[str, Any]) -> str:
    return str(row.get("unit_id") or row.get("roi_key") or row.get("roi_id") or "").strip()


def _group_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("day_id") or row.get("expid") or "").strip(),
        str(row.get("mode") or "").strip(),
        str(row.get("compartment") or row.get("metric") or "").strip(),
    )


def _reference_mean(rows: Sequence[Mapping[str, Any]]) -> float:
    explicit = [_float(row.get("full_day_mean")) for row in rows]
    explicit = [value for value in explicit if np.isfinite(value)]
    if explicit:
        return float(np.median(explicit))
    all_rows = [row for row in rows if canonical_state_label(row.get("state")) == "all"]
    values = [_float(row.get("mean", row.get("value"))) for row in all_rows]
    values = [value for value in values if np.isfinite(value)]
    if values:
        return float(np.median(values))
    weighted = []
    for row in rows:
        value = _float(row.get("mean", row.get("value")))
        n = _float(row.get("n", row.get("n_frames")))
        if np.isfinite(value) and np.isfinite(n) and n > 0:
            weighted.append((value, n))
    if not weighted:
        return float("nan")
    return float(sum(value * n for value, n in weighted) / sum(n for _, n in weighted))


def normalized_roi_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str, str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        unit = _unit_key(row)
        day, mode, compartment = _group_key(row)
        state = canonical_state_label(row.get("state"))
        if unit and day and state:
            grouped[(day, mode, compartment, unit)].append(row)

    output: List[Dict[str, Any]] = []
    for (day, mode, compartment, unit), unit_rows in grouped.items():
        reference = _reference_mean(unit_rows)
        for source in unit_rows:
            state = canonical_state_label(source.get("state"))
            if state == "all":
                continue
            value = _float(source.get("mean", source.get("value")))
            if not np.isfinite(value) or not np.isfinite(reference):
                continue
            difference = value - reference
            output.append({
                "day_id": day,
                "mode": mode,
                "compartment": compartment,
                "unit_id": unit,
                "state": state,
                "state_display": source.get("state_display") or state,
                "full_day_mean": reference,
                "substate_mean": value,
                "difference": difference,
                "percent_change": float(100.0 * difference / reference) if reference != 0 else float("nan"),
                "n_frames": source.get("n", source.get("n_frames")),
                "reference_source": "explicit_or_all_state" if any(np.isfinite(_float(row.get("full_day_mean"))) for row in unit_rows) or any(canonical_state_label(row.get("state")) == "all" for row in unit_rows) else "available_substates_weighted",
            })
    return output


def _wilcoxon(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2 or np.allclose(arr, 0):
        return float("nan"), 1.0 if arr.size else float("nan")
    result = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided", method="auto")
    return float(result.statistic), float(result.pvalue)


def _bootstrap_ci(values: Sequence[float], seed: int, n_boot: int = 1000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sample = rng.choice(arr, size=(min(n_boot, 2000), arr.size), replace=True)
    quantiles = np.quantile(np.mean(sample, axis=1), [0.025, 0.975])
    return float(quantiles[0]), float(quantiles[1])


def _omnibus_permutation(values_by_state: Mapping[str, Sequence[float]], shuffle_n: int, seed: int) -> tuple[float, float, int]:
    states = [state for state, values in values_by_state.items() if np.asarray(values, dtype=float).size >= 2]
    if len(states) < 2:
        return float("nan"), float("nan"), 0
    arrays = {state: np.asarray(values, dtype=float) for state, values in values_by_state.items() if state in states}
    observed = float(np.var([np.mean(arrays[state]) for state in states]))
    units = sorted(set().union(*(set(range(arr.size)) for arr in arrays.values())))
    rng = np.random.default_rng(seed)
    exceed = 0
    success = 0
    for _ in range(max(1, int(shuffle_n))):
        shuffled = {state: [] for state in states}
        for index in units:
            available = [state for state in states if index < arrays[state].size and np.isfinite(arrays[state][index])]
            labels = list(available)
            rng.shuffle(labels)
            for target, source in zip(available, labels):
                shuffled[target].append(arrays[source][index])
        if all(shuffled[state] for state in states):
            null = float(np.var([np.mean(shuffled[state]) for state in states]))
            exceed += int(null >= observed)
            success += 1
    p_value = float((exceed + 1) / (success + 1)) if success else float("nan")
    return observed, p_value, success


def run_family(rows: Sequence[Mapping[str, Any]], *, shuffle_n: int = 1000, seed: int = 12345) -> Dict[str, Any]:
    roi_rows = normalized_roi_rows(rows)
    by_group_state: Dict[tuple[str, str, str], Dict[str, List[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in roi_rows:
        by_group_state[(row["day_id"], row["mode"], row["compartment"])][row["state"]].append(row)

    summary_rows: List[Dict[str, Any]] = []
    comparison_rows: List[Dict[str, Any]] = []
    omnibus_rows: List[Dict[str, Any]] = []
    posthoc_rows: List[Dict[str, Any]] = []
    for group, states in by_group_state.items():
        day, mode, compartment = group
        for state, members in states.items():
            differences = [float(row["difference"]) for row in members]
            ci_low, ci_high = _bootstrap_ci(differences, seed + len(summary_rows))
            statistic, p_value = _wilcoxon(differences)
            summary_rows.append({
                "day_id": day, "mode": mode, "compartment": compartment, "state": state,
                "n_rois": len(differences), "mean_difference": float(np.mean(differences)),
                "median_difference": float(np.median(differences)), "mean_percent_change": float(np.nanmean([row["percent_change"] for row in members])),
                "ci_low": ci_low, "ci_high": ci_high,
            })
            comparison_rows.append({
                "day_id": day, "mode": mode, "compartment": compartment, "state": state,
                "n_rois": len(differences), "statistic": statistic, "p_value": p_value,
                "test": "wilcoxon_signed_rank", "p_value_source": "classical_nonparametric",
            })
        values_by_state = {state: [float(row["difference"]) for row in members] for state, members in states.items()}
        statistic, p_value, n_success = _omnibus_permutation(values_by_state, shuffle_n, seed + len(omnibus_rows))
        omnibus_rows.append({
            "day_id": day, "mode": mode, "compartment": compartment, "n_states": len(values_by_state),
            "statistic": statistic, "p_value": p_value, "shuffle_n_success": n_success,
            "test": "within_roi_state_label_permutation",
        })
        for state_a, state_b in combinations(sorted(states), 2):
            a = {_unit_key(row): float(row["difference"]) for row in states[state_a]}
            b = {_unit_key(row): float(row["difference"]) for row in states[state_b]}
            matched = sorted(set(a) & set(b))
            statistic, p_value = _wilcoxon([a[key] - b[key] for key in matched])
            posthoc_rows.append({
                "day_id": day, "mode": mode, "compartment": compartment,
                "state_a": state_a, "state_b": state_b, "n_rois": len(matched),
                "statistic": statistic, "p_value": p_value, "test": "paired_wilcoxon_signed_rank",
            })

    for table in (comparison_rows, omnibus_rows, posthoc_rows):
        apply_bh_fdr_rows(table, p_key="p_value", adjusted_key="q_value")
    return {
        "available": bool(roi_rows),
        "roi_rows": roi_rows,
        "summary_rows": summary_rows,
        "comparison_rows": comparison_rows,
        "omnibus_rows": omnibus_rows,
        "posthoc_rows": posthoc_rows,
        "method": "nonparametric_primary_with_bootstrap_ci",
    }


def plot_summary(result: Mapping[str, Any], output_dir: Path) -> List[Path]:
    import matplotlib.pyplot as plt

    rows = list(result.get("summary_rows") or [])
    if not rows:
        return []
    states = list(dict.fromkeys(str(row["state"]) for row in rows))
    grouped = {state: [row for row in rows if str(row["state"]) == state] for state in states}
    width_mm, height_mm = 180.0, 100.0
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))
    x = np.arange(len(states), dtype=float)
    means = [float(np.nanmean([row["mean_difference"] for row in grouped[state]])) for state in states]
    lows = [float(np.nanmean([row["ci_low"] for row in grouped[state]])) for state in states]
    highs = [float(np.nanmean([row["ci_high"] for row in grouped[state]])) for state in states]
    lower_error = np.maximum(0.0, np.asarray(means) - np.asarray(lows))
    upper_error = np.maximum(0.0, np.asarray(highs) - np.asarray(means))
    ax.errorbar(x, means, yerr=[lower_error, upper_error], fmt="o", color="#1f4e79", capsize=4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, states, rotation=35, ha="right")
    ax.set_ylabel("Activity difference from full-day mean")
    ax.set_title("Substate activity relative to experimental-day mean")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / "day_normalized_activity.svg", output_dir / "day_normalized_activity.png"]
    fig.savefig(paths[0], format="svg", bbox_inches="tight")
    fig.savefig(paths[1], format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return paths


__all__ = ["normalized_roi_rows", "plot_summary", "run_family"]
