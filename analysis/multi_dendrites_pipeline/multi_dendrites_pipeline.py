"""Multi-plane, apical-dendrite analysis and cache orchestration."""

from __future__ import annotations

import json
import hashlib
import csv
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from analysis.cache_builders.common import dependency_signature
from analysis.shared.cache_utils import load_npz_cache, save_npz_cache
from analysis.shared.cache_config import normalize_staged_config
from analysis.shared.plots.dendrite_plot_support import main as shared_pipeline_main


FAMILY_SCHEMA = "multi_dendrites_families_v4"


def _settings(config: Mapping[str, Any]) -> dict[str, Any]:
    values = config.get("multi_plane") or {}
    return dict(values) if isinstance(values, Mapping) else {}


def _scope_signature(exp_meta: Mapping[str, Any], settings: Mapping[str, Any]) -> str:
    return dependency_signature(FAMILY_SCHEMA, exp_meta.get("source_signature"), settings)


def _roi_rows(source: Mapping[str, Any], exp_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for animal_id, animal in (source.get("animals", {}) or {}).items():
        for dendrite_id, dendrite in (animal.get("dendrites", {}) or {}).items():
            obs = (dendrite.get("observations", {}) or {}).get(exp_id)
            if not isinstance(obs, Mapping):
                continue
            local = obs.get("local_ids", {}) or {}
            trace = np.asarray(obs.get("trace", []), dtype=float).reshape(-1)
            if trace.size == 0:
                continue
            time = np.asarray(obs.get("time", obs.get("t", [])), dtype=float).reshape(-1)
            rows.append({
                "roi_id": str(dendrite_id),
                "animal_id": str(animal_id),
                "exp_id": str(exp_id),
                "plane": int(local.get("plane")) if local.get("plane") is not None else None,
                "plane_roi_id": int(local.get("plane_roi_id")) if local.get("plane_roi_id") is not None else None,
                "trace": trace,
                "time": time if time.size == trace.size else np.array([], dtype=float),
            })
    return rows


def _mask_info(stat_path: Path, roi_id: int) -> tuple[np.ndarray, float, float] | None:
    try:
        stats = np.load(stat_path, allow_pickle=True)
        if roi_id < 0 or roi_id >= len(stats):
            return None
        item = stats[roi_id]
        x = np.asarray(item.get("xpix", []), dtype=float).reshape(-1)
        y = np.asarray(item.get("ypix", []), dtype=float).reshape(-1)
        if x.size == 0 or y.size == 0:
            return None
        return np.column_stack([x, y]), float(np.nanmean(x)), float(np.nanmean(y))
    except Exception:
        return None


def _mask_info_from_stats(stats: Any, roi_id: int) -> tuple[np.ndarray, float, float] | None:
    try:
        if roi_id < 0 or roi_id >= len(stats):
            return None
        item = stats[roi_id]
        x = np.asarray(item.get("xpix", []), dtype=float).reshape(-1)
        y = np.asarray(item.get("ypix", []), dtype=float).reshape(-1)
        if x.size == 0 or y.size == 0:
            return None
        return np.column_stack([x, y]), float(np.nanmean(x)), float(np.nanmean(y))
    except Exception:
        return None


def _spatial_score(a: tuple[np.ndarray, float, float] | None, b: tuple[np.ndarray, float, float] | None) -> tuple[float, float]:
    if a is None or b is None:
        return float("nan"), float("nan")
    distance = float(np.hypot(a[1] - b[1], a[2] - b[2]))
    a_set = {tuple(np.rint(v).astype(int)) for v in a[0]}
    b_set = {tuple(np.rint(v).astype(int)) for v in b[0]}
    union = a_set | b_set
    iou = float(len(a_set & b_set) / len(union)) if union else float("nan")
    return distance, iou


def _correlation(a: np.ndarray, b: np.ndarray, minimum: int) -> tuple[float, int]:
    n = min(a.size, b.size)
    if n < minimum:
        return float("nan"), n
    step = max(1, int(np.ceil(n / 5000)))
    x, y = a[:n:step], b[:n:step]
    mask = np.isfinite(x) & np.isfinite(y)
    count = int(mask.sum())
    if count < minimum:
        return float("nan"), count
    x, y = x[mask], y[mask]
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan"), count
    return float(np.corrcoef(x, y)[0, 1]), count


def _aligned_correlation(left: Mapping[str, Any], right: Mapping[str, Any], minimum: int) -> tuple[float, int, str]:
    """Correlate traces on a shared time base when timestamps are available."""
    left_time = np.asarray(left.get("time", []), dtype=float).reshape(-1)
    right_time = np.asarray(right.get("time", []), dtype=float).reshape(-1)
    left_trace = np.asarray(left.get("trace", []), dtype=float).reshape(-1)
    right_trace = np.asarray(right.get("trace", []), dtype=float).reshape(-1)
    valid_time = (
        left_time.size == left_trace.size and right_time.size == right_trace.size
        and left_time.size >= minimum and right_time.size >= minimum
        and np.all(np.isfinite(left_time)) and np.all(np.isfinite(right_time))
        and np.all(np.diff(left_time) > 0) and np.all(np.diff(right_time) > 0)
    )
    if not valid_time:
        value, count = _correlation(left_trace, right_trace, minimum)
        return value, count, "frame_index_fallback"
    start, stop = max(left_time[0], right_time[0]), min(left_time[-1], right_time[-1])
    if stop <= start:
        return float("nan"), 0, "timestamp_overlap_insufficient"
    common = left_time[(left_time >= start) & (left_time <= stop)]
    if common.size < minimum:
        return float("nan"), int(common.size), "timestamp_overlap_insufficient"
    right_interp = np.interp(common, right_time, right_trace)
    left_interp = np.interp(common, left_time, left_trace)
    value, count = _correlation(left_interp, right_interp, minimum)
    return value, count, "timestamp_aligned"


def _null_diagnostic(left: Mapping[str, Any], right: Mapping[str, Any], minimum: int, n_shifts: int, seed: int, pair_key: str) -> dict[str, Any]:
    """Estimate a deterministic circular-shift null for one trace pair."""
    observed, valid, method = _aligned_correlation(left, right, minimum)
    result = {
        "null_pvalue": float("nan"), "null_max_correlation": float("nan"),
        "null_shift_count": 0, "null_method": method,
    }
    if not np.isfinite(observed) or n_shifts <= 0:
        return result
    left_time = np.asarray(left.get("time", []), dtype=float).reshape(-1)
    right_time = np.asarray(right.get("time", []), dtype=float).reshape(-1)
    left_trace = np.asarray(left.get("trace", []), dtype=float).reshape(-1)
    right_trace = np.asarray(right.get("trace", []), dtype=float).reshape(-1)
    timestamp_ready = (
        left_time.size == left_trace.size and right_time.size == right_trace.size
        and left_time.size >= minimum and right_time.size >= minimum
        and np.all(np.isfinite(left_time)) and np.all(np.isfinite(right_time))
        and np.all(np.diff(left_time) > 0) and np.all(np.diff(right_time) > 0)
    )
    if timestamp_ready:
        start, stop = max(left_time[0], right_time[0]), min(left_time[-1], right_time[-1])
        common = left_time[(left_time >= start) & (left_time <= stop)]
        if common.size < minimum:
            return result
        x = np.interp(common, left_time, left_trace)
        y = np.interp(common, right_time, right_trace)
    else:
        n = min(left_trace.size, right_trace.size)
        if n < minimum:
            return result
        x, y = left_trace[:n], right_trace[:n]
    step = max(1, int(np.ceil(x.size / 5000)))
    x, y = x[::step], y[::step]
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < minimum or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return result
    observed = float(np.corrcoef(x, y)[0, 1])
    if x.size < 3:
        return result
    digest = hashlib.sha256(str(pair_key).encode()).digest()
    rng = np.random.default_rng(int(seed) + int.from_bytes(digest[:4], "little"))
    shifts = rng.integers(1, x.size, size=int(n_shifts))
    null_values = np.asarray([np.corrcoef(x, np.roll(y, int(shift)))[0, 1] for shift in shifts], dtype=float)
    null_values = null_values[np.isfinite(null_values)]
    if null_values.size == 0:
        return result
    result.update({
        "null_pvalue": float((1 + np.sum(null_values >= observed)) / (1 + null_values.size)),
        "null_max_correlation": float(np.max(null_values)),
        "null_shift_count": int(null_values.size),
        "null_method": method,
    })
    return result


def _combine_correlations(values: Sequence[float]) -> float:
    """Combine recordings with equal weight on the Fisher-z scale."""
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if finite.size == 0:
        return float("nan")
    clipped = np.clip(finite, -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(clipped))))


def _concatenated_correlation(recordings_left: Mapping[str, Mapping[str, Any]], recordings_right: Mapping[str, Mapping[str, Any]], minimum: int) -> tuple[float, int]:
    """Correlate raw, uncut traces concatenated in recording-id order."""
    left_parts = []
    right_parts = []
    for exp_id in sorted(set(recordings_left) & set(recordings_right)):
        left_parts.append(np.asarray(recordings_left[exp_id].get("trace", []), dtype=float).reshape(-1))
        right_parts.append(np.asarray(recordings_right[exp_id].get("trace", []), dtype=float).reshape(-1))
    if not left_parts or not right_parts:
        return float("nan"), 0
    left = np.concatenate(left_parts)
    right = np.concatenate(right_parts)
    return _correlation(left, right, minimum)


def _duplicate_rows(source: Mapping[str, Any], exp_id: str, settings: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = _roi_rows(source, exp_id)
    exp_meta = (source.get("experiments", {}) or {}).get(exp_id, {})
    suite2p = Path(str((exp_meta.get("source_paths", {}) or {}).get("suite2p_root") or ""))
    minimum = int(settings.get("duplicate_min_valid_frames", 300))
    max_distance = float(settings.get("duplicate_centroid_distance_px", 40.0))
    threshold = float(settings.get("duplicate_correlation_threshold", 0.8))
    by_plane: dict[int, list[dict[str, Any]]] = defaultdict(list)
    stats_by_plane: dict[int, Any] = {}
    for row in rows:
        if row["plane"] is not None:
            by_plane[int(row["plane"])].append(row)
    for plane in by_plane:
        path = suite2p / f"plane{plane}" / "stat.npy"
        try:
            stats_by_plane[plane] = np.load(path, allow_pickle=True)
        except Exception:
            stats_by_plane[plane] = None
    output: list[dict[str, Any]] = []
    for plane in sorted(by_plane):
        for other_plane in (plane + 1,):
            if other_plane not in by_plane:
                continue
            for left in by_plane[plane]:
                for right in by_plane[other_plane]:
                    left_mask = _mask_info_from_stats(stats_by_plane.get(plane), int(left["plane_roi_id"])) if left["plane_roi_id"] is not None else None
                    right_mask = _mask_info_from_stats(stats_by_plane.get(other_plane), int(right["plane_roi_id"])) if right["plane_roi_id"] is not None else None
                    distance, iou = _spatial_score(left_mask, right_mask)
                    if np.isfinite(distance) and distance > max_distance:
                        continue
                    correlation, valid, correlation_method = _aligned_correlation(left, right, minimum)
                    spatial_support = bool(np.isfinite(distance) or np.isfinite(iou))
                    supported = bool(np.isfinite(correlation) and correlation >= threshold and spatial_support)
                    output.append({
                        "exp_id": exp_id,
                        "roi_a": left["roi_id"], "roi_b": right["roi_id"],
                        "plane_a": plane, "plane_b": other_plane,
                        "centroid_distance_px": distance, "mask_iou": iou,
                        "trace_correlation": correlation, "valid_frames": valid,
                        "correlation_method": correlation_method,
                        "duplicate_status": "duplicate_supported" if supported else "not_supported",
                        "duplicate_confidence": "high" if supported else "low",
                    })
    return output


def _day_key(exp_id: str, exp_meta: Mapping[str, Any]) -> str:
    animal = str(exp_meta.get("animal_id") or exp_id.rsplit("_", 1)[-1])
    date = str(exp_meta.get("date") or exp_id[:10])
    return f"{animal}|{date}"


def _merge_duplicate_rows(rows_by_exp: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Collapse recording-level duplicate evidence to one pair/day row."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for exp_id, rows in rows_by_exp.items():
        for row in rows:
            key = tuple(sorted((str(row["roi_a"]), str(row["roi_b"]))))
            item = merged.setdefault(key, {
                "roi_a": key[0], "roi_b": key[1],
                "plane_a": row.get("plane_a"), "plane_b": row.get("plane_b"),
                "recordings": {},
            })
            evidence = dict(row)
            evidence["recording_exp_id"] = str(exp_id)
            item["recordings"][str(exp_id)] = evidence
    output = []
    for item in merged.values():
        recordings = item.pop("recordings")
        correlations = [float(v["trace_correlation"]) for v in recordings.values() if np.isfinite(v.get("trace_correlation", np.nan))]
        supported = any(v.get("duplicate_status") == "duplicate_supported" for v in recordings.values())
        output.append({
            **item,
            "duplicate_status": "duplicate_supported" if supported else "not_supported",
            "duplicate_confidence": "high" if supported else "low",
            "recording_support_count": int(sum(v.get("duplicate_status") == "duplicate_supported" for v in recordings.values())),
            "recording_count": len(recordings),
            "mean_trace_correlation": float(np.mean(correlations)) if correlations else float("nan"),
            "recording_evidence": recordings,
        })
    return sorted(output, key=lambda row: (row["roi_a"], row["roi_b"]))


def _select_duplicate_edges(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Apply a one-to-one safeguard within each adjacent-plane pair."""
    selected: set[tuple[str, str]] = set()
    used: set[tuple[tuple[int | None, int | None], str]] = set()
    supported = sorted(
        (row for row in rows if row.get("duplicate_status") == "duplicate_supported"),
        key=lambda row: (-float(row.get("mean_trace_correlation", -np.inf)), str(row.get("roi_a")), str(row.get("roi_b"))),
    )
    for row in supported:
        plane_pair = (row.get("plane_a"), row.get("plane_b"))
        left_key = (plane_pair, str(row["roi_a"]))
        right_key = (plane_pair, str(row["roi_b"]))
        if left_key in used or right_key in used:
            continue
        selected.add((str(row["roi_a"]), str(row["roi_b"])))
        used.update((left_key, right_key))
    output = []
    for row in rows:
        item = dict(row)
        key = (str(row["roi_a"]), str(row["roi_b"]))
        if row.get("duplicate_status") == "duplicate_supported":
            item["identity_match_status"] = "confirmed_duplicate" if key in selected else "duplicate_candidate"
        else:
            item["identity_match_status"] = "distinct"
        output.append(item)
    return output


def _score_concatenated_duplicate_rows(source: Mapping[str, Any], exp_ids: Sequence[str], rows: Sequence[Mapping[str, Any]], settings: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Re-score duplicate candidates using raw movie+sleep trace concatenation."""
    minimum = int(settings.get("duplicate_min_valid_frames", 300))
    threshold = float(settings.get("duplicate_correlation_threshold", 0.9))
    by_exp = {exp_id: {row["roi_id"]: row for row in _roi_rows(source, exp_id)} for exp_id in exp_ids}
    output = []
    for row in rows:
        left = {exp_id: by_exp[exp_id][row["roi_a"]] for exp_id in exp_ids if row["roi_a"] in by_exp[exp_id]}
        right = {exp_id: by_exp[exp_id][row["roi_b"]] for exp_id in exp_ids if row["roi_b"] in by_exp[exp_id]}
        correlation, valid = _concatenated_correlation(left, right, minimum)
        item = dict(row)
        item["mean_trace_correlation"] = correlation
        item["combined_trace_correlation"] = correlation
        item["valid_frames"] = valid
        item["correlation_aggregation"] = "raw_uncut_trace_concatenation"
        spatial_support = bool(np.isfinite(item.get("centroid_distance_px", np.nan)) or np.isfinite(item.get("mask_iou", np.nan)))
        supported = bool(np.isfinite(correlation) and correlation >= threshold and spatial_support)
        item["duplicate_status"] = "duplicate_supported" if supported else "not_supported"
        item["duplicate_confidence"] = "high" if supported else "low"
        output.append(item)
    return output


def _day_roi_rows(source: Mapping[str, Any], exp_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Return one identity row per ROI/day, retaining all recording traces."""
    by_roi: dict[str, dict[str, Any]] = {}
    for exp_id in exp_ids:
        for row in _roi_rows(source, exp_id):
            item = by_roi.setdefault(row["roi_id"], {
                "roi_id": row["roi_id"], "animal_id": row["animal_id"], "recordings": {},
            })
            item["recordings"][exp_id] = row
    return list(by_roi.values())


def _canonical_identity_rows(day_rows: Sequence[Mapping[str, Any]], duplicate_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str], list[list[str]]]:
    """Collapse confirmed duplicate pairs into auditable identity classes."""
    parent = {str(row["roi_id"]): str(row["roi_id"]) for row in day_rows}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for row in duplicate_rows:
        if row.get("identity_match_status", row.get("duplicate_status")) == "confirmed_duplicate" and row.get("roi_a") in parent and row.get("roi_b") in parent:
            union(str(row["roi_a"]), str(row["roi_b"]))
    classes: dict[str, list[str]] = defaultdict(list)
    for roi_id in parent:
        classes[find(roi_id)].append(roi_id)
    row_by_id = {str(row["roi_id"]): row for row in day_rows}
    canonical_map: dict[str, str] = {}
    canonical_rows: list[dict[str, Any]] = []
    class_rows: list[list[str]] = []
    for members in sorted(classes.values(), key=lambda values: min(values)):
        def quality(roi_id: str) -> tuple[float, int, float, str]:
            row = row_by_id[roi_id]
            traces = [np.asarray(obs.get("trace", []), dtype=float) for obs in (row.get("recordings", {}) or {}).values()]
            finite_fraction = np.mean([np.isfinite(trace).mean() if trace.size else 0.0 for trace in traces]) if traces else 0.0
            valid_frames = int(sum(np.isfinite(trace).sum() for trace in traces))
            variability = float(sum(np.nanstd(trace) if trace.size else 0.0 for trace in traces))
            return finite_fraction, valid_frames, variability, roi_id
        canonical = max(members, key=quality)
        for member in members:
            canonical_map[member] = canonical
        canonical_row = dict(row_by_id[canonical])
        canonical_row["raw_roi_ids"] = sorted(members)
        canonical_row["identity_status"] = "duplicate_collapsed" if len(members) > 1 else "unique"
        canonical_rows.append(canonical_row)
        class_rows.append(sorted(members))
    return canonical_rows, canonical_map, class_rows


def _group_day_rows(day_rows: Sequence[Mapping[str, Any]], duplicate_rows: Sequence[Mapping[str, Any]], settings: Mapping[str, Any], day_key: str) -> list[dict[str, Any]]:
    threshold = float(settings.get("grouping_correlation_threshold", 0.8))
    minimum = int(settings.get("grouping_min_valid_frames", 300))
    excluded = set()
    if bool(settings.get("exclude_supported_duplicates_from_grouping", True)):
        for row in duplicate_rows:
            if row.get("duplicate_status") == "duplicate_supported":
                excluded.add((str(row["roi_a"]), str(row["roi_b"])))
                excluded.add((str(row["roi_b"]), str(row["roi_a"])))
    graph = {str(row["roi_id"]): set() for row in day_rows}
    pair_rows = []
    for index, left in enumerate(day_rows):
        for right in day_rows[index + 1:]:
            left_id, right_id = str(left["roi_id"]), str(right["roi_id"])
            if (left_id, right_id) in excluded:
                continue
            values = []
            per_recording = {}
            for exp_id in sorted(set(left["recordings"]) & set(right["recordings"])):
                correlation, valid, method = _aligned_correlation(left["recordings"][exp_id], right["recordings"][exp_id], minimum)
                diagnostic = _null_diagnostic(
                    left["recordings"][exp_id], right["recordings"][exp_id], minimum,
                    int(settings.get("grouping_max_null_shifts", 25)),
                    int(settings.get("grouping_seed", 12345)), f"{day_key}|{left_id}|{right_id}|{exp_id}",
                )
                per_recording[exp_id] = {"correlation": correlation, "valid_frames": valid, "correlation_method": method, **diagnostic}
            correlation, valid = _concatenated_correlation(left["recordings"], right["recordings"], minimum)
            if not np.isfinite(correlation):
                continue
            accepted = correlation >= threshold
            p_values = [value["null_pvalue"] for value in per_recording.values() if np.isfinite(value.get("null_pvalue", np.nan))]
            pair_rows.append({
                "day_id": day_key, "roi_a": min(left_id, right_id), "roi_b": max(left_id, right_id),
                "correlation": correlation, "valid_frames": valid, "recording_support_count": len(per_recording),
                "recording_evidence": per_recording,
                "null_pvalue": float(min(p_values)) if p_values else float("nan"),
                "null_significant": bool(p_values and min(p_values) <= 0.05),
                "group_edge": accepted, "group_decision_basis": "correlation_threshold_only",
                "correlation_aggregation": "raw_uncut_trace_concatenation",
            })
            if accepted:
                graph[left_id].add(right_id)
                graph[right_id].add(left_id)
    groups = []
    unseen = set(graph)
    while unseen:
        root = sorted(unseen)[0]
        queue = deque([root])
        unseen.remove(root)
        members = []
        while queue:
            node = queue.popleft()
            members.append(node)
            for neighbour in sorted(graph[node] & unseen):
                unseen.remove(neighbour)
                queue.append(neighbour)
        groups.append(sorted(members))
    return pair_rows + [{
        "day_id": day_key, "group_id": f"{day_key}|group{index + 1}", "members": members,
        "group_size": len(members), "group_status": "putative_group" if len(members) > 1 else "singleton",
    } for index, members in enumerate(groups)]


def _group_rows(duplicate_rows: Sequence[Mapping[str, Any]], source: Mapping[str, Any], exp_id: str, settings: Mapping[str, Any]) -> list[dict[str, Any]]:
    roi_rows = {row["roi_id"]: row for row in _roi_rows(source, exp_id)}
    threshold = float(settings.get("grouping_correlation_threshold", 0.8))
    minimum = int(settings.get("grouping_min_valid_frames", 300))
    excluded = set()
    if bool(settings.get("exclude_supported_duplicates_from_grouping", True)):
        for row in duplicate_rows:
            if row.get("duplicate_status") == "duplicate_supported":
                excluded.add((str(row.get("roi_a")), str(row.get("roi_b"))))
                excluded.add((str(row.get("roi_b")), str(row.get("roi_a"))))
    graph: dict[str, set[str]] = {key: set() for key in roi_rows}
    pair_rows: list[dict[str, Any]] = []
    keys = sorted(roi_rows)
    for index, left_key in enumerate(keys):
        for right_key in keys[index + 1:]:
            if (left_key, right_key) in excluded:
                continue
            correlation, valid = _correlation(roi_rows[left_key]["trace"], roi_rows[right_key]["trace"], minimum)
            if not np.isfinite(correlation):
                continue
            accepted = bool(correlation >= threshold)
            pair_rows.append({"exp_id": exp_id, "roi_a": left_key, "roi_b": right_key, "correlation": correlation, "valid_frames": valid, "group_edge": accepted})
            if accepted:
                graph[left_key].add(right_key)
                graph[right_key].add(left_key)
    groups: list[list[str]] = []
    unseen = set(graph)
    while unseen:
        root = sorted(unseen)[0]
        queue = deque([root]); unseen.remove(root); members = []
        while queue:
            node = queue.popleft(); members.append(node)
            for neighbour in sorted(graph[node] & unseen):
                unseen.remove(neighbour); queue.append(neighbour)
        groups.append(sorted(members))
    return pair_rows + [{"exp_id": exp_id, "group_id": f"{exp_id}|group{index + 1}", "members": members, "group_size": len(members), "group_status": "putative_group" if len(members) > 1 else "singleton"} for index, members in enumerate(groups)]


def _write_identity_report(family_cache_path: Path, cache: Mapping[str, Any]) -> dict[str, str]:
    """Write stable machine-readable identity summaries beside the family cache."""
    report_root = family_cache_path.parent
    json_path = report_root / "multi_dendrites_identity_report.json"
    duplicates_path = report_root / "multi_dendrites_duplicate_matches.csv"
    groups_path = report_root / "multi_dendrites_putative_groups.csv"
    duplicate_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    report_scopes = {}
    for scope, value in sorted((cache.get("scopes", {}) or {}).items()):
        if not isinstance(value, Mapping):
            continue
        report_scopes[scope] = {
            key: value.get(key) for key in (
                "exp_ids", "n_unique_rois", "n_deduplicated_segments",
                "n_recording_observations", "inferential_unit",
            )
        }
        for row in value.get("duplicates", []) or []:
            duplicate_rows.append({
                "scope": scope, "roi_a": row.get("roi_a"), "roi_b": row.get("roi_b"),
                "duplicate_status": row.get("duplicate_status"),
                "identity_match_status": row.get("identity_match_status"),
                "duplicate_confidence": row.get("duplicate_confidence"),
                "mean_trace_correlation": row.get("mean_trace_correlation"),
                "recording_support_count": row.get("recording_support_count"),
                "recording_count": row.get("recording_count"),
                "recording_evidence": json.dumps(row.get("recording_evidence", {}), sort_keys=True, default=str),
            })
        for row in value.get("groups", []) or []:
            if row.get("group_status") != "putative_group":
                continue
            group_rows.append({
                "scope": scope, "group_id": row.get("group_id"),
                "group_size": row.get("group_size"),
                "members": json.dumps(row.get("members", []), sort_keys=True),
                "group_status": row.get("group_status"),
            })
    report = {
        "schema_version": cache.get("schema_version"),
        "scopes": report_scopes,
        "duplicate_match_rows": duplicate_rows,
        "putative_group_rows": group_rows,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str))
    with duplicates_path.open("w", newline="") as handle:
        fields = list(duplicate_rows[0]) if duplicate_rows else ["scope", "roi_a", "roi_b", "identity_match_status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(duplicate_rows)
    with groups_path.open("w", newline="") as handle:
        fields = list(group_rows[0]) if group_rows else ["scope", "group_id", "group_size", "members", "group_status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(group_rows)
    return {"json": str(json_path), "duplicates_csv": str(duplicates_path), "groups_csv": str(groups_path)}


def run_grouping_families(config: Mapping[str, Any], source_cache_path: Path, family_cache_path: Path, *, plots_only: bool = False) -> dict[str, Any]:
    source = load_npz_cache(source_cache_path)
    settings = _settings(config)
    previous = load_npz_cache(family_cache_path) if family_cache_path.exists() else {}
    previous_scopes = previous.get("scopes", {}) if isinstance(previous, Mapping) else {}
    scopes: dict[str, Any] = {}
    summary = {"reused": [], "recomputed": [], "families": ["cross_plane_duplicates", "putative_neuron_groups"]}
    by_day: dict[str, list[str]] = defaultdict(list)
    for exp_id, exp_meta in sorted((source.get("experiments", {}) or {}).items()):
        by_day[_day_key(str(exp_id), exp_meta)].append(str(exp_id))
    for scope, exp_ids in sorted(by_day.items()):
        signature = dependency_signature(
            FAMILY_SCHEMA,
            [_scope_signature((source.get("experiments", {}) or {}).get(exp_id, {}), settings) for exp_id in exp_ids],
            settings,
        )
        cached = previous_scopes.get(scope, {}) if isinstance(previous_scopes, Mapping) else {}
        if not plots_only and cached.get("signature") == signature:
            scopes[scope] = cached
            summary["reused"].append(scope)
            continue
        recording_duplicates = {exp_id: _duplicate_rows(source, exp_id, settings) for exp_id in exp_ids} if bool(settings.get("duplicate_detection_enabled", True)) else {}
        duplicates = _score_concatenated_duplicate_rows(
            source, exp_ids, _merge_duplicate_rows(recording_duplicates), settings,
        )
        duplicates = _select_duplicate_edges(duplicates)
        day_rows = _day_roi_rows(source, exp_ids)
        canonical_rows, canonical_map, identity_classes = _canonical_identity_rows(day_rows, duplicates)
        groups = _group_day_rows(canonical_rows, duplicates, settings, scope) if bool(settings.get("grouping_enabled", True)) else []
        scopes[scope] = {
            "signature": signature, "exp_ids": exp_ids, "duplicates": duplicates, "groups": groups,
            "n_unique_rois": len(day_rows),
            "n_deduplicated_segments": len(canonical_rows),
            "n_recording_observations": sum(len(row["recordings"]) for row in day_rows),
            "duplicate_equivalence_classes": identity_classes,
            "canonical_roi_map": canonical_map,
            "canonical_identities": [{"roi_id": row["roi_id"], "raw_roi_ids": row["raw_roi_ids"], "identity_status": row["identity_status"]} for row in canonical_rows],
            "inferential_unit": "roi_day",
        }
        summary["recomputed"].append(scope)
    if not plots_only:
        family_cache = {"schema_version": FAMILY_SCHEMA, "scopes": scopes, "summary": summary}
        save_npz_cache(family_cache_path, family_cache)
        summary["report_paths"] = _write_identity_report(family_cache_path, family_cache)
    return summary


def main(argv: Sequence[str] | None = None, *, config_override: Mapping[str, Any] | None = None, config_path_override: Path | None = None) -> int:
    config_path = config_path_override or Path("analysis/multi_dendrites_pipeline/pipeline_config.json")
    with Path(config_path).open() as handle:
        raw_config = json.load(handle)
    config = dict(config_override) if config_override else normalize_staged_config(raw_config, pipeline="multi_dendrites", base_dir=Path(config_path).parent)
    config["pipeline"] = {**dict(config.get("pipeline") or {}), "name": "multi_dendrites"}
    config["analysis_name"] = "multi_dendrites_pipeline"
    config["all_rois_as_dendrites"] = True
    config.setdefault("channel", 0)
    multi_dir = str(Path(__file__).resolve().parent)
    if multi_dir not in sys.path:
        sys.path.insert(0, multi_dir)
    status = shared_pipeline_main(argv, config_override=config, config_path_override=Path(config_path))
    source_cache_root = (config.get("cache_paths") or {}).get("source")
    source_cache_path = config.get("cache_path") or (
        Path(source_cache_root) / "source_cache.npz"
        if source_cache_root
        else Path(config.get("output_dir", "results/multi_dendrites_pipeline")) / "analysis" / "cache" / "source" / "source_cache.npz"
    )
    source_cache = Path(str(source_cache_path))
    family_root = Path(str((config.get("cache_paths", {}) or {}).get("for_analysis") or Path(config.get("output_dir", "results/multi_dendrites_pipeline")) / "analysis" / "cache" / "for_analysis"))
    family_cache = family_root / "multi_dendrites_families.npz"
    summary = run_grouping_families(config, source_cache, family_cache, plots_only=bool(config.get("plots_only", False))) if source_cache.exists() else {"status": "source_cache_missing"}
    print(json.dumps({"pipeline": "multi_dendrites", "grouping_cache": str(family_cache), "grouping_summary": summary}, sort_keys=True, default=str))
    return int(status or 0)


if __name__ == "__main__":
    raise SystemExit(main())
