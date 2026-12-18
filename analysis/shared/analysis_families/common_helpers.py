from __future__ import annotations

import re
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from analysis.compartment_common import find_first_key, read_pickle
from analysis.shared.state_utils import canonical_state_label, combined_movie_state_label
from analysis.shared.analysis_families.shared_metrics import (
    EVENT_DETECTION_METHODS,
    get_active_combined_event_window_frames,
    get_active_event_detection_method,
)


BLANK_MOVIE_PATH = r"D:\bonsai_resources\all_movie_clips_bv_sets\007\00000"
GRATING_PREFIX = r"D:\bonsai_resources\all_movie_clips_bv_sets\007\01"
ZEBRA_PREFIX = r"D:\bonsai_resources\all_movie_clips_bv_sets\007\02"
LOCOMOTION_THRESHOLD_FRACTION = 3.0


def row_entity_id(row: Mapping[str, Any]) -> str:
    """Return the canonical entity identifier from any normalized family row."""
    for key in (
        "unit_id", "subject_id", "global_soma_id", "global_bouton_id",
        "global_dendrite_id", "global_spine_id", "roi_key", "roi_id",
    ):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def row_compartments(rows: Sequence[Mapping[str, Any]], *, include_all: bool = True) -> List[str]:
    """Return observed compartments without assuming a fixed pipeline schema."""
    observed = sorted({str(row.get("compartment") or "").strip().lower() for row in rows if str(row.get("compartment") or "").strip()})
    return (["all"] if include_all else []) + observed


def movie_feature_blocks(row: Mapping[str, Any], columns: Sequence[str]) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    prefixes = sorted({match.group(1) for column in columns if (match := re.match(r"^(F\d+)_", str(column)))}, key=lambda value: int(value[1:]))
    for prefix in prefixes:
        if str(row.get(f"{prefix}_type") or "").strip().lower() != "movie":
            continue
        name = row.get(f"{prefix}_name")
        if name:
            blocks.append({"prefix": prefix, "name": str(name)})
    return blocks


def classify_movie_name(feature_name: Any) -> str:
    name = str(feature_name or "").strip().replace("/", "\\").lower()
    if name == BLANK_MOVIE_PATH.lower():
        return "blank"
    if name.startswith(GRATING_PREFIX.lower()):
        return "grating"
    if name.startswith(ZEBRA_PREFIX.lower()):
        return "zebra"
    return "movies"


def movie_trial_type_suffix(trial_type: Any) -> str:
    return {"blank": "blank", "grating": "gratings", "zebra": "zebras", "movies": "movies", "movie": "movies"}.get(canonical_state_label(trial_type), canonical_state_label(trial_type) or "movies")


def _robust_sigma(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if np.isfinite(mad) and mad > 0:
        return 1.4826 * mad
    std = float(np.std(finite))
    return std if np.isfinite(std) and std > 0 else 1.0


def interpolate_series(target_t: np.ndarray, source_t: np.ndarray, source_y: np.ndarray) -> np.ndarray:
    target = np.asarray(target_t, dtype=float)
    source_t = np.asarray(source_t, dtype=float)
    source_y = np.asarray(source_y, dtype=float)
    valid = np.isfinite(source_t) & np.isfinite(source_y)
    if target.size == 0 or valid.sum() == 0:
        return np.full(target.shape, np.nan, dtype=float)
    source_t, source_y = source_t[valid], source_y[valid]
    order = np.argsort(source_t)
    source_t, source_y = source_t[order], source_y[order]
    if source_t.size == 1:
        return np.full(target.shape, source_y[0], dtype=float)
    # Samples outside the measured auxiliary-signal range are unknown.
    # Do not turn missing wheel data into an artificial constant speed.
    return np.interp(target, source_t, source_y, left=np.nan, right=np.nan)


def extract_series_bundle(path: Path, signal_priority: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    bundle = read_pickle(path)
    if isinstance(bundle, Mapping):
        time = find_first_key(bundle, ["t", "time", "timeline"])
        series = find_first_key(bundle, signal_priority)
        if series is None:
            candidates = [value for value in bundle.values() if isinstance(value, (list, tuple, np.ndarray))]
            if not candidates:
                raise KeyError(f"No numeric series found in {path}")
            series = candidates[0]
        values = np.asarray(series, dtype=float)
        axis = np.arange(values.size, dtype=float) if time is None else np.asarray(time, dtype=float)
        return axis, values, dict(bundle)
    values = np.asarray(bundle, dtype=float)
    if values.ndim == 1:
        return np.arange(values.size, dtype=float), values, {"series": values}
    raise TypeError(f"Unexpected series bundle type in {path}")


def choose_locomotion_threshold(explicit_threshold: Optional[float], thresholds: Sequence[float], wheel: Optional[np.ndarray]) -> float:
    if explicit_threshold is not None and np.isfinite(explicit_threshold):
        return float(explicit_threshold)
    finite = [float(value) for value in thresholds if np.isfinite(value)]
    if finite:
        return float(np.median(finite))
    if wheel is not None and np.isfinite(wheel).any():
        wheel_abs = np.abs(np.asarray(wheel, dtype=float))
        return float(np.nanmedian(wheel_abs) + LOCOMOTION_THRESHOLD_FRACTION * _robust_sigma(wheel_abs))
    return 0.0



PUPIL_NREM_CATEGORY_SLUGS = {0: "extra_small", 1: "small", 2: "medium", 3: "big", 4: "extra_big"}

def _nearest_categorical_interpolation(target_t: np.ndarray, source_t: np.ndarray, source_values: np.ndarray, fill_value: int = -1) -> np.ndarray:
    target = np.asarray(target_t, dtype=float).reshape(-1)
    source_t = np.asarray(source_t, dtype=float).reshape(-1)
    source_values = np.asarray(source_values).reshape(-1)
    usable = min(source_t.size, source_values.size)
    result = np.full(target.shape, fill_value, dtype=int)
    if usable == 0:
        return result
    source_t, source_values = source_t[:usable], source_values[:usable]
    valid = np.isfinite(source_t) & np.isfinite(source_values.astype(float, copy=False))
    if not np.any(valid):
        return result
    source_t, source_values = source_t[valid], np.rint(source_values[valid]).astype(int)
    order = np.argsort(source_t, kind="stable")
    source_t, source_values = source_t[order], source_values[order]
    positions = np.searchsorted(source_t, target, side="left")
    right = np.clip(positions, 0, source_t.size - 1)
    left = np.clip(positions - 1, 0, source_t.size - 1)
    nearest = np.where(np.abs(source_t[right] - target) < np.abs(target - source_t[left]), right, left)
    inside = (target >= source_t[0]) & (target <= source_t[-1])
    result[inside] = source_values[nearest[inside]]
    return result

def build_pupil_nrem_substate_masks(
    exp_time: np.ndarray,
    sleep_state: Mapping[str, Any],
    *,
    eye_bundle: Optional[Mapping[str, Any]] = None,
    eye_path: Optional[Path] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    time = np.asarray(exp_time, dtype=float).reshape(-1)
    unavailable = {"pupil_nrem_available": False, "pupil_nrem_state_labels": {}, "pupil_nrem_category_counts": {}, "pupil_nrem_mapping_status": "unavailable"}
    categories = sleep_state.get("pupil_nrem_category")
    if categories is None:
        return {}, unavailable
    categories = np.asarray(categories).reshape(-1)
    if categories.size == 0:
        return {}, unavailable
    if eye_bundle is None and eye_path is not None and eye_path.exists():
        try:
            loaded = read_pickle(eye_path)
            eye_bundle = loaded if isinstance(loaded, Mapping) else None
        except Exception:
            eye_bundle = None
    if not isinstance(eye_bundle, Mapping):
        return {}, {**unavailable, "pupil_nrem_mapping_status": "missing_eye_bundle"}
    frames = np.asarray(eye_bundle.get("frame", []), dtype=float).reshape(-1)
    if frames.size == 0:
        return {}, {**unavailable, "pupil_nrem_mapping_status": "missing_eye_frame"}
    state_time = np.asarray(sleep_state.get("state_10hz_t", []), dtype=float).reshape(-1)
    state_codes = np.asarray(sleep_state.get("state_10hz", []), dtype=float).reshape(-1)
    usable = min(state_time.size, state_codes.size, frames.size)
    if usable == 0:
        return {}, {**unavailable, "pupil_nrem_mapping_status": "missing_sleep_timeline"}
    state_time, state_codes, frames = state_time[:usable], state_codes[:usable], frames[:usable]
    finite_frame = np.isfinite(frames)
    frame_index = np.zeros(frames.shape, dtype=np.int64)
    frame_index[finite_frame] = np.rint(frames[finite_frame]).astype(np.int64)
    valid_frame = finite_frame & (frame_index >= 0) & (frame_index < categories.size)
    category_on_state = np.full(usable, -1, dtype=int)
    category_on_state[valid_frame] = np.rint(categories[frame_index[valid_frame]]).astype(int)
    category_labels = sleep_state.get("pupil_nrem_category_labels", {})
    if not isinstance(category_labels, Mapping):
        category_labels = {}
    labels = {}
    for category, slug in PUPIL_NREM_CATEGORY_SLUGS.items():
        raw = category_labels.get(category, category_labels.get(str(category), f"{slug.replace('_', '-')} pupil NREM"))
        labels[category] = {"state": f"nrem_pupil_{slug}", "display": str(raw)}
    category_on_time = _nearest_categorical_interpolation(time, state_time, category_on_state)
    sleep_on_time = _nearest_categorical_interpolation(time, state_time, state_codes)
    masks, counts = {}, {}
    for category, payload in labels.items():
        mask = (category_on_time == category) & (sleep_on_time == 2)
        masks[payload["state"]] = mask
        counts[payload["state"]] = int(np.count_nonzero(mask))
    return masks, {
        "pupil_nrem_available": True,
        "pupil_nrem_state_labels": {payload["state"]: payload["display"] for payload in labels.values()},
        "pupil_nrem_category_counts": counts,
        "pupil_nrem_sextiles": np.asarray(sleep_state.get("pupil_nrem_sextiles", []), dtype=float).tolist(),
        "pupil_nrem_analysis_version": sleep_state.get("pupil_nrem_analysis_version"),
        "pupil_nrem_mapping_status": "mapped",
    }

def build_state_masks_sleep(exp_time: np.ndarray, sleep_state: Mapping[str, Any], *, exp_root: Optional[Path] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    time = np.asarray(exp_time, dtype=float)
    state_time = np.asarray(sleep_state.get("state_10hz_t", []), dtype=float)
    state_codes = np.asarray(sleep_state.get("state_10hz", []), dtype=float)
    usable = min(state_time.size, state_codes.size)
    state_time = state_time[:usable]
    state_codes = state_codes[:usable]
    valid_state = np.isfinite(state_time) & np.isfinite(state_codes)
    state_time = state_time[valid_state]
    state_codes = state_codes[valid_state]
    if state_time.size:
        order = np.argsort(state_time, kind="stable")
        state_time = state_time[order]
        state_codes = state_codes[order]
    codes = np.full(time.shape, -1, dtype=int)
    if state_time.size and state_codes.size:
        inside = (time >= state_time.min()) & (time <= state_time.max())
        if inside.any():
            codes[inside] = np.rint(np.interp(time[inside], state_time, state_codes)).astype(int)
    labels = {0: "active_awake", 1: "quiet_awake", 2: "nrem", 3: "rem"}
    masks = {label: codes == code for code, label in labels.items()}
    masks["all"] = np.ones(time.shape, dtype=bool)
    eye_path = None
    if exp_root is not None:
        for candidate in ('dlcEyeLeft_resampled.pickle', 'dlcEyeRight_resampled.pickle'):
            path = Path(exp_root) / 'recordings' / candidate
            if path.exists():
                eye_path = path
                break
    pupil_masks, pupil_meta = build_pupil_nrem_substate_masks(time, sleep_state, eye_path=eye_path)
    masks.update(pupil_masks)
    return masks, {'state_labels': labels, 'state_codes_on_calcium_time': codes, **pupil_meta}


def _movie_state_segments(time: np.ndarray, trial_mask: np.ndarray, sleep_codes: Optional[np.ndarray], sleep_labels: Mapping[int, str]) -> List[Tuple[np.ndarray, Optional[str], Optional[int]]]:
    indices = np.flatnonzero(trial_mask)
    if indices.size == 0 or sleep_codes is None:
        return [(trial_mask, None, None)]
    codes = np.asarray(sleep_codes, dtype=int)
    values = codes[indices]
    segments: List[Tuple[np.ndarray, Optional[str], Optional[int]]] = []
    start = 0
    for offset in range(1, indices.size + 1):
        if offset < indices.size and values[offset] == values[start]:
            continue
        segment_mask = np.zeros(trial_mask.shape, dtype=bool)
        segment_mask[indices[start:offset]] = True
        code = int(values[start])
        segments.append((segment_mask, sleep_labels.get(code) if code >= 0 else None, code if code >= 0 else None))
        start = offset
    return segments


def build_state_masks_movie(
    exp_time: np.ndarray,
    trial_rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    wheel_time: Optional[np.ndarray],
    wheel_speed: Optional[np.ndarray],
    sleep_state: Optional[Mapping[str, Any]],
    locomotion_threshold: float,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]], Optional[np.ndarray]]:
    time = np.asarray(exp_time, dtype=float)
    wheel = interpolate_series(time, wheel_time, wheel_speed) if wheel_time is not None and wheel_speed is not None else None
    masks: Dict[str, np.ndarray] = {"all": np.ones(time.shape, dtype=bool)}
    metadata: List[Dict[str, Any]] = []
    sleep_codes_on_time = None
    if isinstance(sleep_state, Mapping):
        state_time = np.asarray(sleep_state.get("state_10hz_t", []), dtype=float)
        state_codes = np.asarray(sleep_state.get("state_10hz", []), dtype=float)
        if state_time.size and state_codes.size:
            sleep_codes_on_time = np.full(time.shape, -1, dtype=int)
            inside = (time >= state_time.min()) & (time <= state_time.max())
            if inside.any():
                sleep_codes_on_time[inside] = np.rint(np.interp(time[inside], state_time, state_codes)).astype(int)
    sleep_labels = {0: "active_awake", 1: "quiet_awake", 2: "nrem", 3: "rem"}
    for index, row in enumerate(trial_rows):
        blocks = movie_feature_blocks(row, columns)
        if len(blocks) > 1:
            metadata.append({"trial_index": index, "parent_trial_index": index, "warning": "multiple movie features detected; trial skipped", "trial_row": dict(row)})
            continue
        category = classify_movie_name(blocks[0]["name"]) if blocks else canonical_state_label(row.get("state_label") or row.get("state") or row.get("trial_type") or row.get("F1_type") or "movies")
        if category == "movie":
            category = "movies"
        start = row.get("start", row.get("onset", row.get("trial_start", row.get("time"))))
        end = row.get("end", row.get("trial_end"))
        if end is None and row.get("duration") is not None:
            try:
                end = float(start) + float(row.get("duration"))
            except (TypeError, ValueError):
                end = None
        try:
            start_value = float(start)
            end_value = float(end) if end is not None else start_value
        except (TypeError, ValueError):
            continue
        if end_value <= start_value:
            continue
        trial_mask = (time >= start_value) & (time < end_value)
        trial_wheel = wheel[trial_mask] if wheel is not None else np.asarray([], dtype=float)
        wheel_score = float(np.nanmedian(np.abs(trial_wheel))) if np.isfinite(trial_wheel).any() else float("nan")
        segments = _movie_state_segments(time, trial_mask, sleep_codes_on_time, sleep_labels)
        if sleep_codes_on_time is None:
            fallback = "quiet_awake" if not np.isfinite(wheel_score) or wheel_score < locomotion_threshold else "active_awake"
            segments = [(trial_mask, fallback, None)]
        else:
            # A sleep timeline is authoritative: code -1 is an explicitly
            # unassigned interval and must not be relabeled from locomotion.
            segments = [segment for segment in segments if segment[1] is not None]
        for segment_index, (segment_mask, sleep_label, sleep_code) in enumerate(segments):
            if not np.any(segment_mask):
                continue
            key = combined_movie_state_label(sleep_label, category) or "quiet_awake_movies"
            masks.setdefault(key, np.zeros(time.shape, dtype=bool))
            masks[key] |= segment_mask
            segment_times = time[segment_mask]
            segment_start = float(np.min(segment_times))
            segment_end = float(np.max(segment_times))
            metadata.append({
                "trial_index": index, "parent_trial_index": index, "segment_index": segment_index,
                "parent_start": start_value, "parent_end": end_value,
                "state_label": key, "category": category, "movie_trial_type": category,
                "sleep_state_label": sleep_label, "sleep_state": sleep_label, "sleep_code": sleep_code,
                "movie_state_label": key, "wheel_score": wheel_score,
                "start": segment_start, "end": segment_end, "duration": segment_end - segment_start,
                "segment_duration": segment_end - segment_start, "locomotion_threshold": locomotion_threshold,
            })
    return masks, metadata, wheel

def _permutation_cache_key(values_a: np.ndarray, values_b: np.ndarray, paired: bool, shuffle_n: int, seed: int) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(values_a, dtype=np.float64).tobytes())
    digest.update(b"|")
    digest.update(np.asarray(values_b, dtype=np.float64).tobytes())
    digest.update(f"|{int(bool(paired))}|{int(shuffle_n)}|{int(seed)}".encode())
    return digest.hexdigest()


def _permutation_null(
    values_a: np.ndarray,
    values_b: np.ndarray,
    paired: bool,
    shuffle_n: int,
    seed: int = 12345,
    shuffle_cache: Dict[str, Any] | None = None,
) -> np.ndarray:
    key = _permutation_cache_key(values_a, values_b, paired, shuffle_n, seed)
    if shuffle_cache is not None:
        entry = shuffle_cache.setdefault("entries", {}).get(key)
        if isinstance(entry, Mapping):
            cached = np.asarray(entry.get("null", []), dtype=float)
            if cached.size >= int(shuffle_n):
                return cached[: int(shuffle_n)]
    rng = np.random.default_rng(seed)
    null: List[float] = []
    if paired:
        differences = values_a - values_b
        for _ in range(int(shuffle_n)):
            signs = rng.choice((-1.0, 1.0), size=differences.size)
            null.append(float(np.mean(differences * signs)))
    else:
        pooled = np.concatenate([values_a, values_b])
        n_a = values_a.size
        for _ in range(int(shuffle_n)):
            permuted = rng.permutation(pooled.size)
            null.append(float(np.mean(pooled[permuted[:n_a]]) - np.mean(pooled[permuted[n_a:]])))
    result = np.asarray(null, dtype=float)
    if shuffle_cache is not None:
        shuffle_cache.setdefault("entries", {})[key] = {
            "null": result,
            "paired": bool(paired),
            "shuffle_n": int(shuffle_n),
            "seed": int(seed),
        }
    return result


def _permutation_pvalue(
    observed: float,
    values_a: np.ndarray,
    values_b: np.ndarray,
    paired: bool,
    shuffle_n: int,
    seed: int = 12345,
    shuffle_cache: Dict[str, Any] | None = None,
) -> float:
    if not np.isfinite(observed) or shuffle_n <= 0:
        return float("nan")
    null = _permutation_null(values_a, values_b, paired, shuffle_n, seed, shuffle_cache)
    return float((np.sum(np.abs(null) >= abs(observed)) + 1) / (len(null) + 1))


def _ci_from_effect(effect: float, standard_error: float, degrees_of_freedom: int) -> tuple[float, float]:
    if not np.isfinite(effect) or not np.isfinite(standard_error) or standard_error < 0 or degrees_of_freedom <= 0:
        return float("nan"), float("nan")
    critical = float(stats.t.ppf(0.975, degrees_of_freedom))
    half_width = critical * standard_error
    return float(effect - half_width), float(effect + half_width)


def _safe_nanmean(values: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    return float(np.mean(finite)) if finite.size else float("nan")


def paired_comparison(values_by_state: Mapping[str, Mapping[str, Sequence[float]]], state_a: str, state_b: str, metric_name: str, shuffle_n: int, *, shuffle_cache: Dict[str, Any] | None = None) -> Dict[str, Any]:
    subjects = sorted(set(values_by_state.get(state_a, {})) & set(values_by_state.get(state_b, {})))
    a = np.asarray([_safe_nanmean(values_by_state[state_a][subject]) for subject in subjects], dtype=float)
    b = np.asarray([_safe_nanmean(values_by_state[state_b][subject]) for subject in subjects], dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    result = stats.ttest_rel(a, b, nan_policy="omit") if a.size >= 2 else None
    effect = float(np.nanmean(a - b)) if a.size else float("nan")
    differences = a - b
    standard_error = float(np.std(differences, ddof=1) / np.sqrt(a.size)) if a.size > 1 else float("nan")
    lower_ci, upper_ci = _ci_from_effect(effect, standard_error, a.size - 1)
    return {"metric": metric_name, "state_a": state_a, "state_b": state_b, "paired": True, "test_choice": "paired_ttest", "n_subjects": int(a.size), "effect_size": effect, "lower_ci": lower_ci, "upper_ci": upper_ci, "classical_p": float(result.pvalue) if result is not None else float("nan"), "shuffle_p": _permutation_pvalue(effect, a, b, True, int(shuffle_n), shuffle_cache=shuffle_cache), "shuffle_n": int(shuffle_n)}


def independent_comparison(values_by_state: Mapping[str, Mapping[str, Sequence[float]]], state_a: str, state_b: str, metric_name: str, shuffle_n: int, *, shuffle_cache: Dict[str, Any] | None = None) -> Dict[str, Any]:
    a = np.asarray([_safe_nanmean(value) for value in values_by_state.get(state_a, {}).values()], dtype=float)
    b = np.asarray([_safe_nanmean(value) for value in values_by_state.get(state_b, {}).values()], dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    result = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit") if a.size >= 2 and b.size >= 2 else None
    effect = float(np.nanmean(a) - np.nanmean(b)) if a.size and b.size else float("nan")
    standard_error = float(np.sqrt(np.var(a, ddof=1) / a.size + np.var(b, ddof=1) / b.size)) if a.size >= 2 and b.size >= 2 else float("nan")
    degrees_of_freedom = int(a.size + b.size - 2)
    lower_ci, upper_ci = _ci_from_effect(effect, standard_error, degrees_of_freedom)
    return {"metric": metric_name, "state_a": state_a, "state_b": state_b, "paired": False, "test_choice": "welch_ttest", "n_subjects": int(min(a.size, b.size)), "n_state_a": int(a.size), "n_state_b": int(b.size), "effect_size": effect, "lower_ci": lower_ci, "upper_ci": upper_ci, "classical_p": float(result.pvalue) if result is not None else float("nan"), "shuffle_p": _permutation_pvalue(effect, a, b, False, int(shuffle_n), shuffle_cache=shuffle_cache), "shuffle_n": int(shuffle_n)}

def apply_bonferroni_correction(records: List[Dict[str, Any]]) -> int:
    valid = [record for record in records if record.get("available") and np.isfinite(record.get("raw_pvalue", np.nan))]
    for record in records:
        record["adjusted_pvalue"] = float("nan")
        record["significant"] = False
        record["star"] = ""
    for record in valid:
        adjusted = min(float(record["raw_pvalue"]) * len(valid), 1.0)
        record["adjusted_pvalue"] = adjusted
        record["significant"] = adjusted < 0.05
        record["star"] = "*" if record["significant"] else ""
    return len(valid)


def build_event_info(trace: np.ndarray, time: Optional[np.ndarray] = None, *, method: str = "derivative", include_all_methods: bool = True) -> Dict[str, Any]:
    values = np.asarray(trace, dtype=float)
    method = get_active_event_detection_method(method)
    axis = np.arange(values.size, dtype=float) if time is None else np.asarray(time, dtype=float)
    finite = np.isfinite(values)
    baseline = float(np.nanmedian(values[finite])) if finite.any() else 0.0
    scale = float(np.nanstd(values[finite])) if finite.any() else 0.0
    amplitude_threshold = baseline + 3.0 * (scale if scale > 0 else 1.0)
    derivative_signal = (np.abs(np.gradient(np.nan_to_num(values, nan=baseline))) if values.size >= 2 else np.zeros_like(values, dtype=float))
    derivative_threshold = float(np.nanmedian(derivative_signal) + 3.0 * (np.nanstd(derivative_signal) or 1.0)) if derivative_signal.size else float("nan")
    if method == "derivative":
        signal = derivative_signal
        threshold = derivative_threshold
        active = np.isfinite(signal) & (signal > threshold)
    elif method == "combined":
        amplitude_active = np.isfinite(values) & (values > amplitude_threshold)
        derivative_active = np.isfinite(derivative_signal) & (derivative_signal > derivative_threshold)
        window = get_active_combined_event_window_frames()
        amplitude_near = np.zeros(values.size, dtype=bool)
        for index in np.flatnonzero(amplitude_active):
            amplitude_near[max(0, int(index) - window):min(values.size, int(index) + window + 1)] = True
        active = derivative_active & amplitude_near
        signal = derivative_signal
        threshold = derivative_threshold
    else:
        signal = values
        threshold = amplitude_threshold
        active = np.isfinite(signal) & (signal > threshold)
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    runs = [(int(start), int(start)) for start in starts]
    duration = float(np.nanmax(axis) - np.nanmin(axis)) if axis.size > 1 and np.isfinite(axis).any() else float(values.size)
    frequency = float(len(runs) * 60.0 / duration) if duration > 0 else float("nan")
    result = {
        "event_count": int(len(runs)), "event_runs": runs, "event_frequency_per_min": frequency,
        "event_active_frame_count": int(np.count_nonzero(active)),
        "duration_seconds": duration, "threshold": threshold, "method": method,
        "source_series": "first_derivative" if method == "derivative" else ("combined" if method == "combined" else "trace"),
        "active": bool(len(runs) > 0),
        "amplitude_threshold": float(amplitude_threshold), "derivative_threshold": float(derivative_threshold),
        "combined_window_frames": get_active_combined_event_window_frames() if method == "combined" else None,
        "primary_method": method, "event_detection_methods": list(EVENT_DETECTION_METHODS),
    }
    if include_all_methods:
        result["methods"] = {name: build_event_info(values, axis, method=name, include_all_methods=False) for name in EVENT_DETECTION_METHODS}
    return result

def trial_activity_means(trace: np.ndarray, time: np.ndarray, duration_s: Optional[float]) -> Tuple[float, float]:
    values = np.asarray(trace, dtype=float)
    axis = np.asarray(time, dtype=float)
    baseline = values[np.isfinite(axis) & (axis < 0)]
    end = float(duration_s) if duration_s is not None and np.isfinite(duration_s) else np.inf
    stimulus = values[np.isfinite(axis) & (axis >= 0) & (axis < end)]
    return (float(np.nanmean(baseline)) if baseline.size else float("nan"), float(np.nanmean(stimulus)) if stimulus.size else float("nan"))


def welch_ttest_summary(values_a: Sequence[float], values_b: Sequence[float]) -> Dict[str, Any]:
    a = np.asarray(values_a, dtype=float); b = np.asarray(values_b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    result = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit") if a.size >= 2 and b.size >= 2 else None
    p_value = float(result.pvalue) if result is not None and np.isfinite(result.pvalue) else float("nan")
    effect = float(np.nanmean(a) - np.nanmean(b)) if a.size and b.size else float("nan")
    standard_error = float(np.sqrt(np.nanvar(a, ddof=1) / a.size + np.nanvar(b, ddof=1) / b.size)) if a.size >= 2 and b.size >= 2 else float("nan")
    ci_half_width = 1.96 * standard_error if np.isfinite(standard_error) else float("nan")
    return {"available": result is not None, "comparison": "stimulus_vs_blank", "test_choice": "welch_ttest", "statistic": float(result.statistic) if result is not None else float("nan"), "raw_pvalue": p_value, "adjusted_pvalue": p_value, "effect_size": effect, "lower_ci": effect - ci_half_width if np.isfinite(ci_half_width) else float("nan"), "upper_ci": effect + ci_half_width if np.isfinite(ci_half_width) else float("nan"), "n_a": int(a.size), "n_b": int(b.size), "significant": False, "star": ""}


def extract_cut_neural_bundle(path: Path, preferred_keys: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    bundle = read_pickle(path)
    if isinstance(bundle, Mapping):
        time = find_first_key(bundle, ["t", "time", "timeline"])
        keys = list(preferred_keys or []) + ["dF", "dff", "dF/F", "df", "signal"]
        values = find_first_key(bundle, keys)
        if values is None:
            values = next((value for value in bundle.values() if isinstance(value, (list, tuple, np.ndarray))), None)
        array = np.asarray(values, dtype=float)
        if array.ndim != 3:
            raise ValueError(f"Expected 3D cut-neural array, got {array.shape}")
        axis = np.arange(array.shape[-1], dtype=float) if time is None else np.asarray(time, dtype=float)
        return axis, array, dict(bundle)
    array = np.asarray(bundle, dtype=float)
    if array.ndim != 3:
        raise ValueError(f"Expected 3D cut-neural array, got {array.shape}")
    return np.arange(array.shape[-1], dtype=float), array, {"dF": array}
