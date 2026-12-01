"""Helpers for applying staged ROI classifications to family-analysis rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from analysis.shared.cache_utils import load_npz_cache


def load_classification_records(path: Any) -> list[dict[str, Any]]:
    if not path:
        return []
    cache_path = Path(str(path))
    if not cache_path.exists():
        return []
    payload = load_npz_cache(cache_path)
    records = payload.get("records", [])
    return [dict(row) for row in records if isinstance(row, Mapping)] if isinstance(records, list) else []


def _keys(row: Mapping[str, Any]) -> set[str]:
    return {
        str(row.get(name)) for name in (
            "roi_key", "unit_id", "global_roi_id", "global_dendrite_id",
            "global_spine_id", "global_soma_id", "global_bouton_id",
        ) if row.get(name) not in (None, "")
    }


def classification_lookup(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for record in records:
        for key in _keys(record):
            lookup[key] = dict(record)
    return lookup


def apply_cached_visual_classification(rows: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    lookup = classification_lookup(records)
    output = []
    for row in rows:
        updated = dict(row)
        match = next((lookup[key] for key in _keys(row) if key in lookup), None)
        if match is not None:
            visual_class = str(match.get("visual_class", "")).lower()
            cohort = "responsive" if visual_class == "visual" else "nonresponsive" if visual_class == "non_visual" else "unknown"
            updated["responsive"] = cohort == "responsive"
            updated["cohort"] = cohort
            updated["visual_response_cohort"] = cohort
            updated["classification_source"] = "classification_cache"
        output.append(updated)
    return output



def load_cached_visual_response_rows(records: Sequence[Mapping[str, Any]], kinds: Sequence[str] = ("soma", "bouton")) -> list[dict[str, Any]]:
    """Load deduplicated full visual-response rows carried by staged records."""
    allowed = {str(kind).strip().lower() for kind in kinds}
    rows: dict[str, dict[str, Any]] = {}
    for record in records:
        payload = record.get("visual_response")
        if not isinstance(payload, Mapping):
            continue
        entity_kind = str(payload.get("compartment") or payload.get("classifier_type") or "").strip().lower()
        if entity_kind not in allowed:
            continue
        identifier = payload.get("global_soma_id") or payload.get("global_bouton_id") or payload.get("unit_id") or payload.get("roi_key")
        if identifier in (None, ""):
            continue
        row = dict(payload)
        visual_class = str(record.get("visual_class") or "").strip().lower()
        if visual_class in {"visual", "non_visual"}:
            row["responsive"] = visual_class == "visual"
            row["cohort"] = "responsive" if row["responsive"] else "nonresponsive"
        rows.setdefault(str(identifier), row)
    return list(rows.values())


def load_cached_visual_response_summary(records: Sequence[Mapping[str, Any]], kind: str) -> dict[str, Any] | None:
    """Recover a visual-response summary from staged records without recomputing it."""
    expected_type = str(kind).strip().lower()
    rows_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        payload = record.get("visual_response")
        if not isinstance(payload, Mapping):
            continue
        classifier_type = str(payload.get("classifier_type") or expected_type).strip().lower()
        if classifier_type != expected_type:
            continue
        identifier = payload.get("global_dendrite_id") if expected_type == "dendrite" else payload.get("global_spine_id")
        if identifier in (None, ""):
            continue
        row = dict(payload)
        visual_class = str(record.get("visual_class") or "").strip().lower()
        if visual_class in {"visual", "non_visual"}:
            row["responsive"] = visual_class == "visual"
            row["cohort"] = "responsive" if row["responsive"] else "nonresponsive"
            row["classification_source"] = "classification_cache"
        rows_by_id.setdefault(str(identifier), row)
    if not rows_by_id:
        return None
    rows = list(rows_by_id.values())
    cohort_ids: dict[str, dict[str, list[str]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        compartment = str(row.get("compartment") or "unknown")
        cohort = str(row.get("cohort") or "nonresponsive")
        identifier = row.get("global_dendrite_id") if expected_type == "dendrite" else row.get("global_spine_id")
        cohort_ids.setdefault(compartment, {}).setdefault(cohort, []).append(str(identifier))
        counts.setdefault(compartment, {}).setdefault(cohort, 0)
        counts[compartment][cohort] += 1
    return {"classifier_type": expected_type, "method": rows[0].get("method", "cached_classification"), "version": rows[0].get("version", "cached"), "response_metric": rows[0].get("response_metric"), "rows": rows, "cohort_ids": cohort_ids, "counts": counts, "classification_source": "classification_cache"}
