"""Shared loaders for auxiliary time-series bundles.

The loader accepts the historical pickle layouts used by the pipelines.  It
is intentionally independent of any pipeline orchestration so PCA, dendrite,
and archived readers use the same compatibility behavior.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from analysis.compartment_common import find_first_key, read_pickle


def extract_series_bundle(path: Path, signal_priority: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load a time-series bundle using the established legacy layouts."""

    bundle = read_pickle(path)
    if isinstance(bundle, dict):
        time_value = find_first_key(bundle, ["t", "time", "timeline"])
        series = find_first_key(bundle, signal_priority)
        if series is None:
            numeric_candidates = [value for value in bundle.values() if isinstance(value, (list, tuple, np.ndarray))]
            if not numeric_candidates:
                raise KeyError(f"Cannot find usable series in {path}")
            series = numeric_candidates[0]
        series_array = np.asarray(series, dtype=float)
        time_array = np.arange(series_array.size, dtype=float) if time_value is None else np.asarray(time_value, dtype=float)
        return time_array, series_array, bundle

    if isinstance(bundle, np.ndarray):
        values = np.asarray(bundle, dtype=float)
        if values.ndim == 1:
            return np.arange(values.size, dtype=float), values, {"series": values}
        if values.ndim == 2 and values.shape[0] == 2:
            return values[0], values[1], {"t": values[0], "series": values[1]}
        raise ValueError(f"Unexpected series bundle shape in {path}: {values.shape}")

    raise TypeError(f"Unexpected series bundle type in {path}: {type(bundle).__name__}")


__all__ = ["extract_series_bundle"]
