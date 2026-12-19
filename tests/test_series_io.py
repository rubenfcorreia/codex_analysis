from __future__ import annotations

import pickle

import numpy as np

from analysis.shared.series_io import extract_series_bundle


def _write(path, value):
    with path.open("wb") as handle:
        pickle.dump(value, handle)


def test_extract_series_bundle_preserves_supported_layouts(tmp_path):
    mapping = tmp_path / "mapping.pickle"
    _write(mapping, {"time": [0.0, 0.5], "speed": [1.0, 2.0]})
    time, values, bundle = extract_series_bundle(mapping, ["speed"])
    assert np.array_equal(time, [0.0, 0.5])
    assert np.array_equal(values, [1.0, 2.0])
    assert bundle["speed"] == [1.0, 2.0]

    paired = tmp_path / "paired.pickle"
    _write(paired, np.array([[0.0, 0.5], [3.0, 4.0]]))
    time, values, metadata = extract_series_bundle(paired, ["speed"])
    assert np.array_equal(time, [0.0, 0.5])
    assert np.array_equal(values, [3.0, 4.0])
    assert set(metadata) == {"t", "series"}


def test_pca_does_not_import_dendrite_driver():
    import sys

    sys.modules.pop("analysis.dendrites_pipeline.dendrites_pipeline", None)
    import analysis.pca_pipeline.pca_pipeline  # noqa: F401

    assert "analysis.dendrites_pipeline.dendrites_pipeline" not in sys.modules
