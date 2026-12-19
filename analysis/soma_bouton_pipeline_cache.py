"""Deprecated compatibility entrypoint for the soma/bouton pipeline.

Use analysis.soma_bouton_pipeline.soma_bouton_pipeline for all new runs.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

from analysis.soma_bouton_pipeline import soma_bouton_pipeline as _canonical

def _warn() -> None:
    warnings.warn(
        "analysis.soma_bouton_pipeline_cache is deprecated; use "
        "analysis.soma_bouton_pipeline.soma_bouton_pipeline instead",
        DeprecationWarning,
        stacklevel=2,
    )

def load_config(path):
    _warn()
    return _canonical.load_config(path)

def run_pipeline(config: Mapping[str, Any]):
    _warn()
    return _canonical.run_pipeline(config)

def run_comparison_preset_runs(config: Mapping[str, Any]):
    _warn()
    return _canonical.run_comparison_preset_runs(config)

def main(argv: Sequence[str] | None = None) -> int:
    _warn()
    return _canonical.main(argv)

if __name__ == "__main__":
    raise SystemExit(main())
