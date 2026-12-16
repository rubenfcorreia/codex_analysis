"""In-memory cache artifacts shared across comparison-preset runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional


@dataclass
class PipelineCacheContext:
    """Validated cache artifacts reused by presets in one pipeline batch."""

    source_cache: Mapping[str, Any]
    source_path: Optional[Path] = None
    analysis_cache: Optional[Mapping[str, Any]] = None
    analysis_tables: Optional[Mapping[str, Any]] = None
    shuffle_cache: Optional[Mapping[str, Any]] = None


__all__ = ["PipelineCacheContext"]
