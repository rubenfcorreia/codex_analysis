"""Manifest-safe completeness checks for generated figure families."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def _family_for_path(path: Path) -> str:
    text = path.as_posix().lower()
    for token, family in (
        ("visual_response", "visual_response"),
        ("coactivity", "spine_coactivity"),
        ("mixed_model", "mixed_model"),
        ("correlation", "correlation"),
        ("blank_movie", "state"),
        ("state_", "state"),
        ("poster_ready", "poster_ready"),
        ("poster_4square", "poster_4square"),
    ):
        if token in text:
            return family
    return "other"


def build_figure_completeness_report(
    root: Path,
    generated_paths: Iterable[str | Path],
    *,
    expected_families: Sequence[str] = (),
    errors: Sequence[str] = (),
) -> dict[str, Any]:
    """Report generated, missing, and unavailable figure-family artifacts."""
    root = Path(root)
    generated = [str(path) for path in generated_paths if str(path).strip()]
    missing_files: list[str] = []
    existing: list[str] = []
    family_files: dict[str, list[str]] = {}
    for raw_path in generated:
        path = Path(raw_path)
        resolved = path if path.is_absolute() else root / path
        if not resolved.exists() or not resolved.is_file():
            missing_files.append(raw_path)
            continue
        relative = str(resolved.relative_to(root)) if resolved.is_relative_to(root) else str(resolved)
        existing.append(relative)
        family_files.setdefault(_family_for_path(resolved), []).append(relative)
    expected = list(dict.fromkeys(str(family).strip() for family in expected_families if str(family).strip()))
    missing_families = [family for family in expected if not family_files.get(family)]
    error_list = [str(error) for error in errors if str(error).strip()]
    if not expected and not error_list and not missing_files:
        status = "disabled"
    elif missing_families or missing_files or error_list:
        status = "partial" if existing else "empty"
    else:
        status = "complete"
    return {
        "root": str(root),
        "status": status,
        "expected_families": expected,
        "generated_file_count": len(existing),
        "generated_files": existing,
        "missing_files": missing_files,
        "missing_families": missing_families,
        "family_files": family_files,
        "errors": error_list,
    }


__all__ = ["build_figure_completeness_report"]
