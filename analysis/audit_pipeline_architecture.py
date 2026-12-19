"""Audit legacy entry points and cross-pipeline boundaries.

This is a static, non-destructive audit.  It deliberately reports adapter and
archive dependencies instead of treating every direct import as an error:
those edges need different migration decisions.

Examples::

    python -m analysis.audit_pipeline_architecture
    python -m analysis.audit_pipeline_architecture --json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_ROOT = ROOT / "analysis"

PIPELINE_DIRS = (
    "dendrites_pipeline",
    "soma_bouton_pipeline",
    "multi_dendrites_pipeline",
    "pca_pipeline",
    "sleep_state_across_days",
    "demo_pipeline",
    "cache_builders",
)
ARCHIVE_PREFIXES = ("analysis/deprecated/",)
SHARED_PREFIXES = ("analysis/shared/",)


@dataclass(frozen=True)
class ImportEdge:
    source: str
    target: str
    kind: str
    classification: str


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _area(path: str) -> str | None:
    parts = path.split("/")
    if len(parts) >= 2 and parts[0] == "analysis":
        if parts[1] in PIPELINE_DIRS:
            return parts[1]
        if parts[1] == "shared":
            return "shared"
        if parts[1] == "deprecated":
            return "deprecated"
    return None


def _is_archive(path: str) -> bool:
    return path.startswith(ARCHIVE_PREFIXES)


def _module_name(path: Path) -> str:
    relative = _relative(path)
    if relative.endswith("/__init__.py"):
        relative = relative[:-12]
    elif relative.endswith(".py"):
        relative = relative[:-3]
    return relative.replace("/", ".")


def _pipeline_target(module: str) -> str | None:
    prefix = "analysis."
    if not module.startswith(prefix):
        return None
    remainder = module[len(prefix) :]
    for pipeline in PIPELINE_DIRS:
        if remainder == pipeline or remainder.startswith(pipeline + "."):
            return pipeline
    return None


def _classification(source_area: str | None, target: str) -> str:
    if source_area == "shared":
        return "shared-layer violation"
    if source_area == "cache_builders" or target == "cache_builders":
        return "staged adapter"
    if source_area == "multi_dendrites_pipeline" and target == "dendrites_pipeline":
        return "domain delegation"
    if source_area == "pca_pipeline" and target == "dendrites_pipeline":
        return "cross-pipeline dependency"
    if source_area == "deprecated":
        return "archive dependency"
    return "pipeline dependency"


def _iter_imports(tree: ast.AST) -> Iterable[tuple[str, str]]:
    """Yield (module, kind), including imports inside functions."""

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, "import"
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module, "from"


def import_edges(paths: Sequence[Path] | None = None) -> list[ImportEdge]:
    edges: list[ImportEdge] = []
    for path in paths or sorted(ANALYSIS_ROOT.rglob("*.py")):
        relative = _relative(path)
        source_area = _area(relative)
        if source_area is None:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        except SyntaxError:
            continue
        for module, kind in _iter_imports(tree):
            target = _pipeline_target(module)
            if target is None or target == source_area:
                continue
            edges.append(
                ImportEdge(
                    source=relative,
                    target=target,
                    kind=kind,
                    classification=_classification(source_area, target),
                )
            )
    return edges


def _top_level_symbols(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return set()
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def duplicate_symbols() -> list[dict[str, object]]:
    active = ANALYSIS_ROOT / "dendrites_pipeline" / "dendrites_pipeline.py"
    shared = ANALYSIS_ROOT / "shared" / "plots" / "dendrite_plot_support.py"
    archive = ANALYSIS_ROOT / "deprecated" / "main_pipeline" / "sleep_dendrite_spine_pipeline.py"
    active_symbols = _top_level_symbols(active)
    findings: list[dict[str, object]] = []
    for label, path in (("shared plotting", shared), ("deprecated main", archive)):
        overlap = sorted(active_symbols & _top_level_symbols(path))
        findings.append({"pair": f"{_relative(active)} ↔ {_relative(path)}", "label": label, "count": len(overlap), "symbols": overlap})
    return findings


def _legacy_candidates() -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    old_soma = ANALYSIS_ROOT / "soma_bouton_pipeline_cache.py"
    if old_soma.exists():
        old_soma_text = old_soma.read_text(encoding="utf-8")
        is_shim = "analysis.soma_bouton_pipeline.soma_bouton_pipeline" in old_soma_text
        candidates.append({
            "path": _relative(old_soma),
            "status": "compatibility shim" if is_shim else "independent legacy runner",
            "reason": (
                "A root-level compatibility entrypoint forwards to the organized soma/bouton launcher."
                if is_shim
                else "A root-level runnable cache implementation coexists with the organized soma/bouton launcher."
            ),
            "references": _references_to("analysis.soma_bouton_pipeline_cache"),
            "action": (
                "Retain temporarily for compatibility; migrate remaining callers and remove after the deprecation window."
                if is_shim
                else "Deprecate after migrating the remaining test/documentation references to the organized runner."
            ),
        })

    poster = ROOT / "poster_plotting.py"
    if poster.exists():
        references = _references_to("poster_plotting")
        poster_text = poster.read_text(encoding="utf-8")
        is_shim = "analysis.shared.plots.poster_plotting" in poster_text
        candidates.append({
            "path": _relative(poster),
            "status": "compatibility shim" if is_shim else "shared utility in legacy location",
            "reason": (
                "The root-level module forwards to the shared plotting implementation."
                if is_shim
                else "Active, shared, and archived modules all import a root-level plotting module."
            ),
            "references": references,
            "action": (
                "Retain temporarily for compatibility; migrate remaining callers and remove after the deprecation window."
                if is_shim
                else "Move behind analysis/shared/plots with a compatibility shim only if old imports must remain."
            ),
        })

    stale = []
    pattern = re.compile(r"analysis/main_pipeline(?:/[A-Za-z0-9_./-]+)?")
    for path in sorted(ROOT.rglob("*.md")):
        if ".git" in path.parts or "results" in path.parts:
            continue
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            referenced = ROOT / match.group(0)
            if not referenced.exists():
                stale.append({"file": _relative(path), "reference": match.group(0)})
    if stale:
        candidates.append({
            "path": "documentation",
            "status": "stale archive references",
            "reason": "Deprecated documentation still points at the removed analysis/main_pipeline path.",
            "references": stale,
            "action": "Rewrite examples to analysis/dendrites_pipeline or explicitly label them historical without runnable commands.",
        })
    return candidates


def _references_to(needle: str) -> list[str]:
    result: list[str] = []
    for path in sorted(ROOT.rglob("*.py")):
        if ".git" in path.parts or "results" in path.parts:
            continue
        if needle in path.read_text(encoding="utf-8") and _relative(path) != needle:
            result.append(_relative(path))
    return result


def build_report() -> dict[str, object]:
    edges = import_edges()
    by_classification: Counter[str] = Counter(edge.classification for edge in edges)
    return {
        "repository": str(ROOT),
        "pipelines": list(PIPELINE_DIRS),
        "import_edges": [edge.__dict__ for edge in edges],
        "edge_summary": dict(sorted(by_classification.items())),
        "duplicate_symbols": duplicate_symbols(),
        "legacy_candidates": _legacy_candidates(),
    }


def markdown_report(report: Mapping[str, object]) -> str:
    edges = report["import_edges"]
    assert isinstance(edges, list)
    legacy = report["legacy_candidates"]
    assert isinstance(legacy, list)
    duplicates = report["duplicate_symbols"]
    assert isinstance(duplicates, list)
    lines = [
        "# Pipeline legacy and separation audit",
        "",
        "Generated by `python -m analysis.audit_pipeline_architecture`.",
        "This is a static audit; it does not inspect or modify generated results.",
        "",
        "## Separation findings",
        "",
        "| Source | Target | Classification |",
        "| --- | --- | --- |",
    ]
    for edge in edges:
        lines.append(f"| `{edge['source']}` | `{edge['target']}` | {edge['classification']} |")
    if not edges:
        lines.append("| _none_ | _none_ | compliant |")
    lines += ["", "## Legacy candidates", "", "| Path | Status | Recommended action |", "| --- | --- | --- |"]
    for item in legacy:
        lines.append(f"| `{item['path']}` | {item['status']} | {item['action']} |")
    if not legacy:
        lines.append("| _none_ | _none_ | _none_ |")
    lines += ["", "## Duplicate implementation signals", "", "| Comparison | Overlap |", "| --- | ---: |"]
    for item in duplicates:
        lines.append(f"| `{item['pair']}` | {item['count']} top-level symbols |")
    lines += ["", "## Interpretation", "", "- `staged adapter` is an intentional boundary but should remain pipeline-agnostic.", "- `domain delegation` is allowed only when the delegated behavior is genuinely dendrite-specific; otherwise it should move behind `analysis/shared/`.", "- `cross-pipeline dependency` is a separation violation and should be migrated to a neutral shared module.", "- `archive dependency` is acceptable for provenance but makes the archive depend on mutable active code."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args(argv)
    report = build_report()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(markdown_report(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
