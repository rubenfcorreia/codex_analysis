from __future__ import annotations

from pathlib import Path

from analysis.audit_pipeline_architecture import (
    ROOT,
    build_report,
    import_edges,
    markdown_report,
)


def test_audit_discovers_supported_pipeline_areas() -> None:
    report = build_report()
    assert set(report["pipelines"]) >= {
        "dendrites_pipeline",
        "soma_bouton_pipeline",
        "multi_dendrites_pipeline",
        "cache_builders",
    }


def test_audit_reports_known_cross_pipeline_edges() -> None:
    edges = import_edges()
    pairs = {(edge.source, edge.target, edge.classification) for edge in edges}
    assert not any(source.endswith("pca_pipeline.py") and target == "dendrites_pipeline" for source, target, _ in pairs)
    # Multi-dendrites currently delegates through the neutral shared entrypoint.
    assert not any(source.endswith("multi_dendrites_pipeline.py") and target == "dendrites_pipeline" for source, target, _ in pairs)


def test_audit_reports_legacy_shims_and_no_stale_paths() -> None:
    report = build_report()
    candidates = report["legacy_candidates"]
    paths = {item["path"] for item in candidates}
    assert "analysis/soma_bouton_pipeline_cache.py" in paths
    assert "documentation" not in paths
    statuses = {item["path"]: item["status"] for item in candidates}
    assert statuses["analysis/soma_bouton_pipeline_cache.py"] == "compatibility shim"
    assert statuses["poster_plotting.py"] == "compatibility shim"


def test_markdown_report_is_human_readable() -> None:
    text = markdown_report(build_report())
    assert text.startswith("# Pipeline legacy and separation audit\n")
    assert "## Separation findings" in text
    assert "## Legacy candidates" in text
    assert str(ROOT) not in text
