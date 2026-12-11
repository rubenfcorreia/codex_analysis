from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.shared.resource_monitor import ResourceMonitor


def test_resource_monitor_writes_independent_per_run_log_and_json(tmp_path: Path) -> None:
    with ResourceMonitor("test_pipeline", log_root=tmp_path) as monitor:
        monitor.sample("stage_boundary")

    assert monitor.resource_log_path.exists()
    assert monitor.resource_json_path.exists()
    assert monitor.resource_log_path.name.endswith(".resources.log")
    assert monitor.resource_json_path.name.endswith(".resources.json")
    assert monitor.resource_log_path.parent == tmp_path / "test_pipeline"

    lines = monitor.resource_log_path.read_text(encoding="utf-8").splitlines()
    report = json.loads(monitor.resource_json_path.read_text(encoding="utf-8"))
    assert len(lines) == len(report["samples"]) == 3
    assert [sample["status"] for sample in report["samples"]] == [
        "started",
        "stage_boundary",
        "completed",
    ]
    assert report["status"] == "completed"
    assert report["summary"]["sample_count"] == 3
    assert report["samples"][0]["cpu_percent"] is None
    assert report["samples"][0]["rss_bytes"] is not None
    assert report["samples"][0]["pipeline_process_count"] >= 1
    assert report["summary"]["max_pipeline_rss_bytes"] >= report["summary"]["max_rss_bytes"]


def test_resource_monitor_records_shared_stage_boundaries(tmp_path: Path) -> None:
    from analysis.shared.pipeline_logging import reset_stage_timings, step_scope

    reset_stage_timings(pipeline="test_pipeline", preset="default")
    with ResourceMonitor("stage_pipeline", log_root=tmp_path) as monitor:
        with step_scope("top-level stage"):
            pass

    report = json.loads(monitor.resource_json_path.read_text(encoding="utf-8"))
    statuses = [sample["status"] for sample in report["samples"]]
    assert any(status == "stage_start:top-level stage" for status in statuses)
    assert any(status == "stage_completed:top-level stage" for status in statuses)


def test_resource_monitor_records_failure_without_masking_exception(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="pipeline failed"):
        with ResourceMonitor("failed_pipeline", log_root=tmp_path) as monitor:
            raise RuntimeError("pipeline failed")

    report = json.loads(monitor.resource_json_path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["error_type"] == "RuntimeError"
    assert report["error_message"] == "pipeline failed"
    assert report["samples"][-1]["status"] == "failed"


def test_resource_monitor_decorator_creates_one_run_artifact(tmp_path: Path) -> None:
    from analysis.shared.resource_monitor import monitor_resources

    @monitor_resources("decorated_pipeline", log_root=tmp_path, enforce_affinity=False)
    def run() -> str:
        return "ok"

    assert run() == "ok"
    assert len(list((tmp_path / "decorated_pipeline").glob("*.resources.log"))) == 1
    assert len(list((tmp_path / "decorated_pipeline").glob("*.resources.json"))) == 1


def test_nested_decorators_write_only_the_outer_run_artifact(tmp_path: Path) -> None:
    from analysis.shared.resource_monitor import monitor_resources

    @monitor_resources("inner_pipeline", log_root=tmp_path, enforce_affinity=False)
    def inner() -> str:
        return "ok"

    @monitor_resources("outer_pipeline", log_root=tmp_path, enforce_affinity=False)
    def outer() -> str:
        return inner()

    assert outer() == "ok"
    assert len(list((tmp_path / "outer_pipeline").glob("*.resources.json"))) == 1
    assert not list((tmp_path / "inner_pipeline").glob("*.resources.json"))


def test_process_tree_usage_includes_live_child() -> None:
    import os
    import subprocess
    import sys
    import time

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    try:
        from analysis.shared.process_limits import process_tree_usage
        time.sleep(0.1)
        usage = process_tree_usage(os.getpid())
        assert usage["pipeline_process_count"] >= 2
    finally:
        child.terminate()
        child.wait()
