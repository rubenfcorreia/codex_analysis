"""Per-run host and process resource telemetry for analysis pipelines."""

from __future__ import annotations

import datetime as _datetime
import functools
import json
import os
import resource
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypeVar

from .process_limits import apply_process_cpu_affinity, process_tree_usage


F = TypeVar("F", bound=Callable[..., Any])
DEFAULT_INTERVAL_SECONDS = 300.0
_ACTIVE_MONITOR: Optional["ResourceMonitor"] = None


def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _proc_status() -> Dict[str, Any]:
    text = _read_text(Path("/proc/self/status"))
    values: Dict[str, Any] = {}
    if not text:
        return values
    for line in text.splitlines():
        key, separator, raw = line.partition(":")
        if not separator:
            continue
        value = raw.strip()
        if key in {"VmRSS", "VmSize", "VmSwap"} and value.endswith(" kB"):
            try:
                values[key] = int(value[:-3].strip()) * 1024
            except ValueError:
                pass
        elif key == "Threads":
            try:
                values[key] = int(value)
            except ValueError:
                pass
    return values


def _proc_io() -> Dict[str, int]:
    text = _read_text(Path("/proc/self/io"))
    values: Dict[str, int] = {}
    if not text:
        return values
    for line in text.splitlines():
        key, separator, raw = line.partition(":")
        if separator and key in {"read_bytes", "write_bytes", "rchar", "wchar"}:
            try:
                values[key] = int(raw.strip())
            except ValueError:
                pass
    return values


def _proc_cpu_stat() -> Optional[Dict[str, int]]:
    text = _read_text(Path("/proc/stat"))
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("cpu "):
            fields = line.split()[1:]
            if len(fields) >= 5:
                try:
                    values = [int(value) for value in fields]
                    return {
                        "user": values[0],
                        "nice": values[1],
                        "system": values[2],
                        "idle": values[3],
                        "iowait": values[4],
                        "total": sum(values),
                    }
                except ValueError:
                    return None
    return None


def _psi(path: Path) -> Dict[str, Dict[str, float]]:
    text = _read_text(path)
    values: Dict[str, Dict[str, float]] = {}
    if not text:
        return values
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        metrics: Dict[str, float] = {}
        for item in parts[1:]:
            key, separator, raw = item.partition("=")
            if separator:
                try:
                    metrics[key] = float(raw)
                except ValueError:
                    pass
        values[parts[0]] = metrics
    return values


def _meminfo() -> Dict[str, int]:
    text = _read_text(Path("/proc/meminfo"))
    values: Dict[str, int] = {}
    if not text:
        return values
    wanted = {"MemAvailable", "MemTotal", "SwapFree", "SwapTotal"}
    for line in text.splitlines():
        key, separator, raw = line.partition(":")
        if separator and key in wanted:
            fields = raw.strip().split()
            if fields:
                try:
                    multiplier = 1024 if len(fields) > 1 and fields[1] == "kB" else 1
                    values[key] = int(fields[0]) * multiplier
                except ValueError:
                    pass
    if "SwapTotal" in values and "SwapFree" in values:
        values["SwapUsed"] = max(0, values["SwapTotal"] - values["SwapFree"])
    return values


def _cpu_seconds() -> Dict[str, float]:
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "process_cpu_seconds": float(own.ru_utime + own.ru_stime),
        "child_cpu_seconds": float(children.ru_utime + children.ru_stime),
    }


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value * 1024 if os.name == "posix" else value


class ResourceMonitor:
    """Write independent per-run resource samples and a final JSON summary."""

    def __init__(
        self,
        pipeline: str,
        *,
        log_root: Path | str = "logs",
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
    ) -> None:
        self.pipeline = str(pipeline)
        self.interval_seconds = max(1.0, float(interval_seconds))
        timestamp = _datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = Path(log_root) / self.pipeline
        run_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{timestamp}_{os.getpid()}"
        self.resource_log_path = run_dir / f"{stem}.resources.log"
        self.resource_json_path = run_dir / f"{stem}.resources.json"
        self._log_handle = self.resource_log_path.open("w", encoding="utf-8")
        self._samples: list[Dict[str, Any]] = []
        self._started_at = time.time()
        self._started_monotonic = time.monotonic()
        self._last_cpu = _cpu_seconds()
        self._last_cpu_stat = _proc_cpu_stat()
        self._last_sample_monotonic = self._started_monotonic
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._owner_pid = os.getpid()
        self._root_pid = self._owner_pid
        self._last_pipeline_usage = process_tree_usage(self._root_pid)

    def __enter__(self) -> "ResourceMonitor":
        global _ACTIVE_MONITOR
        try:
            self.sample("started")
        except Exception as exc:
            self._monitor_error = f"{type(exc).__name__}: {exc}"
            try:
                self._log_handle.close()
            except Exception:
                pass
            return self
        _ACTIVE_MONITOR = self
        self._thread = threading.Thread(
            target=self._sample_loop,
            name=f"{self.pipeline}-resource-monitor",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        status = "failed" if exc_type is not None else "completed"
        try:
            self.stop(status=status, error=exc_value)
        except Exception:
            pass
        return False

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            try:
                self.sample("periodic")
            except Exception:
                self._stop_event.set()
                return

    def sample(self, status: str) -> Dict[str, Any]:
        now = time.time()
        monotonic_now = time.monotonic()
        elapsed = max(0.0, monotonic_now - self._started_monotonic)
        usage = process_tree_usage(self._root_pid)
        wall_delta = max(1e-9, monotonic_now - self._last_sample_monotonic)
        cpu_delta = usage["pipeline_cpu_seconds"] - self._last_pipeline_usage["pipeline_cpu_seconds"]
        cpu_percent = None
        if self._samples:
            cpu_percent = max(0.0, 100.0 * cpu_delta / wall_delta)
        current_cpu_stat = _proc_cpu_stat()
        iowait_percent = None
        if self._samples and self._last_cpu_stat and current_cpu_stat:
            total_delta = current_cpu_stat["total"] - self._last_cpu_stat["total"]
            iowait_delta = current_cpu_stat["iowait"] - self._last_cpu_stat["iowait"]
            if total_delta > 0:
                iowait_percent = 100.0 * iowait_delta / total_delta
        self._last_pipeline_usage = usage
        self._last_cpu_stat = current_cpu_stat
        self._last_sample_monotonic = monotonic_now
        cpu = {key: usage[key] for key in ("process_cpu_seconds", "child_cpu_seconds", "pipeline_cpu_seconds")}

        status_values = _proc_status()
        io_values = _proc_io()
        mem_values = _meminfo()
        try:
            load1, load5, load15 = os.getloadavg()
        except (AttributeError, OSError):
            load1 = load5 = load15 = None
        sample: Dict[str, Any] = {
            "timestamp": _datetime.datetime.now(_datetime.timezone.utc).isoformat(timespec="seconds"),
            "epoch_seconds": now,
            "elapsed_seconds": elapsed,
            "pipeline": self.pipeline,
            "pid": os.getpid(),
            "process_group": os.getpgrp(),
            "status": str(status),
            "cpu_percent": cpu_percent,
            **cpu,
            "pipeline_rss_bytes": usage["pipeline_rss_bytes"],
            "pipeline_vms_bytes": usage["pipeline_vms_bytes"],
            "pipeline_swap_bytes": usage["pipeline_swap_bytes"],
            "pipeline_threads": usage["pipeline_threads"],
            "pipeline_process_count": usage["pipeline_process_count"],
            "threads": status_values.get("Threads"),
            "rss_bytes": status_values.get("VmRSS"),
            "vms_bytes": status_values.get("VmSize"),
            "swap_bytes": status_values.get("VmSwap"),
            "peak_rss_bytes": _peak_rss_bytes(),
            "read_bytes": io_values.get("read_bytes"),
            "write_bytes": io_values.get("write_bytes"),
            "load1": load1,
            "load5": load5,
            "load15": load15,
            "mem_available_bytes": mem_values.get("MemAvailable"),
            "mem_total_bytes": mem_values.get("MemTotal"),
            "swap_used_bytes": mem_values.get("SwapUsed"),
            "cpu_iowait_percent": iowait_percent,
            "psi": {
                "cpu": _psi(Path("/proc/pressure/cpu")),
                "memory": _psi(Path("/proc/pressure/memory")),
                "io": _psi(Path("/proc/pressure/io")),
            },
        }
        try:
            sample["allowed_cpus"] = sorted(int(cpu) for cpu in os.sched_getaffinity(0))
        except (AttributeError, OSError):
            sample["allowed_cpus"] = None
        with self._lock:
            self._samples.append(sample)
            self._log_handle.write(json.dumps(sample, sort_keys=True) + "\n")
            self._log_handle.flush()
        return sample

    def stop(self, *, status: str, error: Optional[BaseException] = None) -> Dict[str, Any]:
        global _ACTIVE_MONITOR
        if _ACTIVE_MONITOR is self:
            _ACTIVE_MONITOR = None
        if self._stop_event.is_set():
            return {}
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_seconds + 1.0))
        self.sample(status)
        with self._lock:
            samples = list(self._samples)
            self._log_handle.flush()
            self._log_handle.close()
        numeric = lambda key: [float(row[key]) for row in samples if row.get(key) is not None]
        def max_psi(resource_name: str, pressure_kind: str, metric: str) -> Optional[float]:
            values = [
                float(sample["psi"][resource_name][pressure_kind][metric])
                for sample in samples
                if isinstance(sample.get("psi"), dict)
                and isinstance(sample["psi"].get(resource_name), dict)
                and isinstance(sample["psi"][resource_name].get(pressure_kind), dict)
                and sample["psi"][resource_name][pressure_kind].get(metric) is not None
            ]
            return max(values, default=None)

        summary: Dict[str, Any] = {
            "sample_count": len(samples),
            "max_cpu_percent": max(numeric("cpu_percent"), default=None),
            "total_process_cpu_seconds": samples[-1].get("process_cpu_seconds") if samples else None,
            "total_child_cpu_seconds": samples[-1].get("child_cpu_seconds") if samples else None,
            "total_pipeline_cpu_seconds": samples[-1].get("pipeline_cpu_seconds") if samples else None,
            "max_threads": max(numeric("threads"), default=None),
            "max_rss_bytes": max(numeric("rss_bytes"), default=None),
            "max_pipeline_rss_bytes": max(numeric("pipeline_rss_bytes"), default=None),
            "max_pipeline_swap_bytes": max(numeric("pipeline_swap_bytes"), default=None),
            "max_pipeline_threads": max(numeric("pipeline_threads"), default=None),
            "max_pipeline_process_count": max(numeric("pipeline_process_count"), default=None),
            "peak_rss_bytes": max(numeric("peak_rss_bytes"), default=None),
            "max_swap_used_bytes": max(numeric("swap_used_bytes"), default=None),
            "max_load1": max(numeric("load1"), default=None),
            "max_cpu_iowait_percent": max(numeric("cpu_iowait_percent"), default=None),
            "max_psi_avg10": {
                resource_name: {
                    pressure_kind: max_psi(resource_name, pressure_kind, "avg10")
                    for pressure_kind in ("some", "full")
                }
                for resource_name in ("cpu", "memory", "io")
            },
        }
        report: Dict[str, Any] = {
            "schema_version": 1,
            "pipeline": self.pipeline,
            "pid": os.getpid(),
            "run_started_at": samples[0].get("timestamp") if samples else None,
            "run_finished_at": samples[-1].get("timestamp") if samples else None,
            "wall_time_seconds": time.monotonic() - self._started_monotonic,
            "status": str(status),
            "error_type": type(error).__name__ if error is not None else None,
            "error_message": str(error) if error is not None else None,
            "resource_log_path": str(self.resource_log_path),
            "resource_json_path": str(self.resource_json_path),
            "summary": summary,
            "samples": samples,
        }
        self.resource_json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report


def record_stage_boundary(label: str, status: str) -> None:
    monitor = _ACTIVE_MONITOR
    if monitor is None or monitor._owner_pid != os.getpid():
        return
    try:
        monitor.sample(f"stage_{status}:{label}")
    except Exception:
        pass


def monitor_resources(
    pipeline: str,
    *,
    log_root: Path | str = "logs",
    enforce_affinity: bool = False,
) -> Callable[[F], F]:
    """Decorate a CLI entrypoint with independent per-run telemetry files."""
    def decorate(function: F) -> F:
        @functools.wraps(function)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if _ACTIVE_MONITOR is not None and _ACTIVE_MONITOR._owner_pid == os.getpid():
                return function(*args, **kwargs)
            if enforce_affinity:
                apply_process_cpu_affinity()
            try:
                monitor = ResourceMonitor(pipeline, log_root=log_root)
            except Exception:
                return function(*args, **kwargs)
            with monitor:
                return function(*args, **kwargs)
        return wrapped  # type: ignore[return-value]
    return decorate


__all__ = [
    "DEFAULT_INTERVAL_SECONDS",
    "ResourceMonitor",
    "monitor_resources",
    "record_stage_boundary",
    "apply_process_cpu_affinity",
]
