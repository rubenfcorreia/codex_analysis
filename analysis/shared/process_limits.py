"""Process-tree CPU affinity and resource aggregation helpers."""

from __future__ import annotations

import os
import resource
from pathlib import Path
from typing import Any, Dict, Optional


def _read(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def apply_process_cpu_affinity() -> Optional[int]:
    """Pin this process and inherited descendants to one allowed CPU."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None
    if not allowed:
        return None
    if len(allowed) == 1:
        return allowed[0]
    target = allowed[os.getpid() % len(allowed)]
    try:
        os.sched_setaffinity(0, {target})
    except (AttributeError, OSError):
        return None
    return target


def _stat(pid: int) -> Optional[Dict[str, int]]:
    text = _read(Path("/proc") / str(pid) / "stat")
    if not text:
        return None
    closing_paren = text.rfind(")")
    if closing_paren < 0:
        return None
    fields = text[closing_paren + 2 :].split()
    if len(fields) < 22:
        return None
    try:
        return {
            "pid": pid,
            "ppid": int(fields[1]),
            "utime_ticks": int(fields[11]),
            "stime_ticks": int(fields[12]),
            "vms_bytes": int(fields[20]),
            "rss_bytes": max(0, int(fields[21])) * os.sysconf("SC_PAGE_SIZE"),
        }
    except (OSError, ValueError):
        return None


def _status(pid: int) -> Dict[str, int]:
    text = _read(Path("/proc") / str(pid) / "status") or ""
    values: Dict[str, int] = {}
    for line in text.splitlines():
        key, separator, raw = line.partition(":")
        if not separator:
            continue
        fields = raw.strip().split()
        if not fields:
            continue
        if key in {"VmRSS", "VmSize", "VmSwap"}:
            try:
                values[key] = int(fields[0]) * (1024 if len(fields) > 1 and fields[1] == "kB" else 1)
            except ValueError:
                pass
        elif key == "Threads":
            try:
                values[key] = int(fields[0])
            except ValueError:
                pass
    return values


def _tree(root_pid: int) -> Dict[int, Dict[str, int]]:
    entries: Dict[int, Dict[str, int]] = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            entry = _stat(int(path.name))
            if entry is not None:
                entries[entry["pid"]] = entry
    tree: Dict[int, Dict[str, int]] = {}
    pending = [root_pid]
    while pending:
        pid = pending.pop()
        if pid in tree or pid not in entries:
            continue
        tree[pid] = entries[pid]
        pending.extend(entry["pid"] for entry in entries.values() if entry["ppid"] == pid)
    return tree


def process_tree_usage(root_pid: int) -> Dict[str, Any]:
    """Return aggregate live-descendant usage plus waited-child CPU time."""
    tree = _tree(root_pid)
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    ticks = float(os.sysconf("SC_CLK_TCK"))
    process_cpu = float(own.ru_utime + own.ru_stime)
    child_cpu = float(children.ru_utime + children.ru_stime)
    live_descendant_cpu = sum(
        (entry["utime_ticks"] + entry["stime_ticks"]) / ticks
        for pid, entry in tree.items()
        if pid != root_pid
    )
    rss = vms = swap = threads = 0
    for pid, entry in tree.items():
        status = _status(pid)
        rss += int(status.get("VmRSS", entry["rss_bytes"]))
        vms += int(status.get("VmSize", entry["vms_bytes"]))
        swap += int(status.get("VmSwap", 0))
        threads += int(status.get("Threads", 0))
    return {
        "process_cpu_seconds": process_cpu,
        "child_cpu_seconds": child_cpu,
        "pipeline_cpu_seconds": process_cpu + child_cpu + live_descendant_cpu,
        "pipeline_rss_bytes": rss,
        "pipeline_vms_bytes": vms,
        "pipeline_swap_bytes": swap,
        "pipeline_threads": threads,
        "pipeline_process_count": len(tree),
    }
