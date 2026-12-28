from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Mapping

from analysis.shared.branch_tree import branch_leaf_root


def comparison_figure_root(config: Mapping[str, Any], *, repo_root: Path | None = None) -> Path | None:
    raw = config.get("branch_first_output_root") or config.get("comparison_output_root")
    if not raw:
        return None
    root = Path(str(raw))
    if repo_root is not None and not root.is_absolute():
        root = repo_root / root
    return root.resolve()


def comparison_leaf_figure_root(config: Mapping[str, Any], *, branch: str, basis: str, repo_root: Path | None = None) -> Path | None:
    root = comparison_figure_root(config, repo_root=repo_root)
    return branch_leaf_root(root, branch, basis) if root is not None else None


def shared_figure_root(pipeline_root: Path | str) -> Path:
    return Path(pipeline_root) / "figures" / "general"


def standalone_figure_root(run_root: Path | str) -> Path:
    return Path(run_root) / "figures"

def poster_ready_root(repo_root: Path | str, pipeline_name: str) -> Path:
    """Return the shared poster-ready directory for one pipeline."""
    return Path(repo_root) / "results" / "poster_ready" / str(pipeline_name)

def poster_pipeline_token(pipeline_name: Any) -> str:
    value = str(pipeline_name or "pipeline").strip().lower()
    if value in {"multi_dendrites", "multi_dendrites_pipeline"} or "multi_dendrites" in value:
        return "multi_dendrite"
    if value in {"soma_bouton", "soma_bouton_pipeline"} or "soma_bouton" in value:
        return "soma_bouton"
    if value in {"dendrites", "dendrites_pipeline"} or "dendrites" in value:
        return "dendrite"
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_") or "pipeline"


def prefix_poster_artifacts(root: Path | str, pipeline_name: Any, preset_name: Any) -> list[Path]:
    """Prefix poster files so they remain identifiable outside their directory."""
    root_path = Path(root)
    if not root_path.exists():
        return []
    pipeline_token = poster_pipeline_token(pipeline_name)
    preset_token = re.sub(r"[^a-z0-9]+", "_", str(preset_name or "default").strip().lower()).strip("_") or "default"
    prefix = f"{pipeline_token}__{preset_token}__"
    renamed: list[Path] = []
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".svg", ".png", ".pdf"}:
            continue
        if path.name.startswith(prefix):
            renamed.append(path)
            continue
        stem = path.stem
        if pipeline_token == "multi_dendrite" and stem.startswith("dendrite_"):
            stem = f"multi_dendrite_{stem[len('dendrite_') :]}"
        target = path.with_name(f"{prefix}{stem}{path.suffix}")
        if target != path:
            if target.exists():
                target.unlink()
            path.rename(target)
            path = target
        renamed.append(path)
    return renamed

__all__ = [
    "comparison_figure_root", "comparison_leaf_figure_root", "poster_ready_root",
    "poster_pipeline_token", "prefix_poster_artifacts",
    "shared_figure_root", "standalone_figure_root",
]
