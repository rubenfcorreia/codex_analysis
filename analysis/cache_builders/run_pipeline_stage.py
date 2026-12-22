"""Run a real legacy pipeline stage through the staged-cache interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from analysis.shared.cache_config import normalize_staged_config, resolve_staged_paths
from analysis.shared.pipeline_logging import configure_run_logging, log_event, log_exception, log_path
from analysis.shared.resource_monitor import monitor_resources


def run_stage(pipeline: str, stage: str, config_path: Path, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    with config_path.open() as handle:
        raw = json.load(handle)
    config = resolve_staged_paths(normalize_staged_config(raw, pipeline=pipeline, base_dir=config_path.parent), repo_root=Path(__file__).resolve().parents[2])
    if overrides:
        config.update(dict(overrides))
    if stage not in {"for_analysis", "results"}:
        raise ValueError("Real execution is currently supported for analysis and results stages")
    if stage == "results":
        config["plots_only"] = True
        # The results stage only renders/reuses completed analysis outputs.  It
        # must not require the non-mask-aware shuffle dataset that is created
        # only by a full analysis run; the persisted results cache already
        # contains the required analysis artifacts.
        config["skip_shuffle_dataset"] = True
    if pipeline == "soma_bouton":
        from analysis.soma_bouton_pipeline import soma_bouton_pipeline as impl
        config = impl.load_config_mapping(config, base_dir=config_path.parent)
        config["_config_path"] = str(config_path)
        if config.get("comparison_presets"):
            manifests = impl.run_comparison_preset_runs(config)
            return {"pipeline": pipeline, "stage": stage, "preset_manifests": manifests}
        return impl.run_pipeline(config)
    if pipeline in {"dendrites", "multi_dendrites"}:
        if pipeline == "multi_dendrites":
            from analysis.multi_dendrites_pipeline import multi_dendrites_pipeline as impl
        else:
            from analysis.dendrites_pipeline import dendrites_pipeline as impl
        # The legacy dendrites entry point imports analysis_families as a script-local package.
        # Expose its directory when the staged runner imports it as a package.
        import sys
        module_dir = str(Path(impl.__file__).resolve().parent)
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        # Keep CLI defaults and validation while passing the normalized config in memory.
        argv = []
        if stage == "results":
            argv.append("--plots-only")
        status = impl.main(argv, config_override=config, config_path_override=config_path)
        return {"pipeline": pipeline, "stage": stage, "exit_code": int(status or 0)}
    raise ValueError(f"Unsupported pipeline: {pipeline}")


@monitor_resources("staged_cache_stage", log_root=Path.cwd() / "logs", enforce_affinity=True)
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", choices=("dendrites", "multi_dendrites", "soma_bouton"), required=True)
    parser.add_argument("--stage", choices=("for_analysis", "results"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"), default="INFO")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    configure_run_logging(args.pipeline, log_level=args.log_level, quiet=args.quiet, log_root=Path.cwd() / "logs")
    log_event("INFO", "stage=start", pipeline=args.pipeline, stage=args.stage, config=args.config)
    try:
        result = run_stage(args.pipeline, args.stage, args.config)
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            log_exception("stage=failed", exc, pipeline=args.pipeline, stage=args.stage, log=log_path())
        raise
    log_event("INFO", "stage=complete", pipeline=args.pipeline, stage=args.stage)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
