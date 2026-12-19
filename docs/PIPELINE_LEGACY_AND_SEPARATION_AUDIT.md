# Pipeline legacy and separation audit

Generated from the static audit implemented in [`analysis/audit_pipeline_architecture.py`](../analysis/audit_pipeline_architecture.py).

Run it with:

```bash
/home/rubencorreia/miniconda3/envs/sci/bin/python3 -m analysis.audit_pipeline_architecture
```

The audit is non-destructive. It inspects Python imports, top-level symbol
overlap, and documentation references; it does not inspect or modify generated
results or cache data.

## Implementation status

- PCA now imports the canonical `extract_series_bundle` loader from
  `analysis/shared/series_io.py`, so it no longer loads the dendrite pipeline.
- `analysis/soma_bouton_pipeline_cache.py` is a deprecation-warning
  compatibility shim that forwards to the organized soma/bouton runner.
- `poster_plotting.py` is a deprecation-warning compatibility shim; active
  imports use `analysis/shared/plots/poster_plotting.py`.
- Deprecated main-pipeline documentation and demo metadata are explicitly
  reference-only. Archived Python modules remain available for provenance but
  are not supported as current launchers.
- The staged cache builder imports are intentional orchestration adapters.

## Remaining migration work

The audit still reports duplicate top-level symbols between the active dendrite
driver, shared plotting support, and the historical archive. These are
migration signals, not safe deletion candidates. They should be reduced
function-by-function after comparing callers, output schemas, and cache
signatures.

The archive still imports mutable active code. That is accepted under the
reference-only archive policy; freeze those dependencies only if historical
re-execution becomes a requirement.

## Cache and pipeline safety

The changes preserve existing cache file formats and cache signatures. The
loader extraction changes only the import location and keeps the historical
input-layout handling. The legacy soma entrypoint delegates to the canonical
runner, so existing callers receive the current cache behavior while emitting
a deprecation warning.

Re-run the static audit after future migrations and require that active
pipelines have no `cross-pipeline dependency` findings.
