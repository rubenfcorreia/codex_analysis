# AGENTS.md

## Purpose

This file gives coding agents the repository-specific rules for working in
`codex_analysis`. Keep it aligned with the canonical workflow guide:
[`docs/DATA_PROCESSING_AND_ANALYSIS_WORKFLOW.md`](docs/DATA_PROCESSING_AND_ANALYSIS_WORKFLOW.md).

## Repository overview

This repository contains several related neural and behavioural analysis
workflows:

- `analysis/dendrites_pipeline/`: dendrite/spine pipeline and its launcher.
- `analysis/soma_bouton_pipeline/`: soma/bouton pipeline and wrapper.
- `analysis/cache_builders/`: staged `source -> processed -> initial_analysis -> classification -> for_analysis/results` graph.
- `analysis/shared/`: reusable cache, state, statistics, plotting, logging, and analysis-family code.
- `analysis/sleep_state_across_days/`: independent sleep-state workflow.
- `analysis/pca_pipeline/`: exploratory PCA workflow.
- `analysis/demo_pipeline/`: synthetic-data generation and validation.
- `docs/`: workflow, methods, and specialized documentation.
- `tests/`: regression, smoke, cache, statistics, and output-layout tests.
- `results/`: generated outputs; do not treat generated files as source code.

Start with the root [`README.md`](README.md), [`INDEX.md`](INDEX.md), and the
end-to-end workflow guide before changing pipeline behavior.

## Source files versus launchers

User-facing launchers include:

- `analysis/dendrites_pipeline/dendrites_pipeline.py`
- `analysis/soma_bouton_pipeline/run_soma_bouton_pipeline.py`
- `analysis/sleep_state_across_days/sleep_state_across_days.py`
- `python -m analysis.pca_pipeline`
- `python -m analysis.cache_builders.run_pipeline`
- `python -m analysis.cache_builders.run_pipeline_stage`

Modules under `analysis/shared/`, pipeline `analysis_families/`, plotting
packages, and poster helpers are normally imported source modules. Run a
launcher or a focused test rather than invoking an internal module directly,
unless the task specifically concerns that module.

## Configuration rules

- Edit the pipeline's `pipeline_config.json` for processing, cache, analysis,
  and plotting behavior.
- Edit the sibling `experiments.json` for experiment membership.
- Edit `analysis_families.json` to enable/disable family caching, result
  writing, plotting, and scope behavior.
- Edit `plot_config.json` for plot-only controls.
- Do not hard-code local raw-data paths into source modules or documentation;
  use configuration fields such as `repo_base`.
- `analysis.families` is optional. If omitted, enabled entries from
  `analysis_families.json` are used. An explicit list selects only named
  families. An explicit empty list builds the four pre-analysis cache stages
  and stops before `for_analysis`.
- Unless the user explicitly says otherwise, a new analysis family is part of
  both the dendrite/spine and soma/bouton pipelines. Its implementation and
  configuration must remain compatible with both pipelines, even if the first
  use case enables it in only one pipeline. Pipeline-specific behavior should
  be handled through normalized inputs or configuration, not by making the
  shared family import one pipeline's private data structures.
- Changing event-detector, state, visual-response, shuffle, statistical, or
  family settings must invalidate affected caches through the existing cache
  signatures. Do not bypass cache metadata to force reuse.

## Running workflows

Use the repository's configured scientific Python environment. The exact
environment path may differ by machine; do not add a new environment or
dependency without discussing it first.

Typical commands are:

```bash
python -m analysis.cache_builders.run_pipeline \
  --pipeline dendrites \
  --config analysis/dendrites_pipeline/pipeline_config.json

python -m analysis.cache_builders.run_pipeline_stage \
  --pipeline dendrites \
  --stage results \
  --config analysis/dendrites_pipeline/pipeline_config.json

python analysis/dendrites_pipeline/dendrites_pipeline.py \
  --config analysis/dendrites_pipeline/pipeline_config.json

python analysis/soma_bouton_pipeline/run_soma_bouton_pipeline.py \
  --config analysis/soma_bouton_pipeline/pipeline_config.json
```

For a code-only or documentation task, do not run a full real-data pipeline
unless explicitly requested. Full runs may read large external data and write
substantial generated output.

## Testing and validation

Prefer focused tests related to the change, then broaden validation as risk
requires. Common commands are:

```bash
python -m pytest tests/test_activity_probability.py
python -m pytest tests/test_staged_cache_config.py
python -m pytest tests/test_state_transitions.py
python -m pytest tests/<relevant_test_file>.py
python -m py_compile <changed_python_file.py>
git diff --check
```

For documentation-only changes, at minimum run `git diff --check` and verify
that changed relative links and referenced paths resolve. Do not claim that a
full pipeline or full test suite was run unless it actually was.

## Analysis execution order

- Keep required prerequisite calculations early, but schedule expensive independent analyses and large figure galleries late in the run.
- Use recorded family and figure-generation timings to order expensive work; do not infer runtime solely from family names.
- Separate prerequisite data preparation from optional gallery or plotting work so interruptions leave reusable analysis caches.

## Data and output safety
- Treat raw experiment data and existing result trees as user data.
- Do not delete, reset, or overwrite broad directories to solve a problem.
- Do not use destructive Git commands such as `git reset --hard` or
  `git checkout --` unless the user explicitly requests them.
- Keep generated results in configured `results/` locations or a clearly
  scoped temporary directory.
- NPZ/pickle caches may contain serialized Python objects and are trusted-input
  formats; do not load arbitrary external caches.
- Preserve unrelated working-tree changes. Before editing, inspect
  `git status --short`; stage only files belonging to the requested task.

## Documentation rules

- Keep the end-to-end workflow map and its numbered sections synchronized.
- Document inputs, outputs, file formats, organization, scripts, launchers,
  configuration fields, cache behavior, and validation expectations when a
  pipeline changes.
- Link specialized documentation from the canonical workflow guide rather
  than duplicating long explanations across README files.
- Keep deprecated documentation clearly marked as historical; do not use it as
  the instructions for new runs.
- Use repository-relative Markdown links for source documentation.
- When adding a new workflow or analysis family, update the relevant README,
  `INDEX.md`, root `README.md`, configuration catalog, workflow map, and methods
  guide as appropriate.

## Analysis and statistics conventions

- Preserve the established day/experiment-day aggregation units and do not
  count raw ROIs, transitions, or repeated observations as independent
  biological replicates.
- Unless ROI tracking across days is explicitly stated or provided, treat ROIs
  observed on different days as distinct entities. Do not match or reuse an
  ROI identity across days based only on a repeated label or index.
- Preserve the configured event detector and record methodology changes in
  cache metadata.
- Keep p-value sources and inferential units explicit in outputs and reports.
- Unless a task explicitly specifies otherwise, every statistical comparison
  must account for both approximately normal and non-normal data. Use the
  established normality-aware branching between parametric and non-parametric
  methods, preserve the selected method in the output, and document the rule
  rather than assuming normality.
- Do not silently substitute missing visual-response bundles, states, cohorts,
  or statistical fits. Report unavailable, empty, fallback, or diagnostic
  statuses using the existing conventions.
- Preserve output schemas unless the task explicitly requires a schema change;
  update documentation and tests when schemas change.

## Git and handoff

- Make focused commits with descriptive messages when the user asks for a
  commit.
- Never include unrelated user changes in a commit.
- Report the files changed, validation performed, commit hash if applicable,
  and any remaining uncommitted changes.
- If a decision materially changes scientific behavior, stop and ask the user
  rather than silently choosing a new method.

## Defined policies

- The canonical Python environment is the `sci` environment. On this machine
  its interpreter is `/home/rubencorreia/miniconda3/envs/sci/bin/python3`;
  contributors and CI should activate or provide an equivalent environment
  named `sci` rather than relying on the system Python.
- Documentation must be updated proactively when code, configuration, outputs,
  workflows, or scientific behavior changes. Documentation-only commits still
  require an explicit commit request unless the user states otherwise.
- Agents must not add or update dependencies without explicit approval. If
  dependency tracking becomes necessary, add an `environment.yml` and treat it
  as the authoritative environment specification.
- Code changes must pass the full test suite before merge:
  `/home/rubencorreia/miniconda3/envs/sci/bin/pytest -q`. Focused tests are
  appropriate during development but do not replace the required pre-merge
  full-suite run. Documentation-only changes require `git diff --check` and
  relevant link/path validation instead.
- Agent branches use `codex/<short-kebab-description>`. Commit messages use
  Conventional Commit style, such as `feat: ...`, `fix: ...`, `docs: ...`, or
  `refactor: ...`.

## Merge requirement

Do not merge code changes unless the full test suite has been explicitly run in
the `sci` environment and completed successfully. Record the command and
result in the handoff or pull-request summary.
