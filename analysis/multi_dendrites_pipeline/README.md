# Multi-dendrites pipeline

This pipeline analyzes channel-0, apical dendritic ROIs from multiplane recordings.
It reuses the staged dendrite cache workflow and adds recording-scoped
`cross_plane_duplicates` and `putative_neuron_groups` outputs.

The initial validation configuration contains:

- `2026-11-25_01_ESRC039` (movies)
- `2026-11-25_02_ESRC039` (sleep)

The matching thresholds are independently configurable under `multi_plane`:
`duplicate_correlation_threshold` defaults to 0.90 for cross-plane duplicate
segments, while `grouping_correlation_threshold` defaults to 0.70 for
putative same-neuron grouping.

Run the staged workflow with:

```bash
python -m analysis.cache_builders.run_pipeline \
  --pipeline multi_dendrites \
  --config analysis/multi_dendrites_pipeline/pipeline_config.json
```

Adjacent-plane duplicate detection uses Suite2p masks and trace similarity.

Identity accounting is day-based: the cache retains one recording observation
per ROI per experiment, but matching and grouping use one unique ROI identity
per animal/day. Thus the ESRC039 validation pair has 116 unique ROIs and 232
recording observations. Duplicate evidence is merged to one ROI-pair/day row,
with movie and sleep measurements retained as recording-level diagnostics.
These identity and matching results are materialized during the initial
analysis stage before classification.
Poster-ready figures are written under `results/poster_ready/multi_dendrites_pipeline/`; blank/movie and paired-state figures live only in `blank_state_comparisons`, shared correlations in `combined`, and files are prefixed with `multi_dendrite__<preset>__`. Ordinary analysis figures remain under `results/multi_dendrites_pipeline/figures/`. Shared non-figure analysis outputs, including general caches, CSVs, and manifests, are stored under `results/multi_dendrites_pipeline/analysis/general/`.

Multi-dendrites is dendrite-only: poster mode selects the state and mixed-model families and does not request spine-coactivity panels. The cross-plane duplicate and putative-neuron grouping cache still runs and remains incrementally reusable. Use --poster-families mixed_model poster_ready to restrict poster regeneration further.

The shared runner resolves an explicit family plan and records it in the manifest
and cache metadata. Full runs use enabled families from `analysis_families.json`;
`--plot-profile poster_only` selects the available poster dependencies and
reuses compatible family caches. Use `--plots-only` or `--figures-only` when
only figure regeneration is needed.

For both matching tasks, the correlation uses the raw, uncut movie and sleep
traces concatenated in recording order without normalization. Cross-plane
duplicate-segment matching additionally requires adjacent-plane mask/centroid
support and uses a 0.90 threshold. Putative same-neuron grouping uses a 0.70
threshold without spatial support because these are different dendritic
segments.
Correlation groups are exploratory putative-neuron groups; original ROI-level
analyses remain primary. Duplicate edges are resolved one-to-one within each
adjacent-plane pair; extra high-correlation edges remain candidates and are
not automatically collapsed. Raw ROI records are always preserved, while
canonical identities are used for downstream counts and grouping.
Same-neuron pair rows use the current temporary threshold of 0.70 and also contain deterministic circular-shift null
diagnostics (`null_pvalue`, maximum null correlation, and shift count). These
diagnostics are reported but do not yet replace the configured 0.70 decision
threshold.

Each family-cache directory also receives
`multi_dendrites_identity_report.json`,
`multi_dendrites_duplicate_matches.csv`, and
`multi_dendrites_putative_groups.csv`.
