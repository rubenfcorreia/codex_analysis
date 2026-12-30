# Analysis Scripts

For the complete data flow, see the [end-to-end data-processing and analysis workflow](../docs/DATA_PROCESSING_AND_ANALYSIS_WORKFLOW.md).

These folders group the runnable analysis launchers by workflow.
The runnable code now lives inside these folders, which keeps the root directory much cleaner.

See also: [root README](../README.md), [dendrites_pipeline](dendrites_pipeline/README.md), [multi_dendrites_pipeline](multi_dendrites_pipeline/README.md), [soma_bouton_pipeline](soma_bouton_pipeline/README.md), [sleep_state_across_days](sleep_state_across_days/README.md), [cache_builders](cache_builders/README.md), [pca_pipeline](pca_pipeline/README.md), [demo_pipeline](demo_pipeline/README.md), [deprecated/main_pipeline](deprecated/main_pipeline/README.md), [deprecated/visual_response](deprecated/visual_response/README.md).

## Folders

| Folder | Purpose |
| --- | --- |
| [dendrites_pipeline/README.md](dendrites_pipeline/README.md) | Main dendrite/spine analysis, day figures, demo builder, and poster launchers, now split into subfolders. Common cache/state/family utilities and the shared ROI split helper live in `analysis/shared/`. |
| [soma_bouton_pipeline/README.md](soma_bouton_pipeline/README.md) | Soma/bouton analysis launcher, coincidence outputs, and ROI split comparisons, with the shared preset flow in `analysis/shared/`. |
| [multi_dendrites_pipeline/README.md](multi_dendrites_pipeline/README.md) | Multiplane apical-dendrite analysis with cross-plane duplicate and putative-neuron grouping outputs. |
| [sleep_state_across_days/README.md](sleep_state_across_days/README.md) | Sleep-state-only across-days launcher. |
| [cache_builders/README.md](cache_builders/README.md) | Staged source, processed, initial-analysis, classification, analysis, and results cache runners. |
| [pca_pipeline/README.md](pca_pipeline/README.md) | Exploratory same-day soma/bouton PCA workflow. |
| [demo_pipeline/README.md](demo_pipeline/README.md) | Synthetic repository builder, validation, GUI, and benchmark workflow. |
| [deprecated/visual_response/README.md](deprecated/visual_response/README.md) | Archived movie dendrite and rapid-retinotopy visual-response launcher. |

## Notes

- Use the folder launchers when you want the organized view.
- The shared analysis helpers that are used by multiple workflows live in `analysis/shared/` so the imports stay local without duplicating infrastructure. Comparison-preset batching, the deferred poster/readback step, the shared ROI split logic, and the shared ROI split figure renderer also live there now (`analysis/shared/comparison_preset_flow.py`, `analysis/shared/roi_split.py`, `analysis/shared/plots/roi_split.py`).
- Each workflow keeps its own cache tree and output tree; the shared helpers reduce repeated preprocessing and regrouping inside a workflow without sharing results across pipelines.
- `analysis/dendrites_pipeline/` keeps the main driver at the root and the analysis-family modules in subfolders, while the generic cache/state helpers are shared.
- `analysis/deprecated/main_pipeline/` preserves the retired main pipeline as a historical archive.
- `analysis/deprecated/visual_response/` keeps the archived movie-style stimulus-vs-blank launcher and prefers `cut_with_intertrials/` for the visual-response summaries.

## Reproducible demo platform

The standalone synthetic demo builder, expected-data previews, validation, GUI, and tmux runner are documented in [analysis/demo_pipeline/README.md](demo_pipeline/README.md).
