# Analysis Methods

Start with the [end-to-end data-processing and analysis workflow](../DATA_PROCESSING_AND_ANALYSIS_WORKFLOW.md).

This page explains how the main analysis metrics are computed in `codex_analysis` and how the statistical tests are applied.
It focuses on the dendrite/spine pipeline, then summarizes the sleep-state and zebra-movie side workflows that share the same repository. It also describes the branch-first ROI split analysis and the split-aware mixed-model leaves.

See also: [../../README.md](../../README.md), [../../analysis/README.md](../../analysis/README.md), [../dendrites_pipeline/README.md](../dendrites_pipeline/README.md), [../visual_response/README.md](../visual_response/README.md), [../sleep_state_across_days/README.md](../sleep_state_across_days/README.md).

Visual-response note: the main pipeline now treats dendrite and spine visual-response metrics as separate cohorts, uses movie-style blank-versus-movies comparisons, and reads those metrics from cut stimulus-period data, preferring `cut_intertrials/` and falling back to `cut_with_intertrials/`.

## Main Dendrite/Spine Pipeline

### Preprocessing

- The pipeline starts from the recorded `dF/F` traces and keeps them in raw form for the main preprocessing path.
- Event detection is run directly on the cached trace being analyzed. The primary detector uses the positive first derivative of `dF/F`, centers that derivative per trace, and counts threshold crossings that stay above `+3 SD` for at least the minimum consecutive-frame window.
- The legacy amplitude detector is still cached in parallel under `event_info["methods"]["amplitude"]`; that branch uses the trace median as its baseline and a noise estimate from the raw trace itself.
- The `combined` detector requires amplitude and derivative evidence to agree within `combined_event_window_frames` (default `2`) before an event is accepted. Set `processing.event_detection_method` and `processing.combined_event_window_frames` in the pipeline config; the selected method and window are recorded in event metadata and cache signatures.
- Event frequency is computed from the event count and the analyzed duration, so state-masked event rates simply reuse the same detector on the masked trace segment.
- Activity probability is the fraction of valid analyzed frames containing detected activity: `event_active_frame_count / valid_frame_count`, clipped to the interval [0, 1]. The family reports per-ROI rows, day/state/compartment mean and median summaries, and state-pair comparisons.
- When active-ROI filtering is enabled, the minimum event-count test uses the configured primary detector, including the combined detector when selected.
- Dendrite traces are used as raw dF/F for dendrite activity metrics.
- Spine-specific activity is computed with robust regression by subtracting the fitted dendrite contribution from the spine trace.
- In code terms, the backbone is `spine_specific = spine_trace - alpha * dendrite_trace`.
- No high-pass filter is applied to the spine-specific signal before event detection or summary calculations.
- The spine event and coactivity metrics use that residual when they need a spine-specific signal, while the raw trace is still retained for trace plots and other comparisons.
- The event-free spine-specific metric masks the residual during parent-dendrite event frames and summarizes only the remaining frames. It is exported as `spine_specific_event_free_mean` alongside the ordinary `spine_specific_mean`.
- Spine analyses are emitted separately for spine_specific and spine_specific_event_free where both signals are available. This includes state/activity summaries, transitions, correlations, matrix similarity, and coactivity. Spine visual responsiveness remains classified from spine_specific only. Event-free coactivity tables use separate spine_coactivity_event_free files.
- When the same-day SpinesGUI conversion is missing for an experiment, the pipeline falls back to a same-day experiment from the same animal.
- Movie experiments keep their trial-type masks, and the state-comparison list is derived from `state_mode` plus the explicit `movie_trial_types` selection.
- When a `sleep_state.pickle` bundle is present the sleep-scoring labels are added too, so quiet periods can be split into `quiet_awake`, `nrem`, and `rem`.
- Those same masks are reused for the state-comparison, basal-vs-apical, spine coactivity, and mixed-model branches so every family sees the same pooled day-level observations.
- Observations are pooled into day-level analysis units before the summary statistics and mixed models are fit.
- Visual-response cohorts are built from cut stimulus-period activity, using `cut_intertrials/` when available and `cut_with_intertrials/` as the fallback source.
- Dendrite responsiveness is computed from dendrite cut activity only.
- Spine responsiveness is computed from spine-specific cut activity only.
- The classifier then assigns each unit to the `all`, `responsive`, or `nonresponsive` cohort for downstream plots and summaries.

### State Groups and Responsiveness Cohorts

- State groups are built from the experiment metadata before the day-level summaries are computed.
- Movie experiments use the trial table plus the locomotion threshold and any available sleep scoring to build the per-trial masks.
- Sleep experiments add the scored quiet-awake, NREM, and REM masks directly from `sleep_state.pickle` when that bundle exists.
- The state masks are then pooled at the day level, so repeated source sessions from the same day share the same state labels in the downstream tables.
- The visual-response cohort is separate from the state masks.
- It uses the cut stimulus-period activity only, with `cut_intertrials/` preferred and `cut_with_intertrials/` used as a fallback.
- Dendrite responsiveness is computed from the dendrite cut trace, while spine responsiveness is computed from the spine-specific residual trace.
- The resulting `all`, `responsive`, and `nonresponsive` cohorts are reused by the visual-response figures and the summary tables.
- Initial-analysis preferred-state summaries also provide separate movie-only and sleep-only views. Pupil-defined NREM substates are collapsed to `nrem` for these preferred-state summaries, while the underlying state-specific activity/frequency mappings remain available in the cache.

### Summary Metrics

- `state_comparisons.csv` and the paired state summary figures report mean activity by requested state.
- `roi_split_subject_state.csv`, `roi_split_membership.csv`, `roi_split_comparisons.csv`, and `roi_split_summary.csv` report the branch-first ROI split analysis. The helper ranks pooled eligible ROIs globally with duration-weighted scores, then builds the `all`, `NREM`, and `REM` split scopes, with `NREM`/`REM` restricted to sleep-session rows only. `activity_split` uses `more_active` / `less_active`, `frequency_split` uses `higher_frequency` / `lower_frequency`, and `activity_frequency_split` uses the four activity-by-frequency quadrants. The same split membership is then passed into the mixed models as a `split_group` factor. Matching figures are written under `results/dendrites_pipeline/<branch>/<basis>/figures/roi_split/<roi_type>/<compartment>/roi_split_<roi_type>_<compartment>_<split_name>_<basis_name>.svg|png` and `results/soma_bouton_pipeline/<branch>/<basis>/figures/roi_split/<roi_type>/roi_split_<roi_type>_<split_name>_<basis_name>.svg|png`.
- `basal_apical_comparisons.csv` and the basal/apical figures compare the same metric between basal and apical compartments.
- Correlation analyses report Pearson `r` for:
  - dendrite activity vs wheel motion
  - dendrite activity vs pupil trace
  - spine-specific activity vs dendrite activity
- Spine-spine matrix similarity compares how the correlation structure of spine-specific activity changes across states.
- Spine coactivity computes Pearson `r` for every unordered spine-pair within each dendrite and within each state.
- Preferred-state concordance compares the state with the largest valid cut-period mean for each dendrite with the preferred state of each attached spine. Its family result contains spine-level rows, dendrite-level match fractions, and a dendrite-by-spine preferred-state confusion table; the plotter renders a concordance heatmap.
- The model-facing response is named `coactivity_r`, while the pair table also keeps `Fisher z` values as `coactivity_z` for optional transformed analyses.
- The coactivity summaries use `coactive = r > 0` as a descriptive persistence label.
- The mixed-model inference layer for coactivity is optional and only runs when `fit_spine_coactivity_mixed_model` is enabled. Its contrast p-values use model-based Wald inference. Shuffle-refit inference is not used for mixed-model contrasts because it is unnecessarily expensive and is not the canonical inferential method.

### Statistical Tests

- Pairwise state and basal/apical comparisons use a normality screen on the paired values:
  - paired t-test when the paired differences look approximately normal
  - Wilcoxon signed-rank test otherwise
- The paired comparisons also compute a shuffle null by sign-flipping the within-subject differences.
- Unpaired comparisons use:
  - Welch's t-test when the data look approximately normal
  - Mann-Whitney U otherwise
- ROI split comparisons use independent-group tests on the branch-specific binary ROI groups: Welch's t-test when both groups look approximately normal, Mann-Whitney U otherwise, plus a shuffle null from permuting the group labels. The 4-way activity-by-frequency branch keeps the same comparison machinery but uses the quadrant groups instead of a binary pair.
- Correlation analyses use Pearson `r` plus:
  - the classical `pearsonr` p-value
  - a circular-shift p-value for time-series inference when `correlation_inference` is `circular_shift`
- Classical correlation p-values are retained as diagnostics for time-series analyses, not as the primary inferential result.
- Correlation rows record the method, p-value source, null model, requested and successful shuffle counts, seed, valid-sample count, effect size, Fisher confidence interval, inferential unit, and correction family.
- The circular-shift nulls used by the trace-based correlation and coactivity families are built from a shared cache so the same surrogate shifts can be reused across those analyses.
- Spine-spine matrix similarity uses Pearson `r` between the upper triangles of state-specific correlation matrices, with a shuffle null made by reassigning spine vectors across the two state groups.
- Spine coactivity uses Pearson `r` on state-masked `spine_specific` traces and a circular-shift shuffle null.
- Multiple-testing correction is defined by analysis family. ROI visual-response classification uses BH-FDR across its declared ROI family; matrix similarity uses vector-label permutation with its own correction family; coactivity and temporal correlation use their declared circular-shift families; mixed-model contrasts use model-derived p-values and their declared correction family.
- A plot or report uses only the p-value named by `p_value_source`. If the source is missing or incompatible, significance is unavailable rather than inferred from another p-value field.
- For visual-response boxplots, compare the mean cut-period activity during blank trials against the mean cut-period activity during movie trials, and only use the `cut_with_intertrials/` bundle for that metric.

### Mixed-Model Layer

- The main mixed model is split into two branches:
  - `all_state`, which uses the full requested-state table
  - `selected_state`, which re-fits the same model on the `state_comparison_states` subset
- The split-first leaf models add the split-group factor on top of that same design, so the split membership can be tested inside the model instead of only in the summary tables.
- The `state_comparison_states` list is now built primarily from `state_mode` and `movie_trial_types`, with `compare_states` kept only as a compatibility shortcut.
- Fixed effects include:
  - state
  - compartment
  - state × compartment interaction
  - any additional covariates carried by the design
- The random-effects structure starts with an animal intercept and then tries richer structures with day/session and dendrite terms when the design supports them.
- If `MixedLM` is unavailable or the fit fails, the result is explicitly marked as unavailable or fallback, with `converged=False`; it is not reported as a successfully converged mixed model and inferential mixed-model claims are suppressed.
- Mixed-model state references use the first available state in this priority order: `quiet_awake_blank`, `quiet_awake_movies`, then `quiet_awake`. Custom state lists with none of these labels retain their first configured state as the reference, and the selected reference is stored in the model design metadata.
- Fixed-effect rows in `mixed_model_summary_*.csv` and `mixed_model_selected_state_summary_*.csv` report the estimate, standard error, z score, and classical p-value.
- Contrast rows in `mixed_model_contrasts.csv` and `mixed_model_contrasts_selected_state.csv` use model-derived Wald p-values and confidence intervals. They include fit method, convergence, warning/diagnostic status, inferential unit, and p-value source. When the coactivity mixed model is disabled, those contrast files are simply not written.

### ROI Split And Split-First Mixed Models

- The split-first branches reuse the same pooled eligible ROIs, but they re-fit the models inside each branch/basis leaf rather than only reporting post-hoc summary tables.
- Binary branches include a `split_group` fixed effect and a `state × split_group` interaction so the model can compare the two split categories within each state.
- `activity_split` and `frequency_split` are binary split models; `activity_frequency_split` uses the same machinery with a four-level activity-by-frequency factor and is treated as exploratory.
- The unsplit baseline remains `pooled`, which keeps the original analysis families intact alongside the split branches.

### Main Pipeline Outputs

- `state_comparisons.csv`
- `roi_split_subject_state.csv`
- `roi_split_membership.csv`
- `roi_split_comparisons.csv`
- `roi_split_summary.csv`
- `correlations.csv`
- `matrix_similarity.csv`
- `mixed_model_summary_mean_dendrite_activity.csv`
- `mixed_model_summary_mean_spine_activity_per_dendrite.csv`
- `mixed_model_contrasts.csv`
- `mixed_model_selected_state_summary_mean_dendrite_activity.csv`
- `mixed_model_selected_state_summary_mean_spine_activity_per_dendrite.csv`
- `mixed_model_contrasts_selected_state.csv`
- `spine_coactivity_table.csv`
- spine_coactivity_event_free_table.csv
- `spine_coactivity_state_summary.csv`
- spine_coactivity_event_free_state_summary.csv
- `spine_coactivity_pair_summary.csv`
- spine_coactivity_event_free_pair_summary.csv
- `spine_coactivity_animal_state_summary.csv`
- spine_coactivity_event_free_animal_state_summary.csv
- `spine_coactivity_state_agreement.csv`
- spine_coactivity_event_free_state_agreement.csv
- `spine_coactivity_compartment_summary.csv`
- spine_coactivity_event_free_compartment_summary.csv
- `spine_coactivity_model_summary_coactivity_r.csv`
- `spine_coactivity_model_contrasts.csv`

## Sleep-State Across Days

- `sleep_state_across_days.py` reads only `sleep_score/sleep_state.pickle`.
- It computes state fraction, bout count, total state time, and mean bout duration for active wake, quiet wake, NREM, and REM.
- Same-day expIDs are pooled within `(animal_id, date, category)` before the figures and tables are written.
- The combined figures compare animals by within-animal day index so day-to-day trends are easier to read.
- The workflow writes CSV tables plus stacked-area, probability-vs-time, REM-latency, REM-fraction, and composition figures.
- This workflow is descriptive rather than inferential: it summarizes sleep-state structure and transitions rather than running the main pipeline's hypothesis tests.

## Correlation Configuration and Cache Provenance

The active correlation defaults are:

`@json
{
  "correlation_method": "pearson",
  "correlation_inference": "circular_shift",
  "correlation_shuffle_n": 1000,
  "correlation_shuffle_seed": 12345,
  "correlation_min_shift_frames": 1
}
`@

Pearson is currently the only supported correlation method; unsupported methods are rejected. Circular shifts preserve the original time axis and missing-frame mask. Shuffle caches are separated by signal identity and include the method, inference mode, null-model settings, seed, shuffle count, and shift configuration. Changing methodology or statistical settings invalidates old active caches. NPZ/pickle object caches are trusted-input formats and must not be loaded from untrusted sources.

## How The Pipeline Treats Significance

- Use the stored `p_value_source` for every inferential result. Time-series correlation and coactivity use circular-shift p-values; matrix similarity uses vector-label permutation; mixed models use model-based Wald p-values; descriptive pairwise soma/bouton correlations do not make population-level significance claims.
- When `movie_expids` are present, `movie_trial_types` should be set explicitly so the compare-state list can include the intended movie categories.
- Use classical p-values for mixed-model fixed effects and mixed-model contrasts in both mixed-model branches.
- Treat `coactive = r > 0` as a descriptive flag only.
- Reuse the shared circular-shift null cache for the correlation/coactivity families, but keep state comparisons, mixed models, and matrix similarity on their own null models. Multiple comparisons are corrected only within explicitly declared families.
- Keep the metric choice and the null model together when interpreting a figure:
  - Pearson `r` shows effect direction and strength
  - classical p-values come from the parametric test
  - shuffle p-values come from the pipeline's permutation or circular-shift nulls
