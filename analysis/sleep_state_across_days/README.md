# Sleep State Across Days Launcher

This folder contains the organized entry point for the sleep-state-only across-days workflow.
It hands off to the root script so the defaults and imports stay unchanged.
This workflow is independent of the main pipeline's visual-response cut-bundle choices.

See also: [../README.md](../README.md), [../../docs/sleep_state_across_days/README.md](../../docs/sleep_state_across_days/README.md).

## Launcher

- `sleep_state_across_days.py`
- The manifest records poster_figure_completeness, including missing poster artifacts and their on-disk status.

## Example

```bash
python3 /home/rubencorreia/code/codex_analysis/analysis/sleep_state_across_days/sleep_state_across_days.py \
  --config /home/rubencorreia/code/codex_analysis/analysis/sleep_state_across_days/sleep_state_across_days_config.json
```
