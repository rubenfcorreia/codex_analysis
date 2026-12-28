"""Poster-ready plots for spine activity grouped by parent-dendrite response."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence

import numpy as np

from analysis.shared.plots.dendrite_plot_support import ensure_dir, save_figure

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None


RESPONSE_NAMES = ("spine_specific_mean", "spine_event_frequency_per_min")
PARENT_COHORTS = ("responsive", "nonresponsive")


def _boxplot(rows: Sequence[Mapping[str, Any]], output_dir: Path, response: str, states: Sequence[str]) -> Optional[str]:
    if plt is None:
        return None
    groups = [(compartment, cohort) for compartment in ("basal", "apical") for cohort in PARENT_COHORTS]
    fig, axes = plt.subplots(1, len(groups), figsize=(12.0, 4.2), sharey=False, squeeze=False)
    for index, (compartment, cohort) in enumerate(groups):
        ax = axes[0, index]
        values_by_state = [
            [
                float(row["value"])
                for row in rows
                if row.get("response") == response
                and row.get("state") == state
                and row.get("compartment") == compartment
                and row.get("parent_dendrite_response_cohort") == cohort
                and np.isfinite(float(row["value"]))
            ]
            for state in states
        ]
        present = [(state, values) for state, values in zip(states, values_by_state) if values]
        if present:
            ax.boxplot([values for _, values in present], positions=np.arange(1, len(present) + 1), widths=0.6, showfliers=False)
            ax.set_xticks(np.arange(1, len(present) + 1))
            ax.set_xticklabels([state.replace("_", "\n") for state, _ in present], fontsize=7)
        ax.set_title(f"{compartment.capitalize()} /\nparent {cohort}", fontsize=9)
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Spine-specific activity" if response == "spine_specific_mean" else "Events per minute")
    fig.suptitle("Spine state distributions by parent-dendrite visual response", fontsize=12)
    fig.tight_layout()
    output_path = output_dir / f"{response}_by_parent_dendrite_response.svg"
    try:
        save_figure(fig, output_path, dpi=300, extra_formats=("png",))
    finally:
        plt.close(fig)
    return str(output_path)


def write_parent_dendrite_response_figures(family_result: Mapping[str, Any], output_dir: Any) -> List[str]:
    rows = family_result.get("table_rows", []) if isinstance(family_result, Mapping) else []
    selection = family_result.get("selection", {}) if isinstance(family_result, Mapping) else {}
    states = selection.get("state_comparison_states", []) if isinstance(selection, Mapping) else []
    root = ensure_dir(Path(output_dir))
    written: List[str] = []
    for response in RESPONSE_NAMES:
        path = _boxplot(rows, root, response, states)
        if path:
            written.append(path)
    return written

