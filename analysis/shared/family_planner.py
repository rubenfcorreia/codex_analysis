"""Dependency-aware analysis-family selection shared by pipeline runners."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class FamilyPlan:
    pipeline: str
    profile: str
    requested: tuple[str, ...]
    dependencies: tuple[str, ...]
    selected: tuple[str, ...]
    omitted: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "pipeline": self.pipeline,
            "profile": self.profile,
            "requested": list(self.requested),
            "dependencies": list(self.dependencies),
            "selected": list(self.selected),
            "omitted": list(self.omitted),
        }


POSTER_FAMILY_DEFAULTS: dict[str, tuple[str, ...]] = {
    "dendrites": ("state", "mixed_model", "day_normalized", "correlation", "basal_apical", "matrix_similarity", "spine_coactivity"),
    "multi_dendrites": ("state", "mixed_model", "day_normalized", "correlation", "matrix_similarity"),
    "soma_bouton": ("state", "visual_response", "correlation", "mixed_model", "day_normalized"),
}

FAMILY_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "basal_apical": ("state",),
    "mixed_model": ("state",),
    "spine_coactivity": ("state",),
    "preferred_state_concordance": ("state",),
    "visual_response": ("state",),
    "correlation": ("state",),
    "lag": ("state",),
    "activity_probability": ("state",),
    "day_normalized": ("state",),
    "coincidence": ("state",),
    "transitions": ("state",),
}


def _ordered_unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


def resolve_family_plan(*, pipeline: str, available_families: Sequence[str], configured_families: Sequence[str] | None, profile: str = "full", family_settings: Mapping[str, Any] | None = None) -> FamilyPlan:
    """Resolve requested families and their declared dependency closure."""
    available = _ordered_unique(available_families)
    configured = None if configured_families is None else _ordered_unique(configured_families)
    normalized_profile = str(profile or "full").strip().lower()
    settings = family_settings if isinstance(family_settings, Mapping) else {}
    enabled = [
        family for family in available
        if not isinstance(settings.get(family), Mapping)
        or bool(settings.get(family, {}).get("enabled", True))
    ]
    if configured is not None:
        requested = configured
    elif normalized_profile == "poster_only":
        requested = _ordered_unique(POSTER_FAMILY_DEFAULTS.get(str(pipeline).strip().lower(), enabled))
        requested = [family for family in requested if family in enabled]
    else:
        requested = list(enabled)
    unknown = [family for family in requested if family not in available]
    if unknown:
        raise ValueError(f"Unknown analysis families for {pipeline}: {unknown}; available families are {available}")
    selected: list[str] = []
    visiting: set[str] = set()
    def add(family: str) -> None:
        if family in selected:
            return
        if family in visiting:
            raise ValueError(f"Cyclic analysis-family dependency involving {family!r}")
        visiting.add(family)
        for dependency in FAMILY_DEPENDENCIES.get(family, ()):
            if dependency in available:
                add(dependency)
            elif dependency not in selected:
                raise ValueError(f"Analysis family {family!r} requires unavailable dependency {dependency!r}")
        visiting.remove(family)
        selected.append(family)
    for family in requested:
        add(family)
    dependencies = [family for family in selected if family not in requested]
    omitted = [family for family in available if family not in selected]
    return FamilyPlan(
        pipeline=str(pipeline), profile=normalized_profile,
        requested=tuple(requested), dependencies=tuple(dependencies),
        selected=tuple(selected), omitted=tuple(omitted),
    )


__all__ = ["FAMILY_DEPENDENCIES", "FamilyPlan", "POSTER_FAMILY_DEFAULTS", "resolve_family_plan"]
