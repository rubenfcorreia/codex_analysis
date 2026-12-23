import pytest

from analysis.shared.family_planner import resolve_family_plan


def test_full_profile_keeps_all_configured_families():
    plan = resolve_family_plan(
        pipeline="dendrites",
        available_families=["state", "mixed_model", "spine_coactivity", "new_family"],
        configured_families=None,
        profile="full",
    )
    assert plan.selected == ("state", "mixed_model", "spine_coactivity", "new_family")
    assert plan.omitted == ()


def test_poster_profile_selects_only_poster_dependencies():
    plan = resolve_family_plan(
        pipeline="dendrites",
        available_families=["state", "mixed_model", "spine_coactivity", "correlation"],
        configured_families=None,
        profile="poster_only",
    )
    assert plan.selected == ("state", "mixed_model", "correlation", "spine_coactivity")
    assert plan.omitted == ()


def test_explicit_empty_family_selection_remains_empty():
    plan = resolve_family_plan(
        pipeline="dendrites",
        available_families=["state", "mixed_model"],
        configured_families=[],
        profile="poster_only",
    )
    assert plan.selected == ()


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError, match="Unknown analysis families"):
        resolve_family_plan(
            pipeline="dendrites",
            available_families=["state"],
            configured_families=["not_a_family"],
        )


def test_dependencies_are_added_before_requested_family():
    plan = resolve_family_plan(
        pipeline="dendrites",
        available_families=["state", "preferred_state_concordance"],
        configured_families=["preferred_state_concordance"],
    )
    assert plan.selected == ("state", "preferred_state_concordance")
    assert plan.dependencies == ("state",)


def test_disabled_registry_families_are_omitted_from_full_default():
    plan = resolve_family_plan(
        pipeline="multi_dendrites",
        available_families=["state", "mixed_model", "preferred_state_concordance"],
        configured_families=None,
        family_settings={"preferred_state_concordance": {"enabled": False}},
    )
    assert plan.selected == ("state", "mixed_model")
    assert plan.omitted == ("preferred_state_concordance",)


def test_explicit_selection_can_request_disabled_family():
    plan = resolve_family_plan(
        pipeline="multi_dendrites",
        available_families=["state", "preferred_state_concordance"],
        configured_families=["preferred_state_concordance"],
        family_settings={"preferred_state_concordance": {"enabled": False}},
    )
    assert plan.selected == ("state", "preferred_state_concordance")


def test_soma_poster_profile_selects_poster_dependencies():
    plan = resolve_family_plan(
        pipeline="soma_bouton",
        available_families=["state", "visual_response", "correlation", "mixed_model", "lag"],
        configured_families=None,
        profile="poster_only",
    )
    assert plan.selected == ("state", "visual_response", "correlation", "mixed_model")
    assert plan.omitted == ("lag",)


def test_multi_dendrites_poster_profile_uses_available_dependencies():
    plan = resolve_family_plan(
        pipeline="multi_dendrites",
        available_families=["state", "mixed_model", "preferred_state_concordance"],
        configured_families=None,
        profile="poster_only",
    )
    assert plan.selected == ("state", "mixed_model")
    assert plan.omitted == ("preferred_state_concordance",)
