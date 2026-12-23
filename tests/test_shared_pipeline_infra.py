from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from analysis.shared.result_manifest import collect_output_artifacts
from analysis.shared.pipeline_logging import get_stage_timings, reset_stage_timings, step_progress, step_scope

import numpy as np

from analysis.compartment_common import LoadedBundle
from analysis.dendrites_pipeline.analysis_families import normalize_analysis_families as main_normalize
from analysis.shared.analysis_families.core import ExperimentContext
from analysis.shared.analysis_families.state import state_summary_rows as shared_state_summary_rows
from analysis.soma_bouton_pipeline.analysis_families.state import state_summary_rows as soma_state_summary_rows
from analysis.dendrites_pipeline import dendrites_pipeline
from analysis.shared.analysis_families.pairwise import build_pairwise_correlation_rows, pairwise_correlation_summary_rows, pairwise_member_from_trace
from analysis.shared.plots.poster_ready import assign_pairwise_visual_response_cohorts, split_rows_by_cohort
from analysis.shared.comparison_preset_flow import (
    POSTER_REQUIRED_COMPARISON_PRESETS,
    build_comparison_preset_batch_plan,
    load_comparison_preset_csv_rows,
)
from analysis.shared.cache_utils import (
    analysis_day_cache_path,
    analysis_results_cache_path,
    analysis_table_cache_path,
    build_pairwise_correlation_cache_key,
    family_results_cache_path,
    load_family_results_cache,
    save_family_results_cache,
    shared_shuffle_cache_path,
)
from analysis.shared.state_utils import grouped_experiments_by_day, make_day_id, resolve_repo_path
from analysis.soma_bouton_pipeline import soma_bouton_pipeline as soma_pipeline
from analysis.shared.plots.boxplots import plot_grouped_boxplot_series
from analysis.soma_bouton_pipeline.plots import plot_state_activity, plot_state_correlation, plot_state_event_frequency
from analysis.soma_bouton_pipeline.analysis_families import normalize_analysis_families as soma_normalize
from analysis.shared.analysis_families.registry import normalize_analysis_families as shared_normalize


def _synthetic_context(day_id: str = "mouse1_2024-01-01") -> ExperimentContext:
    soma_bundle = LoadedBundle(
        path=Path(f"/tmp/{day_id}_soma.pkl"),
        data={"t": np.array([0.0, 1.0, 2.0, 3.0]), "dF": np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]])},
    )
    bouton_bundle = LoadedBundle(
        path=Path(f"/tmp/{day_id}_bouton.pkl"),
        data={"t": np.array([0.0, 1.0, 2.0, 3.0]), "dF": np.array([[1.0, 1.0, 2.0, 2.0], [4.0, 3.0, 2.0, 1.0]])},
    )
    return ExperimentContext(
        expid=f"{day_id}_exp",
        mode="sleep",
        exp_root=Path(f"/tmp/{day_id}"),
        animal_id="mouse1",
        date="2024-01-01",
        day_id=day_id,
        soma_channel=1,
        bouton_channel=0,
        soma=soma_bundle,
        bouton=bouton_bundle,
        state_bundle={},
        state_bundle_path=Path(f"/tmp/{day_id}_state.pkl"),
    )


def test_state_summary_rows_count_unique_entities() -> None:
    rows = [
        {'day_id': 'mouse1_2024-01-01', 'expid': 'exp-a', 'animal_id': 'mouse1', 'mode': 'sleep', 'state': 'sleep', 'state_display': 'Sleep', 'state_color': '#1f77b4', 'compartment': 'soma', 'mean': 1.0},
        {'day_id': 'mouse1_2024-01-01', 'expid': 'exp-b', 'animal_id': 'mouse1', 'mode': 'sleep', 'state': 'sleep', 'state_display': 'Sleep', 'state_color': '#1f77b4', 'compartment': 'soma', 'mean': 3.0},
    ]
    for summary_rows in (shared_state_summary_rows, soma_state_summary_rows):
        summary = summary_rows(rows)
        assert len(summary) == 1
        row = summary[0]
        assert row['n_experiments'] == 2
        assert row['n_days'] == 1
        assert row['n_animals'] == 1
        assert row['n_rois'] == 2
        assert np.isclose(row['mean'], 2.0)


def test_collect_output_artifacts_uses_tracked_artifacts(tmp_path: Path) -> None:
    tracked = tmp_path / 'figures' / 'plot.png'
    tracked.parent.mkdir(parents=True)
    tracked.write_text('tracked')
    extra = tmp_path / 'nested' / 'extra.csv'
    extra.parent.mkdir(parents=True)
    extra.write_text('extra')
    manifest = tmp_path / 'summary' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{}')

    artifacts = collect_output_artifacts(tmp_path, tracked_artifacts=[tracked, manifest, tracked])
    assert artifacts == ['figures/plot.png']

    validated = collect_output_artifacts(tmp_path, tracked_artifacts=[tracked], validate=True)
    assert validated == ['figures/plot.png', 'nested/extra.csv']


def test_visual_response_cohort_settings_separates_dendrite_and_spine_cohorts() -> None:
    settings = dendrites_pipeline.visual_response_cohort_settings(
        {
            'dendrite_response_cohort': 'responsive',
            'spine_visual_response_cohort': 'nonresponsive',
        }
    )
    assert settings == {
        'dendrite_response_cohort': 'responsive',
        'spine_visual_response_cohort': 'nonresponsive',
    }


def test_stage_timings_are_recorded_and_excluded_from_analysis_results_cache_payload() -> None:
    dendrites_pipeline.reset_stage_timings()
    with dendrites_pipeline.step_scope('unit test stage'):
        pass
    timings = dendrites_pipeline.get_stage_timings()
    assert timings and timings[-1]['name'] == 'unit test stage'
    assert timings[-1]['status'] == 'completed'
    payload = dendrites_pipeline.analysis_results_cache_payload({'stage_timings': timings, 'keep': 7})
    assert 'stage_timings' not in payload
    assert payload['keep'] == 7


def test_cache_paths_are_stage_scoped() -> None:
    base = Path('/tmp/example/dendrites_cache.npz')
    assert analysis_table_cache_path(base).name == 'dendrites_cache_analysis_tables_cache.npz'
    assert analysis_results_cache_path(base).name == 'dendrites_cache_analysis_results_cache.npz'
    assert analysis_day_cache_path(base).name == 'dendrites_cache_analysis_day_cache.npz'
    assert shared_shuffle_cache_path(base).name == 'dendrites_cache_shuffle_cache.npz'
    assert family_results_cache_path(base, 'state').name.endswith('_state_results_cache.npz')
    assert family_results_cache_path(base, 'mixed_model').name.endswith('_mixed_model_results_cache.npz')
    assert family_results_cache_path(base, 'pairwise_correlation').name.endswith('_pairwise_correlation_results_cache.npz')


def test_shuffle_cache_keys_scope_roi_ids_by_day() -> None:
    from analysis.shared.cache_utils import build_shared_shuffle_cache_key

    key_a = build_shared_shuffle_cache_key(
        family='state',
        signal='activity',
        analysis_unit='day',
        animal_id='mouse1',
        day_id='mouse1_2024-01-01',
        source_id='roi-17',
        vector_length=100,
    )
    key_b = build_shared_shuffle_cache_key(
        family='state',
        signal='activity',
        analysis_unit='day',
        animal_id='mouse1',
        day_id='mouse1_2024-01-02',
        source_id='roi-17',
        vector_length=100,
    )
    assert key_a != key_b


def test_pairwise_cache_key_scopes_same_roi_ids_by_day() -> None:
    key_a = build_pairwise_correlation_cache_key(
        family='pairwise_correlation',
        comparison_name='soma_pairwise',
        analysis_unit='day',
        animal_id='mouse1',
        day_id='mouse1_2024-01-01',
        mode='sleep',
        left_compartment='soma',
        left_channel=1,
        right_compartment='soma',
        right_channel=1,
        pair_mode='within_compartment',
        selected_states=['sleep'],
        source_signature={'roi_id': 17},
    )
    key_b = build_pairwise_correlation_cache_key(
        family='pairwise_correlation',
        comparison_name='soma_pairwise',
        analysis_unit='day',
        animal_id='mouse1',
        day_id='mouse1_2024-01-02',
        mode='sleep',
        left_compartment='soma',
        left_channel=1,
        right_compartment='soma',
        right_channel=1,
        pair_mode='within_compartment',
        selected_states=['sleep'],
        source_signature={'roi_id': 17},
    )
    assert key_a != key_b


def test_pairwise_roi_ids_do_not_collide_across_days() -> None:
    ctx_a = _synthetic_context('mouse1_2024-01-01')
    ctx_b = _synthetic_context('mouse1_2024-01-02')
    masks = {'sleep': np.array([True, True, True, True])}
    members_a = [
        pairwise_member_from_trace(ctx=ctx_a, compartment='soma', channel=1, roi_index=0, roi_id=17, trace=[1.0, 2.0, 3.0, 4.0]),
        pairwise_member_from_trace(ctx=ctx_a, compartment='soma', channel=1, roi_index=1, roi_id=18, trace=[2.0, 3.0, 4.0, 5.0]),
    ]
    members_b = [
        pairwise_member_from_trace(ctx=ctx_b, compartment='soma', channel=1, roi_index=0, roi_id=17, trace=[1.0, 2.0, 3.0, 4.0]),
        pairwise_member_from_trace(ctx=ctx_b, compartment='soma', channel=1, roi_index=1, roi_id=18, trace=[2.0, 3.0, 4.0, 5.0]),
    ]
    rows_a = build_pairwise_correlation_rows(ctx_a, masks, comparison_name='soma_pairwise', left_members=members_a)
    rows_b = build_pairwise_correlation_rows(ctx_b, masks, comparison_name='soma_pairwise', left_members=members_b)
    assert rows_a[0]['left_unit_id'] != rows_b[0]['left_unit_id']
    assert rows_a[0]['pair_unit_id'] != rows_b[0]['pair_unit_id']


def test_pairwise_rows_split_by_visual_response_cohort() -> None:
    visual_response_rows = [
        {'compartment': 'soma', 'unit_id': 'soma-responsive', 'responsive': True},
        {'compartment': 'soma', 'unit_id': 'soma-nonresponsive', 'responsive': False},
        {'compartment': 'bouton', 'unit_id': 'bouton-responsive', 'responsive': True},
        {'compartment': 'bouton', 'unit_id': 'bouton-nonresponsive', 'responsive': False},
    ]
    pairwise_rows = [
        {'left_unit_id': 'soma-responsive', 'right_unit_id': 'bouton-responsive'},
        {'left_unit_id': 'soma-nonresponsive', 'right_unit_id': 'bouton-nonresponsive'},
        {'left_unit_id': 'soma-responsive', 'right_unit_id': 'bouton-nonresponsive'},
    ]
    assigned = assign_pairwise_visual_response_cohorts(pairwise_rows, visual_response_rows)
    grouped = split_rows_by_cohort(assigned)
    assert len(grouped['all']) == 3
    assert len(grouped['responsive']) == 1
    assert len(grouped['nonresponsive']) == 1
    assert {row['cohort'] for row in assigned} == {'responsive', 'nonresponsive', 'mixed'}


def test_shared_pairwise_helper_smoke_same_day() -> None:
    ctx = _synthetic_context('mouse1_2024-01-01')
    masks = {'sleep': np.array([True, True, True, True])}
    members = [
        pairwise_member_from_trace(ctx=ctx, compartment='soma', channel=1, roi_index=0, roi_id=17, trace=[1.0, 2.0, 3.0, 4.0]),
        pairwise_member_from_trace(ctx=ctx, compartment='soma', channel=1, roi_index=1, roi_id=18, trace=[2.0, 4.0, 6.0, 8.0]),
    ]
    rows = build_pairwise_correlation_rows(ctx, masks, comparison_name='soma_pairwise', left_members=members)
    summary = pairwise_correlation_summary_rows(rows)
    assert len(rows) == 1
    assert rows[0]['day_id'] == ctx.day_id
    assert rows[0]['pair_mode'] == 'within_compartment'
    assert np.isclose(rows[0]['corr'], 1.0)
    assert len(summary) == 1
    assert summary[0]['n_pairs'] == 1
    assert np.isclose(summary[0]['mean_corr'], 1.0)


def test_pairwise_family_cache_round_trip(tmp_path: Path) -> None:
    base_cache = tmp_path / 'analysis_cache.npz'
    cache_path = family_results_cache_path(base_cache, 'pairwise_correlation')
    ctx = _synthetic_context('mouse1_2024-01-01')
    masks = {'sleep': np.array([True, True, True, True])}
    members = [
        pairwise_member_from_trace(ctx=ctx, compartment='soma', channel=1, roi_index=0, roi_id=17, trace=[1.0, 2.0, 3.0, 4.0]),
        pairwise_member_from_trace(ctx=ctx, compartment='soma', channel=1, roi_index=1, roi_id=18, trace=[2.0, 4.0, 6.0, 8.0]),
    ]
    rows = build_pairwise_correlation_rows(ctx, masks, comparison_name='soma_pairwise', left_members=members)
    summary = pairwise_correlation_summary_rows(rows)
    base_meta = {
        'analysis_name': 'soma_bouton_pipeline',
        'comparison_preset_name': 'default',
        'state_modes': ['sleep'],
        'selected_states_by_mode': {'sleep': ['sleep']},
        'soma_channel': 1,
        'bouton_channel': 0,
        'pairwise_correlation_schema_version': 1,
    }
    save_family_results_cache(
        base_cache,
        'pairwise_correlation',
        {
            'correlation_rows': rows,
            'soma_pairwise_rows': rows,
            'bouton_pairwise_rows': [],
            'correlation_summary_rows': summary,
            'soma_pairwise_summary_rows': summary,
            'bouton_pairwise_summary_rows': [],
        },
        base_meta=base_meta,
    )
    loaded, status = load_family_results_cache(
        cache_path,
        expected_meta={**base_meta, 'family_result_stage': 'pairwise_correlation'},
    )
    assert status == 'ok'
    assert loaded is not None
    assert loaded['analysis_results']['correlation_rows'] == rows


def test_source_cache_signature_supports_list_and_mapping_layouts():
    from analysis.shared.cache_utils import source_cache_signature

    mapping = {"experiments": {"e1": {"source_signature": "s1"}}}
    listed = {"experiments": [{"exp_id": "e1", "source_signature": "s1"}]}
    assert source_cache_signature(mapping) == source_cache_signature(listed)


def test_soma_pipeline_reuses_pairwise_family_cache(tmp_path: Path, monkeypatch) -> None:
    ctx = _synthetic_context('mouse1_2024-01-01')
    sleep_mask = {'sleep': np.array([True, True, True, True])}
    soma_a = pairwise_member_from_trace(ctx=ctx, compartment='soma', channel=1, roi_index=0, roi_id=17, trace=[1.0, 2.0, 3.0, 4.0])
    soma_b = pairwise_member_from_trace(ctx=ctx, compartment='soma', channel=1, roi_index=1, roi_id=18, trace=[4.0, 3.0, 2.0, 1.0])
    bouton_a = pairwise_member_from_trace(ctx=ctx, compartment='bouton', channel=0, roi_index=0, roi_id=27, trace=[1.0, 1.0, 2.0, 2.0])
    bouton_b = pairwise_member_from_trace(ctx=ctx, compartment='bouton', channel=0, roi_index=1, roi_id=28, trace=[2.0, 3.0, 4.0, 5.0])
    cached_rows = {
        'correlation_rows': build_pairwise_correlation_rows(ctx, sleep_mask, comparison_name='bouton_soma', left_members=[soma_a], right_members=[bouton_a]),
        'soma_pairwise_rows': build_pairwise_correlation_rows(ctx, sleep_mask, comparison_name='soma_pairwise', left_members=[soma_a, soma_b]),
        'bouton_pairwise_rows': build_pairwise_correlation_rows(ctx, sleep_mask, comparison_name='bouton_pairwise', left_members=[bouton_a, bouton_b]),
    }

    result_root = tmp_path / 'results'
    cache_root = tmp_path / 'cache'
    pairwise_cache_calls = []

    def fake_load_analysis_results_cache(*args, **kwargs):
        return None, 'missing'

    def fake_load_family_results_cache(path, *, expected_meta=None, rebuild=False):
        pairwise_cache_calls.append((Path(path), dict(expected_meta or {}), bool(rebuild)))
        return {'analysis_results': dict(cached_rows)}, 'ok'

    def fake_build_experiment_context(*args, **kwargs):
        expid = kwargs.get('expid') if 'expid' in kwargs else args[0]
        mode = kwargs.get('mode') if 'mode' in kwargs else args[1]
        soma_channel = kwargs.get('soma_channel') if 'soma_channel' in kwargs else args[2]
        bouton_channel = kwargs.get('bouton_channel') if 'bouton_channel' in kwargs else args[3]
        return SimpleNamespace(
            expid=expid,
            mode=mode,
            animal_id='mouse1',
            date='2024-01-01',
            day_id='mouse1_2024-01-01',
            soma_channel=soma_channel,
            bouton_channel=bouton_channel,
            soma=ctx.soma,
            bouton=ctx.bouton,
            state_bundle={
                "state_10hz_t": np.array([0.0, 1.0, 2.0, 3.0]),
                "state_10hz": np.array([2, 2, 2, 2]),
            },
        )

    monkeypatch.setattr(soma_pipeline, 'load_analysis_results_cache', fake_load_analysis_results_cache)
    monkeypatch.setattr(soma_pipeline, 'load_family_results_cache', fake_load_family_results_cache)
    monkeypatch.setattr(soma_pipeline, 'build_experiment_context', fake_build_experiment_context)
    monkeypatch.setattr(soma_pipeline, 'activity_rows_for_context', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'experiment_summary_row', lambda ctx: {'expid': ctx.expid, 'mode': ctx.mode, 'day_id': ctx.day_id})
    monkeypatch.setattr(soma_pipeline, 'bouton_soma_correlation_rows', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('pairwise should come from cache')))
    monkeypatch.setattr(soma_pipeline, 'soma_pairwise_correlation_rows', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('pairwise should come from cache')))
    monkeypatch.setattr(soma_pipeline, 'bouton_pairwise_correlation_rows', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('pairwise should come from cache')))
    monkeypatch.setattr(soma_pipeline, 'lag_scan_rows', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'lag_summary_rows', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'state_summary_rows', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'state_comparison_rows', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'run_mixed_model_family', lambda *args, **kwargs: {})
    monkeypatch.setattr(soma_pipeline, 'run_visual_response_family', lambda *args, **kwargs: {'available': False, 'rows': []})
    monkeypatch.setattr(soma_pipeline, 'shared_visual_response_day_rows', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'plot_state_activity', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'plot_state_correlation', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'plot_lag_heatmap', lambda *args, **kwargs: [])
    monkeypatch.setattr(soma_pipeline, 'resolve_analysis_state_selections', lambda *args, **kwargs: ['sleep'])

    config = {
        'analysis_name': 'soma_bouton_pipeline',
        'result_root': str(result_root),
        'cache_root': str(cache_root),
        'movie_expids': [],
        'sleep_expids': ['mouse1_sleep_2024-01-01'],
        'soma_channel': 1,
        'bouton_channel': 0,
        'rebuild': False,
        'plots_only': False,
        'poster_ready_only': False,
        'comparison_preset_name': 'default',
        'state_mode': 'sleep',
        'visual_response_cohort': 'all',
    }

    manifest = soma_pipeline.run_pipeline(config)
    assert pairwise_cache_calls
    assert pairwise_cache_calls[0][1]['family_result_stage'] == 'pairwise_correlation'
    assert manifest['counts']['correlation_rows'] == len(cached_rows['correlation_rows'])
    assert manifest['counts']['soma_pairwise_correlation_rows'] == len(cached_rows['soma_pairwise_rows'])
    assert manifest['counts']['bouton_pairwise_correlation_rows'] == len(cached_rows['bouton_pairwise_rows'])


def test_day_grouping_uses_animal_and_date() -> None:
    assert make_day_id('Mouse A', '2024-01-05') == 'Mouse_A_2024-01-05'
    grouped = grouped_experiments_by_day(['2024-01-05_mouseA', '2024-01-05_mouseB', '2024-01-06_mouseA'])
    assert len(grouped) == 3
    assert grouped['mouseA_2024-01-05'] == ['2024-01-05_mouseA']
    assert grouped['mouseB_2024-01-05'] == ['2024-01-05_mouseB']
    assert grouped['mouseA_2024-01-06'] == ['2024-01-06_mouseA']


def test_repo_relative_paths_anchor_to_repo_root() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    relative = 'results/soma_bouton_pipeline/cache/source_cache.npz'
    absolute = Path('/tmp/example/source_cache.npz')

    assert resolve_repo_path(relative, repo_root) == repo_root / relative
    assert resolve_repo_path(absolute, repo_root) == absolute


def test_analysis_family_registry_is_shared_across_pipeline_packages() -> None:
    expected = ['state', 'mixed_model']
    assert shared_normalize(expected, allowed_families=['state', 'mixed_model']) == expected
    assert main_normalize(expected) == expected
    assert soma_normalize(expected) == expected


def test_shared_comparison_preset_plan_includes_required_presets() -> None:
    presets = [
        ('movies_state_comparisons', {'movie': True}),
        ('blank_state_comparisons', {'blank': True}),
        ('all_states', {'all': True}),
        ('unused_preset', {'unused': True}),
    ]
    normal_plan = build_comparison_preset_batch_plan(
        presets,
        selected_names=['movies_state_comparisons'],
        poster_ready_only=False,
        poster_required_names=POSTER_REQUIRED_COMPARISON_PRESETS,
    )
    assert [name for name, _ in normal_plan.presets] == ['movies_state_comparisons']
    assert normal_plan.reference_preset_name == 'movies_state_comparisons'

    poster_plan = build_comparison_preset_batch_plan(
        presets,
        selected_names=['movies_state_comparisons'],
        poster_ready_only=True,
        poster_required_names=POSTER_REQUIRED_COMPARISON_PRESETS,
    )
    # Explicit poster selection narrows the run; canonical defaults are used
    # only when no --comparison-presets selection is supplied.
    assert [name for name, _ in poster_plan.presets] == ['movies_state_comparisons']
    assert poster_plan.reference_preset_name == 'movies_state_comparisons'



def test_poster_defaults_select_canonical_presets_when_unspecified() -> None:
    presets = [
        ('quiet_blank_movies_sleep_states', {}),
        ('nrem_substates_vs_sleep', {}),
        ('all_states', {}),
    ]
    plan = build_comparison_preset_batch_plan(
        presets, poster_ready_only=True, poster_required_names=POSTER_REQUIRED_COMPARISON_PRESETS
    )
    assert [name for name, _ in plan.presets] == [
        'quiet_blank_movies_sleep_states', 'nrem_substates_vs_sleep'
    ]
    assert plan.reference_preset_name == 'quiet_blank_movies_sleep_states'


def test_shared_comparison_preset_csv_loader_reads_sibling_results(tmp_path: Path) -> None:
    batch_root = tmp_path / 'results'
    csv_dir = batch_root / 'analysis' / 'blank_state_comparisons' / 'csv'
    csv_dir.mkdir(parents=True)
    csv_path = csv_dir / 'state_activity_by_experiment.csv'
    csv_path.write_text('expid,state,mean\nexp1,sleep,1.5\n')

    rows = load_comparison_preset_csv_rows(batch_root, 'blank_state_comparisons', 'state_activity_by_experiment.csv')
    assert rows == [{'expid': 'exp1', 'state': 'sleep', 'mean': '1.5'}]



def test_state_correlation_plot_helper_supports_custom_labels(tmp_path: Path) -> None:
    rows = [
        {'state': 'sleep', 'state_display': 'Sleep', 'mean_corr': 0.5, 'day_id': 'mouse1_2024-01-01'},
        {'state': 'sleep', 'state_display': 'Sleep', 'mean_corr': 0.25, 'day_id': 'mouse1_2024-01-02'},
    ]
    outputs = plot_state_correlation(
        rows,
        tmp_path,
        cohort_label='soma_pairwise',
        title='Soma-soma correlation',
        output_stem='soma_pairwise_state_summary_boxplots_correlation',
    )
    assert outputs
    assert {path.name for path in outputs} == {
        'soma_pairwise_state_summary_boxplots_correlation.png',
        'soma_pairwise_state_summary_boxplots_correlation.svg',
    }


def test_soma_branch_state_plots_require_split_rows_when_requested() -> None:
    split_rows = [
        {"state": "quiet_awake", "mean": 1.0, "split_group": "more_active"},
        {"state": "quiet_awake", "mean": 2.0, "split_group": "less_active"},
    ]
    selected = soma_pipeline._state_plot_rows_for_branch(
        {"subject_state_rows": split_rows},
        [{"state": "quiet_awake", "mean": 9.0}],
        "all",
    )
    assert selected == split_rows
    fallback = soma_pipeline._state_plot_rows_for_branch(
        {"subject_state_rows": split_rows},
        [{"state": "quiet_awake", "mean": 9.0}],
        "responsive",
    )
    assert fallback == [{"state": "quiet_awake", "mean": 9.0}]
    import pytest
    with pytest.raises(ValueError, match="at least 2 split groups"):
        soma_pipeline._state_plot_rows_for_branch(
            {"branch_name": "activity_split", "basis_name": "nrem", "subject_state_rows": []},
            [{"state": "nrem", "mean": 9.0}],
            "all",
            require_split=True,
        )


def test_grouped_state_boxplots_preserve_state_colors_and_split_hatches(tmp_path, monkeypatch) -> None:
    captured = []
    import matplotlib.axes

    original = matplotlib.axes.Axes.boxplot

    def capture(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        captured.extend(result["boxes"])
        return result

    monkeypatch.setattr(matplotlib.axes.Axes, "boxplot", capture)
    rows = [
        {"state": "quiet_awake", "state_display": "Quiet Awake", "state_color": "#f58518", "split_group": "more_active", "split_group_display": "More active", "split_group_rank": 1, "mean": 1.0},
        {"state": "quiet_awake", "state_display": "Quiet Awake", "state_color": "#f58518", "split_group": "less_active", "split_group_display": "Less active", "split_group_rank": 2, "mean": 2.0},
    ]
    paths = plot_grouped_boxplot_series(
        rows,
        tmp_path,
        state_col="state",
        value_col="mean",
        state_order=["quiet_awake"],
        state_label_col="state_display",
        state_color_col="state_color",
        group_col="split_group",
        group_label_col="split_group_display",
        group_rank_col="split_group_rank",
        stem="state",
        title="State",
        ylabel="Activity",
        xlabel="State",
    )
    assert paths
    assert {patch.get_hatch() for patch in captured} == {"///", "\\"}
    edge_colors = np.asarray([patch.get_edgecolor()[:3] for patch in captured])
    assert np.allclose(
        edge_colors,
        np.asarray([[0.9607843137254902, 0.521568627451, 0.09411764705882353]]),
    )


def test_two_subset_spacing_matches_neighboring_state_spacing(tmp_path, monkeypatch) -> None:
    import matplotlib.axes
    import numpy as np

    captured = {}
    original = matplotlib.axes.Axes.boxplot

    def capture(self, *args, **kwargs):
        captured["positions"] = np.asarray(kwargs["positions"], dtype=float)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "boxplot", capture)
    rows = []
    for state, color in (("quiet_awake", "#f58518"), ("nrem", "#54a24b")):
        for rank, group in ((1, "more_active"), (2, "less_active")):
            rows.append({
                "state": state,
                "state_display": state.replace("_", " ").title(),
                "state_color": color,
                "split_group": group,
                "split_group_display": group.replace("_", " ").title(),
                "split_group_rank": rank,
                "mean": float(1.0 + rank),
            })

    paths = plot_grouped_boxplot_series(
        rows,
        tmp_path,
        state_col="state",
        value_col="mean",
        state_order=["quiet_awake", "nrem"],
        state_label_col="state_display",
        state_color_col="state_color",
        group_col="split_group",
        group_label_col="split_group_display",
        group_rank_col="split_group_rank",
        stem="two_subset_spacing",
        title="Two subsets",
        ylabel="Metric",
    )
    assert paths
    positions = captured["positions"]
    within_state_gap = positions[1] - positions[0]
    neighboring_state_gap = positions[2] - positions[1]
    assert np.isclose(within_state_gap, 0.65)
    assert np.isclose(neighboring_state_gap, 1.00)


def test_canonical_secondary_grouped_boxplots_reserve_subset_slots(tmp_path, monkeypatch) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.axes

    captured = {}
    original = matplotlib.axes.Axes.boxplot

    def capture(self, *args, **kwargs):
        captured["positions"] = list(kwargs.get("positions", []))
        result = original(self, *args, **kwargs)
        captured["boxes"] = list(result["boxes"])
        captured["axes"] = self
        return result

    monkeypatch.setattr(matplotlib.axes.Axes, "boxplot", capture)
    rows = []
    groups = [
        "low_activity_low_frequency",
        "high_activity_high_frequency",
    ]
    for state, state_color in (("quiet_awake", "#f58518"), ("nrem", "#54a24b")):
        for group_index, group in enumerate(groups):
            for compartment, face in (("basal", "#d97706"), ("apical", "#fbbf24")):
                if state == "nrem" and group != "high_activity_high_frequency":
                    continue
                rows.append({
                    "state": state,
                    "state_display": state.replace("_", " ").title(),
                    "state_color": state_color,
                    "group": group,
                    "group_display": group,
                    "compartment": compartment,
                    "values": [group_index + 1.0, group_index + 2.0, group_index + 3.0],
                    "face": face,
                    "edge": state_color,
                    "hatch": "///" if group_index else "...",
                })

    figure = plot_grouped_boxplot_series(
        rows,
        tmp_path,
        state_col="state",
        value_col="values",
        state_order=["quiet_awake", "nrem"],
        state_label_col="state_display",
        state_color_col="state_color",
        group_col="group",
        group_label_col="group_display",
        secondary_col="compartment",
        values_col="values",
        face_color_col="face",
        edge_color_col="edge",
        hatch_col="hatch",
        stem="canonical",
        title="Canonical",
        ylabel="Metric",
        return_figure=True,
    )
    assert figure is not None
    assert len(captured["positions"]) == 6
    assert len({round(position, 3) for position in captured["positions"]}) == 6
    assert abs(captured["positions"][0] - captured["positions"][1]) < abs(captured["positions"][1] - captured["positions"][2])
    assert [tick.get_text() for tick in captured["axes"].get_xticklabels()][:4] == ["LA/LF", "LA/HF", "HA/LF", "HA/HF"]
    assert {patch.get_hatch() for patch in captured["boxes"]} == {"...", "///"}
    assert captured["boxes"][0].get_facecolor() != captured["boxes"][1].get_facecolor()
    plt.close(figure)


def test_result_layout_auditor_flags_only_comparison_level_figures(tmp_path: Path) -> None:
    from analysis.audit_result_layout import find_illegal_figure_dirs

    comparison = tmp_path / "comparison"
    (comparison / "pooled" / "all" / "figures").mkdir(parents=True)
    (comparison / "figures").mkdir()
    direct = tmp_path / "direct"
    (direct / "figures").mkdir(parents=True)

    assert find_illegal_figure_dirs(tmp_path) == [comparison / "figures", comparison / "pooled" / "all" / "figures"]


def test_split_state_metrics_emit_multi_panel_group_figures(tmp_path: Path) -> None:
    rows = []
    for state_index, state in enumerate(("quiet_awake", "nrem")):
        for group_index, group in enumerate(("higher_frequency", "lower_frequency")):
            rows.append({
                "state": state,
                "state_display": state.replace("_", " ").title(),
                "split_group": group,
                "split_group_display": group.replace("_", " ").title(),
                "split_group_rank": group_index + 1,
                "mean": float(state_index + group_index + 1),
                "event_frequency_per_min": float(state_index + group_index + 2),
                "global_soma_id": f"roi-{state_index}-{group_index}",
            })
    activity_outputs = plot_state_activity(rows, tmp_path, state_order=["quiet_awake", "nrem"])
    frequency_outputs = plot_state_event_frequency(rows, tmp_path, state_order=["quiet_awake", "nrem"])
    correlation_rows = [dict(row, mean_corr=row["mean"] / 10.0) for row in rows]
    correlation_outputs = plot_state_correlation(
        correlation_rows,
        tmp_path,
        state_order=["quiet_awake", "nrem"],
        output_stem="state_correlation",
    )

    expected = {
        "state_summary_boxplots_mean_multi_panel_split_groups.png",
        "state_summary_boxplots_mean_multi_panel_split_groups.svg",
    }
    assert expected.issubset({path.name for path in activity_outputs})
    assert {
        "state_summary_boxplots_event_frequency_multi_panel_split_groups.png",
        "state_summary_boxplots_event_frequency_multi_panel_split_groups.svg",
    }.issubset({path.name for path in frequency_outputs})
    assert {
        "state_correlation_multi_panel_split_groups.png",
        "state_correlation_multi_panel_split_groups.svg",
    }.issubset({path.name for path in correlation_outputs})


def test_shared_pipeline_logging_supports_pipeline_specific_tasks_and_metadata(capsys) -> None:
    reset_stage_timings(pipeline="soma_bouton_pipeline", preset="coincidence")
    with step_scope(
        "event metrics",
        task="coincidence",
        metadata={"compartment": "soma", "analysis_family": "coincidence"},
    ):
        with step_scope("ROI split", task="roi_split", index=1, total=2):
            step_progress(1, 2, label="subject-1")

    stages = get_stage_timings()
    assert len(stages) == 2
    assert stages[0]["pipeline"] == "soma_bouton_pipeline"
    assert stages[0]["comparison_preset_name"] == "coincidence"
    assert stages[0]["task"] == "roi_split"
    assert "metadata" not in stages[0]
    assert stages[1]["task"] == "coincidence"
    assert stages[1]["metadata"] == {"compartment": "soma", "analysis_family": "coincidence"}
    output = capsys.readouterr().err
    assert "soma_bouton_pipeline/coincidence" in output
    assert "PROGRESS 1/2 subject-1" in output


def test_shared_pipeline_logging_captures_failure_and_resets() -> None:
    reset_stage_timings(pipeline="dendrites_pipeline", preset="default")
    try:
        with step_scope("mixed model", task="mixed_model"):
            raise RuntimeError("synthetic failure")
    except RuntimeError:
        pass
    failed = get_stage_timings()
    assert failed[-1]["status"] == "failed"
    assert failed[-1]["error"] == "synthetic failure"

    reset_stage_timings(pipeline="dendrites_pipeline", preset="poster")
    assert get_stage_timings() == []
    with step_scope("poster outputs", task="poster"):
        pass
    stage = get_stage_timings()[0]
    assert stage["comparison_preset_name"] == "poster"
    assert stage["status"] == "completed"



def test_explicit_comparison_preset_selection_is_strict() -> None:
    presets = [
        ("movies_state_comparisons", {"states": ["movie"]}),
        ("blank_state_comparisons", {"states": ["blank"]}),
        ("all_states", {"states": ["all"]}),
        ("custom", {"states": ["custom"]}),
    ]
    explicit = build_comparison_preset_batch_plan(
        presets,
        selected_names=["movies_state_comparisons"],
    )
    assert [name for name, _ in explicit.presets] == ["movies_state_comparisons"]
    default = build_comparison_preset_batch_plan(presets)
    assert {name for name, _ in default.presets} >= {
        "movies_state_comparisons", "blank_state_comparisons", "all_states"
    }


def test_empty_state_comparisons_return_insufficient_data_without_warning() -> None:
    import warnings
    from analysis.shared.analysis_families.common_helpers import independent_comparison, paired_comparison

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paired = paired_comparison({"a": {"subject": []}, "b": {"subject": []}}, "a", "b", "metric", 0)
        independent = independent_comparison({"a": {"subject": []}, "b": {}}, "a", "b", "metric", 0)
    assert not [warning for warning in caught if issubclass(warning.category, RuntimeWarning)]
    assert paired["n_subjects"] == 0
    assert independent["n_subjects"] == 0
    assert np.isnan(paired["effect_size"])
    assert np.isnan(independent["effect_size"])


def test_stage_group_summary_identifies_expensive_analysis_families() -> None:
    from analysis.shared.runtime_diagnostics import summarize_stage_groups

    groups = summarize_stage_groups([
        {"name": "correlations", "task": "analysis", "elapsed_s": 4.0, "status": "completed"},
        {"name": "matrix similarity", "task": "analysis", "elapsed_s": 3.0, "status": "completed"},
        {"name": "mixed model fit", "task": "mixed_model", "elapsed_s": 2.0, "status": "completed"},
        {"name": "poster figure generation", "task": "plot", "elapsed_s": 1.0, "status": "completed"},
    ])
    assert groups["correlations"]["elapsed_s"] == 4.0
    assert groups["matrix_similarity"]["elapsed_s"] == 3.0
    assert groups["mixed_models"]["elapsed_s"] == 2.0
    assert groups["plot_preparation"]["elapsed_s"] == 1.0


def test_soma_shuffle_dataset_is_only_required_for_full_trace():
    assert not soma_pipeline._requires_full_trace_shuffle_dataset(
        {"pairwise_correlation_null_model": "mask_aware"},
        [("states", {})],
    )
    assert soma_pipeline._requires_full_trace_shuffle_dataset(
        {"pairwise_correlation_null_model": "mask_aware"},
        [("states", {"pairwise_correlation_null_model": "full_trace"})],
    )
    assert soma_pipeline._requires_full_trace_shuffle_dataset(
        {"pairwise_correlation_null_model": "full_trace"},
        [("states", {})],
    )


def test_run_timer_records_wall_time_and_persists_manifest_and_report(tmp_path: Path) -> None:
    import json
    from analysis.shared.run_timing import RunTimer, attach_timing_to_outputs

    root = tmp_path / "run"
    (root / "summary").mkdir(parents=True)
    manifest_path = root / "summary" / "manifest.json"
    manifest_path.write_text(json.dumps({"output_root": str(root)}))
    timer = RunTimer("test_pipeline", config_path="config.json", output_root=str(root), preset_names=["all_states"])
    payload = timer.finish(exit_status="completed")
    attach_timing_to_outputs(root, payload)

    stored = json.loads((root / "run_timing.json").read_text())
    manifest = json.loads(manifest_path.read_text())
    timing = json.loads((root / "timing_report.json").read_text())
    assert stored["exit_status"] == "completed"
    assert stored["wall_time_s"] >= 0
    assert stored["preset_names"] == ["all_states"]
    assert manifest["run_timing"]["run_started_at"] == stored["run_started_at"]
    assert timing["wall_time_s"] == stored["wall_time_s"]


def test_run_timer_records_failure_metadata() -> None:
    from analysis.shared.run_timing import RunTimer

    payload = RunTimer("test_pipeline").finish(exit_status="failed", error=RuntimeError("boom"))
    assert payload["exit_status"] == "failed"
    assert payload["error_type"] == "RuntimeError"
    assert payload["error_message"] == "boom"
