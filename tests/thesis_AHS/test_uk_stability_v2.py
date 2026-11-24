"""Bounded pilot definitions and reporting, without extra geological fits."""

from copy import deepcopy
import numpy as np
import pytest

from validation import validate_uk_stability_v2 as pilot
from thesis_AHS.storage import read_json

HISTORICAL_CONDITION_RTOL = 2e-3

@pytest.fixture(scope='module')
def flags():
    return read_json(pilot.BASE/'conditioning/flagged_states.json')


def test_saved_lattice_lookup_not_arbitrary_intermediate():
    levels, lower = pilot.lower_lattice([0, .2, .4, .6, .8, 1, .6000000000000001], 1.)
    assert lower == .8 and len(levels) == 6


@pytest.mark.parametrize('values,upper', [([0,.5,1],1),([0,.2,.4,.6,.8,1],.9)])
def test_invalid_lattice_is_rejected(values,upper):
    with pytest.raises(ValueError): pilot.lower_lattice(values,upper)


@pytest.mark.parametrize('state',range(5))
def test_variants_change_only_requested_parameters(flags,state):
    flag = deepcopy(flags[state]); before = deepcopy(flag)
    lower = 14.764480384449558
    variants = pilot.variant_settings(flag,lower)
    assert tuple(variants) == pilot.VARIANTS and len(variants)*2 == 12
    assert variants['original'] == flag['interpolation'] and flag == before
    for name,setting in variants.items():
        changed = {k for k,v in setting.items() if v != flag['interpolation'][k]}
        allowed = {'nugget','nugget_fraction'} if name.startswith('nugget') else set()
        if name == 'range_lower': allowed = {'range','range_spacing_ratio'}
        if name == 'combined_005': allowed = {'range','range_spacing_ratio','nugget','nugget_fraction'}
        assert changed == allowed
        assert setting['sill'] == 1 and setting['nugget'] == setting['nugget_fraction']
    assert variants['range_lower']['range'] == lower*(flag['interpolation']['range']/flag['interpolation']['range_spacing_ratio'])


@pytest.mark.parametrize('state',range(5))
def test_exact_flagged_data_reconstructed_and_condition_reproduced(flags,state):
    flag = flags[state]
    _,geometry,design,obs = pilot.load_state(flag)
    assert obs.counts['n_locations'] == flag['shared_data_factors']['n_locations']
    assert geometry.physical_values['fold_phase_fraction'] == flag['realization']['fold_phase_fraction']
    original = pilot.matrix_diagnostics(pilot.probe_matrix(obs,flag['interpolation']))
    assert original['matrix_size'] == int(flag['matrix_size'])
    assert original['numerical_rank'] == int(flag['numerical_rank'])
    np.testing.assert_allclose(
        original['condition_number'],
        float(flag['condition_number']),
        atol=0,
        rtol=HISTORICAL_CONDITION_RTOL,
    )
    setting = pilot.variant_settings(flag,14.764480384449558)['nugget_005']
    regularized = pilot.matrix_diagnostics(pilot.probe_matrix(obs,setting))
    assert regularized['full_rank']
    assert regularized['condition_number'] < original['condition_number']


def test_rank_definition_and_nonfinite_reporting():
    assert pilot.matrix_diagnostics(np.eye(4))['numerical_rank'] == 4
    assert pilot.matrix_diagnostics(np.diag([1.,0.]))['condition_number'] is None
    assert not pilot.matrix_diagnostics(np.full((2,2),np.nan))['matrix_finite']


def test_repeatability_checks_entire_scalar_field_not_only_metrics():
    record = dict(metrics_finite=True,metrics={'mean_rmse':2.,'mean_mae':1.})
    field = np.arange(12.).reshape(2,2,3)
    exact = pilot.compare_repeats(record,record,field,field.copy())
    assert exact['metrics_repeatable'] and exact['scalar_repeatable']
    assert exact['scalar_max_abs_difference'] == exact['metrics_max_abs_difference'] == 0
    changed = field.copy(); changed[0,0,0] += 1e-4
    assert not pilot.compare_repeats(record,record,field,changed)['scalar_repeatable']


def test_failed_metrics_never_treated_as_repeatable():
    failed = dict(metrics_finite=False, metrics=None)
    result = pilot.compare_repeats(failed,failed)
    assert not result['metrics_repeatable'] and not result['scalar_repeatable']
    assert result['metrics_max_abs_difference'] is None


def test_solver_failure_record_and_resume_without_another_call(flags,tmp_path,monkeypatch):
    monkeypatch.setattr(pilot,'OUTPUT',tmp_path)
    calls = []
    def fail(*args,**kwargs):
        calls.append(1)
        raise np.linalg.LinAlgError('synthetic solver failure')
    monkeypatch.setattr(pilot,'run_interpolation_v2',fail)
    plan = dict(states=flags,grid_extent=[0,1000,0,1000,0,1000],grid_resolution=[50]*3,
                interface_tolerance=10,extraction_mode='linear_crossing_v2',no_crossing_policy='fail')
    state = pilot.load_state(flags[0]); setting = flags[0]['interpolation']
    first = pilot.execute_fit(1,'original',1,setting,state,plan)
    second = pilot.execute_fit(1,'original',1,setting,state,plan)
    assert first == second and len(calls) == 1
    assert not first['solver_success'] and not first['evaluation_success']
    assert first['error']['type'] == 'LinAlgError'
    assert first['observations_unchanged']
