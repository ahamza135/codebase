"""Reporting/selection changes only: no fitted or generated geological fields."""
from copy import deepcopy
import numpy as np
import pytest
from thesis_AHS.response_reporting import (PRIMARY_ABSOLUTE, PRIMARY_PAIRED, PRIMARY_RESPONSES,
    reporting_policy, summarize_response_rows, analyze_primary_responses)
from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.storage import read_json


def row(coverage=0., lithology=20., complete=0, reference_failed=False):
    responses=dict(zip(PRIMARY_RESPONSES,(coverage,lithology,None if reference_failed else 0.,None if reference_failed else 0.)))
    responses.update(strict_reconstruction_indicator=complete,crossing_completeness_mean_fraction=.8,
                     mean_rmse=1. if complete else None, mean_mae=.5 if complete else None)
    reasons={n:None for n in responses}
    if not complete: reasons.update(mean_rmse='incomplete_geological_extraction',mean_mae='incomplete_geological_extraction')
    if reference_failed:
        reasons.update({n:'reference_solver_error' for n in PRIMARY_PAIRED})
    return {'field_status':'finite_valid_field','responses':responses,'response_reasons':reasons}


def test_configuration_has_primary_selection_without_definition_changes():
    config=read_json('configs/native_response_v1_proposed.json')
    assert config==proposed_specification()
    assert config['response_reporting']==reporting_policy()
    assert PRIMARY_ABSOLUTE==('within_tolerance_mean_percent','finite_field_lithology_match_percent')
    assert PRIMARY_PAIRED==('difference_within_tolerance_mean_percent','difference_finite_field_lithology_match_percent')
    assert 'mean_rmse' not in PRIMARY_RESPONSES


def test_incomplete_finite_zero_coverage_is_defined_and_strict_is_descriptive():
    r=row(); before=deepcopy(r); report=summarize_response_rows([r])
    assert r==before and report['rows_removed']==0 and not report['ranking_performed']
    assert report['outcomes']['finite_incomplete']==1
    assert report['responses'][PRIMARY_ABSOLUTE[0]]['mean']==0.
    assert report['responses'][PRIMARY_ABSOLUTE[0]]['all_declared_rows_defined']
    strict=report['responses']['mean_rmse']
    assert strict['role']=='strict_descriptive' and strict['defined_rows']==0
    assert strict['missing_reason_counts']=={'incomplete_geological_extraction':1}


def test_reference_failure_preserves_absolute_with_response_specific_denominators():
    report=summarize_response_rows([row(25.,70.,reference_failed=True),row(50.,80.,complete=1)])
    assert report['responses'][PRIMARY_ABSOLUTE[0]]['defined_rows']==2
    for n in PRIMARY_PAIRED:
        assert report['responses'][n]['defined_rows']==1
        assert report['responses'][n]['missing_reason_counts']=={'reference_solver_error':1}
    assert report['responses']['mean_rmse']['defined_rows']==1


@pytest.mark.parametrize('status',['solver_error','execution_error','nonfinite_output','missing_data','corrupt_output'])
def test_nongeological_failure_never_becomes_zero_coverage(status):
    r=row();r['field_status']=status
    report=summarize_response_rows([row(),r])
    for name in PRIMARY_RESPONSES:
        assert report['responses'][name]['defined_rows']==1
        assert report['responses'][name]['missing_reason_counts']=={status:1}
    assert report['outcomes']['nongeological_or_missing']==1


def test_zero_pair_is_kept_with_poor_absolute_quality_and_missing_rows():
    report=summarize_response_rows([row(0.,10.),{'field_status':'missing_data','responses':{},'response_reasons':{}}])
    assert report['responses'][PRIMARY_PAIRED[0]]['mean']==0.
    assert report['responses'][PRIMARY_ABSOLUTE[0]]['mean']==0.
    assert report['declared_rows']==2 and not report['responses'][PRIMARY_PAIRED[0]]['all_declared_rows_defined']


def test_primary_analysis_keeps_full_design_eligibility_no_strict_subset_ranking():
    from thesis_AHS.response_analysis import experiment_binding
    from thesis_AHS.response_contract import content_hash
    x=np.array([[0,0],[.6,0],[.6,.6],[1,1],[.4,1],[.4,.4]])
    p={'num_vars':2,'names':['x','y'],'bounds':[[0.,1.],[0.,1.]]}
    binding=experiment_binding(p,x,experiment_id='selection',method='rbf',condition_id='tps',variogram=None,replicate_id=0,source_manifest_sha256='a'*64)
    rows=[]
    for i,coords in enumerate(x):
        r=row(100*coords[0],60.,reference_failed=(i==0))
        r.update(run_id=i+1,experiment_binding_sha256=content_hash(binding),design_values=list(coords))
        rows.append(r)
    settings={'levels':6,'optimal_trajectories':2,'analysis':{'seed':123,'num_resamples':1000,'conf_level':.95,'scaled':False}}
    result=analyze_primary_responses(p,x,rows,binding,settings=settings)
    assert [r['response'] for r in result['eligibility']]==list(PRIMARY_RESPONSES)
    assert [r['eligible'] for r in result['eligibility']]==[True,True,False,False]
    assert all(r['rows_removed']==0 for r in result['eligibility'])
    assert len(result['rows'])==6
    assert set(r['response'] for r in result['rankings'])==set(PRIMARY_ABSOLUTE)
