"""Focused provisional contract tests. Synthetic fields only; zero backend fits."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from thesis_AHS import response_contract as contract
from thesis_AHS.response_contract import VERSION, classify_field, content_hash, definitions, validate_result
from thesis_AHS.response_pairing import (
    NAMESPACE, paired_responses, cache_record, check_cache, publish_reference, read_reference,
    reference_key, cache_path, failure_inventory, reference_binding,
)
from thesis_AHS.interface_extraction import extract_interface, UnbracketedInterface


def field_result(complete=True, *, lower=10., upper=20.):
    z=np.arange(0.,41.,10.); axes=(np.arange(2.),np.arange(3.),z)
    f=np.broadcast_to(z/10.,(2,3,5)).copy() if complete else np.zeros((2,3,5))
    t=(np.full((2,3),lower),np.full((2,3),upper))
    return classify_field(f,axes,t,version=VERSION)


def binding(**updates):
    return {"namespace":NAMESPACE,"response_version":VERSION,"test_only":"synthetic",**updates}


def test_complete_strict_bundle_and_asymmetric_axes():
    r,e=field_result()
    assert r['shape']==[2,3,5] and r['responses']['mean_rmse']==0
    assert r['responses']['within_tolerance_mean_percent']==100
    assert r['strict_metrics']['lithology_match_percent']==100
    assert r['horizons']['lower']['required_columns']==6
    assert np.isfinite(e['selected_lower']).all()
    assert e['missing_column_scalar_profiles'].shape==(0,5)
    validate_result(json.loads(json.dumps(r,allow_nan=False)))


@pytest.mark.parametrize('which',['lower','upper'])
def test_missing_one_column_retains_denominators_and_null_whole_bundle(which):
    z=np.arange(5.)*10; f=np.broadcast_to(z/10.,(2,3,5)).copy()
    f[1,2]=[1.1,1.3,1.6,2.,2.2] if which=='lower' else [0,.5,1.,1.4,1.8]
    r,e=classify_field(f,(np.arange(2.),np.arange(3.),z),(np.full((2,3),10.),np.full((2,3),20.)),version=VERSION)
    assert r['responses']['strict_reconstruction_indicator']==0
    assert r['horizons'][which]['missing_crossing_count']==1
    assert r['responses']['crossing_completeness_'+which+'_fraction']==5/6
    assert np.isnan(e['selected_'+which][1,2])
    np.testing.assert_array_equal(e['missing_profile_xy_indices'],[[1,2]])
    np.testing.assert_array_equal(e['missing_column_scalar_profiles'],f[1,2][None,:])
    assert all(r['responses'][k] is None for k in contract.STRICT)
    assert r['strict_metrics_reason']=='incomplete_geological_extraction'
    assert r['responses']['finite_field_lithology_match_percent'] is not None
    validate_result(r)


def test_all_missing_is_geological_zero_and_not_missing_data():
    r,e=field_result(False)
    assert all(r['responses'][k]==0 for k in contract.BOUNDED[:-1])
    assert r['field_status']=='finite_valid_field' and np.isnan(e['selected_lower']).all()
    assert e['missing_column_scalar_profiles'].shape==(6,5)
    assert classify_field(None,None,None,version=VERSION)[0]['responses']['strict_reconstruction_indicator'] is None


def test_exact_boundary_and_nextafter_without_tolerance_change():
    r,_=field_result(lower=20.,upper=30.)
    assert r['responses']['within_tolerance_mean_percent']==100
    r,_=field_result(lower=np.nextafter(20.,np.inf),upper=30.)
    assert r['responses']['within_tolerance_lower_percent']==0
    assert r['responses']['within_tolerance_upper_percent']==100


@pytest.mark.parametrize('profile,expected',[( [1,1,0,3,4],0.),([0,2,0,2,3],.5),([0,1.2,.9,2,3],2.+.1/1.1)])
def test_exact_zero_plateau_sign_change_ties_and_multiple_selection(profile,expected):
    z=np.arange(5.);f=np.array(profile,dtype=float)[None,None,:]
    r,e=classify_field(f,([0.],[0.],z),(np.array([[.2]]),np.array([[3.]])),version=VERSION)
    assert e['selected_lower'][0,0]==pytest.approx(expected)
    assert r['horizons']['lower']['multiple_root_columns']>=1
    p,_=extract_interface(f,1.,SimpleNamespace(gridz=z))
    np.testing.assert_array_equal(p,e['selected_lower'])


def test_layer_order_reversal_is_diagnostic_and_does_not_reject():
    f=np.array([[[3.,2.,1.,0.]]]);z=np.arange(4.)
    r,_=classify_field(f,([0.],[0.],z),(np.array([[1.]]),np.array([[2.]])),version=VERSION)
    assert r['responses']['strict_reconstruction_indicator']==1
    assert r['diagnostics']['selected_lower_ge_upper_columns']==1


@pytest.mark.parametrize('status',contract.STATUSES[1:])
def test_nongeological_errors_are_null_never_zero(status):
    r,e=classify_field(None,None,None,version=VERSION,solver_status=status)
    assert r['field_status']==status and all(v is None for v in r['responses'].values()) and e is None
    assert set(r['response_reasons'].values())=={status}
    validate_result(r)


@pytest.mark.parametrize('change,status',[
    ('nan','nonfinite_output'),('inf','nonfinite_output'),('wrong_shape','corrupt_output'),
    ('reversed_z','corrupt_output'),('same_z','corrupt_output'),('xy_axis','corrupt_output'),
    ('units','corrupt_output'),('axis_order','corrupt_output'),('truth_none','missing_or_invalid_truth'),
    ('truth_shape','missing_or_invalid_truth'),('truth_nan','missing_or_invalid_truth'),
    ('truth_order','missing_or_invalid_truth'),('bad_lith','corrupt_output')])
def test_bad_data_classification(change,status):
    f=np.broadcast_to(np.arange(5.),(2,3,5)).copy(); axes=[np.arange(2.),np.arange(3.),np.arange(5.)]
    truth=[np.ones((2,3)),np.full((2,3),2.)];kw={}
    if change in ('nan','inf'):f[0,0,0]=float(change)
    if change=='wrong_shape':f=f[:,:,0]
    if change=='reversed_z':axes[2]=axes[2][::-1]
    if change=='same_z':axes[2][1]=0
    if change=='xy_axis':axes[0]=[0]
    if change=='units':kw['axis_units']='unknown'
    if change=='axis_order':kw['axis_order']='ZYX'
    if change=='truth_none':truth=None
    if change=='truth_shape':truth[0]=[1.]
    if change=='truth_nan':truth[0][0,0]=np.nan
    if change=='truth_order':truth=truth[::-1]
    if change=='bad_lith':kw['model_lithology']=np.ones_like(f)
    r,e=classify_field(f,axes,truth,version=VERSION,**kw)
    assert r['field_status']==status and e is None
    validate_result(r)


@pytest.mark.parametrize('version,tolerance',[(None,10.),('old',10.),(VERSION,20.)])
def test_version_and_tolerance_explicit(version,tolerance):
    with pytest.raises(ValueError):classify_field(None,None,None,version=version,tolerance=tolerance)


def test_classifier_matches_model_labels_and_hashes_change():
    r,e=field_result(); f=np.broadcast_to(np.arange(5.),(2,3,5)).copy()
    r2,_=classify_field(f,(np.arange(2.),np.arange(3.),np.arange(5.)*10),
        (np.full((2,3),10.),np.full((2,3),20.)),version=VERSION,
        model_lithology=np.where(f>=2,2,np.where(f>=1,1,0)))
    assert r2==r
    f[0,0,0]=.01
    r3,_=classify_field(f,(np.arange(2.),np.arange(3.),np.arange(5.)*10),
        (np.full((2,3),10.),np.full((2,3),20.)),version=VERSION)
    assert r3['field_sha256']!=r['field_sha256']


@pytest.mark.parametrize('c,r',[(True,True),(True,False),(False,True),(False,False)])
def test_four_geological_pair_states(c,r):
    cc,_=field_result(c);rr,_=field_result(r)
    pair=paired_responses(cc,rr,candidate_binding=binding(),reference_binding_record=binding())
    assert pair['paired_available']
    assert pair['responses']['difference_strict_reconstruction_indicator']==int(c)-int(r)
    assert pair['responses']['difference_within_tolerance_mean_percent']==100*(int(c)-int(r))
    assert pair['responses']['log_relative_rmse'] is not None if c and r else pair['responses']['log_relative_rmse'] is None
    assert pair['strict_pair_outcome']==f'candidate_{int(c)}_reference_{int(r)}'


@pytest.mark.parametrize('status',['solver_error','execution_error','corrupt_output','nonfinite_output','missing_data'])
def test_bad_reference_preserves_candidate_absolute_and_counts_unique_failures(status):
    cc,_=field_result();rr=contract.error_result(status)
    pair=paired_responses(cc,rr,candidate_binding=binding(),reference_binding_record=binding())
    assert not pair['paired_available'] and pair['candidate']['responses']['within_tolerance_mean_percent']==100
    assert all(v is None for v in pair['responses'].values())
    assert failure_inventory([pair,pair])['unique_reference_nongeological_errors']==1
    assert failure_inventory([pair,pair])['affected_pair_count']==2


def test_missing_reference_binding_grid_and_truth_fail_closed():
    cc,_=field_result()
    for rr,b in [(None,binding()),(cc,binding(observation_hash='changed'))]:
        pair=paired_responses(cc,rr,candidate_binding=binding(),reference_binding_record=b)
        assert not pair['paired_available']
    rr=deepcopy(cc);rr['grid_sha256']='b'*64
    assert paired_responses(cc,rr,candidate_binding=binding(),reference_binding_record=binding())['paired_unavailable_reason']=='binding_mismatch'


@pytest.mark.parametrize('c,r',[(0.,0.),(1.,0.),(0.,1.),(1e-13,1e-12),(1e-12,np.nextafter(1e-12,np.inf))])
def test_historical_raw_log_floor_exact(c,r):
    from thesis_AHS.paired_reference import relative_responses
    c,r=float(c),float(r)
    cc,_=field_result();rr=deepcopy(cc)
    for result,value in [(cc,c),(rr,r)]:
        for key in ('mean_rmse','mean_mae'):
            result['strict_metrics'][key]=value; result['responses'][key]=value
    pair=paired_responses(cc,rr,candidate_binding=binding(),reference_binding_record=binding())
    expected=relative_responses(cc['strict_metrics'],rr['strict_metrics'])
    assert all(pair['responses'][k]==expected[k] for k in contract.RELATIVE)
    assert (pair['responses']['relative_rmse'] is None)==(r<=1e-12)


@pytest.mark.parametrize('mutation',['version','observation','reference_setting','source','manifest','response_definition'])
def test_cache_namespace_and_binding_mutations_rejected(tmp_path,mutation):
    r,e=field_result();b=binding(observation='a',reference_setting=1,source='a',manifest='a',response_definition='a')
    publish_reference(tmp_path,b,r,e); assert read_reference(tmp_path,b)==r
    changed=deepcopy(b)
    if mutation=='version':changed['response_version']='old'
    else:changed[mutation]='changed'
    with pytest.raises(ValueError):check_cache(json.loads(cache_path(tmp_path,b).read_text()),changed)
    assert not (tmp_path/reference_key(b)).exists()


def test_cache_old_namespace_never_hits_and_corruption_rejected(tmp_path):
    r,e=field_result();b=binding()
    (tmp_path/(reference_key(b)+'.json')).write_text(json.dumps(cache_record(b,r)))
    assert read_reference(tmp_path,b) is None
    publish_reference(tmp_path,b,r,e)
    cache_path(tmp_path,b).with_suffix('.columns.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='evidence integrity'):read_reference(tmp_path,b)


def test_result_tampering_rejected():
    r,_=field_result();r['responses']['mean_rmse']=float('nan')
    with pytest.raises(ValueError):validate_result(r)
    r,_=field_result(False);r['responses']['mean_rmse']=0
    with pytest.raises(ValueError):validate_result(r)


def test_historical_strict_extractor_still_raises():
    with pytest.raises(UnbracketedInterface):extract_interface(np.zeros((2,3,5)),1.,SimpleNamespace(gridz=np.arange(5.)))


def test_historical_extraction_and_strict_evaluation_algorithms_unchanged():
    import ast
    import subprocess
    source=Path('thesis_AHS/interface_extraction.py')
    historical=ast.parse(subprocess.check_output(['git','show','7097d49f15540e5fd10a3c69ca985577ab95742e:'+source.as_posix()]).decode())
    current=ast.parse(source.read_text())
    for name in ('extract_interface','evaluate_versioned'):
        old=next(n for n in historical.body if getattr(n,'name',None)==name)
        new=next(n for n in current.body if getattr(n,'name',None)==name)
        assert ast.dump(old)==ast.dump(new)
