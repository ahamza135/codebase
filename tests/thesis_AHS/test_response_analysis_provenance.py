"""No-fit Morris, source-integrity and provisional worker acceptance tests."""

from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from thesis_AHS.response_analysis import analyze_responses, experiment_binding, replicate_summary
from thesis_AHS.response_contract import VERSION, array_hash, classify_field, content_hash, definitions
from thesis_AHS import scientific_provenance as provenance
from thesis_AHS.candidate_design import proposed_specification, validate_specification


def analysis_inputs(rep=0):
    x=np.array([[0,0],[.6,0],[.6,.6],[1,1],[.4,1],[.4,.4]])
    problem={'num_vars':2,'names':['x','y'],'bounds':[[0.,1.],[0.,1.]]}
    bind=experiment_binding(problem,x,experiment_id=f'test{rep}',method='rbf',condition_id='tps',
                            variogram=None,replicate_id=rep,source_manifest_sha256='a'*64)
    rows=[{'run_id':i+1,'experiment_binding_sha256':content_hash(bind),'design_values':list(u),
           'field_status':'finite_valid_field', 'responses':{'within_tolerance_mean_percent':100*u[0],
           'strict_reconstruction_indicator':1.,'mean_rmse':None},
           'response_reasons':{'within_tolerance_mean_percent':None,'strict_reconstruction_indicator':None,
                               'mean_rmse':'incomplete_geological_extraction'}} for i,u in enumerate(x)]
    settings={'levels':6,'optimal_trajectories':2,'analysis':{'seed':123,'num_resamples':1000,'conf_level':.95,'scaled':False}}
    return problem,x,rows,bind,settings


def test_full_vector_negative_steps_constant_and_response_specific_eligibility():
    p,x,rows,b,s=analysis_inputs()
    result=analyze_responses(p,x,rows,b,['within_tolerance_mean_percent','strict_reconstruction_indicator','mean_rmse'],settings=s)
    assert [r['eligible'] for r in result['eligibility']]==[True,True,False]
    assert result['eligibility'][2]['valid_rows']==0 and result['eligibility'][2]['complete_trajectories']==0
    rankings=result['rankings']; percent=[r for r in rankings if r['response']=='within_tolerance_mean_percent']
    assert next(r for r in percent if r['parameter']=='x')['mu']==pytest.approx(100.)
    constant=[r for r in rankings if r['constant']]
    assert len(constant)==2 and all(r['rank'] is None for r in constant)
    assert all(r[k]==0 for r in constant for k in ['mu','mu_star','morris_sigma','mu_star_conf'])
    assert result['rows']==rows and len(result['rows'])==6


def test_nonconstant_binary_jump_response_uses_normalized_unscaled_effects():
    p,x,rows,b,s=analysis_inputs()
    for row in rows:
        row['responses']['strict_reconstruction_indicator']=float(row['design_values'][0]>=.5)
    result=analyze_responses(p,x,rows,b,['strict_reconstruction_indicator'],settings=s)
    r=next(r for r in result['rankings'] if r['parameter']=='x')
    assert r['mu']==pytest.approx(1/.6) and r['mu_star']==pytest.approx(1/.6)
    assert not r['constant'] and result['eligibility'][0]['eligible']


@pytest.mark.parametrize('bad',['missing','reorder','duplicate_id','wrong_rep','wrong_values','foreign_design','nonlattice'])
def test_design_identity_or_row_order_errors_refused(bad):
    p,x,r,b,s=analysis_inputs()
    if bad=='missing':r.pop()
    if bad=='reorder':r[0],r[1]=r[1],r[0]
    if bad=='duplicate_id':r[1]['run_id']=1
    if bad=='wrong_rep':r[0]['experiment_binding_sha256']='other'
    if bad=='wrong_values':r[0]['design_values']=[.6,.6]
    if bad=='foreign_design':x=x[::-1]
    if bad=='nonlattice':
        x[0,0]=.01;b['normalized_design_sha256']=array_hash(x)
    with pytest.raises(ValueError):analyze_responses(p,x,r,b,['within_tolerance_mean_percent'],settings=s)


@pytest.mark.parametrize('bad',['null','nan','solver_error','execution_error','missing_reason','paired_reference_failure'])
def test_invalid_response_blocks_only_affected_full_vector(bad):
    p,x,r,b,s=analysis_inputs();name='within_tolerance_mean_percent'
    if bad in ('null','missing_reason','paired_reference_failure'):
        r[0]['responses'][name]=None
        r[0]['response_reasons'][name]='reference_missing_data' if bad=='paired_reference_failure' else None
    if bad=='nan':r[0]['responses'][name]=np.nan
    if bad in ('solver_error','execution_error'):r[0]['field_status']=bad
    result=analyze_responses(p,x,r,b,[name,'strict_reconstruction_indicator'],settings=s)
    e=result['eligibility'][0]
    assert not e['eligible'] and e['valid_rows']==5 and e['complete_trajectories']==1
    assert len(result['rows'])==6 and e['rows_removed']==0
    if bad not in ('solver_error','execution_error'): assert result['eligibility'][1]['eligible']


def test_replicates_separate_descriptive_coverage_no_survivor_average():
    analyses=[]
    for rep in [0,1]:
        p,x,r,b,s=analysis_inputs(rep)
        if rep==1:r[0]['responses']['within_tolerance_mean_percent']=None
        analyses.append(analyze_responses(p,x,r,b,['within_tolerance_mean_percent'],settings=s))
    summary=replicate_summary(analyses)[0]
    assert summary['eligible_replicates']==[0] and summary['missing_analyses']==[2]
    assert summary['valid_analysis_coverage']==1/3
    assert summary['descriptive_parameter_agreement']['x']['mu_star_min']==pytest.approx(100.)
    with pytest.raises(ValueError):replicate_summary(analyses+analyses)


def test_proposed_design_exact_settings_and_workload():
    s=proposed_specification(); validate_specification(s)
    science=s['scientific_specification']
    assert len(science['conditions'])==7 and len(science['common_factors'])==11
    assert science['sensitivity']['local_optimization'] is True
    assert science['replication']['replicate_ids']==[0,1,2]
    counts={}
    for c in science['conditions']:
        k=11+len(science['method_factors']['rbf' if c['method']=='rbf' else 'kriging'])
        counts[c['method']]=counts.get(c['method'],0)+3*20*(k+1)
    assert counts=={'rbf':840,'ordinary_kriging':3420,'universal_kriging':3420}
    assert not s['catalog_generated'] and not s['production_authorized']
    changed=deepcopy(s);changed['scientific_specification']['common_factors'][0]['bounds'][0]=13
    with pytest.raises(ValueError):validate_specification(changed)
    with pytest.raises(PermissionError):provenance.production_gate()


@pytest.fixture
def source_root(tmp_path,monkeypatch):
    for name in ['core/backend.py','core/minimum_data.py','core/fitted_field.py','core/input_order.py',
                 'thesis_AHS/extraction.py','thesis_AHS/pairing.py','thesis_AHS/response.py',
                 'thesis_AHS/execution/worker.py','configs/proposed.json']:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('{}' if name.endswith('.json') else 'VALUE = 1\n')
    monkeypatch.setattr(provenance,'_git',lambda root,*a: 'abc' if a==('rev-parse','HEAD') else '?? draft.py')
    monkeypatch.setattr(provenance.subprocess,'run',lambda *a,**kw:None)
    return tmp_path


@pytest.mark.parametrize('path',['core/backend.py','core/minimum_data.py','core/fitted_field.py','core/input_order.py',
                                'thesis_AHS/extraction.py','thesis_AHS/pairing.py','thesis_AHS/response.py',
                                'thesis_AHS/execution/worker.py','configs/proposed.json'])
def test_science_dependency_mutations_fail_closed(source_root,path):
    m=provenance.build_manifest({'test':1},root=source_root,environment_record={'test':1})
    assert path in m['files_sha256']
    (source_root/path).write_text('{"changed":true}' if path.endswith('.json') else 'VALUE = 2\n')
    with pytest.raises(ValueError):provenance.check_manifest(m,{'test':1},root=source_root,environment_record={'test':1})


@pytest.mark.parametrize('mutation',['manifest','config','environment','definition'])
def test_manifest_definition_environment_and_config_rejection(source_root,monkeypatch,mutation):
    config={'test':1};env={'test':1}
    m=provenance.build_manifest(config,root=source_root,environment_record=env)
    if mutation=='manifest':m['pinned_upstream']='changed'
    if mutation=='config':config['test']=2
    if mutation=='environment':env['test']=2
    if mutation=='definition':monkeypatch.setattr(provenance,'definitions',lambda:{'changed':True})
    with pytest.raises(ValueError):provenance.check_manifest(m,config,root=source_root,environment_record=env)


def test_structural_identity_is_distinct_from_exact_bytes_no_roundoff_whitelist(source_root):
    m=provenance.build_manifest({},root=source_root,environment_record={})
    (source_root/'core/backend.py').write_text('# formatting only\nVALUE=1\n')
    n=provenance.build_manifest({},root=source_root,environment_record={})
    assert m['structural_source_sha256']==n['structural_source_sha256']
    assert m['files_sha256']!=n['files_sha256']
    assert m['identity_policy']['derived_roundoff_whitelist']==[] and m['dirty']


@pytest.fixture
def state():
    from thesis_AHS import morris_campaign_v2 as v2
    from thesis_AHS.storage import read_json
    c=v2.experiments(read_json(v2.FINAL_CONFIG))[1][0]
    p=v2.problem_for(c['factors'])
    values={n:(.4 if n=='n_locations' else sum(b)/2) for n,b in zip(p['names'],p['bounds'])}
    values['log10_smoothing']=2.4
    return v2.resolve_state(c,values)


def test_native_reference_identity_excludes_candidate_settings_and_binds_actual_inputs(state):
    m={'response_version':VERSION,'production_authorized':False,'scientific_ready_for_production':False,
       'definition_sha256':content_hash(definitions()),'environment':{'test':1}}
    m['manifest_sha256']=content_hash(m)
    b=__import__('thesis_AHS.response_pairing',fromlist=['reference_binding']).reference_binding(state,m)
    state['candidate']['physical_values']['smoothing']=2000.
    assert __import__('thesis_AHS.response_pairing',fromlist=['reference_binding']).reference_binding(state,m)==b
    state['observations'].z_observed[0]+=.001
    with pytest.raises(ValueError,match='Observation hash'): __import__('thesis_AHS.response_pairing',fromlist=['reference_binding']).reference_binding(state,m)


@pytest.mark.parametrize('reference_failure',[False,True])
def test_real_worker_result_path_without_backend_fits(state,tmp_path,monkeypatch,reference_failure):
    from thesis_AHS.execution import run_response_case as worker
    from thesis_AHS.response_pairing import reference_binding
    from thesis_AHS.response_contract import error_result
    from unittest.mock import patch
    specification=proposed_specification()
    m={'response_version':VERSION,'production_authorized':False,'scientific_ready_for_production':False,
       'definition_sha256':content_hash(definitions()),'environment':{'test':1}}
    m['manifest_sha256']=content_hash(m)
    monkeypatch.setattr(worker,'check_manifest',lambda *a,**kw:m['manifest_sha256'])
    b=reference_binding(state,m);task=worker.task_binding(state,1,b);seen=[]
    def evaluator(s,settings):
        seen.append(settings)
        if settings==state['reference'] and reference_failure:return error_result('solver_error','synthetic'),None
        z=np.arange(10.,1000.,20.);xy=np.arange(10.,1000.,20.)
        return classify_field(np.broadcast_to(z/300.,(50,50,50)),(xy,xy,z),
                              (np.full((50,50),300.),np.full((50,50),600.)),version=VERSION)
    with patch('thesis_AHS.interpolation_v2.run_interpolation_v2',side_effect=AssertionError('zero fits')) as guard:
        result=worker.run_development_case(state,task,m,specification,tmp_path/'run1.json',tmp_path/'cache',
            version=VERSION,development=True,evaluator=evaluator)
        assert guard.call_count==0
    worker.validate_worker_record(result,task,m['manifest_sha256'])
    from thesis_AHS.response_analysis import worker_analysis_row
    normalized=task['normalized_design_values'];names=task['design_problem']['names']
    analysis_binding=experiment_binding({'num_vars':len(names),'names':names,'bounds':[[0.,1.]]*len(names)},
        [normalized],experiment_id=task['experiment_id'],method='rbf',condition_id='tps',variogram=None,
        replicate_id=0,source_manifest_sha256=m['manifest_sha256'])
    row=worker_analysis_row(result,task,analysis_binding,normalized)
    assert row['responses']==result['responses'] and row['run_id']==1
    with pytest.raises(ValueError):worker_analysis_row(result,task,analysis_binding,[0.]*len(names))
    assert result['responses']['within_tolerance_mean_percent']==100
    assert result['pair']['paired_available'] is (not reference_failure)
    assert len(seen)==2 and not result['reference_reused']
    again=worker.run_development_case(state,task,m,specification,tmp_path/'run2.json',tmp_path/'cache',
        version=VERSION,development=True,evaluator=evaluator)
    assert again['reference_reused'] and len(seen)==3
    assert result['evidence']['contains_full_scalar_field'] is False
    with pytest.raises(FileExistsError):worker.run_development_case(state,task,m,specification,tmp_path/'run2.json',tmp_path/'cache',version=VERSION,development=True,evaluator=evaluator)
    changed=deepcopy(task);changed['run_id']=2
    with pytest.raises(ValueError):worker.validate_worker_record(result,changed,m['manifest_sha256'])
    from thesis_AHS.response_pairing import cache_path
    reference_file=cache_path(tmp_path/'cache',b)
    reference_file.write_text('{corrupt retained cache')
    corrupted=worker.run_development_case(state,task,m,specification,tmp_path/'run3.json',tmp_path/'cache',
        version=VERSION,development=True,evaluator=evaluator)
    assert corrupted['responses']['within_tolerance_mean_percent']==100
    assert corrupted['reference_cache_status']=='corrupt_preserved'
    assert corrupted['pair']['reference_outcome']=='corrupt_output'
    assert corrupted['responses']['difference_within_tolerance_mean_percent'] is None
    assert reference_file.read_text()=='{corrupt retained cache'


def test_production_worker_cannot_be_authorized_by_boolean(state,tmp_path):
    from thesis_AHS.execution.run_response_case import run_development_case
    with pytest.raises(PermissionError):run_development_case(state,{}, {}, {},tmp_path/'x',tmp_path/'c',version=VERSION)


def test_native_worker_evaluator_uses_new_contract_with_saved_shape_and_classifier(monkeypatch):
    from thesis_AHS.execution.run_response_case import evaluate_native
    from thesis_AHS.interpolation import Reconstruction
    from types import SimpleNamespace
    z=np.arange(5.)*10;f=np.broadcast_to(z/10.,(2,3,5)).copy()
    recon=Reconstruction(SimpleNamespace(gridx=np.arange(2.),gridy=np.arange(3.),gridz=z),f,
        {'rock1':1.,'rock2':2.},{'rock1':1,'rock2':2},np.where(f>=2,2,np.where(f>=1,1,0)))
    calls=[]
    def saved(*args,**kwargs):calls.append(kwargs);return recon
    monkeypatch.setattr('thesis_AHS.interpolation_v2.run_interpolation_v2',saved)
    monkeypatch.setattr('thesis_AHS.interpolation_v2.observation_frame',lambda obs:obs)
    state={'observations':None,'config':{'grid':{'extent':[0,1000]*3,'resolution':[2,3,5]}},
           'geometry':SimpleNamespace(interfaces=lambda x,y:(np.full(x.shape,10.),np.full(x.shape,20.)))}
    result,evidence=evaluate_native(state,{})
    assert result['field_status']=='finite_valid_field' and result['responses']['mean_rmse']==0
    assert len(calls)==1 and calls[0]['grid_resolution']==(2,3,5)
    recon.scalar_values['rock1']=3.
    assert evaluate_native(state,{})[0]['status_detail']=='unsupported_structural_ordering_or_scalar_ids'
