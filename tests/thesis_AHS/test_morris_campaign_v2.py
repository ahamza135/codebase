"""No production fits: realized data, relative responses and frozen v2 design."""

from copy import deepcopy
import math
from pathlib import Path
import numpy as np
import pytest

from thesis_AHS import morris_campaign_v2 as v2
from thesis_AHS import morris_campaign as v1
from thesis_AHS.realizations_v2 import realization,sample_realized,observation_identity,mean_spacing,RealizedFold
from thesis_AHS.sampling_design import random_stream,generate_sampling_design
from thesis_AHS.paired_reference import evaluate_pair,relative_responses
from thesis_AHS.storage import read_json,METRIC_NAMES,json_bytes


@pytest.fixture(scope='module')
def configs():return v2.experiments(read_json(v2.DEFAULT_CONFIG))[1]


def values(config):
    problem=v2.problem_for(config['factors'])
    return {n:(.4 if n=='n_locations' else (b[0]+b[1])/2) for n,b in zip(problem['names'],problem['bounds'])}


@pytest.mark.parametrize('rep',[0,1,2])
def test_realization_is_reproducible_and_independent_of_legacy_streams(rep):
    seed={'master_seed':0,'replicate_id':rep};before={n:random_stream(seed,n).random(15) for n in ('arrangement','completeness','vertical_noise')}
    a=realization(seed);assert a==realization(seed)
    assert 0<=a['fold_phase_fraction']<1 and 0<=a['coverage_offset_u_x']<=1
    for n,draws in before.items():np.testing.assert_array_equal(draws,random_stream(seed,n).random(15))
    assert a!=realization({**seed,'replicate_id':rep+10})


@pytest.mark.parametrize('coverage',[.6,.8,1.])
@pytest.mark.parametrize('rep',[0,1,2])
def test_translated_windows_containment_latent_reuse_and_original_arrangement(configs,coverage,rep):
    config=deepcopy(configs[rep]);v=values(config);v['coverage']=coverage
    state=v2.resolve_state(config,v);geometry,design,obs=state['geometry'],state['design'],state['observations']
    latent=realization(config['replication']);meta=state['metadata']['resolved_sampling']
    width=1000*math.sqrt(coverage)
    assert meta['coverage_offset_x']==pytest.approx((1000-width)*latent['coverage_offset_u_x'])
    assert np.all((design.xy>=0)&(design.xy<=1000))
    original=generate_sampling_design(state['case'])
    np.testing.assert_array_equal(original.unit_xy,design.unit_xy)
    if coverage==1:assert design.support_window==(0.,1000.,0.,1000.)
    else:assert meta['coverage_offset_x']!=pytest.approx((1000-width)/2)
    assert geometry.physical_values['fold_phase_fraction']==latent['fold_phase_fraction']


def test_coverage_realizations_include_one_sided_windows():
    draws=[realization({'master_seed':0,'replicate_id':i}) for i in range(50)]
    assert any(r['coverage_offset_u_x']<.05 for r in draws) and any(r['coverage_offset_u_x']>.95 for r in draws)


def test_sampling_counts_noise_and_completeness_streams_are_unchanged(configs):
    c=deepcopy(configs[0]);v=values(c);v.update(noise_z_std=5.,completeness=.6)
    a=v2.resolve_state(c,v)
    other=v2.resolve_state(c,{**v,'coverage':1.,'fold_axis_azimuth':90.})
    np.testing.assert_array_equal(a['observations'].z_error,other['observations'].z_error)
    np.testing.assert_array_equal(a['observations'].complete_mask,other['observations'].complete_mask)
    assert a['observations'].counts['n_locations']==27
    assert a['observations'].counts['n_total_observations']==27+math.floor(27*.6)
    np.testing.assert_array_equal(a['observations'].z_observed,a['observations'].z_true+a['observations'].z_error)


@pytest.mark.parametrize('phase',[0.,.1,.25,.5,.9,np.nextafter(1.,0.)])
def test_phase_formula_and_all_phase_domain_certificate(configs,phase):
    c=v2.resolve_state(configs[0],values(configs[0]));g=c['geometry']
    args={**g.input_values,'base_elevation':g.base_elevation,'origin':g.origin,'domain':g.domain,'fold_phase_fraction':phase}
    fold=RealizedFold(**args);x=np.array([0.,333.,1000.]);y=np.array([0.,275.,1000.])
    q=fold.normal[0]*x+fold.normal[1]*y
    expected=400+fold.amplitude*np.sin(2*np.pi*q/fold.wavelength+2*np.pi*phase)+fold.tilt_x*x+fold.tilt_y*y
    np.testing.assert_allclose(fold.interfaces(x,y)[0],expected,atol=2e-12,rtol=0)
    assert fold.validate_full_domain()['domain_valid']
    proof=v2.geometry_certificate(read_json(v2.DEFAULT_CONFIG))
    assert proof['all_phase_valid'] and proof['all_interfaces_z_lower_bound']>0 and proof['all_interfaces_z_upper_bound']<1000


@pytest.mark.parametrize('bad',[0,32,63,65,True])
def test_k_is_globally_fixed(configs,bad):
    c=deepcopy(configs[0]);c['sampling']['candidate_count']=bad
    with pytest.raises(ValueError):v2.validate_experiment(c)


@pytest.mark.parametrize('index',[6,9,12,15,18,21])
def test_kriging_ratio_and_nugget_settings(configs,index):
    c=configs[index];v=values(c);s=v2.resolve_state(c,v)
    p=s['candidate']['physical_values'];spacing=s['metadata']['spacing']['realized_mean_data_spacing']
    assert p['range']==v['range_spacing_ratio']*spacing
    assert p['sill']==1 and p['nugget']==v['nugget_fraction']*p['sill']
    assert s['reference']['physical_values']['range']==c['range_calibration']['reference_range_ratio']*spacing
    assert s['reference']['physical_values']['nugget']==.05
    assert s['metadata']['resolved_sampling']['candidate_count']==64


def test_calibration_exact_bounds_no_rounding(configs):
    c=configs[6]['range_calibration'];assert c['ratio_bounds']==[300/c['median_spacing'],1200/c['median_spacing']]
    bad=deepcopy(c);bad['ratio_bounds'][0]=round(bad['ratio_bounds'][0],2)
    with pytest.raises(ValueError):v2.validate_calibration(bad)


@pytest.mark.parametrize('index',[0,3,6,12,15,21])
def test_candidate_interpolation_values_do_not_enter_reference_key(configs,index):
    c=configs[index];v=values(c);a=v2.resolve_state(c,v)
    for f in c['factors'][11:]:
        w={**v,f['name']:f['bounds'][1]};b=v2.resolve_state(c,w)
        assert a['metadata']['reference_key']==b['metadata']['reference_key']
        assert observation_identity(a['observations'])==observation_identity(b['observations'])
    changed=v2.resolve_state(c,{**v,'coverage':.6})
    assert a['metadata']['reference_key']!=changed['metadata']['reference_key']
    changed=v2.resolve_state(c,{**v,'wavelength':600.})
    assert a['metadata']['reference_key']!=changed['metadata']['reference_key']


def test_cached_pair_reuses_reference_and_preserves_identical_data(configs,tmp_path):
    c=configs[0];s=v2.resolve_state(c,values(c));calls=[]
    def evaluate(state,settings):
        calls.append((id(state['observations']),observation_identity(state['observations']),settings))
        return {'metrics':{k:2. for k in METRIC_NAMES},'extraction':{'mode':'linear_crossing_v2'}}
    a=evaluate_pair(s,tmp_path,{'source':'test'},evaluator=evaluate)
    t=v2.resolve_state(c,{**values(c),'log10_smoothing':4.})
    b=evaluate_pair(t,tmp_path,{'source':'test'},evaluator=evaluate)
    assert len(calls)==3 and calls[0][:2]==calls[1][:2]
    assert not a['reference_reused'] and b['reference_reused']
    assert a['candidate_data_sha256']==a['reference_data_sha256'] and a['data_byte_identical']
    assert b['responses']['relative_rmse']==1
    evaluate_pair(t,tmp_path,{'source':'different'},evaluator=evaluate)
    assert len(calls)==5  # Source changes cannot reuse an old reference.


@pytest.mark.parametrize('c,r',[(2.,4.),(.5,1.),(4.,2.),(0.,2.),(0.,0.),(1.,0.),(1e-14,1e-14)])
def test_relative_and_log_ratios_have_explicit_zero_policy(c,r):
    a=relative_responses({'mean_rmse':c,'mean_mae':c},{'mean_rmse':r,'mean_mae':r})
    if r<=1e-12:
        assert a['relative_rmse'] is None and a['relative_response_diagnostics']['rmse']['reference_near_zero']
    else:assert a['relative_rmse']==c/r
    assert math.isfinite(a['log_relative_rmse'])
    expected=math.log(c+1e-12)-math.log(r+1e-12) if min(c,r)<=1e-12 else math.log(c/r)
    assert a['log_relative_rmse']==pytest.approx(expected,abs=1e-14)


def test_failed_reference_is_audited_not_reused(configs,tmp_path):
    s=v2.resolve_state(configs[0],values(configs[0]))
    def fail(*args):raise RuntimeError('synthetic reference failure')
    with pytest.raises(ValueError,match='retained'):evaluate_pair(s,tmp_path,{},evaluator=fail)
    assert list(tmp_path.rglob('attempts/*/*.json'))
    with pytest.raises(ValueError,match='previously failed'):evaluate_pair(s,tmp_path,{},evaluator=fail)


def test_morris_shared_analyzer_supports_all_eight_responses_and_refuses_missing(configs):
    c=deepcopy(configs[0]);c['sensitivity'].update(trajectories=8,optimal_trajectories=2)
    problem=v2.problem_for(c['factors']);x=v1.generate_morris(problem,c['sensitivity'])
    y=np.sum(x,axis=1)
    rows=[{'run':i+1,'status':'success',**{r:float(y[i]) for r in v2.ABSOLUTE+v2.RELATIVE}} for i in range(len(x))]
    ranks=v2.analyze_response_table(c,x,rows)
    assert set(ranks['response'])==set(v2.ABSOLUTE+v2.RELATIVE)
    with pytest.raises(ValueError):v2.analyze_response_table(c,x,rows[:-1])
    rows[0]['relative_rmse']=None
    with pytest.raises(ValueError,match='Undefined'):v2.analyze_response_table(c,x,rows)


@pytest.fixture(scope='module')
def small_freeze(tmp_path_factory):
    root=tmp_path_factory.mktemp('morris_v2_frozen');plan=read_json(v2.DEFAULT_CONFIG)
    plan['sensitivity'].update(trajectories=8,optimal_trajectories=2)
    path=root/'plan.json';path.write_bytes(json_bytes(plan))
    parent=Path('results/design_validation/morris_calibration_submission_v1/frozen_submission_verified')
    return v2.prepare(path,parent,root/'frozen',progress=lambda _:None)


def test_complete_design_only_audit_and_matched_replicates(small_freeze):
    report=v2.dry_run(small_freeze)
    assert report['experiments']==24 and report['candidate_evaluations']==852
    assert report['unique_reference_evaluations']>0
    assert report['combined_evaluations']==852+report['unique_reference_evaluations']
    assert report['production_result_jsons']==report['sbatch_calls']==0
    assert report['production_authorized'] is False and report['matched_coordinate_designs']==2
    assert report['workload']['combined_allocation_with_contingency_core_hours']==pytest.approx(1.25*report['workload']['combined_allocated_single_core_hours'])
    assert report['workload']['total_evaluations']==report['combined_evaluations']
    assert report['workload']['worker_core_hours']==report['workload']['combined_worker_core_hours']


def test_frozen_input_tampering_is_refused(small_freeze,monkeypatch):
    original=v2.provenance()
    monkeypatch.setattr(v2,'provenance',lambda:{**original,'changed':'source'})
    with pytest.raises(ValueError,match='source/environment'):v2.dry_run(small_freeze)


def test_condition_cannot_override_candidate_count():
    plan=read_json(v2.DEFAULT_CONFIG);plan['conditions'][0]['candidate_count']=32
    with pytest.raises(ValueError):v2.experiments(plan)


def test_read_only_parent_verification_is_portable_but_not_an_execution_override(configs,monkeypatch):
    parent=Path('results/design_validation/morris_calibration_submission_v1/frozen_submission_verified')
    def native():raise RuntimeError('native execution check still applies')
    monkeypatch.setattr(v1,'provenance',native)
    manifest=v2.validate_parent_archive(parent,configs[0]['range_calibration'])
    assert manifest['total_runs']==8520
    with pytest.raises(RuntimeError,match='native execution'):v2.provenance()


def test_parent_archive_cannot_be_substituted(configs):
    calibration=deepcopy(configs[0]['range_calibration']);calibration['source_manifest_sha256']='0'*64
    parent=Path('results/design_validation/morris_calibration_submission_v1/frozen_submission_verified')
    with pytest.raises(ValueError,match='parent manifest'):v2.validate_parent_archive(parent,calibration)


def test_schema_v2_backend_receives_byte_identical_candidate_reference_frames(configs,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from thesis_AHS.interpolation import Reconstruction
    import thesis_AHS.interpolation_v2 as adapter
    state=v2.resolve_state(configs[0],values(configs[0]));frames=[]
    def fake(settings,frame,**kwargs):
        frames.append(frame[['X','Y','Z']].to_numpy().tobytes())
        axis=np.linspace(0,1000,5);z=np.linspace(0,1000,21)
        x,y=np.meshgrid(axis,axis,indexing='ij');lower,upper=state['geometry'].interfaces(x,y)
        f=1+(z[None,None,:]-lower[:,:,None])/(upper-lower)[:,:,None]
        lith=np.where(f<1,0,np.where(f<2,1,2))
        return Reconstruction(SimpleNamespace(gridx=axis,gridy=axis,gridz=z),f,{'rock1':1.,'rock2':2.},{'rock1':1,'rock2':2},lith)
    monkeypatch.setattr(adapter,'run_interpolation_v2',fake)
    pair=evaluate_pair(state,tmp_path,{'test':'backend frame'})
    assert len(frames)==2 and frames[0]==frames[1]
    assert pair['data_byte_identical'] and pair['candidate']['metrics']['mean_rmse']<1e-12


def test_run_by_id_resume_failure_journals_and_no_authorization(small_freeze,tmp_path,monkeypatch):
    from thesis_AHS.execution import run_campaign_case_v2 as worker
    state=worker.prepare_state(small_freeze,tmp_path/'state')
    binding=read_json(state/'binding.json');manifest=read_json(small_freeze/'campaign_manifest.json')
    experiment=manifest['experiments'][0]['experiment_id']
    with pytest.raises(ValueError):worker.run_case(small_freeze,state,experiment,1)
    (state/'authorization.json').write_bytes(json_bytes({'authorized':True,'binding_sha256':binding['identity_sha256'],
        'approved_by':'temporary test fixture','reason':'Mocked model calls only'}))
    for k,v in v1.ENVIRONMENT.items():monkeypatch.setenv(k,v)
    for k in ('SLURM_JOB_ID','SLURM_CPUS_PER_TASK','SLURM_MEM_PER_CPU'):monkeypatch.delenv(k,raising=False)
    def mock_pair(resolved,*args,**kwargs):
        return evaluate_pair(resolved,tmp_path/'mock_cache',{'test':'no model fits'},
            evaluator=lambda *args:{'metrics':{k:2. for k in METRIC_NAMES},'extraction':{}})
    monkeypatch.setattr(worker,'evaluate_pair',mock_pair)
    first=worker.run_case(small_freeze,state,experiment,1)
    monkeypatch.setattr(worker,'evaluate_pair',lambda *args,**kwargs:pytest.fail('Successful case must not rerun'))
    assert worker.run_case(small_freeze,state,experiment,1)==first
    def fail(*args,**kwargs):raise RuntimeError('mock failure')
    monkeypatch.setattr(worker,'evaluate_pair',fail)
    result=worker.run_case(small_freeze,state,experiment,2)
    assert result['status']=='failed' and 'mock failure' in result['error']['message']
    with pytest.raises(FileExistsError):worker.run_case(small_freeze,state,experiment,2)
    assert len(list((state/'attempts').rglob('*.finished.json')))==2
    with pytest.raises(ValueError):worker.run_case(small_freeze,state,experiment,99999)
