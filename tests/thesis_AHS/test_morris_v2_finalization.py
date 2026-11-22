"""Approved bound revision and fail-closed, design-only readiness gates."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from thesis_AHS import morris_campaign as v1
from thesis_AHS import morris_campaign_v2 as v2
from thesis_AHS.storage import read_json,json_bytes
from validation import finalize_morris_v2 as final


@pytest.fixture(scope='module')
def plans():
    return read_json(v2.DEFAULT_CONFIG),read_json(v2.FINAL_CONFIG)


def test_only_approved_bound_and_explicit_revision_metadata_change(plans):
    old,new=plans; expected=deepcopy(old)
    for key in ('campaign_id','scientific_revision','stability_review'):expected[key]=new[key]
    expected['method_factors']['kriging'][1]['bounds']=[.005,.2]
    assert expected==new and old['method_factors']['kriging'][1]['bounds']==[0.,.2]
    assert new['stability_review']['methods']==['ordinary_kriging','universal_kriging']


@pytest.mark.parametrize('method',['rbf','ordinary_kriging','universal_kriging'])
def test_normalized_design_and_reference_invariance(plans,method):
    configs=[v2.experiments(p)[1] for p in plans]
    a=next(c for c in configs[0] if c['interpolation']['method']==method)
    b=next(c for c in configs[1] if c['interpolation']['method']==method)
    problems=[v2.problem_for(c['factors']) for c in (a,b)]
    settings={**a['sensitivity'],'trajectories':8,'optimal_trajectories':2}
    samples=[v1.generate_morris(p,settings) for p in problems]
    normalized=[]
    for p,x in zip(problems,samples):
        bounds=np.array(p['bounds']); normalized.append(np.rint(5*(x-bounds[:,0])/(bounds[:,1]-bounds[:,0])).astype(int))
    np.testing.assert_array_equal(*normalized)
    if method=='rbf':np.testing.assert_array_equal(*samples)
    states=[v2.resolve_state(c,dict(zip(p['names'],map(float,x[0])))) for c,p,x in zip((a,b),problems,samples)]
    assert states[0]['metadata']['data_identity']==states[1]['metadata']['data_identity']
    assert states[0]['metadata']['reference_key']==states[1]['metadata']['reference_key']
    assert states[0]['reference']==states[1]['reference']
    if method!='rbf':
        assert states[1]['candidate']['physical_values']['nugget']>=.005
        assert states[1]['reference']['physical_values']['nugget']==.05


@pytest.mark.parametrize('bounds',[[0.,.2],[.01,.2],[.005,.21]])
def test_unapproved_final_nugget_bounds_fail(plans,bounds):
    raw=deepcopy(plans[1]);raw['method_factors']['kriging'][1]['bounds']=bounds
    with pytest.raises(ValueError):v2.experiments(raw)


def test_cannot_disguise_final_bound_as_precursor(plans):
    raw=deepcopy(plans[0]);raw['method_factors']['kriging'][1]['bounds']=[.005,.2]
    with pytest.raises(ValueError):v2.experiments(raw)


@pytest.mark.parametrize('key,value',[('approved',False),('approved_bounds',[0.,.2]),('pilot_plan_sha256','invalid')])
def test_explicit_approval_and_pilot_anchors_required(plans,key,value):
    raw=deepcopy(plans[1]);raw['stability_review'][key]=value
    with pytest.raises(ValueError):v2.experiments(raw)


def probe_rows(condition=1e6,full_rank=True):
    return [dict(method=m,variogram=v,condition_number=condition,full_rank=full_rank)
        for m in ('ordinary_kriging','universal_kriging') for v in ('gaussian','spherical','exponential')]


@pytest.mark.parametrize('condition,rank,passed',[(1e6,True,True),(1e6,False,False),(2e15,True,False)])
def test_rank_and_severe_condition_flags_are_independent_gates(condition,rank,passed):
    report=final.conditioning_summary(probe_rows(condition,rank))
    assert report['passed'] is passed
    assert sum(c['probes'] for c in report['by_condition'])==report['probes']


def test_tests_and_missing_coverage_cannot_authorize_readiness():
    report=final.conditioning_summary(probe_rows())
    test=dict(passed=1,failures=0,errors=0,classes=[])
    with pytest.raises(ValueError,match='coverage'):
        final.validate_gates(report,{'passed':True},{'passed':True},test,test)
    with pytest.raises(ValueError,match='Conditioning'):
        final.validate_gates({**report,'passed':False},{'passed':True},{'passed':True},test,test)
    with pytest.raises(ValueError,match='Tests'):
        final.validate_gates(report,{'passed':True},{'passed':True},{**test,'failures':1},test)


def test_junit_counts_failures_skips_and_passes_separately(tmp_path):
    path=tmp_path/'tests.xml'
    path.write_text('<testsuites><testsuite><testcase classname="a"/><testcase classname="b"><skipped/></testcase>'
                    '<testcase classname="c"><failure/></testcase></testsuite></testsuites>')
    report=final.test_summary(path)
    assert report['cases']==3 and report['passed']==report['skipped']==report['failures']==1


@pytest.fixture(scope='module')
def freezes(plans,tmp_path_factory):
    root=tmp_path_factory.mktemp('morris_final_freezes')
    parent=Path('results/design_validation/morris_calibration_submission_v1/frozen_submission_verified')
    old=deepcopy(plans[0]);old['sensitivity'].update(trajectories=8,optimal_trajectories=2)
    old_path=root/'old.json';old_path.write_bytes(json_bytes(old))
    old_dir=v2.prepare(old_path,parent,root/'old',progress=lambda _:None)
    new=deepcopy(plans[1]);new['sensitivity'].update(trajectories=8,optimal_trajectories=2)
    from thesis_AHS.storage import sha256
    new['stability_review']['precursor_manifest_sha256']=sha256((old_dir/'campaign_manifest.json').read_bytes())
    new_path=root/'new.json';new_path.write_bytes(json_bytes(new))
    new_dir=v2.prepare(new_path,parent,root/'new',progress=lambda _:None)
    return old_dir,new_dir


def test_fresh_preparation_not_ready_and_complete_comparison(freezes):
    old,new=freezes
    before=(old/'campaign_manifest.json').read_bytes()
    report=final.compare_precursor(new,old)
    assert report['passed'] and report['reference_catalog_byte_identical']
    assert report['geometry_certificate_byte_identical']
    assert len(report['experiments'])==24 and report['candidate_rows']==852
    assert sum(r['design_byte_identical'] for r in report['experiments'])==6
    assert v2.dry_run(new)['scientific_ready_for_production'] is False
    assert (old/'campaign_manifest.json').read_bytes()==before


def test_new_freeze_provenance_still_fails_closed(freezes,monkeypatch):
    native=v2.provenance()
    monkeypatch.setattr(v2,'provenance',lambda:{**native,'foreign':True})
    with pytest.raises(ValueError,match='source/environment'):v2.dry_run(freezes[1])


def test_final_config_run_by_id_uses_same_worker_and_resume(freezes,tmp_path,monkeypatch):
    from thesis_AHS.execution import run_campaign_case_v2 as worker
    from thesis_AHS.paired_reference import evaluate_pair
    from thesis_AHS.storage import METRIC_NAMES
    new=freezes[1];state=worker.prepare_state(new,tmp_path/'state')
    binding=read_json(state/'binding.json'); manifest=read_json(new/'campaign_manifest.json')
    experiment=next(e['experiment_id'] for e in manifest['experiments'] if e['method']=='universal_kriging')
    (state/'authorization.json').write_bytes(json_bytes(dict(authorized=True,binding_sha256=binding['identity_sha256'],
        approved_by='unit test only',reason='Mocked numerical evaluations, not production authorization')))
    for k,v in v1.ENVIRONMENT.items():monkeypatch.setenv(k,v)
    for k in ('SLURM_JOB_ID','SLURM_CPUS_PER_TASK','SLURM_MEM_PER_CPU'):monkeypatch.delenv(k,raising=False)
    calls=[]
    def fake(resolved,*args,**kwargs):
        calls.append(1)
        return evaluate_pair(resolved,tmp_path/'cache',{'test':'no fits'},evaluator=lambda *a:
            {'metrics':{k:2. for k in METRIC_NAMES},'extraction':{}})
    monkeypatch.setattr(worker,'evaluate_pair',fake)
    first=worker.run_case(new,state,experiment,1)
    assert first['resolved']['physical_values']['nugget']>=.005
    assert worker.run_case(new,state,experiment,1)==first and len(calls)==1
