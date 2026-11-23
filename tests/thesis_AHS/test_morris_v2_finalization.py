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
    assert report['passed'] and report['reference_catalog_semantically_equivalent']
    assert report['reference_catalog_bytes_identical']
    assert report['observation_hash_difference_count']==report['reference_key_difference_count']==0
    assert report['derived_float_difference_count']==0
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


@pytest.fixture(scope='module')
def reference_state(plans):
    config=v2.experiments(plans[0])[1][6]
    problem=v2.problem_for(config['factors'])
    values={name:(.4 if name=='n_locations' else (lo+hi)/2)
            for name,(lo,hi) in zip(problem['names'],problem['bounds'])}
    return v2.resolve_state(config,values)


def portability_pair(state,*,identity_change=None,metadata_change=None):
    old=deepcopy(state['metadata']);new=deepcopy(old)
    old_identity=deepcopy(state['reference_identity']);new_identity=deepcopy(old_identity)
    if identity_change is not None:identity_change(new_identity)
    new['reference_key']=v1.content_hash(new_identity)
    new['data_identity']=deepcopy(new_identity['data'])
    new['reference_interpolation']=deepcopy(new_identity['reference_interpolation'])
    if metadata_change is not None:metadata_change(new)
    return old,new,{old['reference_key']:old_identity},{v1.content_hash(new_identity):new_identity}


def compare_pair(pair):
    a,b,old_catalog,new_catalog=pair
    structures,catalog_report=final.compare_reference_catalogs(old_catalog,new_catalog)
    evidence=final._float_evidence()
    counts=final._compare_resolved_metadata(a,b,old_catalog,new_catalog,structures,evidence)
    return counts,evidence,catalog_report


@pytest.mark.parametrize('path,delta',[
    (('spacing','realized_mean_data_spacing'),1e-13),
    (('spacing','min_observation_spacing'),1e-13),
    (('spacing','mean_unique_xy_spacing'),1e-13),
    (('physical_values','realized_mean_data_spacing'),1e-13),
    (('physical_values','range'),9.094947017729282e-13),
    (('resolved_geometry','domain_validation','lower_min'),1e-13),
])
def test_only_allowlisted_derived_float_roundoff_passes(reference_state,path,delta):
    def mutate(meta):
        parent=meta
        for name in path[:-1]:parent=parent[name]
        parent[path[-1]]+=delta
    counts,evidence,_=compare_pair(portability_pair(reference_state,metadata_change=mutate))
    assert counts==(0,0) and evidence['derived_float_difference_count']==1
    maximum=evidence['maximum_absolute_differences_by_path']['.'.join(path)]
    assert 0<maximum<=final.CROSS_PLATFORM_ATOL


@pytest.mark.parametrize('path,delta',[
    (('physical_values','range'),3e-12),
    (('resolved_geometry','domain_validation','lower_min'),3e-12),
    (('resolved_geometry','domain_validation','lower_min'),1e-8),
    (('resolved_geometry','physical_values','amplitude'),1e-13),
    (('physical_values','nugget'),1e-13),
])
def test_out_of_tolerance_or_nonallowlisted_values_fail(reference_state,path,delta):
    def mutate(meta):
        parent=meta
        for name in path[:-1]:parent=parent[name]
        parent[path[-1]]+=delta
    with pytest.raises(ValueError):compare_pair(portability_pair(reference_state,metadata_change=mutate))


def test_unlisted_geometry_diagnostic_float_remains_exact(reference_state):
    state=deepcopy(reference_state)
    state['metadata']['resolved_geometry']['domain_validation']['unlisted_diagnostic']=1.0
    pair=portability_pair(state)
    compare_pair(pair)
    pair[1]['resolved_geometry']['domain_validation']['unlisted_diagnostic']+=1e-13
    with pytest.raises(ValueError,match='Exact scientific metadata changed'):
        compare_pair(pair)


@pytest.mark.parametrize('path,value',[
    (('data','shared_inputs','wavelength'),961.),
    (('data','condition','variogram_model'),'spherical'),
    (('data','replication','master_seed'),1),
    (('data','realization','coverage_offset_u_x'),.5),
    (('data','sampling_definition','candidate_count'),65),
    (('reference_interpolation','input_values','nugget'),.0500000000001),
    (('evaluation','interface_tolerance'),10.0000000000001),
    (('grid','resolution'),[51,50,50]),
])
def test_hash_changes_cannot_hide_changed_scientific_identity(reference_state,path,value):
    def mutate(identity):
        identity['data']['observations_sha256']='b'*64
        parent=identity
        for name in path[:-1]:parent=parent[name]
        parent[path[-1]]=value
    with pytest.raises(ValueError,match='structural'):
        compare_pair(portability_pair(reference_state,identity_change=mutate))


def test_derived_reference_ranges_and_native_hash_changes_pass(reference_state):
    def mutate(identity):
        identity['data']['observations_sha256']='b'*64
        for container in ('input_values','physical_values'):
            identity['reference_interpolation'][container]['range']+=9.094947017729282e-13
    counts,evidence,report=compare_pair(portability_pair(reference_state,identity_change=mutate))
    assert counts==(1,1) and evidence['derived_float_difference_count']==2
    assert report['reference_catalog_semantically_equivalent']


def test_derived_reference_range_exceeding_absolute_tolerance_fails(reference_state):
    def mutate(identity):
        for container in ('input_values','physical_values'):
            identity['reference_interpolation'][container]['range']+=3e-12
    with pytest.raises(ValueError,match='tolerance'):
        compare_pair(portability_pair(reference_state,identity_change=mutate))


def test_arbitrary_unbound_observation_hash_or_outer_key_is_refused(reference_state):
    pair=portability_pair(reference_state)
    pair[1]['data_identity']['observations_sha256']='b'*64
    with pytest.raises(ValueError):compare_pair(pair)
    pair=portability_pair(reference_state)
    _,identity=pair[3].popitem();pair[3]['c'*64]=identity
    with pytest.raises(ValueError,match='hash its own'):compare_pair(pair)


def test_reference_identity_multiplicity_and_cardinality_are_not_deduplicated(reference_state):
    a=deepcopy(reference_state['reference_identity']);b=deepcopy(a)
    b['data']['observations_sha256']='b'*64
    old={v1.content_hash(x):x for x in (a,b)}
    _,report=final.compare_reference_catalogs(old,deepcopy(old))
    assert report['reference_catalog_entries']==2 and report['structural_identity_groups']==1
    with pytest.raises(ValueError,match='cardinality'):
        final.compare_reference_catalogs(old,{v1.content_hash(a):a})
    changed=deepcopy(b);changed['data']['shared_inputs']['wavelength']+=1
    with pytest.raises(ValueError,match='multiplicities'):
        final.compare_reference_catalogs(old,{v1.content_hash(x):x for x in (a,changed)})


@pytest.mark.parametrize('field,value',[('domain_valid',False),('domain_valid',1),('minimum_separation',172)])
def test_geometry_booleans_and_numeric_types_remain_exact(reference_state,field,value):
    def mutate(meta):meta['resolved_geometry']['domain_validation'][field]=value
    with pytest.raises(ValueError):compare_pair(portability_pair(reference_state,metadata_change=mutate))


def test_cross_platform_catalog_and_metadata_end_to_end(freezes,tmp_path):
    import json
    import shutil
    old,new=freezes
    # Only a disposable test copy is changed; no persisted freeze is edited.
    foreign=tmp_path/'simulated_other_platform';shutil.copytree(new,foreign)
    catalog=read_json(foreign/'reference_catalog.json')
    key,identity=next((k,v) for k,v in catalog.items() if v['data']['method']=='ordinary_kriging')
    catalog.pop(key);identity['data']['observations_sha256']='b'*64
    for container in ('input_values','physical_values'):
        identity['reference_interpolation'][container]['range']+=9.094947017729282e-13
    new_key=v1.content_hash(identity);catalog[new_key]=identity
    (foreign/'reference_catalog.json').write_bytes(json_bytes(catalog))
    changed_rows=0
    for entry in read_json(foreign/'campaign_manifest.json')['experiments']:
        path=foreign/entry['directory']/'resolved_parameters.csv';rows=final.read_rows(path)
        for row in rows:
            meta=json.loads(row['resolved'])
            if meta['reference_key']!=key:continue
            meta['reference_key']=new_key;meta['data_identity']=deepcopy(identity['data'])
            meta['reference_interpolation']=deepcopy(identity['reference_interpolation'])
            meta['physical_values']['range']+=9.094947017729282e-13
            meta['resolved_geometry']['domain_validation']['lower_min']+=1e-13
            row['resolved']=json.dumps(meta,separators=(',',':'));changed_rows+=1
        from thesis_AHS.storage import csv_bytes
        path.write_bytes(csv_bytes(rows))
    report=final.compare_precursor(foreign,old)
    assert report['cross_platform_roundoff_only'] and report['structural_fields_exact']
    assert report['reference_catalog_semantically_equivalent'] and not report['reference_catalog_bytes_identical']
    assert report['observation_hash_difference_count']==report['reference_key_difference_count']==changed_rows>0
    assert report['derived_float_difference_count']==4*changed_rows
    assert report['cross_platform_tolerance']=={'atol':2e-12,'rtol':0}
    assert report['models_fitted']==report['sbatch_calls']==0
    # Design coordinates are never covered by the derived metadata tolerance.
    entry=read_json(foreign/'campaign_manifest.json')['experiments'][0]
    path=foreign/entry['directory']/'design.csv';rows=final.read_rows(path)
    rows[0]['coverage']=repr(float(rows[0]['coverage'])+1e-13)
    path.write_bytes(csv_bytes(rows))
    with pytest.raises(ValueError,match='Non-nugget design'):
        final.compare_precursor(foreign,old)
