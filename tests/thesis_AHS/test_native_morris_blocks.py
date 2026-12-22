"""Full-plan readback and bounded-worker no-fit acceptance."""
from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from thesis_AHS.execution import native_morris_blocks as blocks
from thesis_AHS.execution.response_transactions import digest,publish
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.response_contract import content_hash,error_result
from thesis_AHS.storage import read_json


@pytest.fixture(autouse=True)
def no_native_constructors():
    with ExitStack() as stack:
        targets=('scipy.interpolate.RBFInterpolator.__init__','pykrige.ok3d.OrdinaryKriging3D.__init__',
                 'pykrige.uk3d.UniversalKriging3D.__init__','thesis_AHS.execution.run_response_case.evaluate_native',
                 'thesis_AHS.execution.native_campaign_worker.retain_native_evaluation')
        guards=[stack.enter_context(patch(t,side_effect=AssertionError('No native fits'))) for t in targets]
        yield guards
        assert all(g.call_count==0 for g in guards)


@pytest.fixture(scope='session')
def full_plan():
    path=os.environ.get('TASK10B_NOFIT_PLAN')
    if not path:
        pytest.skip('Supply constructor-guarded no-fit full-plan artifact via TASK10B_NOFIT_PLAN')
    plan=blocks.load_plan(path,digest(path))
    assert plan['preparation_mode']=='validation_only'
    return plan


def test_exact_full_partition_and_original_order(full_plan):
    tasks=[]; rows=[]
    for phase in ('reference','candidate'):
        blocks_for_phase=full_plan['phase_blocks'][phase]
        assert len(blocks_for_phase)==(51 if phase=='reference' else 77)
        for desc in blocks_for_phase:
            shard=blocks.load_shard(full_plan,phase,desc['block_id'])
            tasks.extend(shard['tasks'])
            assert len(shard['rows'])<=100
            if phase=='candidate':
                rows.extend((t['item']['experiment_id'],t['item']['run_id']) for t in shard['tasks'])
    assert [t['slot'] for t in tasks]==list(range(1,12721))
    assert len({content_hash(t['item']) for t in tasks})==12720
    catalog=blocks.read_catalog(full_plan)
    assert rows==catalog.identities()
    assert len(catalog.references)==5040
    assert len(catalog.experiments)==21
    assert [len(e['entry']['rows']) for e in catalog.experiments].count(280)==3
    assert [len(e['entry']['rows']) for e in catalog.experiments].count(380)==18
    refs={content_hash(blocks.reference_item({'reference_key':k,'binding':v})) for k,v in catalog.references.items()}
    candidates={content_hash(blocks.candidate_item(r)) for r in catalog._rows.values()}
    assert not refs&candidates


@pytest.mark.parametrize('size',[0,101,-1,True,1.2])
def test_invalid_partition_size(size):
    with pytest.raises(ValueError):
        blocks.partition(list(range(12720)),size)


def test_partition_deterministic():
    items=list(range(5040))
    assert blocks.partition(items)==blocks.partition(items)
    assert [x for batch in blocks.partition(items) for x in batch]==items
    assert len(blocks.partition(items))==51
    assert len(blocks.partition(list(range(7680))))==77


def test_runtime_authority_cannot_promote_local_validation(full_plan):
    with pytest.raises(PermissionError,match='Validation-only'):
        blocks.verify_plan_runtime(full_plan)


@pytest.mark.parametrize('mutation',['hash','duplicate_path','wrong_count','reordered','concurrency','resource','role'])
def test_plan_partition_and_limit_refusals(full_plan,mutation):
    plan=deepcopy(full_plan)
    if mutation=='hash':
        plan['limits']['max_fits']=1
    else:
        if mutation=='duplicate_path': plan['phase_blocks']['candidate'][0]['path']=plan['phase_blocks']['reference'][0]['path']
        if mutation=='wrong_count': plan['phase_blocks']['reference'][-1]['task_count']=39
        if mutation=='reordered': plan['phase_blocks']['candidate'][0]['block_id']=1
        if mutation=='concurrency': plan['limits']['max_running_jobs']=9
        if mutation=='resource': plan['resources']['cpus_per_task']=2
        if mutation=='role': plan['phase_blocks']['unexpected']=[]
        plan=sealed(plan)
    with pytest.raises(ValueError): blocks.validate_plan(plan)


@pytest.mark.parametrize('phase,index',[('reference',-1),('reference',51),('candidate',77),('wrong',0),('candidate',True)])
def test_array_bounds(full_plan,phase,index):
    with pytest.raises(ValueError): blocks.load_shard(full_plan,phase,index)


def test_corrupt_shard_refused(full_plan,tmp_path):
    plan=deepcopy(full_plan); desc=plan['phase_blocks']['reference'][0]
    path=tmp_path/'altered.json'; path.write_bytes(Path(desc['path']).read_bytes()+b' ')
    desc['path']=str(path)
    with pytest.raises(ValueError,match='bytes changed'): blocks.load_shard(plan,'reference',0)


def test_fit_slots_exact_exclusive_cross_role_and_interruption(full_plan,tmp_path):
    plan=deepcopy(full_plan); plan['paths']['output_root']=str(tmp_path/'output')
    ref=blocks.load_shard(full_plan,'reference',0); cand=blocks.load_shard(full_plan,'candidate',0)
    declaration={'identity_sha256':'a'*64}
    a=blocks.BlockBudget(plan,ref,declaration); b=blocks.BlockBudget(plan,cand,declaration)
    task_a={'catalog_index':0,**ref['tasks'][0]['item']}; task_b={'catalog_index':0,**cand['tasks'][0]['item']}
    assert a.begin(task_a,'synthetic').name=='fit_000001'
    assert b.begin(task_b,'synthetic').name=='fit_005041'
    with pytest.raises(FileExistsError): a.begin(task_a,'synthetic')
    with pytest.raises(PermissionError): a.begin(task_b,'synthetic')
    interrupted=a.root/'fit_000002'; interrupted.mkdir()
    with pytest.raises(FileExistsError): a.begin({'catalog_index':0,**ref['tasks'][1]['item']},'synthetic')


def test_missing_or_foreign_barrier_refused(full_plan,tmp_path):
    plan=deepcopy(full_plan); plan['paths']['output_root']=str(tmp_path/'output')
    with pytest.raises(ValueError,match='Cannot read'): blocks.read_reference_barrier(plan)
    publish(Path(plan['paths']['output_root'])/'Reference_Barrier.json',sealed({'schema':'task10b_full_reference_barrier_v1',
        'plan_identity_sha256':plan['identity_sha256'],'catalog_sha256':plan['catalog_sha256'],'references':{}}))
    with pytest.raises(ValueError,match='references'): blocks.read_reference_barrier(plan)


def test_full_barrier_terminal_failures_are_terminal_not_finite(full_plan,tmp_path):
    plan=deepcopy(full_plan); plan['paths']['output_root']=str(tmp_path/'output')
    catalog=blocks.read_catalog(full_plan)
    references={key:{'outcome':'nongeological_failure'} for key in catalog.references}
    barrier=sealed({'schema':'task10b_full_reference_barrier_v1','plan_identity_sha256':plan['identity_sha256'],
        'catalog_sha256':plan['catalog_sha256'],'references':references})
    publish(Path(plan['paths']['output_root'])/'Reference_Barrier.json',barrier)
    assert len(blocks.read_reference_barrier(plan)['references'])==5040


@pytest.mark.parametrize('reference_failure',[False,True])
def test_matched_reference_only_and_absolute_preservation(full_plan,tmp_path,monkeypatch,reference_failure):
    from thesis_AHS.execution.response_synthetic import synthetic_evaluator
    plan=deepcopy(full_plan); plan['paths']['output_root']=str(tmp_path/'output')
    ref=blocks.load_shard(full_plan,'reference',0); cand=blocks.load_shard(full_plan,'candidate',0)
    declaration={'identity_sha256':'a'*64}; verifier=lambda *args:None
    controller=blocks.native_block_controller(plan,ref,declaration,verifier)
    controller.evaluator=(lambda state,settings:(error_result('solver_error','synthetic reference failure'),None)) if reference_failure else synthetic_evaluator
    controller.run_task(ref['tasks'][0]); key=ref['tasks'][0]['item']['reference_key']
    marker=controller.ledger.item(ref['tasks'][0]['item'])/'accepted.json'
    monkeypatch.setattr(blocks,'read_reference_barrier',lambda plan:{'references':{key:{'item':ref['tasks'][0]['item'],'accepted_sha256':digest(marker)}}})
    candidate=blocks.native_block_controller(plan,cand,declaration,verifier); candidate.evaluator=synthetic_evaluator
    record=candidate.run_task(cand['tasks'][0])
    assert record['responses']['within_tolerance_mean_percent'] is not None
    if reference_failure:
        assert record['responses']['difference_within_tolerance_mean_percent'] is None
        assert 'reference_' in record['response_reasons']['difference_within_tolerance_mean_percent']
    else:
        assert record['pair']['binding_verified'] is True
    with pytest.raises(FileExistsError): candidate.run_task(cand['tasks'][0])
    marker.write_bytes(marker.read_bytes()+b' ')
    with pytest.raises(ValueError,match='changed after barrier'): candidate.reference_state(key)


def test_worker_requires_explicit_cli_flag_before_dispatch(monkeypatch):
    monkeypatch.setattr(blocks,'run_block',lambda *args:pytest.fail('dispatch must not run'))
    with pytest.raises(SystemExit) as exc:
        blocks.main(['run','--plan','plan','--plan-sha256','a'*64,'--declaration','auth','--declaration-sha256','b'*64,'--phase','reference','--block-id','0'])
    assert exc.value.code==2


def test_reference_merge_builds_one_bound_barrier_and_reports_exact_missing(full_plan,tmp_path,monkeypatch):
    from types import SimpleNamespace
    plan=deepcopy(full_plan); plan['paths']['output_root']=str(tmp_path/'output')
    catalog=blocks.read_catalog(full_plan); real=blocks.controller_for_catalog(plan,catalog)
    marker_dir=tmp_path/'fake_accepted'; marker_dir.mkdir()
    publish(marker_dir/'accepted.json',{'generation':1})
    missing_key=[None]
    ledger=SimpleNamespace(item=lambda item:marker_dir,
        read=lambda item,validator:None if item['reference_key']==missing_key[0] else {'result':error_result('solver_error','synthetic terminal reference')})
    controller=SimpleNamespace(ledger=ledger,reference_item=real.reference_item,
        reference_validator=lambda key:None,outcome=real.outcome)
    monkeypatch.setattr(blocks,'read_catalog',lambda value:catalog)
    monkeypatch.setattr(blocks,'controller_for_catalog',lambda value,view:controller)
    barrier=blocks.build_reference_barrier(plan)
    assert len(barrier['references'])==5040
    assert barrier['terminal_counts']=={'nongeological_failure':5040}
    with pytest.raises(FileExistsError): blocks.build_reference_barrier(plan)
    plan['paths']['output_root']=str(tmp_path/'missing_output')
    missing_key[0]=next(iter(catalog.references))
    with pytest.raises(ValueError,match='exact IDs saved'): blocks.build_reference_barrier(plan)
    reviews=list((Path(plan['paths']['output_root'])/'reference_reviews').glob('*/Issues.json'))
    assert len(reviews)==1
    saved=read_json(reviews[0])
    assert saved['verified']==5039
    assert [r['reference_key'] for r in saved['missing_or_corrupt']]==[missing_key[0]]
    assert saved['automatic_retry'] is False
