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


# Exact archival row checks remain separate from derived physical diagnostics.
@pytest.fixture
def original_row_pair():
    problem = {'num_vars': 2, 'names': ['log10_smoothing', 'log2_a_z'],
               'bounds': [[2.0, 4.0], [-1.0, 1.0]]}
    source = {'experiment_id': 'synthetic_tps_rep0', 'run_id': 3,
              'row_index': 2, 'trajectory_index': 0, 'step_index': 2,
              'ordered_design_values': [3.2, 0.19999999999999996],
              'ordered_physical_values': [['kernel', 'thin_plate_spline'],
                  ['degree', 1], ['epsilon', None], ['neighbors', None],
                  ['smoothing', 1584.893192461114], ['a_z', 1.1486983549970349]]}
    row = {key: deepcopy(source[key]) for key in ('row_index', 'trajectory_index',
           'step_index', 'ordered_design_values', 'ordered_physical_values')}
    row['task'] = {'experiment_id': source['experiment_id'], 'run_id': source['run_id'],
                   'design_problem': deepcopy(problem),
                   'design_values': dict(zip(problem['names'], source['ordered_design_values']))}
    return source, row, problem


def test_original_row_exact_comparisons_pass(original_row_pair):
    source, row, problem = original_row_pair
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is True
    for name in ('ordered_design_values', 'row_index', 'trajectory_index',
                 'step_index', 'experiment_id', 'run_id', 'factor_definitions', 'physical_values'):
        assert result['checks'][name] is True
    physical = result['physical']
    assert physical['field_order_equal'] is True
    assert physical['preview_sha256'] == content_hash(source['ordered_physical_values'])
    assert physical['actual_sha256'] == content_hash(row['ordered_physical_values'])
    assert physical['differences'] == []


@pytest.mark.parametrize('name', ['ordered_design_values', 'row_index', 'trajectory_index',
                                  'step_index', 'experiment_id', 'run_id'])
def test_original_row_identifies_individual_exact_mismatch(original_row_pair, name):
    import math
    source, row, problem = original_row_pair
    if name == 'ordered_design_values':
        # Even a single representable step in an input coordinate is forbidden.
        row[name][0] = math.nextafter(row[name][0], math.inf)
    elif name in ('experiment_id', 'run_id'):
        row['task'][name] = 'different_rep0' if name == 'experiment_id' else 4
    else:
        row[name] += 1
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is False
    assert result['checks'][name] is False
    assert result['checks']['physical_values'] is True


@pytest.mark.parametrize('mutation', ['factor_order', 'bounds', 'num_vars'])
def test_original_row_factor_definitions_remain_exact(original_row_pair, mutation):
    import math
    source, row, problem = original_row_pair
    changed = row['task']['design_problem']
    if mutation == 'factor_order':
        changed['names'].reverse()
    elif mutation == 'bounds':
        changed['bounds'][0][0] = math.nextafter(changed['bounds'][0][0], math.inf)
    else:
        changed['num_vars'] = 3
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is False
    assert result['checks']['factor_definitions'] is False


def test_original_row_physical_field_order_remains_exact(original_row_pair):
    source, row, problem = original_row_pair
    row['ordered_physical_values'][0:2] = reversed(row['ordered_physical_values'][0:2])
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is False
    assert result['checks']['physical_values'] is False
    assert result['physical']['field_order_equal'] is False


@pytest.mark.parametrize('field,value', [
    ('degree', 1.0), ('degree', 2), ('kernel', 'cubic'), ('epsilon', 0.0),
    ('smoothing', '1584.893192461114'), ('smoothing', float('nan')),
    ('smoothing', float('inf')), ('smoothing', float('-inf')),
])
def test_original_row_rejects_physical_type_category_and_nonfinite_changes(original_row_pair, field, value):
    source, row, problem = original_row_pair
    for pair in row['ordered_physical_values']:
        if pair[0] == field:
            pair[1] = value
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is False
    assert result['checks']['physical_values'] is False
    differences = [item for item in result['physical']['differences'] if item['field'] == field]
    assert differences
    assert all(item['accepted'] is False and item['reason'] for item in differences)


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'renamed', 'duplicate'])
def test_original_row_rejects_physical_field_inventory_changes(original_row_pair, mutation):
    source, row, problem = original_row_pair
    physical = row['ordered_physical_values']
    if mutation == 'missing':
        physical.pop()
    elif mutation == 'extra':
        physical.append(['unreviewed_setting', 1.0])
    elif mutation == 'renamed':
        physical[-1][0] = 'renamed_a_z'
    else:
        physical.append(deepcopy(physical[-1]))
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is False
    assert result['checks']['physical_values'] is False
    assert result['physical']['field_order_equal'] is False


def test_original_row_reports_one_ulp_derived_float_without_silent_acceptance(original_row_pair):
    import math
    source, row, problem = original_row_pair
    original = row['ordered_physical_values'][-1][1]
    actual = math.nextafter(original, math.inf)
    row['ordered_physical_values'][-1][1] = actual
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is False
    assert result['checks']['physical_values'] is False
    assert result['physical']['preview_sha256'] != result['physical']['actual_sha256']
    difference, = result['physical']['differences']
    assert difference['field'] == 'a_z'
    assert difference['preview_type'] == difference['actual_type'] == 'float'
    assert difference['preview'] == original
    assert difference['actual'] == actual
    assert difference['absolute_difference'] == actual - original
    assert difference['relative_difference'] == pytest.approx((actual - original) / max(abs(original), abs(actual)))
    assert difference['ulp_distance'] == 1
    assert difference['accepted'] is False
    assert difference['reason']


@pytest.mark.parametrize('name', ['ordered_design_values', 'row_index', 'trajectory_index',
                                  'step_index', 'experiment_id', 'run_id', 'factor_definitions'])
def test_original_row_failed_exact_checks_retain_values_and_hashes(original_row_pair, name):
    import math
    source, row, problem = original_row_pair
    if name == 'ordered_design_values':
        row[name][0] = math.nextafter(row[name][0], math.inf)
        preview, actual = source[name], row[name]
    elif name in ('experiment_id', 'run_id'):
        row['task'][name] = 'different_rep0' if name == 'experiment_id' else 4
        preview, actual = source[name], row['task'][name]
    elif name == 'factor_definitions':
        row['task']['design_problem']['bounds'][0][0] = math.nextafter(problem['bounds'][0][0], math.inf)
        preview, actual = problem, row['task']['design_problem']
    else:
        row[name] += 1
        preview, actual = source[name], row[name]
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    detail = result['failed_check_details'][name]
    assert detail['preview'] == preview
    assert detail['actual'] == actual
    assert detail['preview_sha256'] == content_hash(preview)
    assert detail['actual_sha256'] == content_hash(actual)
    assert detail['preview_sha256'] != detail['actual_sha256']
    assert 'physical_values' not in result['failed_check_details']
    if name == 'ordered_design_values':
        assert detail['preview'][0] == 3.2
        assert detail['actual'][0] == math.nextafter(3.2, math.inf)


def test_original_row_structural_review_is_sealed_unique_and_preserves_no_fit_output(original_row_pair, tmp_path):
    from thesis_AHS.native_response_catalog import check_seal
    source, row, problem = original_row_pair
    row['task']['run_id'] = 4
    comparison = blocks.compare_original_row(source, row, expected_problem=problem)
    issue = {'component': 'reference_grouping', 'reason': 'synthetic'}
    output = tmp_path / 'untouched_campaign'
    first = blocks._comparison_review(output, [comparison], structural_issue=issue)
    first_bytes = Path(first).read_bytes()
    second = blocks._comparison_review(output, [comparison], structural_issue=issue)
    assert first != second
    assert Path(first).name == Path(second).name == 'Issues.json'
    assert Path(first).read_bytes() == first_bytes
    assert not output.exists()
    for path in (first, second):
        saved = read_json(path)
        check_seal(saved)
        assert saved['fits_performed'] == 0
        assert saved['mismatches'] == [comparison]
        assert saved['structural_issue'] == issue


@pytest.mark.parametrize('nonfinite', [float('nan'), float('inf'), float('-inf')])
def test_original_row_nonfinite_diagnostics_remain_strict_json_serializable(original_row_pair, nonfinite):
    import json
    source, row, problem = original_row_pair
    row['ordered_design_values'][0] = nonfinite
    row['ordered_physical_values'][-1][1] = nonfinite
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is False
    assert result['checks']['ordered_design_values'] is False
    assert result['checks']['physical_values'] is False
    detail = result['failed_check_details']['ordered_design_values']
    assert detail['actual_sha256'] is None
    assert isinstance(detail['actual'][0], str)
    physical, = result['physical']['differences']
    assert physical['field'] == 'a_z'
    assert physical['actual_type'] == 'float'
    assert isinstance(physical['actual'], str)
    assert physical['absolute_difference'] is None
    assert physical['accepted'] is False
    encoded = json.dumps(result, allow_nan=False, sort_keys=True)
    assert json.loads(encoded) == result



def test_preparation_comparison_report_readback_bound(full_plan, tmp_path):
    plan = deepcopy(full_plan)
    plan['paths']['run_manifest'] = str(tmp_path / 'Run_Manifest.json')
    comparison_path = tmp_path / 'Preparation_Comparisons.json'
    publish(comparison_path, sealed({'rows_checked': 7680, 'fits_performed': 0}))
    plan['comparison_report_sha256'] = digest(comparison_path)
    plan = sealed(plan)
    plan_path = tmp_path / 'Plan.json'
    publish(plan_path, plan)
    assert blocks.load_plan(plan_path, digest(plan_path)) == plan
    comparison_path.write_bytes(comparison_path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='Preparation comparison report changed'):
        blocks.load_plan(plan_path, digest(plan_path))


# First CLAIX difference of job 7074168 (OK Gaussian rep0, run 59) and the measured maxima.
@pytest.fixture
def kriging_row_pair(original_row_pair):
    source, row, problem = original_row_pair
    values = [['range', 569.771915455226], ['nugget', 0.05], ['range_spacing_ratio', 9.553487342143173],
              ['realized_mean_data_spacing', 59.64020227491741]]
    for item in (source, row):
        item['ordered_physical_values'] = deepcopy(values)
    return source, row, problem


def _set_physical(row, field, value):
    next(pair for pair in row['ordered_physical_values'] if pair[0] == field)[1] = value


def test_observed_linux_range_and_spacing_are_accepted_and_reported(kriging_row_pair):
    source, row, problem = kriging_row_pair
    _set_physical(row, 'range', 569.7719154552261)
    _set_physical(row, 'realized_mean_data_spacing', 59.640202274917414)
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['equivalent'] is True
    assert result['physical']['preview_sha256'] != result['physical']['actual_sha256']
    assert [(d['field'], d['accepted'], d['ulp_distance']) for d in result['physical']['differences']] == [
        ('range', True, 1), ('realized_mean_data_spacing', True, 1)]
    assert row['ordered_physical_values'][0][1] == 569.7719154552261


@pytest.mark.parametrize('field,base,delta,accepted', [
    ('range', 3000., 9.094947017729282e-13, True), ('range', 3000., -9.094947017729282e-13, True),
    ('realized_mean_data_spacing', 69., 2.842170943040401e-14, True),
    ('range', 3000., 1e-11, False), ('realized_mean_data_spacing', 69., 1e-11, False),
    ('range_spacing_ratio', 9.5, 1e-14, False), ('nugget', 0.05, 1e-16, False)])
def test_only_range_and_spacing_have_a_bounded_equivalence(kriging_row_pair, field, base, delta, accepted):
    source, row, problem = kriging_row_pair
    _set_physical(source, field, base)
    _set_physical(row, field, base + delta)
    assert base + delta != base
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    difference, = result['physical']['differences']
    assert difference['field'] == field
    assert difference['accepted'] is accepted and result['equivalent'] is accepted


@pytest.mark.parametrize('field', ['range', 'realized_mean_data_spacing'])
@pytest.mark.parametrize('value', [570, '570.0', None, True, float('nan'), float('inf'), float('-inf')])
def test_bounded_fields_still_require_finite_floats(kriging_row_pair, field, value):
    source, row, problem = kriging_row_pair
    _set_physical(source, field, 570.)
    _set_physical(row, field, value)
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    difference, = result['physical']['differences']
    assert difference['accepted'] is False and result['equivalent'] is False


def test_accepted_rounding_does_not_mask_another_mismatch(kriging_row_pair):
    source, row, problem = kriging_row_pair
    _set_physical(row, 'range', 569.7719154552261)
    row['task']['run_id'] = 4
    result = blocks.compare_original_row(source, row, expected_problem=problem)
    assert result['checks']['physical_values'] is True
    assert result['checks']['run_id'] is False and result['equivalent'] is False
