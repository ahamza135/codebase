"""Sealed full Morris blocks reusing the established resolver and paired worker.

No-fit preparation is separate from explicit production/Slurm authority. The
pilot, scientific evaluator and accepted result schema are left unchanged.
"""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import time

from thesis_AHS.execution.block_campaigns import CASE_SCHEMA, MORRIS, MORRIS_SCHEMA, campaign_for
from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import read_json, utc_now

SCHEMA = MORRIS_SCHEMA
RUN_SCHEMA = MORRIS.run_schema
COUNTS = MORRIS.counts
BINDING_KEYS = ('source_manifest_sha256','environment_sha256','dependency_lock_sha256','installed_runtime_sha256')


def compact_row(state, run_id, manifest):
    """Existing task contract; resolve observation arrays only when needed."""
    from thesis_AHS.execution.run_response_case import task_binding
    from thesis_AHS.interpolation_v2 import native_backend_configuration
    from thesis_AHS.response_pairing import reference_binding
    task = task_binding(state,run_id,reference_binding(state,manifest))
    k = task['design_problem']['num_vars']
    return {'row_index':run_id-1,'trajectory_index':(run_id-1)//(k+1),'step_index':(run_id-1)%(k+1),
        'task':task,'ordered_design_values':[task['design_values'][n] for n in task['design_problem']['names']],
        'ordered_physical_values':[[n,v] for n,v in state['metadata']['physical_values'].items()],
        'effective_candidate':native_backend_configuration(state['candidate'])}


def candidate_item(row):
    task=row['task']
    return {'kind':'candidate','experiment_id':task['experiment_id'],'run_id':task['run_id'],'task_sha256':content_hash(task)}


def reference_item(reference):
    return {'kind':'reference','reference_key':reference['reference_key'],'reference_binding_sha256':content_hash(reference['binding'])}


def partition(items,size=100):
    if type(size) is not int or not 1<=size<=100:
        raise ValueError('Block size must be an integer in 1..100')
    return [items[i:i+size] for i in range(0,len(items),size)]



# Archive-vs-platform check only: absolute bounds (model length units, rtol=0) for the
# two derived floats. Job 7074168 measured maxima of 9.1e-13 (range) and 2.8e-14
# (spacing); 2e-12 is the CROSS_PLATFORM_ATOL already used for these fields in
# validation/finalize_morris_v2.py. Every other field stays exact, and the actual
# platform values are the ones that are kept and executed.
PHYSICAL_EQUIVALENCE = {'range': 2e-12, 'realized_mean_data_spacing': 2e-12}


def _json_digest(value):
    try:
        return content_hash(value)
    except (ValueError, TypeError):
        return None


def _diagnostic_value(value):
    import math
    if type(value) is float and not math.isfinite(value):
        return repr(value)
    if isinstance(value, list):
        return [_diagnostic_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _diagnostic_value(v) for k, v in value.items()}
    return value


def _exact_json(left, right):
    digest = _json_digest(left)
    return digest is not None and digest == _json_digest(right)


def _ulp_distance(left, right):
    import struct
    def ordered(value):
        bits = struct.unpack('>Q', struct.pack('>d', value))[0]
        return (~bits & ((1 << 64)-1)) if bits >> 63 else bits | (1 << 63)
    return abs(ordered(left)-ordered(right))


def compare_original_row(source, row, expected_problem=None):
    """Keep exact input/order checks separate from physical-value diagnostics."""
    import math
    task = row.get('task', {})
    checks = {name: name in source and name in row and _exact_json(source[name], row[name])
              for name in ('ordered_design_values', 'row_index', 'trajectory_index', 'step_index')}
    checks.update({name: name in source and name in task and _exact_json(source[name], task[name])
                   for name in ('experiment_id', 'run_id')})
    checks['factor_definitions'] = (expected_problem is None or
        _exact_json(expected_problem, task.get('design_problem')))
    old, new = source.get('ordered_physical_values'), row.get('ordered_physical_values')
    def fields(value):
        if not isinstance(value, list) or not all(isinstance(pair, list) and len(pair) == 2
                and isinstance(pair[0], str) for pair in value):
            return None
        names = [pair[0] for pair in value]
        return names if len(names) == len(set(names)) else None
    old_names, new_names = fields(old), fields(new)
    order_equal = old_names is not None and old_names == new_names
    physical = {'preview_sha256': _json_digest(old), 'actual_sha256': _json_digest(new),
                'field_order_equal': order_equal, 'preview_field_order': old_names,
                'actual_field_order': new_names, 'differences': []}
    if old_names is None or new_names is None:
        physical['differences'].append({'field': '<structure>', 'accepted': False,
            'reason': 'Physical values require unique, ordered [name, value] pairs'})
    else:
        actual = dict(new)
        for name, a in old:
            if name not in actual:
                physical['differences'].append({'field': name, 'accepted': False, 'reason': 'Missing physical field'})
                continue
            b = actual[name]
            if type(a) is type(b) and _exact_json(a, b):
                continue
            detail = {'field': name, 'preview_type': type(a).__name__, 'actual_type': type(b).__name__,
                      'preview': _diagnostic_value(a), 'actual': _diagnostic_value(b), 'absolute_difference': None,
                      'relative_difference': None, 'ulp_distance': None, 'accepted': False,
                      'reason': 'Exact physical value or JSON type differs'}
            if type(a) is float and type(b) is float:
                if math.isfinite(a) and math.isfinite(b):
                    delta = abs(a-b)
                    detail.update(absolute_difference=delta,
                        relative_difference=delta/max(abs(a), abs(b)) if a or b else 0.,
                        ulp_distance=_ulp_distance(a, b), preview_hex=a.hex(), actual_hex=b.hex())
                    if name in PHYSICAL_EQUIVALENCE and delta <= PHYSICAL_EQUIVALENCE[name]:
                        detail.update(accepted=True, reason='Within reviewed derived-float bound')
                else:
                    detail['reason'] = 'Nonfinite physical value'
            physical['differences'].append(detail)
        for name in (name for name in new_names if name not in old_names):
            physical['differences'].append({'field': name, 'accepted': False, 'reason': 'Unexpected physical field'})
    checks['physical_values'] = order_equal and all(d['accepted'] for d in physical['differences'])
    failed_details = {}
    for name, ok in checks.items():
        if ok or name == 'physical_values':
            continue
        if name == 'factor_definitions':
            a, b = expected_problem, task.get('design_problem')
        else:
            a = source.get(name)
            b = (task if name in ('experiment_id', 'run_id') else row).get(name)
        failed_details[name] = {'preview': _diagnostic_value(a), 'actual': _diagnostic_value(b),
            'preview_sha256': _json_digest(a), 'actual_sha256': _json_digest(b)}
    return {'experiment_id': source.get('experiment_id'), 'run_id': source.get('run_id'),
            'checks': checks, 'failed_check_details': failed_details,
            'equivalent': all(checks.values()), 'physical': physical}


def _comparison_review(output, comparisons, *, structural_issue=None):
    import uuid
    path = Path(output).parent/'preparation_reviews'/('row_comparison_'+uuid.uuid4().hex)/'Issues.json'
    publish(path, sealed({'schema': 'task10b_full_row_comparison_review_v1',
        'fits_performed': 0, 'physical_equivalence_policy': PHYSICAL_EQUIVALENCE,
        'mismatches': comparisons, 'structural_issue': structural_issue}))
    return path


def bind_runtime(manifest_path,runtime_path,dependency_lock,cache_binding_path,output,*,
                 source_root,python_path,validation_only,specification):
    """Source/environment/lock/runtime binding and paths shared by all campaigns."""
    manifest_path=Path(manifest_path).resolve(); manifest=read_json(manifest_path)
    check_seal(manifest,'manifest_sha256'); output=Path(output).resolve()
    binding={'source_manifest_sha256':manifest['manifest_sha256'],'environment_sha256':content_hash(manifest['environment']),
        'source_commit':manifest['head'],'dependency_lock_sha256':digest(dependency_lock),'installed_runtime_sha256':digest(runtime_path)}
    binding['cache_namespace']=content_hash({k:binding[k] for k in BINDING_KEYS})
    cache=read_json(cache_binding_path)
    if cache.get('identity')!=binding['cache_namespace'] or cache.get('inputs')!={k:binding[k] for k in BINDING_KEYS}:
        raise ValueError('Fresh source/environment/lock/runtime cache binding required')
    paths={'source_root':str(Path(source_root).resolve()),'python':str(Path(python_path).absolute()),
        'manifest':str(manifest_path),'installed_runtime':str(Path(runtime_path).resolve()),
        'dependency_lock':str(Path(dependency_lock).resolve()),'cache_root':cache['path'],
        'specification':str(output/'Specification.json'),'run_manifest':str(output/'Run_Manifest.json'),
        'output_root':str(output/'results'),'declaration':str(output/'Authority.json'),'logs':str(output/'logs')}
    mode='validation_only' if validation_only else 'runtime_bound'
    if not validation_only:
        verify_plan_runtime({'binding':binding,'paths':paths,'preparation_mode':mode},specification=specification)
    elif manifest.get('environment',{}).get('validation_only') is not True:
        raise ValueError('Local validation requires explicitly synthetic, non-executable environment evidence')
    return manifest,binding,paths,mode,output


def publish_blocks(output,tasks,entries,references,run_manifest,binding,block_size,block_schema=MORRIS.block_schema):
    """Write the immutable shards of both phases; tasks are already in final order."""
    row_index={(r['task']['experiment_id'],r['task']['run_id']):r for e in entries for r in e['entry']['rows']}
    configs={e['entry']['experiment_id']:e['entry']['configuration'] for e in entries}; phase_blocks={}
    for phase in ('reference','candidate'):
        selected=[t for t in tasks if t['item']['kind']==phase]; blocks=[]
        for block_id,batch in enumerate(partition(selected,block_size)):
            rows=[row_index[tuple(t['identity'])] for t in batch]
            unique_rows=list({(r['task']['experiment_id'],r['task']['run_id']):r for r in rows}.values())
            keys=list(dict.fromkeys(r['task']['reference_key'] for r in rows))
            shard=sealed({'schema':block_schema,'phase':phase,'block_id':block_id,
                'catalog_sha256':run_manifest['identity_sha256'],'source_manifest_sha256':binding['source_manifest_sha256'],
                'tasks':batch,'rows':unique_rows,'configurations':{r['task']['experiment_id']:configs[r['task']['experiment_id']] for r in unique_rows},
                'references':[references[k] for k in keys]})
            path=output/'blocks'/f'{phase}_{block_id:03d}.json'; publish(path,shard)
            blocks.append({'block_id':block_id,'path':str(path),'sha256':digest(path),'task_count':len(batch)})
        phase_blocks[phase]=blocks
    return phase_blocks


def prepare_plan(preview,manifest_path,runtime_path,dependency_lock,cache_binding_path,output,*,
                 source_root,python_path,block_size=100,validation_only=False):
    """Verify archival full design once and bind actual resolved states once."""
    import numpy as np
    from thesis_AHS.candidate_design import proposed_specification
    from thesis_AHS.execution.prepare_morris_pilot import read_existing_preview,_fit_key
    from thesis_AHS.morris_campaign_v2 import resolve_state
    from thesis_AHS.response_analysis import experiment_binding
    from thesis_AHS.execution.native_campaign_worker import peak_rss_bytes
    started=time.perf_counter(); partition([],block_size)
    spec=proposed_specification(); verified=read_existing_preview(preview)
    manifest,binding,paths,mode,output=bind_runtime(manifest_path,runtime_path,dependency_lock,cache_binding_path,output,
        source_root=source_root,python_path=python_path,validation_only=validation_only,specification=spec)
    entries=[]; references={}; mapping={}; reverse={}; unit_cache={}
    candidate_fits=Counter(); reference_fits=set(); observation_differences=[]
    row_mismatches=[]; physical_differences=[]; rows_checked=0
    for original in verified['experiments']:
        config=original['configuration']; rows=[]
        for source in original['rows']:
            values=dict(zip(original['problem']['names'],source['ordered_design_values']))
            state=resolve_state(config,values,unit_cache=unit_cache)
            row=compact_row(state,source['run_id'],manifest); task=row['task']
            comparison=compare_original_row(source,row,expected_problem=original['problem'])
            rows_checked+=1
            if not comparison['equivalent']:
                row_mismatches.append(comparison)
            elif comparison['physical']['preview_sha256']!=comparison['physical']['actual_sha256']:
                physical_differences.append(comparison)
            old,key=source['reference_key'],task['reference_key']
            if (old in mapping and mapping[old]!=key) or (key in reverse and reverse[key]!=old):
                issue=_comparison_review(output,row_mismatches+physical_differences,structural_issue={
                    'component':'reference_grouping','experiment_id':task['experiment_id'],'run_id':task['run_id'],
                    'preview_reference_key':old,'actual_reference_key':key,
                    'previous_actual_key':mapping.get(old),'previous_preview_key':reverse.get(key)})
                raise ValueError(f'Original reference grouping changed; exact diagnostics={issue}')
            mapping[old]=key; reverse[key]=old; identity=[task['experiment_id'],task['run_id']]
            if key not in references:
                references[key]={'reference_key':key,'binding':task['reference_binding'],'dependents':[],'representative':identity}
            if references[key]['binding']!=task['reference_binding']:
                issue=_comparison_review(output,row_mismatches+physical_differences,structural_issue={
                    'component':'within_linux_reference_binding','experiment_id':task['experiment_id'],
                    'run_id':task['run_id'],'reference_key':key,
                    'previous_binding':references[key]['binding'],'actual_binding':task['reference_binding']})
                raise ValueError(f'Shared reference binds different actual observations/geometry/grid; exact diagnostics={issue}')
            references[key]['dependents'].append(identity)
            actual_obs=task['reference_binding']['data']['observations_sha256']
            if actual_obs!=source['observations_sha256']:
                observation_differences.append({'experiment_id':task['experiment_id'],'run_id':task['run_id'],
                    'preview':source['observations_sha256'],'actual':actual_obs})
            candidate_fits[_fit_key(task['reference_binding'],content_hash(row['effective_candidate']))]+=1
            reference_fits.add(_fit_key(task['reference_binding'],content_hash(task['reference_binding']['effective_reference'])))
            rows.append(row)
        problem={'num_vars':original['problem']['num_vars'],'names':original['problem']['names'],
                 'bounds':[[0.,1.]]*original['problem']['num_vars']}
        design=[r['task']['normalized_design_values'] for r in rows]
        entry={k:deepcopy(original[k]) for k in ('experiment_id','condition_id','method','replicate_id','configuration')}
        entry.update(variogram=config['interpolation']['conditions'].get('variogram_model'),analysis_settings=deepcopy(config['sensitivity']),rows=rows)
        eb=experiment_binding(problem,np.asarray(design),experiment_id=entry['experiment_id'],method=entry['method'],
            condition_id=entry['condition_id'],variogram=entry['variogram'],replicate_id=entry['replicate_id'],
            source_manifest_sha256=manifest['manifest_sha256'])
        entries.append({'entry':entry,'problem':problem,'design':design,'binding':eb})
    if row_mismatches:
        issue=_comparison_review(output,row_mismatches)
        failed=sorted({name for row in row_mismatches for name,ok in row['checks'].items() if not ok})
        raise ValueError(f'Original full design/ID/trajectory order differs: {len(row_mismatches)} rows; '
                         f'failed checks={failed}; exact diagnostics={issue}')
    comparison_report=sealed({'schema':'task10b_full_row_comparisons_v1','rows_checked':rows_checked,
        'all_exact_input_checks_passed':True,'physical_equivalence_policy':PHYSICAL_EQUIVALENCE,
        'accepted_physical_differences':physical_differences,'fits_performed':0})
    if (len(entries)!=21 or sum(len(e['entry']['rows']) for e in entries)!=7680 or len(references)!=5040
            or len(mapping)!=5040 or set(candidate_fits)&reference_fits):
        raise ValueError('Full counts or candidate/reference fit separation differs')
    for old in verified['references']:
        if references[mapping[old['reference_key']]]['dependents']!=old['dependents']:
            raise ValueError('Exact full reference dependent mapping differs')
    run_manifest=sealed({'schema':RUN_SCHEMA,'source_manifest_sha256':binding['source_manifest_sha256'],
        'specification_sha256':content_hash(spec),'experiments':entries,'references':list(references.values())})
    tasks=[]
    for ref in references.values():
        tasks.append({'slot':len(tasks)+1,'item':reference_item(ref),'identity':ref['representative']})
    for e in entries:
        for row in e['entry']['rows']:
            t=row['task']; tasks.append({'slot':len(tasks)+1,'item':candidate_item(row),'identity':[t['experiment_id'],t['run_id']]})
    if len({content_hash(t['item']) for t in tasks})!=12720 or [t['slot'] for t in tasks]!=list(range(1,12721)):
        raise ValueError('Duplicate/colliding task or fit slot')
    output.mkdir(parents=True,exist_ok=False); (output/'logs').mkdir()
    publish(paths['specification'],spec); publish(paths['run_manifest'],run_manifest)
    comparison_path=output/'Preparation_Comparisons.json'; publish(comparison_path,comparison_report)
    phase_blocks=publish_blocks(output,tasks,entries,references,run_manifest,binding,block_size)
    plan=sealed({'schema':SCHEMA,'campaign_id':'morris_full_20261222','scheduler_user':'fxa08040',
        'preparation_mode':mode,'binding':binding,'paths':paths,'catalog_sha256':run_manifest['identity_sha256'],
        'run_manifest_sha256':digest(paths['run_manifest']),'specification_sha256':content_hash(spec),
        'preview_identity_sha256':verified['summary']['complete_preview_identity_sha256'],
        'comparison_report_sha256':digest(comparison_path),
        'reference_keys_sha256':content_hash(list(references)),'counts':COUNTS,'phase_blocks':phase_blocks,
        'resources':{'account':'default','partition':'c23ms','cpus_per_task':1,'memory_mib':8192,'walltime_seconds':3600},
        'limits':{'max_tasks_per_block':block_size,'max_running_jobs':8,'max_fits':12720,'max_jobs':sum(len(v) for v in phase_blocks.values())},
        'retention':'all_full_fields_and_compact_diagnostics','retry_policy':'none',
        'reference_policy':'all_declared_references_terminal_first','execution_authorized':False})
    validate_plan(plan); publish(output/'Plan.json',plan)
    publish(output/'Preview_To_Actual_Bindings.json',{'preview_to_actual_reference_keys':mapping,
        'observation_identity_differences':observation_differences,
        'note':'Actual platform/source/environment identities; no cross-platform byte-equivalence claim'})
    report={'plan':str(output/'Plan.json'),'plan_file_sha256':digest(output/'Plan.json'),'identity_sha256':plan['identity_sha256'],
        'counts':COUNTS,'array_tasks':{k:len(v) for k,v in phase_blocks.items()},'wall_seconds':time.perf_counter()-started,
        'peak_process_rss_bytes':peak_rss_bytes(),'fits_performed':0,'preparation_mode':mode,
        'repeated_physical_candidate_states_retained':sum(n-1 for n in candidate_fits.values()),
        'observation_identity_difference_count':len(observation_differences),
        'physical_equivalence_difference_rows':len(physical_differences)}
    publish(output/'Preparation_Measurements.json',report)
    return report


def validate_plan(plan):
    import re
    check_seal(plan); campaign=campaign_for(plan)
    if (plan.get('counts')!=campaign.counts or plan.get('execution_authorized') is not False
            or plan.get('preparation_mode') not in ('runtime_bound','validation_only') or plan.get('retry_policy')!='none'
            or plan.get('reference_policy')!='all_declared_references_terminal_first'
            or plan.get('retention')!='all_full_fields_and_compact_diagnostics'):
        raise ValueError('Unknown full campaign scope/policy')
    resources,limits=plan['resources'],plan['limits']
    if (resources!={'account':'default','partition':'c23ms','cpus_per_task':1,'memory_mib':8192,'walltime_seconds':3600}
            or type(limits['max_running_jobs']) is not int or not 1<=limits['max_running_jobs']<=8 or limits['max_fits']!=campaign.fits):
        raise ValueError('Reviewed campaign resource ceilings exceeded')
    partition([],limits['max_tasks_per_block'])
    hashes=[plan[k] for k in ('catalog_sha256','run_manifest_sha256','specification_sha256','reference_keys_sha256')]
    if 'comparison_report_sha256' in plan:
        hashes.append(plan['comparison_report_sha256'])
    if plan['schema']==CASE_SCHEMA:
        from thesis_AHS.execution.native_case_blocks import validate_case_plan
        validate_case_plan(plan)
    for value in hashes+[plan['binding'][k] for k in BINDING_KEYS]:
        if not isinstance(value,str) or not re.fullmatch(r'[0-9a-f]{64}',value):
            raise ValueError('Exact campaign/source/runtime identity required')
    if not re.fullmatch(r'[0-9a-f]{40}',plan['binding']['source_commit']):
        raise ValueError('Exact reviewed source checkpoint required')
    cache_id=content_hash({k:plan['binding'][k] for k in BINDING_KEYS})
    if plan['binding']['cache_namespace']!=cache_id or cache_id not in plan['paths']['cache_root']:
        raise ValueError('Fresh bound cache namespace required')
    for value in plan['paths'].values():
        if not Path(value).is_absolute() or any(c in value for c in '\r\n\x00'):
            raise ValueError('Absolute safe campaign paths required')
    paths=[]
    if set(plan['phase_blocks'])!={'reference','candidate'}:
        raise ValueError('Exactly two declared phases required')
    for phase,blocks in plan['phase_blocks'].items():
        expected=[len(v) for v in partition(list(range(campaign.counts[phase])),limits['max_tasks_per_block'])]
        if [b['task_count'] for b in blocks]!=expected or [b['block_id'] for b in blocks]!=list(range(len(blocks))):
            raise ValueError('Exact contiguous bounded partition required')
        for b in blocks:
            if not Path(b['path']).is_absolute() or not re.fullmatch(r'[0-9a-f]{64}',b['sha256']):
                raise ValueError('Exact immutable shard binding required')
            paths.append(b['path'])
    if len(set(paths))!=len(paths) or limits['max_jobs']!=len(paths):
        raise ValueError('Duplicate block path or wrong job budget')
    return plan


def load_plan(path,expected_sha256=None):
    if expected_sha256 is not None and digest(path)!=expected_sha256:
        raise ValueError('Plan file changed')
    plan=validate_plan(read_json(path))
    if 'comparison_report_sha256' in plan:
        report=Path(plan['paths']['run_manifest']).with_name('Preparation_Comparisons.json')
        if digest(report)!=plan['comparison_report_sha256']:
            raise ValueError('Preparation comparison report changed')
    return plan


def verify_plan_runtime(plan,*,specification=None):
    from thesis_AHS.execution.native_campaign_worker import BoundManifestVerifier,configure_process
    if plan.get('preparation_mode')!='runtime_bound':
        raise PermissionError('Validation-only preparation cannot execute or submit')
    configure_process()
    verifier=BoundManifestVerifier({**plan['binding'],'paths':plan['paths']})
    verifier(read_json(plan['paths']['manifest']),specification if specification is not None else read_json(plan['paths']['specification']))
    return verifier


def load_shard(plan,phase,block_id):
    if phase not in ('reference','candidate') or type(block_id) is not int or not 0<=block_id<len(plan['phase_blocks'][phase]):
        raise ValueError('Undeclared array phase/index')
    desc=plan['phase_blocks'][phase][block_id]
    if digest(desc['path'])!=desc['sha256']:
        raise ValueError('Immutable block bytes changed')
    shard=read_json(desc['path']); check_seal(shard)
    if (shard['schema']!=campaign_for(plan).block_schema or shard['phase']!=phase or shard['block_id']!=block_id
            or shard['catalog_sha256']!=plan['catalog_sha256'] or shard['source_manifest_sha256']!=plan['binding']['source_manifest_sha256']
            or len(shard['tasks'])!=desc['task_count']):
        raise ValueError('Block/catalog/source identity differs')
    offset=0 if phase=='reference' else campaign_for(plan).reference
    start=offset+sum(d['task_count'] for d in plan['phase_blocks'][phase][:block_id])+1
    if ([t['slot'] for t in shard['tasks']]!=list(range(start,start+len(shard['tasks'])))
            or any(t['item']['kind']!=phase for t in shard['tasks'])):
        raise ValueError('Block fit slots or role differ')
    rows={(r['task']['experiment_id'],r['task']['run_id']):r for r in shard['rows']}
    refs={r['reference_key']:r for r in shard['references']}
    if len(rows)!=len(shard['rows']) or len(refs)!=len(shard['references']):
        raise ValueError('Duplicate row/reference in block')
    for t in shard['tasks']:
        row=rows[tuple(t['identity'])]; task=row['task']; ref=refs[task['reference_key']]
        if task['reference_binding']!=ref['binding'] or content_hash(ref['binding'])!=ref['reference_key']:
            raise ValueError('Within-platform observation/truth/grid reference binding differs')
        if t['item']!=(candidate_item(row) if phase=='candidate' else reference_item(ref)):
            raise ValueError('Block task differs from resolved binding')
    return shard


class ResolvedCatalog:
    """Detached ledger view; only state() resolves observations, never a fit."""
    def __init__(self,plan,rows,configurations,references,*,experiments=(),checker=None):
        self.manifest=read_json(plan['paths']['manifest']); self.specification=read_json(plan['paths']['specification'])
        self.source=plan['binding']['source_manifest_sha256']; self.identity=plan['catalog_sha256']
        check_seal(self.manifest,'manifest_sha256')
        if self.manifest['manifest_sha256']!=self.source or content_hash(self.specification)!=plan['specification_sha256']:
            raise ValueError('Catalog source/specification differs')
        self._rows={(r['task']['experiment_id'],r['task']['run_id']):r for r in rows}; self._configs=configurations
        self.references={r['reference_key']:r['binding'] for r in references}
        self.dependents={r['reference_key']:[tuple(r['representative'])] for r in references}
        self.experiments=list(experiments); self._checker=checker; self._last=None; self._unit_cache={}

    def verify_source(self):
        if self._checker:
            self._checker(self.manifest,self.specification)

    def task(self,experiment_id,run_id):
        if type(run_id) is not int or (experiment_id,run_id) not in self._rows:
            raise ValueError('Undeclared experiment/run ID')
        return deepcopy(self._rows[experiment_id,run_id]['task'])

    def state(self,experiment_id,run_id):
        from thesis_AHS.morris_campaign_v2 import resolve_state
        identity=experiment_id,run_id; task=self.task(*identity)
        if self._last is None or self._last[0]!=identity:
            expected=self._rows[identity]
            if 'row_kind' in expected:
                from thesis_AHS.execution.native_case_blocks import case_row,resolve_case_state
                state=resolve_case_state(self._configs[experiment_id],task['design_values'],expected['row_kind'],unit_cache=self._unit_cache)
                actual=case_row(state,run_id,self.manifest,**{k:expected[k] for k in ('case_id','row_kind','setting_id')})
            else:
                state=resolve_state(self._configs[experiment_id],task['design_values'],unit_cache=self._unit_cache)
                actual=compact_row(state,run_id,self.manifest)
            if actual!=expected:
                raise ValueError('Actual block state/observations/settings differs from immutable task')
            self._last=identity,state
        return deepcopy(self._last[1])

    def identities(self):
        return list(self._rows)

    def counts(self):
        return {'candidate_evaluations':len(self._rows),'unique_reference_evaluations':len(self.references),'experiments':len(self.experiments)}


def read_catalog(plan):
    """Full read-only merge view: no design generation or state resolution."""
    if digest(plan['paths']['run_manifest'])!=plan['run_manifest_sha256']:
        raise ValueError('Full run manifest changed')
    raw=read_json(plan['paths']['run_manifest']); check_seal(raw)
    if raw['schema']!=campaign_for(plan).run_schema or raw['identity_sha256']!=plan['catalog_sha256']:
        raise ValueError('Foreign full run manifest')
    entries=raw['experiments']
    return ResolvedCatalog(plan,[r for e in entries for r in e['entry']['rows']],
        {e['entry']['experiment_id']:e['entry']['configuration'] for e in entries},raw['references'],experiments=entries)


def controller_for_catalog(plan,catalog):
    from thesis_AHS.execution.paired_response_controller import Controller
    return Controller(catalog,Path(plan['paths']['output_root'])/'transactions')


def read_reference_barrier(plan):
    barrier=read_json(Path(plan['paths']['output_root'])/'Reference_Barrier.json'); check_seal(barrier)
    if (barrier.get('schema')!='task10b_full_reference_barrier_v1' or barrier['plan_identity_sha256']!=plan['identity_sha256']
            or barrier['catalog_sha256']!=plan['catalog_sha256'] or len(barrier['references'])!=campaign_for(plan).reference
            or content_hash(list(barrier['references']))!=plan['reference_keys_sha256']
            or any(r['outcome'] not in ('finite_complete','finite_incomplete','nongeological_failure') for r in barrier['references'].values())):
        raise ValueError('All declared references must be verified terminal first')
    return barrier


def build_reference_barrier(plan):
    catalog=read_catalog(plan); controller=controller_for_catalog(plan,catalog); accepted={}; issues=[]
    for key in catalog.references:
        item=controller.reference_item(key)
        try:
            result=controller.ledger.read(item,controller.reference_validator(key))
            if result is None:
                raise ValueError('missing terminal reference')
            marker_path=controller.ledger.item(item)/'accepted.json'; marker=read_json(marker_path)
            stage=marker_path.parent/'attempts'/f"{marker['generation']:04d}"/'stage'
            accepted[key]={'item':item,'accepted_sha256':digest(marker_path),'stage':str(stage),'outcome':controller.outcome(result['result'])}
        except (ValueError,KeyError,TypeError,OSError) as exc:
            issues.append({'reference_key':key,'reason':type(exc).__name__+': '+str(exc)})
    if issues:
        review=sealed({'schema':'task10b_reference_barrier_review_v1','plan_identity_sha256':plan['identity_sha256'],
            'verified':len(accepted),'missing_or_corrupt':issues,'automatic_retry':False})
        path=Path(plan['paths']['output_root'])/'reference_reviews'/utc_now().replace(':','-')/'Issues.json'
        publish(path,review); raise ValueError('Reference barrier refused; exact IDs saved: '+str(path))
    barrier=sealed({'schema':'task10b_full_reference_barrier_v1','plan_identity_sha256':plan['identity_sha256'],
        'catalog_sha256':plan['catalog_sha256'],'references':accepted,'terminal_counts':dict(Counter(r['outcome'] for r in accepted.values()))})
    publish(Path(plan['paths']['output_root'])/'Reference_Barrier.json',barrier)
    return read_reference_barrier(plan)


class BlockBudget:
    def __init__(self,plan,shard,declaration):
        self.root=Path(plan['paths']['output_root'])/'fit_ledger'
        self.tasks={content_hash({'catalog_index':0,**t['item']}):t for t in shard['tasks']}
        self.declaration=declaration

    def begin(self,task,backend):
        entry=self.tasks.get(content_hash(task))
        if entry is None:
            raise PermissionError('Fit outside declared block refused')
        slot=self.root/f"fit_{entry['slot']:06d}"
        slot.parent.mkdir(parents=True,exist_ok=True); slot.mkdir()
        publish(slot/'entered.json',{'task':task,'backend':backend,'declaration_sha256':self.declaration['identity_sha256'],
            'entered_at':utc_now(),'counts_against_budget':True})
        return slot


def native_block_controller(plan,shard,declaration,verifier):
    from thesis_AHS.execution.paired_response_controller import Controller
    from thesis_AHS.execution.native_campaign_worker import retain_native_evaluation
    from thesis_AHS.execution import run_response_case
    from unittest.mock import patch
    catalog=ResolvedCatalog(plan,shard['rows'],shard['configurations'],shard['references'],checker=verifier)
    barrier=read_reference_barrier(plan) if shard['phase']=='candidate' else None

    class BlockController(Controller):
        def __init__(self):
            super().__init__(catalog,Path(plan['paths']['output_root'])/'transactions')
            self.declaration={**declaration,**plan['binding'],'paths':plan['paths']}
            self.active=None; self.budget=BlockBudget(plan,shard,declaration)
            self.evaluator=lambda state,settings:retain_native_evaluation(self,state,settings)

        def _allowed(self):
            self.catalog.verify_source()

        def reference_state(self,key):
            if barrier is None:
                return super().reference_state(key)
            expected=barrier['references'][key]; item=self.reference_item(key)
            marker_path=self.ledger.item(item)/'accepted.json'
            if expected['item']!=item or digest(marker_path)!=expected['accepted_sha256']:
                raise ValueError('Matched accepted reference changed after barrier')
            result=self.ledger.read(item,self.reference_validator(key))
            if result is None:
                raise ValueError('Matched accepted reference absent')
            return self.outcome(result['result']),result['result']

        def run_task(self,entry):
            item=entry['item']; identity=tuple(entry['identity'])
            if self.ledger.attempts(item) or (self.ledger.item(item)/'accepted.json').exists():
                raise FileExistsError('Existing attempt/accepted evaluation; no automatic retry')
            self.active=({'catalog_index':0,**item},identity)
            try:
                with patch.object(run_response_case,'check_manifest',verifier):
                    if item['kind']=='reference':
                        return super().run_reference(item['reference_key'])
                    return super().run_candidate(*identity)
            finally:
                self.active=None
    return BlockController()


def run_block(plan_path,expected_sha256,declaration_path,declaration_sha256,phase,block_id):
    from hpc.native_morris_array import validate_authority,verify_array_allocation
    from thesis_AHS.execution.native_campaign_worker import peak_rss_bytes
    entered=time.perf_counter(); cpu=time.process_time(); plan=load_plan(plan_path,expected_sha256)
    if digest(declaration_path)!=declaration_sha256:
        raise ValueError('Authority file changed')
    declaration=read_json(declaration_path)
    validate_authority(declaration,plan,expected_sha256,require_authorized=True)
    shard=load_shard(plan,phase,block_id)
    verify_array_allocation(plan,phase,block_id,declaration,expected_sha256,declaration_sha256)
    verifier=verify_plan_runtime(plan); controller=native_block_controller(plan,shard,declaration,verifier)
    startup_seconds=time.perf_counter()-entered
    output=Path(plan['paths']['output_root'])/'blocks'/f'{phase}_{block_id:03d}'
    output.mkdir(parents=True,exist_ok=False)
    publish(output/'started.json',{'plan_identity_sha256':plan['identity_sha256'],'phase':phase,'block_id':block_id,
        'startup_wall_seconds':startup_seconds,'startup_cpu_seconds':time.process_time()-cpu,'startup_peak_process_rss_bytes':peak_rss_bytes()})
    completed=[]
    for entry in shard['tasks']:
        if digest(plan_path)!=expected_sha256 or digest(declaration_path)!=declaration_sha256:
            raise ValueError('Immutable campaign authority/plan changed')
        controller.run_task(entry); completed.append(entry['slot'])
    verifier(controller.catalog.manifest,controller.catalog.specification)
    publish(output/'completed.json',{'plan_identity_sha256':plan['identity_sha256'],'phase':phase,'block_id':block_id,
        'completed_slots':completed,'wall_seconds':time.perf_counter()-entered,'cpu_seconds':time.process_time()-cpu,
        'peak_process_rss_bytes':peak_rss_bytes(),'automatic_retry':False})
    return {'phase':phase,'block_id':block_id,'completed':len(completed)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare')
    for name in ('preview','manifest','runtime','dependency-lock','cache-binding','output','source-root'):
        prepare.add_argument('--'+name,required=True)
    prepare.add_argument('--python',default=sys.executable); prepare.add_argument('--block-size',type=int,default=100)
    barrier=sub.add_parser('barrier'); run=sub.add_parser('run')
    for command in (barrier,run):
        command.add_argument('--plan',required=True); command.add_argument('--plan-sha256',required=True)
    for name in ('declaration','declaration-sha256','phase'):
        run.add_argument('--'+name,required=True)
    run.add_argument('--block-id',required=True,type=int)
    run.add_argument('--execute-authorized',action='store_true',required=True)
    a=p.parse_args(argv)
    if a.command=='prepare':
        result=prepare_plan(a.preview,a.manifest,a.runtime,a.dependency_lock,a.cache_binding,a.output,
            source_root=a.source_root,python_path=a.python,block_size=a.block_size)
    elif a.command=='barrier':
        result=build_reference_barrier(load_plan(a.plan,a.plan_sha256))
        result={'references':len(result['references']),'identity_sha256':result['identity_sha256']}
    else:
        result=run_block(a.plan,a.plan_sha256,a.declaration,a.declaration_sha256,a.phase,a.block_id)
    import json
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
