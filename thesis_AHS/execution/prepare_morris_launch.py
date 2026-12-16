"""Prepare the actual Morris subset for a reviewed Linux checkpoint; no fits."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import sys

from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.execution.native_campaign_worker import (BoundManifestVerifier, declared_catalog_tasks,
    validate_declaration, verify_morris_catalogs)
from thesis_AHS.execution.prepare_morris_pilot import execution_catalog_inputs
from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import Catalog, make_development_catalog, check_seal, sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import read_json


def prepare(selection_path, manifest_path, runtime_path, cache_binding_path, output, *,
            source_root, python_path, dependency_lock, partition, account, memory_mib=8192,
            walltime_seconds=3600, chunk_size=20, fits_authorized=False,
            scheduler_authorized=False, authorization_id=None):
    if type(chunk_size) is not int or not 1<=chunk_size<=20:
        raise ValueError('Bounded sequential chunk size 1..20 required')
    if (fits_authorized or scheduler_authorized) and not authorization_id:
        raise PermissionError('An explicit reviewed user authorization ID is required')
    selection_path=Path(selection_path).resolve();selection=read_json(selection_path);check_seal(selection)
    manifest_path=Path(manifest_path).resolve();manifest=read_json(manifest_path)
    runtime_path=Path(runtime_path).resolve();cache=read_json(cache_binding_path)
    output=Path(output).resolve()
    spec=proposed_specification()
    base={'schema':'task10b_native_launch_v1','scope':'native_morris_pilot','campaign_id':'morris-rep0-t01',
        'scheduler_user':'fxa08040','source_commit':manifest['head'],
        'source_manifest_sha256':manifest['manifest_sha256'],'environment_sha256':content_hash(manifest['environment']),
        'dependency_lock_sha256':digest(dependency_lock),'installed_runtime_sha256':digest(runtime_path),
        'morris_selection_sha256':selection['identity_sha256'],'morris_selection_file_sha256':digest(selection_path),
        'paths':{'source_root':str(Path(source_root).resolve()),'python':str(Path(python_path).absolute()),
            'manifest':str(manifest_path),'specification':str(output/'Specification.json'),
            'catalog':[str(output/f'Catalog_{i}.json') for i in range(3)],'output_root':str(output/'results'),
            'declaration':str(output/'Launch.json'),'chunk_root':str(output/'chunks'),'logs':str(output/'logs'),
            'dependency_lock':str(Path(dependency_lock).resolve()),'installed_runtime':str(runtime_path),
            'cache_root':cache['path'],'morris_selection':str(selection_path)},
        'resources':{'partition':partition,'account':account,'cpus_per_task':1,'memory_mib':memory_mib,'walltime_seconds':walltime_seconds},
        'limits':{'max_jobs':math.ceil(selection['counts']['unique_reference_evaluations']/chunk_size)+math.ceil(256/chunk_size),
            'max_fits':selection['counts']['declared_task_fit_cap'],'max_tasks_per_chunk':chunk_size,'max_running_jobs':1},
        'retry_policy':'none','reference_policy':'all_declared_references_terminal_first',
        'authorization':{'fits':bool(fits_authorized),'scheduler':bool(scheduler_authorized),'production':False},
        'authorization_id':authorization_id,'interpretation':'diagnostic actual Morris subset, no final rankings or automatic production reuse'}
    base['cache_namespace']=content_hash({k:base[k] for k in ('source_manifest_sha256','environment_sha256','dependency_lock_sha256','installed_runtime_sha256')})
    if cache.get('identity')!=base['cache_namespace'] or cache.get('inputs')!={k:base[k] for k in ('source_manifest_sha256','environment_sha256','dependency_lock_sha256','installed_runtime_sha256')}:
        raise ValueError('Successor cache binding does not match actual source/environment/locks/runtime')
    verifier=BoundManifestVerifier(base)
    inputs=execution_catalog_inputs(selection)
    groups=[inputs[:1],inputs[1:4],inputs[4:7]]
    catalogs=[];raws=[]
    for group in groups:
        raw=make_development_catalog(group,manifest,spec)
        catalogs.append(Catalog(raw,manifest,spec,manifest_checker=verifier));raws.append(raw)
    mapping=verify_morris_catalogs(selection,catalogs)
    base['catalog_sha256']=[c.identity for c in catalogs]
    base['tasks']=declared_catalog_tasks(catalogs,base['paths']['output_root'])
    declaration=sealed(base);validate_declaration(declaration)
    output.mkdir(parents=True,exist_ok=False)
    for directory in ('chunks','logs'): (output/directory).mkdir()
    publish(output/'Specification.json',spec)
    for i,raw in enumerate(raws):publish(output/f'Catalog_{i}.json',raw)
    publish(output/'Reference_Identity_Map.json',{'source_selection_sha256':selection['identity_sha256'],
        'actual_source_manifest_sha256':manifest['manifest_sha256'],'preview_reference_to_actual_reference':mapping,
        'note':'new actual Linux provenance, not relabelled Windows identity or numerical certification'})
    publish(output/'Launch.json',declaration)
    return {'launch':str(output/'Launch.json'),'launch_file_sha256':digest(output/'Launch.json'),
        'declaration_sha256':declaration['identity_sha256'],'counts':selection['counts'],'limits':base['limits'],
        'resources':base['resources'],'fits_performed':0,'authorization':base['authorization']}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('selection','manifest','runtime','cache-binding','output','source-root','dependency-lock','partition','account'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--python',default=sys.executable);p.add_argument('--memory-mib',type=int,default=8192)
    p.add_argument('--walltime-seconds',type=int,default=3600);p.add_argument('--chunk-size',type=int,default=20)
    p.add_argument('--authorize-fits',action='store_true');p.add_argument('--authorize-scheduler',action='store_true')
    p.add_argument('--authorization-id')
    a=p.parse_args()
    import json
    print(json.dumps(prepare(a.selection,a.manifest,a.runtime,a.cache_binding,a.output,source_root=a.source_root,
        python_path=a.python,dependency_lock=a.dependency_lock,partition=a.partition,account=a.account,
        memory_mib=a.memory_mib,walltime_seconds=a.walltime_seconds,chunk_size=a.chunk_size,
        fits_authorized=a.authorize_fits,scheduler_authorized=a.authorize_scheduler,authorization_id=a.authorization_id),indent=2))
if __name__=='__main__':main()
