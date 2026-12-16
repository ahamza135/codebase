"""Actual-design pilot integration with no evaluators, fits or new fields."""
from copy import deepcopy
from pathlib import Path
import pytest
from thesis_AHS.execution import native_campaign_worker as worker
from thesis_AHS.execution.prepare_morris_pilot import execution_catalog_inputs
from thesis_AHS.native_response_catalog import Catalog, make_development_catalog, sealed
from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.response_contract import VERSION, definitions, content_hash
from thesis_AHS.storage import read_json

SELECTION=Path(__file__).parent/'fixtures/morris_rep0_t01_coordinates.json'

@pytest.fixture(scope='module')
def real_selection():return read_json(SELECTION)

@pytest.fixture(scope='module')
def catalogs(real_selection):
    manifest={'response_version':VERSION,'production_authorized':False,'scientific_ready_for_production':False,
        'definition_sha256':content_hash(definitions()),'environment':{'no_fit_test':True}}
    manifest['manifest_sha256']=content_hash(manifest)
    inputs=execution_catalog_inputs(real_selection);spec=proposed_specification()
    return [Catalog(make_development_catalog(group,manifest,spec),manifest,spec,manifest_checker=lambda *a:None)
        for group in (inputs[:1],inputs[1:4],inputs[4:7])]


def test_original_selected_trajectories_bind_real_worker_ids_without_sampling(real_selection,catalogs,monkeypatch):
    from thesis_AHS import morris_campaign
    monkeypatch.setattr(morris_campaign,'generate_morris',lambda *a,**k:(_ for _ in ()).throw(AssertionError('resampling forbidden')))
    mapping=worker.verify_morris_catalogs(real_selection,catalogs)
    tasks=worker.declared_catalog_tasks(catalogs,'/isolated/results')
    assert len(mapping)==168 and len(set(mapping.values()))==168
    assert len(tasks)==424 and [t['kind'] for t in tasks]==['reference']*168+['candidate']*256
    assert sum(c.counts()['candidate_evaluations'] for c in catalogs)==256


@pytest.mark.parametrize('mutation',['rows','trajectory','configuration','reference_group'])
def test_pilot_reordering_or_changed_reference_group_refused(real_selection,catalogs,mutation):
    selection=deepcopy(real_selection)
    if mutation=='rows':selection['experiments'][0]['rows'].reverse()
    if mutation=='trajectory':selection['trajectory_indices']=[1,2]
    if mutation=='configuration':selection['experiments'][0]['configuration']['grid']['resolution']=[2,2,2]
    if mutation=='reference_group':selection['experiments'][0]['rows'][1]['reference_key']=selection['experiments'][0]['rows'][-1]['reference_key']
    with pytest.raises(ValueError):worker.verify_morris_catalogs(sealed(selection),catalogs)


def test_new_morris_scope_is_separate_from_optional_fourteen_fit_panel(real_selection,catalogs,tmp_path):
    tasks=worker.declared_catalog_tasks(catalogs,str(tmp_path/'results'))
    paths={k:str(tmp_path/k) for k in ('source_root','python','manifest','specification','output_root','declaration','chunk_root','logs','dependency_lock','installed_runtime','morris_selection')}
    paths['catalog']=[str(tmp_path/f'Catalog_{i}.json') for i in range(3)]
    d={'schema':worker.SCHEMA,'scope':'native_morris_pilot','campaign_id':'morris-test','scheduler_user':'fxa08040',
        'source_commit':'e'*40,'catalog_sha256':[c.identity for c in catalogs],'source_manifest_sha256':'a'*64,
        'environment_sha256':'b'*64,'dependency_lock_sha256':'c'*64,'installed_runtime_sha256':'d'*64,
        'morris_selection_sha256':real_selection['identity_sha256'],'morris_selection_file_sha256':'f'*64,
        'paths':paths,'tasks':tasks,'retry_policy':'none','reference_policy':'all_declared_references_terminal_first',
        'authorization':{'fits':False,'scheduler':False,'production':False},
        'resources':{'partition':'c23ms','account':'default','cpus_per_task':1,'memory_mib':8192,'walltime_seconds':3600},
        'limits':{'max_jobs':22,'max_fits':424,'max_tasks_per_chunk':20,'max_running_jobs':1}}
    d['cache_namespace']=content_hash({k:d[k] for k in ('source_manifest_sha256','environment_sha256','dependency_lock_sha256','installed_runtime_sha256')})
    d['paths']['cache_root']=str(tmp_path/d['cache_namespace']);d=sealed(d)
    assert worker.validate_declaration(d)==d
    with pytest.raises(PermissionError):worker.validate_declaration(d,require_authorized=True)
    wrong=deepcopy(d);wrong['scope']='native_pilot'
    with pytest.raises(ValueError):worker.validate_declaration(sealed(wrong))
    from hpc.native_slurm import _resource_check
    linux=deepcopy(d)
    for key in ('source_root','python','output_root','declaration','chunk_root','logs','cache_root'):linux['paths'][key]='/state/'+key
    _resource_check(sealed(linux))
    linux['limits']['max_fits']=513
    with pytest.raises(ValueError,match='Morris pilot'):_resource_check(sealed(linux))
