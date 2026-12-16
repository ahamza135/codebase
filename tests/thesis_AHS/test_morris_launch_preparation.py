"""No-fit artifact preparation from frozen actual trajectory coordinates."""
from pathlib import Path
import pytest
from thesis_AHS.execution import prepare_morris_launch as launch
from thesis_AHS.execution.response_transactions import digest
from thesis_AHS.response_contract import VERSION, definitions, content_hash
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.storage import json_bytes, read_json


def test_prepare_independent_pilot_catalogs_declaration_and_reference_map(tmp_path,monkeypatch):
    calls=[]
    class NoFitManifestTestVerifier:
        def __init__(self,declaration):pass
        def __call__(self,*args):calls.append('source-check')
    monkeypatch.setattr(launch,'BoundManifestVerifier',NoFitManifestTestVerifier)
    fixture=Path(__file__).parent/'fixtures/morris_rep0_t01_coordinates.json'
    manifest={'head':'e'*40,'response_version':VERSION,'production_authorized':False,
        'scientific_ready_for_production':False,'definition_sha256':content_hash(definitions()),'environment':{'no_fit_test':True}}
    manifest['manifest_sha256']=content_hash(manifest)
    manifest_path=tmp_path/'manifest.json';manifest_path.write_bytes(json_bytes(manifest))
    runtime=tmp_path/'runtime.json';runtime.write_bytes(b'{"test_only":true}')
    lock=tmp_path/'lock';lock.write_bytes(b'reviewed lock test')
    inputs={'source_manifest_sha256':manifest['manifest_sha256'],'environment_sha256':content_hash(manifest['environment']),
            'dependency_lock_sha256':digest(lock),'installed_runtime_sha256':digest(runtime)}
    cache=tmp_path/content_hash(inputs);cache.mkdir()
    binding=tmp_path/'cache.json';binding.write_bytes(json_bytes({'identity':content_hash(inputs),'inputs':inputs,'path':str(cache)}))
    result=launch.prepare(fixture,manifest_path,runtime,binding,tmp_path/'pilot',source_root=tmp_path/'reviewed',
        python_path=tmp_path/'venv/bin/python',dependency_lock=lock,partition='c23ms',account='default')
    assert result['fits_performed']==0 and result['limits']=={'max_fits':424,'max_jobs':22,'max_tasks_per_chunk':20,'max_running_jobs':1}
    declaration=read_json(result['launch']);assert not any(declaration['authorization'].values())
    assert len(declaration['tasks'])==424 and len(set(t['reference_key'] for t in declaration['tasks'] if t['kind']=='reference'))==168
    assert len(list((tmp_path/'pilot').glob('Catalog_*.json')))==3
    assert len(read_json(tmp_path/'pilot/Reference_Identity_Map.json')['preview_reference_to_actual_reference'])==168
    assert calls and list(cache.iterdir())==[]
    with pytest.raises(FileExistsError):
        launch.prepare(fixture,manifest_path,runtime,binding,tmp_path/'pilot',source_root=tmp_path/'reviewed',
            python_path=tmp_path/'venv/bin/python',dependency_lock=lock,partition='c23ms',account='default')


def test_fit_authority_cannot_be_enabled_without_named_review(tmp_path):
    with pytest.raises(PermissionError,match='authorization ID'):
        launch.prepare('unread','unread','unread','unread',tmp_path/'unwritten',source_root='unread',
            python_path='unread',dependency_lock='unread',partition='c23ms',account='default',fits_authorized=True)
    assert not (tmp_path/'unwritten').exists()
