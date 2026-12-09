"""Archive-path contracts only: no backend fits or replacement observations."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

import pytest
from validation import validate_reconstruction_feasibility as diagnostic


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


@pytest.fixture(autouse=True)
def forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Portability tests must not fit backend models')
    monkeypatch.setattr(diagnostic, 'run_interpolation_v2', forbidden)


@pytest.fixture
def reports(tmp_path):
    root = tmp_path/'retained reports'
    put(root/'Task4/exploratory_failure_input_record.json', {})
    source = root/'Task5/diagnostics'
    put(source/'validation_manifest.json', {'geological_candidate_cases': 2})
    put(source/'fit_log.json', [{'success': False, 'extraction': {'lower': 'absent'}}])
    put(source/'cases/good.json', {'summary': {'success': True}})
    put(source/'cases/failed.json', {'summary': {'success': False, 'method': 'ordinary_kriging'},
                                    'error': {'extraction': {'lower': 'absent'}}})
    (source/'cases/good.npz').write_bytes(b'retained field fixture; never evaluated')
    (source/'cases/ordinary_kriging_failure_1.npz').write_bytes(b'retained failure fixture; never evaluated')
    return root


@pytest.fixture
def declared(tmp_path, reports):
    output = tmp_path/'declared output'
    source = reports/'Task5/diagnostics/cases'
    inventory = []
    for case_id, array in [('good', 'good.npz'), ('failed', 'ordinary_kriging_failure_1.npz')]:
        inventory.append({'case_id': case_id, 'source_json': str(source/(case_id+'.json')),
                          'source_array': str(source/array),
                          'source_array_sha256': hashlib.sha256((source/array).read_bytes()).hexdigest()})
    put(output/'saved_task5_inventory.json', inventory)
    put(output/'diagnostic_plan.json', {'flagged_states': [{'source_experiment_id': 'historical_case'}]})
    archive = tmp_path/'historical archive'
    parent = archive/'morris_calibration_submission_v1/frozen_submission_verified/experiments/historical_case'
    put(parent/'configuration.json', {})
    (parent/'design.csv').write_text('run\n1\n', encoding='utf-8')
    return output, archive


def test_saved_preflight_accepts_explicit_paths_with_spaces(reports):
    assert [p.stem for p in diagnostic.preflight_saved_inputs(reports)] == ['failed', 'good']


@pytest.mark.parametrize('relative', [
    'Task4/exploratory_failure_input_record.json',
    'Task5/diagnostics/validation_manifest.json',
    'Task5/diagnostics/fit_log.json',
    'Task5/diagnostics/cases/good.npz',
    'Task5/diagnostics/cases/ordinary_kriging_failure_1.npz',
])
def test_missing_saved_input_is_explicit_and_never_replaced(reports, tmp_path, relative):
    (reports/relative).unlink()
    output = tmp_path/'must remain absent'
    with pytest.raises(FileNotFoundError, match='Required archived diagnostic input is missing') as error:
        diagnostic.saved_evidence(output, reports_root=reports)
    assert relative.split('/')[-1] in str(error.value)
    assert 'no replacement data' in str(error.value)
    assert not output.exists() and not (reports/relative).exists()


def test_incomplete_json_inventory_is_not_silently_accepted(reports):
    (reports/'Task5/diagnostics/cases/good.json').unlink()
    with pytest.raises(ValueError, match='expected 2, found 1'):
        diagnostic.preflight_saved_inputs(reports)


def test_failure_without_original_log_mapping_is_not_recreated(reports):
    put(reports/'Task5/diagnostics/fit_log.json', [])
    with pytest.raises(ValueError, match='no matching fit-log entry'):
        diagnostic.preflight_saved_inputs(reports)


def test_complete_run_preflight_is_read_only(reports, declared):
    output, archive = declared
    before = {p: p.read_bytes() for root in [reports, output, archive] for p in root.rglob('*') if p.is_file()}
    diagnostic.preflight_run_inputs(output, reports_root=reports, archive_root=archive)
    assert before == {p: p.read_bytes() for root in [reports, output, archive] for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('name', ['configuration.json', 'design.csv'])
def test_missing_parent_input_stops_before_runner(reports, declared, monkeypatch, name):
    output, archive = declared
    parent = archive/'morris_calibration_submission_v1/frozen_submission_verified/experiments/historical_case'
    (parent/name).unlink()
    monkeypatch.setattr(diagnostic, 'Runner', lambda *args: pytest.fail('Runner constructed before input checks'))
    with pytest.raises(FileNotFoundError, match=name):
        diagnostic.execute(output, reports_root=reports, archive_root=archive)
    assert not (output/'arrays').exists()


def test_changed_archived_field_rejected(reports, declared):
    output, archive = declared
    (reports/'Task5/diagnostics/cases/good.npz').write_bytes(b'changed field')
    with pytest.raises(ValueError, match='field hash changed'):
        diagnostic.preflight_run_inputs(output, reports_root=reports, archive_root=archive)


def test_incomplete_prepared_inventory_rejected(reports, declared):
    output, archive = declared
    put(output/'saved_task5_inventory.json', [])
    with pytest.raises(ValueError, match='inventory is incomplete'):
        diagnostic.preflight_run_inputs(output, reports_root=reports, archive_root=archive)


def test_prepare_missing_flags_creates_no_plan(tmp_path):
    output = tmp_path/'new output'
    with pytest.raises(FileNotFoundError, match='flagged_states.json'):
        diagnostic.prepare(output, archive_root=tmp_path/'missing archive')
    assert not output.exists()


@pytest.mark.parametrize('stage,option', [('prepare', '--archive-root'), ('saved', '--reports-root'), ('run', '--reports-root')])
def test_cli_requires_explicit_archive_roots(tmp_path, capsys, stage, option):
    with pytest.raises(SystemExit) as error:
        diagnostic.main([stage, '--output', str(tmp_path/'output')])
    assert error.value.code == 2 and option in capsys.readouterr().err


def test_cli_missing_input_is_informative(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        diagnostic.main(['prepare', '--archive-root', str(tmp_path/'absent'), '--output', str(tmp_path/'output')])
    assert error.value.code == 2
    assert 'Required archived diagnostic input is missing' in capsys.readouterr().err
    assert not (tmp_path/'output').exists()


def test_old_source_bound_plan_still_rejects_changed_script(tmp_path):
    relative = 'validation/validate_reconstruction_feasibility.py'
    historical = subprocess.check_output(['git', 'show', 'd4f78e6d290d3dfe938d59ace032fd73e49a29fb:'+relative])
    put(tmp_path/'diagnostic_plan.json', {'source_sha256': {relative: hashlib.sha256(historical).hexdigest()}})
    with pytest.raises(ValueError, match='Predeclared diagnostic sources changed'):
        diagnostic.Runner(tmp_path)
    assert not (tmp_path/'arrays').exists()


def test_scientific_functions_and_runner_are_ast_identical_to_checkpoint():
    relative = 'validation/validate_reconstruction_feasibility.py'
    historical = ast.parse(subprocess.check_output(['git', 'show', 'd4f78e6d290d3dfe938d59ace032fd73e49a29fb:'+relative]).decode('utf-8'))
    current = ast.parse(Path(diagnostic.__file__).read_text(encoding='utf-8'))
    names = ['crossings', 'profile_evidence', 'conditioning', 'pairing_outcome', 'reference_identity',
             'settings_for', 'materialize', 'panel_definitions', 'axes', 'Runner', 'query_same_fit',
             'grid_diagnostic', 'figures', 'run_panel']
    for name in names:
        old = next(n for n in historical.body if getattr(n, 'name', None) == name)
        new = next(n for n in current.body if getattr(n, 'name', None) == name)
        assert ast.dump(old) == ast.dump(new), name
    for name in ['ANGLES', 'METRICS', 'METHODS', 'SHARED', 'SOURCES']:
        def assignment(tree):
            return next(n for n in tree.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
        assert ast.dump(assignment(historical)) == ast.dump(assignment(current)), name


def test_prepare_empty_flags_is_not_replaced(tmp_path):
    archive = tmp_path/'archive'
    put(archive/'expanded_morris_v2/conditioning/flagged_states.json', [])
    output = tmp_path/'must remain absent'
    with pytest.raises(ValueError, match='flags are missing or empty'):
        diagnostic.prepare(output, archive_root=archive)
    assert not output.exists()


def test_run_missing_declared_flags_is_not_silently_omitted(reports, declared):
    output, archive = declared
    put(output/'diagnostic_plan.json', {'flagged_states': []})
    with pytest.raises(ValueError, match='flags are missing or empty'):
        diagnostic.preflight_run_inputs(output, reports_root=reports, archive_root=archive)
