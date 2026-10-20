"""Operational execution tests use a fake worker, never new geological studies."""

from copy import deepcopy
import csv
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from thesis_AHS.configuration import load_configuration
from thesis_AHS.design import generate_design
from thesis_AHS.evaluation import CaseMetrics
from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.execution.merge_results import IncompleteExperimentError, merge_results
from thesis_AHS.execution.run_local import run_local
from thesis_AHS.execution.run_single_case import run_single_case
from thesis_AHS.storage import (
    ExperimentValidationError, atomic_write, expected_parameters, json_bytes,
    load_experiment, read_design, read_json, result_path, run_lock,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/morris_gentle_fold.json"
SINGLE = importlib.import_module("thesis_AHS.execution.run_single_case")


def fake_worker(configuration, values):
    selections = configuration["parameters"]
    row = {item["name"]: values[item["name"]] if item["active"] else item["value"] for item in selections}
    _, design, physical = expected_parameters(configuration, row)
    return SimpleNamespace(
        scenario=configuration["scenario"], interpolation_method=configuration["interpolation"]["method"],
        kernel=configuration["interpolation"]["settings"]["kernel"], design_parameters=design,
        physical_parameters=physical, sampling_seed=configuration["sampling"]["seed"], n_xy_points=25,
        interpolation_settings={**configuration["interpolation"]["settings"], "smoothing": physical["smoothing"]},
        grid_extent=tuple(configuration["grid"]["extent"]), grid_resolution=tuple(configuration["grid"]["resolution"]),
        interface_tolerance=configuration["evaluation"]["interface_tolerance"],
        metrics=CaseMetrics(0.1, 0.2, 80.0, 0.3, 0.4, 90.0, 85.0, 99.0, 0.2, 0.3),
    )


@pytest.fixture
def prepared(tmp_path):
    return prepare_experiment(CONFIG, tmp_path / "experiment")


@pytest.fixture
def mocked_worker(monkeypatch):
    calls = []
    def worker(configuration, values):
        calls.append(deepcopy(values))
        return fake_worker(configuration, values)
    monkeypatch.setattr(SINGLE, "_evaluate_case", worker)
    return calls


def test_preparation_freezes_deterministic_design_without_running_models(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Preparation attempted geological execution.")
    monkeypatch.setattr(SINGLE, "_evaluate_case", forbidden)
    first = prepare_experiment(CONFIG, tmp_path / "first")
    second = prepare_experiment(CONFIG, tmp_path / "second")
    assert (first / "design.csv").read_bytes() == (second / "design.csv").read_bytes()
    assert (first / "configuration.json").read_bytes() == (second / "configuration.json").read_bytes()
    experiment = load_experiment(first, verify_environment=True)
    assert len(read_design(experiment)) == 40
    assert experiment.manifest["problem"] == {
        "num_vars": 3, "names": ["log10_smoothing", "delta", "sampling_sigma"],
        "bounds": [[2.0, 5.0], [150.0, 300.0], [0.0, 0.4]],
    }
    assert experiment.manifest["experiment_fingerprint"] == load_experiment(second).manifest["experiment_fingerprint"]
    saved = pd.read_csv(first / "design.csv")
    baseline = pd.read_csv(ROOT / "tests/thesis_AHS/fixtures/morris_gentle_fold_design.csv")
    np.testing.assert_allclose(saved.to_numpy(), baseline.to_numpy(), rtol=0, atol=1e-14)
    assert list((first / "runs").iterdir()) == []
    assert not (first / "merged").exists()
    with pytest.raises(FileExistsError):
        prepare_experiment(CONFIG, first)


def test_design_seed_zero_is_deterministic_and_global_rng_is_preserved():
    config = load_configuration(CONFIG)
    config["sensitivity"]["design_seed"] = 0
    before = np.random.get_state()
    _, first = generate_design(config)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
    np.random.seed(918)
    try:
        _, second = generate_design(config)
    finally:
        np.random.set_state(before)
    assert first == second


def test_invalid_preparation_creates_no_experiment(tmp_path):
    config = load_configuration(CONFIG)
    config["grid"]["resolution"] = [50, 0, 50]
    source = tmp_path / "bad.json"
    source.write_bytes(json_bytes(config))
    with pytest.raises(ValueError):
        prepare_experiment(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_single_run_structure_runtime_and_explicit_resume(prepared, mocked_worker):
    before_design = (prepared / "design.csv").read_bytes()
    outcome = run_single_case(prepared, 17)
    assert outcome.action == "executed" and outcome.record["status"] == "success"
    record = read_json(prepared / "runs/run_0017.json")
    assert record == outcome.record
    assert record["run_id"] == 17 and record["attempt"] == 1
    assert record["previous_attempts"] == [] and record["error"] is None
    assert record["runtime_seconds"] >= 0
    assert len(record["metrics"]) == 10
    assert record["n_xy_points"] == 25
    assert len(list((prepared / "runs").glob("*.json"))) == 1
    assert not (prepared / "runs.csv").exists() and not (prepared / "merged").exists()
    original = (prepared / "runs/run_0017.json").read_bytes()
    with pytest.raises(FileExistsError, match="--resume"):
        run_single_case(prepared, 17)
    skipped = run_single_case(prepared, 17, resume=True)
    assert skipped.action == "skipped" and len(mocked_worker) == 1
    assert (prepared / "runs/run_0017.json").read_bytes() == original
    assert (prepared / "design.csv").read_bytes() == before_design
    assert not list(prepared.rglob("*.tmp")) and not list(prepared.glob(".locks/*.lock"))


@pytest.mark.parametrize("run_id", [0, 41, True, "17"])
def test_unknown_run_does_not_create_a_result(prepared, mocked_worker, run_id):
    with pytest.raises(ExperimentValidationError):
        run_single_case(prepared, run_id)
    assert mocked_worker == [] and not list((prepared / "runs").iterdir())


def test_failed_run_is_recorded_and_requires_explicit_retry(prepared, monkeypatch):
    def fail(*args):
        raise RuntimeError("Deliberate worker failure in operational test")
    monkeypatch.setattr(SINGLE, "_evaluate_case", fail)
    failed = run_single_case(prepared, 3)
    assert failed.record["status"] == "failed"
    assert failed.record["metrics"] is None and failed.record["n_xy_points"] is None
    assert failed.record["error"]["type"] == "RuntimeError"
    assert "Deliberate worker failure" in failed.record["error"]["traceback"]
    old = (prepared / "runs/run_0003.json").read_bytes()
    assert run_single_case(prepared, 3, resume=True).action == "failed_existing"
    assert (prepared / "runs/run_0003.json").read_bytes() == old
    with pytest.raises(FileExistsError, match="--retry-failed"):
        run_single_case(prepared, 3)
    monkeypatch.setattr(SINGLE, "_evaluate_case", fake_worker)
    retried = run_single_case(prepared, 3, retry_failed=True)
    assert retried.record["status"] == "success" and retried.record["attempt"] == 2
    assert retried.record["previous_attempts"][0]["error"] == failed.record["error"]
    assert len(list((prepared / "runs").glob("*.json"))) == 1


def test_local_runner_executes_only_missing_runs_and_resumes(prepared, mocked_worker):
    run_single_case(prepared, 30)
    run_single_case(prepared, 7)
    messages = []
    summary = run_local(prepared, progress=messages.append)
    assert summary == {"executed": 38, "skipped": 2, "failed": 0, "blocked": 0}
    assert len(mocked_worker) == 40
    assert len(list((prepared / "runs").glob("*.json"))) == 40
    assert "[40/40]" in messages[-2]
    assert run_local(prepared, progress=messages.append) == {"executed": 0, "skipped": 40, "failed": 0, "blocked": 0}
    assert len(mocked_worker) == 40 and not (prepared / "runs.csv").exists()


def test_complete_merge_uses_design_order_and_preserves_float_values(prepared, mocked_worker):
    for run_id in reversed(range(1, 41)):
        run_single_case(prepared, run_id)
    report = merge_results(prepared)
    assert report.path.name == "runs.csv" and not report.missing and not report.failed
    assert report.run_ids == tuple(range(1, 41))
    with report.path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["run"]) for row in rows] == list(range(1, 41))
    for row in rows:
        record = read_json(prepared / "runs" / f"run_{int(row['run']):04d}.json")
        for key, value in {**record["design_parameters"], **record["physical_parameters"], **record["metrics"]}.items():
            assert float(row[key]) == value


def test_missing_and_failed_results_block_complete_merge(prepared, mocked_worker, monkeypatch):
    run_single_case(prepared, 7)
    def fail(*args):
        raise ValueError("Deliberate test failure")
    monkeypatch.setattr(SINGLE, "_evaluate_case", fail)
    run_single_case(prepared, 13)
    with pytest.raises(IncompleteExperimentError) as caught:
        merge_results(prepared)
    assert caught.value.failed == (13,)
    assert caught.value.missing == tuple(run for run in range(1, 41) if run not in (7, 13))
    assert not (prepared / "merged").exists()
    preview = merge_results(prepared, allow_incomplete=True)
    assert preview.path.name == "partial_runs.csv" and preview.run_ids == (7,)
    assert preview.failed == (13,) and not (prepared / "merged/runs.csv").exists()


def test_duplicate_result_is_rejected_even_for_partial_merge(prepared, mocked_worker):
    run_single_case(prepared, 1)
    shutil.copyfile(prepared / "runs/run_0001.json", prepared / "runs/duplicate.json")
    with pytest.raises(ExperimentValidationError, match="Duplicate result"):
        merge_results(prepared, allow_incomplete=True)


@pytest.mark.parametrize("path, value", [
    (("experiment_id",), "foreign_experiment"),
    (("experiment_fingerprint",), "foreign_fingerprint"),
    (("run_id",), 41),
    (("scenario",), "tight_fold"),
    (("design_parameters", "delta"), 199.0),
    (("physical_parameters", "smoothing"), 999.0),
    (("sampling_seed",), 1),
    (("metrics", "mean_rmse"), None),
    (("runtime_seconds",), -1),
])
def test_mismatched_or_invalid_result_is_never_skipped_or_merged(prepared, mocked_worker, path, value):
    run_single_case(prepared, 1)
    filename = prepared / "runs/run_0001.json"
    record = read_json(filename)
    destination = record
    for key in path[:-1]:
        destination = destination[key]
    destination[path[-1]] = value
    atomic_write(filename, json_bytes(record), replace=True)
    with pytest.raises(ExperimentValidationError):
        run_single_case(prepared, 1, resume=True)
    with pytest.raises(ExperimentValidationError):
        merge_results(prepared, allow_incomplete=True)
    assert not (prepared / "merged").exists()


@pytest.mark.parametrize("filename", ["configuration.json", "design.csv"])
def test_frozen_input_changes_are_detected(prepared, mocked_worker, filename):
    path = prepared / filename
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ExperimentValidationError, match="hash mismatch"):
        run_single_case(prepared, 1)
    assert mocked_worker == []


def test_run_lock_prevents_competing_execution(prepared, mocked_worker):
    experiment = load_experiment(prepared)
    with run_lock(experiment, 1):
        with pytest.raises(FileExistsError, match="locked"):
            run_single_case(prepared, 1)
    assert mocked_worker == []
    run_single_case(prepared, 1)
    assert len(mocked_worker) == 1


def test_failed_atomic_publication_keeps_previous_file_and_removes_temporary(tmp_path, monkeypatch):
    storage = importlib.import_module("thesis_AHS.storage")
    path = tmp_path / "result.json"
    path.write_bytes(b"original")
    def fail(*args):
        raise OSError("Deliberate replacement failure")
    monkeypatch.setattr(storage.os, "replace", fail)
    with pytest.raises(OSError):
        atomic_write(path, b"new", replace=True)
    assert path.read_bytes() == b"original"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["result.json"]


def test_run_id_execution_imports_no_salib_and_never_regenerates_design(prepared):
    code = '''
import builtins, importlib, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'SALib' or name.startswith('SALib.'):
        raise AssertionError('Run execution must not import SALib')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
module = importlib.import_module('thesis_AHS.execution.run_single_case')
def controlled_failure(*args):
    raise RuntimeError('test-only worker substitute')
module._evaluate_case = controlled_failure
result = module.run_single_case(sys.argv[1], 1)
assert result.record['status'] == 'failed'
assert result.record['error']['type'] == 'RuntimeError'
assert 'SALib' not in sys.modules
'''
    before = (prepared / "design.csv").read_bytes()
    subprocess.run([sys.executable, "-B", "-c", code, str(prepared)], cwd=ROOT, check=True, capture_output=True, text=True)
    assert (prepared / "design.csv").read_bytes() == before


def test_preparation_imports_no_wbgeo(tmp_path):
    code = (
        "import sys; from thesis_AHS.execution.prepare import prepare_experiment; "
        "prepare_experiment(sys.argv[1], sys.argv[2]); "
        "assert not any(n == 'core' or n.startswith('core.') for n in sys.modules)"
    )
    subprocess.run([sys.executable, "-B", "-c", code, str(CONFIG), str(tmp_path / "no_models")], cwd=ROOT, check=True, capture_output=True, text=True)
