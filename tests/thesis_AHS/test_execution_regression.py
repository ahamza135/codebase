"""Real gentle-fold cases: saved JSON and merged CSV must equal the worker exactly."""

import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.execution.run_single_case import run_single_case
from thesis_AHS.execution.merge_results import merge_results
from thesis_AHS.model import evaluate_case
from thesis_AHS.storage import expected_parameters, load_experiment, read_design, read_json


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def executed_experiment(tmp_path_factory):
    directory = prepare_experiment(ROOT / "configs/morris_gentle_fold.json", tmp_path_factory.mktemp("execution_regression") / "experiment")
    # Deliberately complete neither in design order nor in sorted run-ID order.
    for run_id in (30, 7, 13):
        outcome = run_single_case(directory, run_id)
        assert outcome.record["status"] == "success", outcome.record["error"]
    return directory


@pytest.mark.parametrize("run_id", [7, 13, 30])
def test_json_and_merged_metrics_equal_phase2_worker_exactly(executed_experiment, run_id):
    experiment = load_experiment(executed_experiment)
    row = read_design(experiment, run_id=run_id)
    active, design, physical = expected_parameters(experiment.configuration, row)
    direct = evaluate_case(experiment.configuration, active, include_artifacts=False)
    record = read_json(executed_experiment / "runs" / f"run_{run_id:04d}.json")
    assert record["design_parameters"] == design == direct.design_parameters
    assert record["physical_parameters"] == physical == direct.physical_parameters
    assert record["metrics"] == asdict(direct.metrics)
    assert record["n_xy_points"] == direct.n_xy_points
    report = merge_results(executed_experiment, allow_incomplete=True)
    assert report.run_ids == (7, 13, 30)
    assert len(report.missing) == 37 and not report.failed
    with report.path.open(newline="", encoding="utf-8") as stream:
        merged = {int(item["run"]): item for item in csv.DictReader(stream)}
    for name, value in {**design, **physical, **record["metrics"]}.items():
        assert float(merged[run_id][name]) == value
    baseline = pd.read_csv(ROOT / "tests/thesis_AHS/fixtures/morris_gentle_fold_runs.csv").set_index("run").loc[run_id]
    assert record["n_xy_points"] == int(baseline["n_xy_points"])
    for name, value in record["metrics"].items():
        np.testing.assert_allclose(value, baseline[name], rtol=0, atol=1e-12)
    print(f"\nRun {run_id}: JSON vs worker = 0; merged CSV vs JSON = 0 for all numerical fields.")


def test_real_resume_preserves_existing_json_bytes(executed_experiment):
    path = executed_experiment / "runs/run_0007.json"
    before = path.read_bytes()
    outcome = run_single_case(executed_experiment, 7, resume=True)
    assert outcome.action == "skipped" and path.read_bytes() == before
