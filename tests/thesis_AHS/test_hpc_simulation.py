"""Complete shuffled execution/merge/analysis simulation with a fake worker.

Real shell-task numerical regression is also demonstrated in the Phase 5 example.
This test avoids adding 40 more geological model evaluations to every test run.
"""

import importlib

import pandas as pd

from test_execution import fake_worker
from thesis_AHS.execution.analyze_results import analyze_results
from thesis_AHS.execution.inspect_results import inspect_results
from thesis_AHS.execution.merge_results import merge_results
from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.execution.run_single_case import run_single_case
from thesis_AHS.storage import read_json


def test_shuffled_independent_runs_merge_and_analyze_without_scheduler(tmp_path, monkeypatch):
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    directory = prepare_experiment(root / "configs/morris_gentle_fold.json", tmp_path / "simulation")
    module = importlib.import_module("thesis_AHS.execution.run_single_case")
    monkeypatch.setattr(module, "_evaluate_case", fake_worker)
    # Deterministic shuffled order, with every ID executed independently.
    order = [30, 7, 13] + [run_id for run_id in reversed(range(1, 41)) if run_id not in (30, 7, 13)]
    for run_id in order:
        assert run_single_case(directory, run_id).record["status"] == "success"
    assert inspect_results(directory)["pending_run_ids"] == []
    assert run_single_case(directory, 30, resume=True).action == "skipped"
    merged = merge_results(directory)
    assert merged.run_ids == tuple(range(1, 41))
    output = analyze_results(directory)
    assert len(output.result.inputs.runs) == 40
    for row in output.result.inputs.runs.to_dict(orient="records"):
        record = read_json(directory / "runs" / f"run_{row['run']:04d}.json")
        assert all(row[name] == value for name, value in record["metrics"].items())
    # The fake worker supplies constant responses; no numerical effects are
    # introduced by completion order, storage or the shared analysis layer.
    assert (output.result.rankings["mu_star"] == 0).all()
    assert (output.result.relative_importance["relative_mu_star"] == 0).all()
    assert len(output.figures) == 9
