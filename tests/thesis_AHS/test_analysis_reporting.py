"""Validation, reporting directions, ties, timing, and noninteractive figures."""

from copy import deepcopy
import csv
from dataclasses import replace
import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from test_analysis_regression import create_historical_experiment
from thesis_AHS.execution.analyze_results import analyze_results
from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.reporting import best_worst_runs, execution_summary, response_summary, write_reports
from thesis_AHS.responses import RESPONSES
from thesis_AHS.sensitivity import add_relative_importance, analyze_morris, load_analysis_inputs
from thesis_AHS.storage import ExperimentValidationError, atomic_write, csv_bytes
from thesis_AHS.visualization import NORMALIZATION_LABEL, write_sensitivity_figures


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    directory = create_historical_experiment(tmp_path_factory.mktemp("shared_reports") / "experiment", "gentle_fold")
    return analyze_morris(load_analysis_inputs(directory))


@pytest.fixture
def mutable_experiment(tmp_path):
    directory = create_historical_experiment(tmp_path / "experiment", "gentle_fold")
    with (directory / "merged/runs.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return directory, rows


def test_responses_keep_existing_columns_labels_and_directions():
    assert RESPONSES["interface_match"].column == "quality_mean_percent"
    assert RESPONSES["lithology_match"].column == "lithology_match_percent"
    assert [response.direction for response in RESPONSES.values()] == [
        "higher_is_better", "higher_is_better", "lower_is_better", "lower_is_better",
    ]


def test_best_and_worst_respect_each_response_direction_and_sample_std(result):
    extremes = best_worst_runs(result)
    summaries = response_summary(result).set_index("response")
    for name, response in RESPONSES.items():
        measured = result.inputs.runs[response.column]
        subset = extremes.loc[extremes["response"] == name].set_index("selection")
        best, worst = (measured.max(), measured.min()) if response.direction == "higher_is_better" else (measured.min(), measured.max())
        assert subset.loc["best", "metric_value"] == best
        assert subset.loc["worst", "metric_value"] == worst
        for selection in ("best", "worst"):
            chosen = result.inputs.runs.set_index("run").loc[subset.loc[selection, "run"]]
            for parameter in ("log10_smoothing", "delta", "sampling_sigma", "smoothing"):
                assert subset.loc[selection, parameter] == chosen[parameter]
        assert summaries.loc[name, "standard_deviation"] == measured.std(ddof=1)
        assert summaries.loc[name, "count"] == 40
        assert summaries.loc[name, "range"] == measured.max() - measured.min()


def test_extreme_ties_are_explicit_and_choose_lowest_run_id(result):
    inputs = replace(result.inputs, runs=result.inputs.runs.copy())
    inputs.runs["quality_mean_percent"] = 50.0
    extremes = best_worst_runs(replace(result, inputs=inputs))
    subset = extremes.loc[extremes["response"] == "interface_match"]
    assert subset["run"].tolist() == [1, 1]
    assert subset["tied_count"].tolist() == [40, 40]
    assert json.loads(subset.iloc[0]["tied_run_ids"]) == list(range(1, 41))


def test_relative_normalization_is_within_response_and_handles_zero():
    rankings = pd.DataFrame({"response": ["a", "a", "b", "b", "zero", "zero"], "mu_star": [2.0, 1.0, 100.0, 25.0, 0.0, 0.0]})
    relative = add_relative_importance(rankings)
    assert relative["relative_mu_star"].tolist() == [1.0, 0.5, 1.0, 0.25, 0.0, 0.0]
    assert "relative_mu_star" not in rankings.columns


def test_tied_morris_effects_share_rank_and_keep_configured_parameter_order(result, monkeypatch):
    from SALib.analyze import morris

    def identical(problem, X, Y, **kwargs):
        return {"mu": np.ones(3), "mu_star": np.ones(3), "sigma": np.zeros(3), "mu_star_conf": np.zeros(3)}
    monkeypatch.setattr(morris, "analyze", identical)
    tied = analyze_morris(result.inputs)
    assert (tied.rankings["rank"] == 1).all()
    for _, subset in tied.rankings.groupby("response", sort=False):
        assert subset["parameter"].tolist() == result.inputs.problem["names"]


def test_execution_timing_distinguishes_sum_from_elapsed_window(result):
    inputs = replace(result.inputs, runs=result.inputs.runs.copy())
    inputs.runs["runtime_seconds"] = 2.0
    inputs.runs["started_at"] = "2026-01-01T00:00:00+00:00"
    inputs.runs["finished_at"] = "2026-01-01T00:00:02+00:00"
    summary = execution_summary(replace(result, inputs=inputs))
    assert summary["summed_model_runtime_seconds"] == 80.0
    assert summary["elapsed_run_window_seconds"] == 2.0
    assert summary["runtime_recorded_runs"] == 40
    inputs.runs.loc[0, "runtime_seconds"] = np.nan
    summary = execution_summary(replace(result, inputs=inputs))
    assert summary["summed_model_runtime_seconds"] is None
    assert summary["available_model_runtime_sum_seconds"] == 78.0


def test_incomplete_experiment_has_no_analysis_outputs(tmp_path):
    directory = prepare_experiment(ROOT / "configs/morris_gentle_fold.json", tmp_path / "incomplete")
    (directory / "merged").mkdir()
    (directory / "merged/partial_runs.csv").write_text("run\n7\n", encoding="utf-8")
    with pytest.raises(ExperimentValidationError, match="complete merged/runs.csv"):
        analyze_results(directory)
    assert not (directory / "analysis").exists() and not (directory / "summary.txt").exists()


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "failed", "parameter", "identity", "nonfinite"])
def test_invalid_merged_results_are_refused_before_reporting(mutable_experiment, mutation):
    directory, rows = mutable_experiment
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = deepcopy(rows[0])
    elif mutation == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "failed":
        rows[0]["status"] = "failed"
    elif mutation == "parameter":
        rows[0]["delta"] = "151"
    elif mutation == "identity":
        rows[0]["experiment_fingerprint"] = "foreign"
    else:
        rows[0]["mean_rmse"] = "NaN"
    atomic_write(directory / "merged/runs.csv", csv_bytes(rows), replace=True)
    with pytest.raises(ExperimentValidationError):
        analyze_results(directory)
    assert not (directory / "analysis").exists()


def test_figures_are_headless_and_normalization_label_is_explicit(result, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    def forbidden(*args, **kwargs):
        pytest.fail("Sensitivity figures attempted interactive plotting.")
    monkeypatch.setattr(plt, "show", forbidden)
    monkeypatch.setattr(plt, "figure", forbidden)
    labels = []
    original = Figure.savefig
    def capture(figure, *args, **kwargs):
        labels.extend(axis.get_title() + axis.get_ylabel() + axis.get_xlabel() for axis in figure.axes)
        return original(figure, *args, **kwargs)
    monkeypatch.setattr(Figure, "savefig", capture)
    paths = write_sensitivity_figures(result)
    assert len(paths) == 9
    assert any(NORMALIZATION_LABEL in text for text in labels)
    assert any("not percentage of explained variance" in text for text in labels)
    assert all(path.stat().st_size > 1000 for path in paths)


def test_reports_are_repeatable_and_include_measured_values_without_model_calls(result):
    first = write_reports(result)
    contents = {path: path.read_bytes() for path in first}
    second = write_reports(result)
    assert contents == {path: path.read_bytes() for path in second}
    summary = (result.inputs.experiment.directory / "summary.txt").read_text(encoding="utf-8")
    assert "mu reports average signed effects" in summary
    assert "does not establish statistically separated" in summary


def test_analysis_cli_imports_no_geological_worker_and_never_executes_models(result):
    code = '''
import builtins, sys
original = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and (name == 'core' or name.startswith('core.') or name == 'thesis_AHS.model'):
        raise AssertionError('Analysis must not import geological execution')
    return original(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
from thesis_AHS.execution.analyze_results import main
assert main(['--experiment', sys.argv[1]]) == 0
assert 'thesis_AHS.model' not in sys.modules
assert not any(name == 'core' or name.startswith('core.') for name in sys.modules)
'''
    completed = subprocess.run([sys.executable, "-B", "-c", code, str(result.inputs.experiment.directory)], cwd=ROOT, check=True, capture_output=True, text=True)
    assert "no geological models executed" in completed.stdout
