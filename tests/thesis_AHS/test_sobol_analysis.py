"""Analytical population checks and generic execution/reporting integration.

The population tolerance is 0.02 absolute, rtol=0, at analytical N=4096.
Deterministic repeats/prefix identity are exact. No geological cases are run.
"""

from dataclasses import replace
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_execution import fake_worker
from test_sobol_design import sobol_config
from thesis_AHS.design import generate_design
from thesis_AHS.evaluation import CaseMetrics
from thesis_AHS.execution.analyze_results import analyze_results
from thesis_AHS.execution.merge_results import IncompleteExperimentError, merge_results
from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.execution.run_single_case import run_single_case
from thesis_AHS.responses import RESPONSES
from thesis_AHS.sensitivity import AnalysisInputs, load_analysis_inputs
from thesis_AHS.sobol_analysis import analyze_sobol
from thesis_AHS.storage import ExperimentValidationError, atomic_write, csv_bytes, read_json


SINGLE = importlib.import_module("thesis_AHS.execution.run_single_case")
POPULATION_ATOL = 0.02


def analytical_inputs(size, function, *, second_order=True, seed=123):
    """In-memory scalar analytical evaluations, explicitly not model results."""
    configuration = sobol_config(size, second_order=second_order, seed=seed)
    configuration["sensitivity"]["analysis"]["num_resamples"] = 100
    problem, rows = generate_design(configuration)
    design = pd.DataFrame(rows)
    bounds = np.array(problem["bounds"])
    normalized = (design[problem["names"]].to_numpy() - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    values = function(normalized)
    runs = pd.DataFrame({"run": design["run"], "status": "success"})
    for response in RESPONSES.values():
        runs[response.column] = values
    experiment = SimpleNamespace(configuration=configuration, run_ids=list(range(1, len(rows) + 1)))
    return AnalysisInputs(experiment, problem, design, runs, "analytical_in_memory")


@pytest.mark.parametrize("function, first, total, pairs", [
    (lambda u: u[:, 0] + 2*u[:, 1] + 3*u[:, 2], np.array([1, 4, 9])/14, np.array([1, 4, 9])/14, [0, 0, 0]),
    (lambda u: u[:, 0] + 2*u[:, 1], [0.2, 0.8, 0], [0.2, 0.8, 0], [0, 0, 0]),
    (lambda u: u[:, 0]*u[:, 1], [3/7, 3/7, 0], [4/7, 4/7, 0], [1/7, 0, 0]),
])
def test_known_analytical_sobol_population_indices(function, first, total, pairs):
    # Var(U)=1/12; additive contributions are coefficient^2 / sum(coefficient^2).
    # Var(U1*U2)=7/144, main variances=1/48, pair variance=1/144.
    result = analyze_sobol(analytical_inputs(4096, function))
    for response in RESPONSES:
        subset = result.indices.loc[result.indices["response"] == response]
        np.testing.assert_allclose(subset["S1"], first, atol=POPULATION_ATOL, rtol=0)
        np.testing.assert_allclose(subset["ST"], total, atol=POPULATION_ATOL, rtol=0)
        np.testing.assert_allclose(result.interactions.loc[result.interactions["response"] == response, "S2"], pairs,
                                   atol=POPULATION_ATOL, rtol=0)
    assert result.indices["status"].eq("ok").all()
    assert (result.indices[["S1_conf", "ST_conf"]].to_numpy() >= 0).all()


def test_deterministic_analysis_and_exact_prefix_reuse():
    function = lambda u: u[:, 0]*u[:, 1] + 0.1*u[:, 2]
    inputs = analytical_inputs(256, function, seed=0)
    inputs.experiment.configuration["sensitivity"]["analysis"]["seed"] = 0
    np.random.seed(43)
    state = np.random.get_state()
    result = analyze_sobol(inputs)
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])
    assert np.random.get_state()[2:] == state[2:]
    repeated = analyze_sobol(inputs)
    pd.testing.assert_frame_equal(result.indices, repeated.indices, check_exact=True)
    pd.testing.assert_frame_equal(result.interactions, repeated.interactions, check_exact=True)
    pd.testing.assert_frame_equal(result.convergence, repeated.convergence, check_exact=True)
    assert result.convergence["base_N"].unique().tolist() == [64, 128, 256]
    for size in (64, 128, 256):
        separate = analytical_inputs(size, function, seed=0)
        separate.experiment.configuration["sensitivity"]["analysis"]["seed"] = 0
        smaller = analyze_sobol(separate)
        pd.testing.assert_frame_equal(inputs.design.iloc[:8 * size], separate.design, check_exact=True)
        for kind in ("S1", "ST"):
            saved_prefix = result.convergence.loc[(result.convergence["base_N"] == size) & (result.convergence["index"] == kind)]
            np.testing.assert_array_equal(saved_prefix["estimate"], smaller.indices[kind])
            np.testing.assert_array_equal(saved_prefix["confidence_half_width"], smaller.indices[kind + "_conf"])
        saved_pairs = result.convergence.loc[(result.convergence["base_N"] == size) & (result.convergence["index"] == "S2")]
        np.testing.assert_array_equal(saved_pairs["estimate"], smaller.interactions["S2"])


def test_first_total_only_analysis_marks_interactions_not_requested():
    result = analyze_sobol(analytical_inputs(128, lambda u: u[:, 0] + u[:, 1], second_order=False))
    assert result.interactions["status"].eq("not_requested").all()
    assert result.interactions["S2"].isna().all()
    assert set(result.convergence["index"]) == {"S1", "ST"}


def test_constant_response_is_undefined_without_salib_warning():
    result = analyze_sobol(analytical_inputs(64, lambda u: np.full(len(u), 5.0)))
    assert result.indices["status"].eq("undefined").all()
    assert result.indices["reason"].eq("constant_response").all()
    assert result.indices[["S1", "ST", "S1_conf", "ST_conf"]].isna().all().all()
    assert result.interactions["S2"].isna().all()
    assert result.rankings[["rank_S1", "rank_ST"]].isna().all().all()


def test_negative_finite_estimates_and_rankings_are_preserved():
    result = analyze_sobol(analytical_inputs(64, lambda u: u[:, 0]*u[:, 1] + 0.1*u[:, 2]))
    assert (result.interactions["S2"] < 0).any()
    # No maximum normalization: leading estimates are well below one.
    assert result.indices["ST"].max() < 0.8
    for _, subset in result.rankings.groupby("response"):
        assert subset["ST"].tolist() == sorted(subset["ST"], reverse=True)
        np.testing.assert_array_equal(subset["rank_S1"], subset["S1"].rank(method="min", ascending=False))


def test_negative_s1_and_s2_are_preserved_without_normalization(monkeypatch):
    from SALib.analyze import sobol

    def estimates(*args, **kwargs):
        second = np.full((3, 3), np.nan)
        second[0, 1], second[0, 2], second[1, 2] = -0.04, 0.02, 0.08
        confidence = np.full((3, 3), 0.03)
        return {"S1": np.array([-0.02, 0.4, 0.5]), "S1_conf": np.full(3, 0.03),
                "ST": np.array([0.01, 0.45, 0.55]), "ST_conf": np.full(3, 0.04),
                "S2": second, "S2_conf": confidence}
    monkeypatch.setattr(sobol, "analyze", estimates)
    result = analyze_sobol(analytical_inputs(64, lambda u: u[:, 0] + u[:, 1]))
    assert result.indices["S1"].min() == -0.02
    assert result.interactions["S2"].min() == -0.04
    assert result.indices["ST"].max() == 0.55


@pytest.mark.parametrize("corruption", ["missing", "failed", "nan", "duplicate", "reorder", "design_order", "hybrid"])
def test_incomplete_or_corrupt_analytical_data_is_refused(corruption):
    inputs = analytical_inputs(64, lambda u: u[:, 0] + u[:, 1])
    if corruption == "missing":
        inputs = replace(inputs, runs=inputs.runs.iloc[:-1])
    elif corruption == "failed":
        inputs.runs.loc[7, "status"] = "failed"
    elif corruption == "nan":
        inputs.runs.loc[7, "mean_rmse"] = np.nan
    elif corruption == "duplicate":
        inputs.runs.loc[7, "run"] = 1
    elif corruption == "reorder":
        inputs = replace(inputs, runs=inputs.runs.iloc[::-1])
    elif corruption == "design_order":
        inputs = replace(inputs, design=inputs.design[["run", "sampling_sigma", "delta", "log10_smoothing", "smoothing"]])
    else:
        inputs.design.loc[1, "sampling_sigma"] += 0.01
    with pytest.raises(ExperimentValidationError):
        analyze_sobol(inputs)


def analytical_worker(configuration, values):
    result = fake_worker(configuration, values)
    u = [(values[item["name"]] - item["bounds"][0]) / (item["bounds"][1] - item["bounds"][0])
         for item in configuration["parameters"]]
    error = 1 + u[0] + 2*u[1] + 3*u[2]
    quality = 100 - error
    result.metrics = CaseMetrics(error, error, quality, error, error, quality, quality, quality, error, error)
    return result


@pytest.fixture
def executed_analytical_experiment(tmp_path, monkeypatch):
    config = sobol_config(8)
    config["experiment_id"] = "analytical_sobol_execution_test"
    config["sensitivity"]["analysis"]["num_resamples"] = 100
    source = tmp_path / "configuration.json"
    source.write_text(json.dumps(config), encoding="utf-8")
    directory = prepare_experiment(source, tmp_path / "experiment")
    monkeypatch.setattr(SINGLE, "_evaluate_case", analytical_worker)
    # Deliberately shuffled independent calls to the unchanged public worker.
    for run_id in np.random.default_rng(99).permutation(np.arange(1, 65)):
        outcome = run_single_case(directory, int(run_id))
        assert outcome.record["status"] == "success"
    merge_results(directory)
    return directory


def test_shared_worker_shuffled_merge_resume_dispatch_reports_and_headless_figures(executed_analytical_experiment, monkeypatch):
    import matplotlib.pyplot as plt
    directory = executed_analytical_experiment
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: pytest.fail("Interactive plotting attempted"))
    output = analyze_results(directory)
    assert len(output.reports) == 8
    assert len(output.figures) == 16
    assert all(path.is_file() and path.stat().st_size > 1000 for path in output.figures)
    assert plt.get_fignums() == []
    assert list(output.result.inputs.runs["run"]) == list(range(1, 65))
    assert len(list((directory / "runs").glob("run_*.json"))) == 64
    before = (directory / "runs/run_0017.json").read_bytes()
    assert run_single_case(directory, 17, resume=True).action == "skipped"
    assert (directory / "runs/run_0017.json").read_bytes() == before
    with pytest.raises(FileExistsError):
        run_single_case(directory, 17)
    expected = {"sobol_indices.csv", "sobol_interactions.csv", "sobol_rankings.csv", "sobol_convergence.csv",
                "response_summary.csv", "best_worst_runs.csv", "execution_summary.json"}
    assert {p.name for p in (directory / "analysis").iterdir()} == expected
    assert not (directory / "analysis/morris_rankings.csv").exists()
    assert not (directory / "analysis/relative_importance.csv").exists()
    for row in output.result.inputs.runs.to_dict("records"):
        saved = read_json(directory / f"runs/run_{row['run']:04d}.json")
        assert row["mean_rmse"] == saved["metrics"]["mean_rmse"]
    summary = (directory / "summary.txt").read_text(encoding="utf-8")
    assert "not clipped" in summary and "half-widths" in summary and "fixed sampling seed" in summary
    execution = read_json(directory / "analysis/execution_summary.json")
    assert (execution["expected_runs"], execution["successful_runs"], execution["failed_runs"], execution["missing_runs"]) == (64, 64, 0, 0)


@pytest.mark.parametrize("corruption", ["missing", "failed", "parameter", "reorder"])
def test_saved_sobol_analysis_refuses_incomplete_and_mismatched_rows(executed_analytical_experiment, corruption):
    directory = executed_analytical_experiment
    inputs = load_analysis_inputs(directory)
    rows = inputs.runs.to_dict("records")
    if corruption == "missing":
        rows.pop()
    elif corruption == "failed":
        rows[0]["status"] = "failed"
    elif corruption == "parameter":
        rows[0]["delta"] += 1
    else:
        rows.reverse()
    atomic_write(directory / "merged/runs.csv", csv_bytes(rows), replace=True)
    with pytest.raises(ExperimentValidationError):
        analyze_results(directory)


def test_missing_failed_json_are_not_silently_dropped(tmp_path, monkeypatch):
    config = sobol_config(8)
    source = tmp_path / "config.json"
    source.write_text(json.dumps(config), encoding="utf-8")
    directory = prepare_experiment(source, tmp_path / "experiment")
    monkeypatch.setattr(SINGLE, "_evaluate_case", lambda *args: (_ for _ in ()).throw(RuntimeError("deliberate analytical failure")))
    assert run_single_case(directory, 1).record["status"] == "failed"
    with pytest.raises(IncompleteExperimentError):
        merge_results(directory)
    with pytest.raises(ExperimentValidationError):
        analyze_results(directory)
    monkeypatch.setattr(SINGLE, "_evaluate_case", analytical_worker)
    assert run_single_case(directory, 1, retry_failed=True).record["status"] == "success"
    assert run_single_case(directory, 1, resume=True).action == "skipped"


def test_constant_reporting_and_figures_keep_undefined_values_blank(executed_analytical_experiment):
    directory = executed_analytical_experiment
    inputs = load_analysis_inputs(directory)
    rows = inputs.runs.to_dict("records")
    for row in rows:
        for response in RESPONSES.values():
            row[response.column] = 5.0
        row["data_origin"] = "analytical_constant_validation"
    atomic_write(directory / "merged/runs.csv", csv_bytes(rows), replace=True)
    output = analyze_results(directory)
    saved = pd.read_csv(directory / "analysis/sobol_indices.csv")
    assert saved[["S1", "S1_conf", "ST", "ST_conf"]].isna().all().all()
    assert saved["reason"].eq("constant_response").all()
    assert read_json(directory / "analysis/execution_summary.json")["undefined_sobol_rows"] == 12
    assert len(output.figures) == 16 and all(path.stat().st_size > 1000 for path in output.figures)
