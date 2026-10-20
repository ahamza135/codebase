"""Reanalyze both historical baselines without executing geological models.

The import helper creates archival prepared/merged examples only. Original
timings were not saved, so it leaves runtime and timestamps blank rather than
inventing current execution records. All Morris comparisons use atol=1e-12,
rtol=0, retaining the Phase 1 documented numerical tolerance.
"""

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.execution.analyze_results import analyze_results
from thesis_AHS.sensitivity import analyze_morris, load_analysis_inputs
from thesis_AHS.storage import METRIC_NAMES, atomic_write, csv_bytes, json_bytes, load_experiment, read_design, sha256


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
ATOL = 1e-12


def create_historical_experiment(directory, scenario):
    """Copy existing responses into a separately labeled archival merged table."""
    directory = prepare_experiment(ROOT / "configs" / f"morris_{scenario}.json", directory)
    experiment = load_experiment(directory)
    source = FIXTURES / f"morris_{scenario}_runs.csv"
    with source.open(newline="", encoding="utf-8") as stream:
        historical = {int(row["run"]): row for row in csv.DictReader(stream)}
    rows = []
    for design in read_design(experiment):
        saved = historical[design["run"]]
        for key, value in design.items():
            np.testing.assert_allclose(value, float(saved[key]), rtol=0, atol=1e-14)
        rows.append({
            "run": design["run"], "experiment_id": experiment.configuration["experiment_id"],
            "experiment_fingerprint": experiment.manifest["experiment_fingerprint"], "status": "success",
            "scenario": scenario, "interpolation_method": "rbf", "kernel": saved["kernel"],
            **{key: value for key, value in design.items() if key != "run"},
            "sampling_seed": int(saved["sampling_seed"]), "n_xy_points": int(saved["n_xy_points"]),
            "epsilon": None, "neighbors": None,
            **{name: float(saved[name]) for name in METRIC_NAMES},
            "runtime_seconds": None, "started_at": None, "finished_at": None,
            "data_origin": "historical_import",
        })
    content = csv_bytes(rows)
    atomic_write(directory / "merged/runs.csv", content)
    atomic_write(directory / "historical_import.json", json_bytes({
        "data_origin": "historical_import", "source": source.relative_to(ROOT).as_posix(),
        "source_sha256": sha256(source.read_bytes()), "merged_sha256": sha256(content),
        "baseline_manifest_sha256": sha256((FIXTURES / "baseline_manifest.json").read_bytes()),
        "models_executed_during_import": 0, "original_execution_timing": None,
        "note": "Scientific response values copied from saved baseline; prepared inputs validated against historical parameters. Current preparation provenance is not the original model execution environment.",
    }))
    return directory


@pytest.fixture(scope="module", params=["gentle_fold", "tight_fold"])
def historical_analysis(request, tmp_path_factory):
    scenario = request.param
    directory = create_historical_experiment(tmp_path_factory.mktemp(f"analysis_{scenario}") / "experiment", scenario)
    output = analyze_results(directory)
    return scenario, directory, output


def test_all_historical_morris_statistics_and_relative_importance(historical_analysis):
    scenario, directory, output = historical_analysis
    saved = pd.read_csv(FIXTURES / f"morris_{scenario}_rankings.csv").set_index(["response", "parameter"])
    actual = output.result.relative_importance.set_index(["response", "parameter"]).loc[saved.index]
    differences = {}
    for name in ["mu", "mu_star", "morris_sigma", "mu_star_conf"]:
        np.testing.assert_allclose(actual[name], saved[name], rtol=0, atol=ATOL)
        differences[name] = float(np.max(np.abs(actual[name] - saved[name])))
    expected_relative = saved["mu_star"] / saved.groupby(level="response")["mu_star"].transform("max")
    np.testing.assert_allclose(actual["relative_mu_star"], expected_relative, rtol=0, atol=ATOL)
    differences["relative_mu_star"] = float(np.max(np.abs(actual["relative_mu_star"] - expected_relative)))
    assert set(actual.index.get_level_values("response")) == {"interface_match", "lithology_match", "mean_rmse", "mean_mae"}
    for name, subset in output.result.rankings.groupby("response", sort=False):
        assert subset["parameter"].tolist() == ["delta", "log10_smoothing", "sampling_sigma"]
        assert subset["rank"].tolist() == [1, 2, 3]
    print(f"\n{scenario}: maximum absolute Morris differences: {json.dumps(differences, sort_keys=True)}")


def test_analysis_is_deterministic_and_preserves_random_state(historical_analysis):
    scenario, directory, output = historical_analysis
    state = np.random.get_state()
    again = analyze_morris(load_analysis_inputs(directory))
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])
    pd.testing.assert_frame_equal(output.result.rankings, again.rankings, check_exact=True)
    pd.testing.assert_frame_equal(output.result.relative_importance, again.relative_importance, check_exact=True)


def test_historical_reports_figures_and_unknown_timing(historical_analysis):
    scenario, directory, output = historical_analysis
    assert {path.name for path in output.reports} == {
        "morris_rankings.csv", "relative_importance.csv", "response_summary.csv",
        "best_worst_runs.csv", "execution_summary.json", "summary.txt",
    }
    assert len(output.figures) == 9
    for path in output.figures:
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    execution = json.loads((directory / "analysis/execution_summary.json").read_text())
    assert (execution["expected_runs"], execution["successful_runs"], execution["failed_runs"], execution["missing_runs"]) == (40, 40, 0, 0)
    assert execution["summed_model_runtime_seconds"] is None
    assert execution["elapsed_run_window_seconds"] is None
    assert execution["runtime_recorded_runs"] == 0
    assert execution["data_origins"] == ["historical_import"]
    summary = (directory / "summary.txt").read_text(encoding="utf-8")
    assert "NOT percentage of explained variance" in summary
    assert "maximum = 1" in summary and "[2.0, 5.0]" in summary
    assert "Measured response statistics" in summary and "Interpretation notes" in summary
    assert "Best and worst measured configurations" in summary
    assert not list((directory / "runs").glob("*.json"))
