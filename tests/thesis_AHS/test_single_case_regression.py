"""Scientific regression against six saved cases, with no orchestration or plots.

Cases are the best, upper-middle, and worst interface-match results in each
baseline (ties ordered by run ID). Parameter values, transformed smoothing and
sample counts must match exactly. All ten metric fields use atol=1e-12 and
rtol=0, allowing only floating-point/CSV round-trip differences. Run with -x to
stop on the first material discrepancy; do not tune scientific settings to pass.

    .venv/Scripts/python.exe -B -m pytest tests/thesis_AHS/test_single_case_regression.py -x -q -s -p no:cacheprovider
"""

from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thesis_AHS.configuration import load_configuration
from thesis_AHS.model import CaseConfig, evaluate_case
from thesis_AHS.parameters import build_salib_problem
from thesis_AHS.sampling import sample_two_layer_surface_points_perturbed_grid, create_simple_orientations_df
from thesis_AHS.scenarios import resolve_scenario


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
METRIC_ATOL = 1e-12
CASES = [
    ("gentle_fold", 7, "good"),
    ("gentle_fold", 30, "intermediate"),
    ("gentle_fold", 13, "poor"),
    ("tight_fold", 22, "good"),
    ("tight_fold", 29, "intermediate"),
    ("tight_fold", 37, "poor"),
]


@pytest.fixture(scope="module", params=CASES, ids=[f"{scenario}-{run}-{quality}" for scenario, run, quality in CASES])
def representative_case(request):
    scenario, run_id, quality = request.param
    config = load_configuration(ROOT / "configs" / f"morris_{scenario}.json")
    table = pd.read_csv(FIXTURES / f"morris_{scenario}_runs.csv")
    row = table.set_index("run").loc[run_id]
    names = build_salib_problem(config["parameters"])["names"]
    values = {name: float(row[name]) for name in names}
    case_config = CaseConfig.from_configuration(config)
    result = evaluate_case(case_config, values, include_artifacts=True)
    return case_config, values, row, result, run_id, quality


def test_worker_reproduces_representative_baseline(representative_case):
    config, values, row, result, run_id, quality = representative_case
    assert result.scenario == config.scenario
    assert result.interpolation_method == "rbf"
    assert result.kernel == row["kernel"]
    assert result.design_parameters == values
    assert result.physical_parameters == {
        "smoothing": float(row["smoothing"]), "delta": float(row["delta"]),
        "sampling_sigma": float(row["sampling_sigma"]),
    }
    assert result.sampling_seed == int(row["sampling_seed"])
    assert result.n_xy_points == int(row["n_xy_points"])
    assert result.interpolation_settings == {
        "kernel": "thin_plate_spline", "smoothing": float(row["smoothing"]),
        "epsilon": None, "neighbors": None,
    }
    assert result.grid_extent == config.grid_extent
    assert result.grid_resolution == config.grid_resolution
    assert result.interface_tolerance == config.interface_tolerance
    differences = {name: actual - float(row[name]) for name, actual in asdict(result.metrics).items()}
    for name, actual in asdict(result.metrics).items():
        np.testing.assert_allclose(actual, row[name], rtol=0, atol=METRIC_ATOL, err_msg=f"{config.scenario}, run {run_id}, {name}")
    assert result.metrics.interface_match == result.metrics.quality_mean_percent
    assert result.metrics.lithology_match == result.metrics.lithology_match_percent
    print(f"\n{config.scenario} run {run_id} ({quality}), actual-minus-baseline: {json.dumps(differences, sort_keys=True)}")


def test_artifacts_preserve_sampling_and_analytical_z(representative_case):
    config, values, row, result, run_id, quality = representative_case
    scenario = resolve_scenario(config.scenario)
    artifacts = result.artifacts
    assert artifacts is not None
    expected_points = sample_two_layer_surface_points_perturbed_grid(
        delta=values["delta"], sampling_sigma=values["sampling_sigma"],
        x_min=config.grid_extent[0], x_max=config.grid_extent[1],
        y_min=config.grid_extent[2], y_max=config.grid_extent[3],
        interface_func=scenario.interfaces, seed=config.sampling_seed,
        lower_name="rock1", upper_name="rock2",
    )
    # WBGeo mutates this column on the original dataframe before sorting its
    # internal copy. Preserve its categorical metadata as well as all samples.
    expected_points["formation"] = expected_points["formation"].astype(
        pd.CategoricalDtype(categories=["rock2", "rock1"], ordered=True)
    )
    pd.testing.assert_frame_equal(artifacts.surface_points, expected_points, check_exact=True)
    pd.testing.assert_frame_equal(artifacts.orientations, create_simple_orientations_df(
        lower_z=scenario.z0, upper_z=scenario.z0 + scenario.thickness,
        lower_name="rock1", upper_name="rock2",
    ), check_exact=True)
    lower = artifacts.surface_points.query("formation == 'rock1'")
    upper = artifacts.surface_points.query("formation == 'rock2'")
    np.testing.assert_array_equal(lower[["X", "Y"]], upper[["X", "Y"]])
    true_lower, true_upper = scenario.interfaces(lower["X"].to_numpy(), lower["Y"].to_numpy())
    np.testing.assert_array_equal(lower["Z"], true_lower)
    np.testing.assert_array_equal(upper["Z"], true_upper)
    surfaces = artifacts.surfaces
    true_lower, true_upper = scenario.interfaces(surfaces["X"], surfaces["Y"])
    np.testing.assert_array_equal(surfaces["true_lower"], true_lower)
    np.testing.assert_array_equal(surfaces["true_upper"], true_upper)
    assert all(value.shape == config.grid_resolution[:2] for value in surfaces.values())


@pytest.mark.parametrize("scenario", ["gentle_fold", "tight_fold"])
def test_representative_selection_spans_baseline_quality(scenario):
    table = pd.read_csv(FIXTURES / f"morris_{scenario}_runs.csv").sort_values(["quality_mean_percent", "run"])
    selected = {quality: run for name, run, quality in CASES if name == scenario}
    assert selected == {
        "good": int(table.iloc[-1]["run"]),
        "intermediate": int(table.iloc[len(table) // 2]["run"]),
        "poor": int(table.iloc[0]["run"]),
    }


def test_fixed_parameters_and_artifact_flag_preserve_science():
    config = CaseConfig.from_configuration(load_configuration(ROOT / "configs/morris_gentle_fold.json"))
    # Same saved good case as above, expressed without any active factors.
    values = {"log10_smoothing": 4.0, "delta": 200.0, "sampling_sigma": 0.0}
    fixed = replace(config, parameters=tuple(
        {"name": name, "active": False, "value": value} for name, value in values.items()
    ))
    result = evaluate_case(fixed, {}, include_artifacts=False)
    baseline = pd.read_csv(FIXTURES / "morris_gentle_fold_runs.csv").set_index("run").loc[7]
    assert result.artifacts is None
    assert result.design_parameters == values
    assert result.physical_parameters == {"smoothing": 10000.0, "delta": 200.0, "sampling_sigma": 0.0}
    for name, actual in asdict(result.metrics).items():
        np.testing.assert_allclose(actual, baseline[name], rtol=0, atol=METRIC_ATOL)
