"""Saved-design and analysis regression, without recomputing geological models.

Run from the repository root with the existing environment::

    .venv/Scripts/python.exe -B -m pytest tests/thesis_AHS -q -s -p no:cacheprovider

The absolute tolerances account only for CSV round trips and floating-point
arithmetic. They do not permit changes to the scientific response definitions.
"""

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from SALib.analyze import morris as morris_analyze
from SALib.sample import morris as morris_sample

from thesis_AHS.configuration import RESPONSE_COLUMNS, load_configuration
from thesis_AHS.parameters import build_salib_problem, resolve_parameters


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = json.loads((FIXTURES / "baseline_manifest.json").read_text(encoding="utf-8"))
SCENARIOS = ("gentle_fold", "tight_fold")
DESIGN_ATOL = 1e-14
STATISTICS_ATOL = 1e-12


def _table(scenario, kind):
    filename = MANIFEST["experiments"][scenario]["fixtures"][kind]["file"]
    return pd.read_csv(FIXTURES / filename)


def _config(scenario):
    return load_configuration(ROOT / MANIFEST["experiments"][scenario]["configuration_path"])


def _source_constants(path):
    """Read legacy literals without importing its WBGeo and plotting dependencies."""
    constants = {}
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        constants[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
    return constants


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_configuration_preserves_historical_settings(scenario):
    config = _config(scenario)
    baseline = MANIFEST["experiments"][scenario]
    legacy = baseline["legacy_configuration"]
    assert config["scenario"] == legacy["scenario"] == scenario
    assert config["interpolation"] == {
        "method": "rbf",
        "settings": {key: legacy[key] for key in ("kernel", "epsilon", "neighbors")},
    }
    assert config["sampling"] == {"strategy": "perturbed_regular_grid", "seed": legacy["sampling_seed"]}
    assert config["grid"] == {"extent": legacy["grid_extent"], "resolution": legacy["grid_resolution"]}
    assert config["evaluation"]["interface_tolerance"] == legacy["interface_tolerance"]
    assert config["evaluation"]["primary_response"] == legacy["primary_response"]
    assert config["evaluation"]["responses"] == list(legacy["responses"])
    assert build_salib_problem(config["parameters"]) == legacy["problem"]
    assert config["parameters"][0]["bounds"] == [2.0, 5.0]
    sensitivity = config["sensitivity"]
    assert sensitivity["trajectories"] == legacy["morris_trajectories"] == 10
    assert sensitivity["levels"] == legacy["morris_levels"] == 4
    assert sensitivity["design_seed"] == legacy["morris_seed"] == 123
    assert sensitivity["analysis"] == {
        "seed": 123, "num_resamples": 1000, "conf_level": 0.95, "scaled": False,
    }
    for response in config["evaluation"]["responses"]:
        assert RESPONSE_COLUMNS[response] == legacy["responses"][response]["column"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_fixtures_have_40_runs_and_complete_trajectories(scenario):
    design = _table(scenario, "design")
    runs = _table(scenario, "runs")
    config = _config(scenario)
    problem = build_salib_problem(config["parameters"])
    assert len(design) == len(runs) == MANIFEST["experiments"][scenario]["expected_runs"] == 40
    for table in (design, runs):
        np.testing.assert_array_equal(table["run"], np.arange(1, 41))
        assert table["run"].is_unique
        assert np.isfinite(table[problem["names"]].to_numpy()).all()
    assert set(runs["scenario"]) == {scenario}
    for response in config["evaluation"]["responses"]:
        assert np.isfinite(runs[RESPONSE_COLUMNS[response]]).all()
    low, high = np.array(problem["bounds"]).T
    trajectories = ((design[problem["names"]].to_numpy() - low) / (high - low)).reshape(10, 4, 3)
    steps = np.abs(np.diff(trajectories, axis=1))
    changed = steps > DESIGN_ATOL
    np.testing.assert_array_equal(changed.sum(axis=2), np.ones((10, 3)))
    np.testing.assert_array_equal(changed.sum(axis=1), np.ones((10, 3)))
    np.testing.assert_allclose(steps[changed], 2.0 / 3.0, rtol=0, atol=DESIGN_ATOL)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_saved_design_is_reproduced_deterministically(scenario):
    config = _config(scenario)
    problem = build_salib_problem(config["parameters"])
    sensitivity = config["sensitivity"]
    options = {
        "N": sensitivity["trajectories"], "num_levels": sensitivity["levels"],
        "optimal_trajectories": sensitivity["optimal_trajectories"], "seed": sensitivity["design_seed"],
    }
    first = morris_sample.sample(deepcopy(problem), **options)
    second = morris_sample.sample(deepcopy(problem), **options)
    np.testing.assert_array_equal(first, second)
    saved = _table(scenario, "design")[problem["names"]].to_numpy()
    np.testing.assert_allclose(first, saved, rtol=0, atol=DESIGN_ATOL)
    print(f"\n{scenario} design: maximum absolute difference = {np.max(np.abs(first - saved)):.17g}")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_saved_run_inputs_match_design_and_parameter_mapping(scenario):
    config = _config(scenario)
    names = build_salib_problem(config["parameters"])["names"]
    design, runs = _table(scenario, "design"), _table(scenario, "runs")
    np.testing.assert_array_equal(design[["run", *names, "smoothing"]], runs[["run", *names, "smoothing"]])
    assert (runs["sampling_seed"] == config["sampling"]["seed"]).all()
    assert (runs["kernel"] == config["interpolation"]["settings"]["kernel"]).all()
    assert runs["epsilon"].isna().all() and runs["neighbors"].isna().all()
    for row in design.to_dict(orient="records"):
        physical = resolve_parameters(config["parameters"], {name: row[name] for name in names})
        assert physical["interpolation"]["settings"]["smoothing"] == row["smoothing"]
    np.testing.assert_allclose(runs["mean_rmse"], (runs["rmse_lower"] + runs["rmse_upper"]) / 2, rtol=0, atol=1e-13)
    np.testing.assert_allclose(runs["mean_mae"], (runs["mae_lower"] + runs["mae_upper"]) / 2, rtol=0, atol=1e-13)


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("response", tuple(RESPONSE_COLUMNS))
def test_salib_reanalysis_reproduces_saved_statistics(scenario, response):
    config = _config(scenario)
    problem = build_salib_problem(config["parameters"])
    design, runs = _table(scenario, "design"), _table(scenario, "runs")
    statistics = morris_analyze.analyze(
        deepcopy(problem), design[problem["names"]].to_numpy(),
        runs[RESPONSE_COLUMNS[response]].to_numpy(),
        num_levels=config["sensitivity"]["levels"], print_to_console=False,
        **config["sensitivity"]["analysis"],
    )
    saved = _table(scenario, "rankings")
    saved = saved.loc[saved["response"] == response].set_index("parameter")
    assert len(saved) == problem["num_vars"] and saved.index.is_unique
    saved = saved.loc[problem["names"]]
    differences = {}
    for actual, column in [("mu", "mu"), ("mu_star", "mu_star"), ("sigma", "morris_sigma"), ("mu_star_conf", "mu_star_conf")]:
        expected = saved[column].to_numpy()
        np.testing.assert_allclose(statistics[actual], expected, rtol=0, atol=STATISTICS_ATOL)
        differences[column] = float(np.max(np.abs(statistics[actual] - expected)))
    assert saved.sort_values("mu_star", ascending=False).index.tolist() == [
        "delta", "log10_smoothing", "sampling_sigma",
    ]
    print(f"\n{scenario}/{response} maximum absolute differences: {json.dumps(differences, sort_keys=True)}")


def test_scenarios_share_the_same_sensitivity_design():
    pd.testing.assert_frame_equal(_table("gentle_fold", "design"), _table("tight_fold", "design"))


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("kind", ["design", "runs", "rankings"])
def test_fixture_bytes_match_provenance(scenario, kind):
    record = MANIFEST["experiments"][scenario]["fixtures"][kind]
    content = (FIXTURES / record["file"]).read_bytes()
    assert len(content) == record["size_bytes"]
    assert hashlib.sha256(content).hexdigest() == record["sha256"]


def test_manifest_records_verification_environment_without_inventing_original_versions():
    assert MANIFEST["original_execution_environment"] is None
    assert MANIFEST["verification_environment"]["packages"]["SALib"] == "1.5.1"
    assert MANIFEST["numerical_tolerances"] == {
        "design_absolute": DESIGN_ATOL, "run_inputs_absolute": 0.0,
        "statistics_absolute": STATISTICS_ATOL, "relative": 0.0,
    }


@pytest.mark.parametrize("scenario, script", [
    ("gentle_fold", "thesis_AHS/experiment_phase2_morris_final.py"),
    ("tight_fold", "thesis_AHS/experiment_phase2_morris_tight_fold.py"),
])
def test_final_scripts_remain_unchanged_and_define_the_baseline(scenario, script):
    path = ROOT / script
    assert hashlib.sha256(path.read_bytes()).hexdigest() == MANIFEST["source_files"][script]["sha256"]
    constants = _source_constants(path)
    config = _config(scenario)
    assert constants["SCENARIO_NAME"] == scenario
    assert constants["KERNEL_NAME"] == config["interpolation"]["settings"]["kernel"]
    assert constants["EPSILON"] is None and constants["NEIGHBORS"] is None
    assert constants["MORRIS_SEED"] == config["sensitivity"]["design_seed"]
    assert constants["SAMPLING_SEED"] == config["sampling"]["seed"]
    assert constants["MORRIS_TRAJECTORIES"] == config["sensitivity"]["trajectories"]
    assert constants["MORRIS_LEVELS"] == config["sensitivity"]["levels"]


def test_scenario_grid_and_tolerance_match_unmodified_phase1_definitions():
    constants = _source_constants(ROOT / "thesis_AHS/experiment_sampling_kernel_quality.py")
    for scenario in SCENARIOS:
        config = _config(scenario)
        assert constants["SCENARIOS"][scenario] == MANIFEST["experiments"][scenario]["scenario_definition"]
        assert list(constants["GRID_EXTENT"]) == config["grid"]["extent"]
        assert list(constants["GRID_RESOLUTION"]) == config["grid"]["resolution"]
        assert constants["TOLERANCE"] == config["evaluation"]["interface_tolerance"]
