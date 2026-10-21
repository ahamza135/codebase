"""Sobol preparation tests; none of these tests execute geological models."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from thesis_AHS.configuration import expected_evaluations, load_configuration, validate_configuration
from thesis_AHS.design import generate_design
from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.parameters import build_salib_problem
from thesis_AHS.sobol_design import generate_sobol_samples, validate_sobol_blocks
from thesis_AHS.storage import load_experiment, read_design


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/sobol_gentle_fold_smoothing_v2.json"


def sobol_config(size=256, *, second_order=True, seed=123):
    configuration = load_configuration(CONFIG)
    configuration["sensitivity"].update(base_sample_size=size, calc_second_order=second_order, design_seed=seed)
    return validate_configuration(configuration)


@pytest.mark.parametrize("size, rows", [(64, 512), (128, 1024), (256, 2048), (512, 4096)])
def test_required_second_order_design_sizes(size, rows):
    config = sobol_config(size)
    problem, design = generate_design(config)
    assert len(design) == rows == expected_evaluations(config)
    assert problem["names"] == ["delta", "sampling_sigma", "log10_smoothing"]
    samples = np.array([[row[name] for name in problem["names"]] for row in design])
    validate_sobol_blocks(problem, samples, size, True)
    assert [row["run"] for row in design] == list(range(1, rows + 1))
    for row in design:
        assert row["smoothing"] == 10 ** row["log10_smoothing"]


@pytest.mark.parametrize("seed", [0, 123])
def test_determinism_rng_independence_and_nested_extension(seed):
    settings = sobol_config(512, seed=seed)["sensitivity"]
    problem = build_salib_problem(sobol_config()["parameters"])
    np.random.seed(32)
    state = np.random.get_state()
    large = generate_sobol_samples(problem, settings)
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])
    assert np.random.get_state()[2:] == state[2:]
    np.random.seed(74)
    np.testing.assert_array_equal(large, generate_sobol_samples(problem, settings))
    for size in (64, 128, 256):
        smaller = generate_sobol_samples(problem, {**settings, "base_sample_size": size})
        np.testing.assert_array_equal(large[:8 * size], smaller)
    changed = generate_sobol_samples(problem, {**settings, "design_seed": seed + 1})
    assert not np.array_equal(large, changed)


@pytest.mark.parametrize("second_order", [False, True])
def test_first_total_only_and_fixed_parameter_designs(second_order):
    config = sobol_config(64, second_order=second_order)
    config["parameters"][2] = {"name": "log10_smoothing", "active": False, "value": 3.0}
    config = validate_configuration(config)
    problem, design = generate_design(config)
    assert problem["num_vars"] == 2
    assert len(design) == 64 * (6 if second_order else 4)
    assert all(row["log10_smoothing"] == 3.0 and row["smoothing"] == 1000.0 for row in design)
    validate_sobol_blocks(problem, [[row[name] for name in problem["names"]] for row in design], 64, second_order)


@pytest.mark.parametrize("corruption", ["ab", "ba", "reorder", "missing", "nonfinite", "bounds"])
def test_structural_validation_rejects_corruption_beyond_row_count(corruption):
    config = sobol_config(64)
    problem = build_salib_problem(config["parameters"])
    samples = generate_sobol_samples(problem, config["sensitivity"])
    if corruption == "ab":
        samples[1, 1] += 0.01
    elif corruption == "ba":
        samples[4, 1] += 0.01
    elif corruption == "reorder":
        samples[[1, 2]] = samples[[2, 1]]
    elif corruption == "missing":
        samples = samples[:-1]
    elif corruption == "nonfinite":
        samples[0, 0] = np.nan
    else:
        samples[0, 0] = 301
    with pytest.raises(ValueError, match="Sobol"):
        validate_sobol_blocks(problem, samples, 64, True)


@pytest.mark.parametrize("key, value", [
    ("base_sample_size", 63), ("base_sample_size", True), ("base_sample_size", 0),
    ("calc_second_order", 1), ("scramble", None), ("design_seed", -1),
    ("trajectories", 10), ("skip_values", 16),
])
def test_method_aware_configuration_rejects_invalid_sobol_settings(key, value):
    config = sobol_config()
    config["sensitivity"][key] = value
    with pytest.raises(ValueError):
        validate_configuration(config)


@pytest.mark.parametrize("key", ["base_sample_size", "calc_second_order", "scramble", "design_seed", "analysis"])
def test_sobol_settings_are_explicit(key):
    config = sobol_config()
    del config["sensitivity"][key]
    with pytest.raises(ValueError):
        validate_configuration(config)


def test_analysis_settings_are_method_specific_and_required():
    config = sobol_config()
    for key in ("seed", "num_resamples", "conf_level"):
        changed = deepcopy(config)
        del changed["sensitivity"]["analysis"][key]
        with pytest.raises(ValueError):
            validate_configuration(changed)
    config["sensitivity"]["analysis"]["scaled"] = False
    with pytest.raises(ValueError):
        validate_configuration(config)


def test_sobol_preparation_freezes_same_provenance_and_exact_order(tmp_path):
    config = sobol_config(64)
    source = tmp_path / "analytical_test_configuration.json"
    source.write_text(json.dumps(config), encoding="utf-8")
    first = prepare_experiment(source, tmp_path / "first")
    second = prepare_experiment(source, tmp_path / "second")
    assert (first / "design.csv").read_bytes() == (second / "design.csv").read_bytes()
    experiment = load_experiment(first, verify_environment=True)
    assert experiment.manifest["experiment_fingerprint"] == load_experiment(second).manifest["experiment_fingerprint"]
    assert len(experiment.run_ids) == 512
    expected_problem, expected_rows = generate_design(config)
    assert experiment.manifest["problem"] == expected_problem
    assert read_design(experiment) == expected_rows
    assert read_design(experiment, run_id=17) == expected_rows[16]
    assert list((first / "runs").iterdir()) == []
    assert not (first / "merged").exists()


@pytest.mark.parametrize("scenario", ["gentle_fold", "tight_fold"])
def test_proposed_configs_preserve_scientific_settings(scenario):
    new = load_configuration(ROOT / f"configs/sobol_{scenario}_smoothing_v2.json")
    old = load_configuration(ROOT / f"configs/morris_{scenario}_smoothing_v2.json")
    for field in ("scenario", "interpolation", "sampling", "grid", "evaluation"):
        assert new[field] == old[field]
    assert {item["name"]: item for item in new["parameters"]} == {item["name"]: item for item in old["parameters"]}
    assert new["sensitivity"]["base_sample_size"] == 256
    assert new["sensitivity"]["calc_second_order"] is True
    assert new["experiment_id"] != old["experiment_id"]
    assert new["output"]["directory"] != old["output"]["directory"]
