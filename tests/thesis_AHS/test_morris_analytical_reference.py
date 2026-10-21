"""Algebraic expectations independent of SALib's Morris calculations.

SALib remains the sampler/analyzer. No geological model or replacement Morris
estimator is used. Every numerical comparison uses atol=1e-12, rtol=0.
"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from SALib.analyze import morris

from thesis_AHS.configuration import load_configuration
from thesis_AHS.design import generate_design
from thesis_AHS.sensitivity import AnalysisInputs, analyze_morris


ROOT = Path(__file__).resolve().parents[2]
ATOL = 1e-12


@pytest.fixture(scope="module", params=[5.0, 4.0], ids=["historical", "candidate"])
def design(request):
    configuration = load_configuration(ROOT / "configs/morris_gentle_fold.json")
    configuration["parameters"][0]["bounds"] = [2.0, request.param]
    problem, rows = generate_design(configuration)
    frame = pd.DataFrame(rows)
    X = frame[problem["names"]].to_numpy()
    low, high = np.array(problem["bounds"]).T
    return configuration, problem, frame, X, (X - low) / (high - low)


def analyze(problem, X, Y):
    state = np.random.get_state()
    try:
        np.random.seed(123)
        return morris.analyze(
            deepcopy(problem), X, np.asarray(Y, dtype=float), num_levels=4,
            num_resamples=1000, conf_level=0.95, scaled=False, seed=123,
        )
    finally:
        np.random.set_state(state)


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


def test_linear_exact_effects_signs_sigma_and_confidence(design):
    _, problem, _, X, u = design
    Y = 5 + u[:, 0] + 10 * u[:, 1] - 0.1 * u[:, 2]
    result = analyze(problem, X, Y)
    equal(result["mu"], [1, 10, -0.1])
    equal(result["mu_star"], [1, 10, 0.1])
    equal(result["sigma"], [0, 0, 0])
    equal(result["mu_star_conf"], [0, 0, 0])


def test_null_factor_is_zero(design):
    _, problem, _, X, u = design
    result = analyze(problem, X, 5 + u[:, 0] + 10 * u[:, 1])
    equal(result["mu"], [1, 10, 0])
    equal(result["mu_star"], [1, 10, 0])
    equal(result["sigma"], [0, 0, 0])
    equal(result["mu_star_conf"], [0, 0, 0])


def test_interaction_against_closed_form_effects_at_sampled_coordinates(design):
    _, problem, _, X, u = design
    expected = np.zeros((3, 10))
    # Function-specific algebra: for u1*u2, a change in u1 has effect u2,
    # and a change in u2 has effect u1, regardless of step direction or size.
    for trajectory_id, trajectory in enumerate(u.reshape(10, 4, 3)):
        for step, displacement in enumerate(np.diff(trajectory, axis=0)):
            changed = np.flatnonzero(np.abs(displacement) > ATOL)
            assert len(changed) == 1
            factor = changed[0]
            if factor in (0, 1):
                expected[factor, trajectory_id] = trajectory[step, 1 - factor]
    result = analyze(problem, X, u[:, 0] * u[:, 1])
    equal(result["mu"], expected.mean(axis=1))
    equal(result["mu_star"], np.abs(expected).mean(axis=1))
    equal(result["sigma"], expected.std(axis=1, ddof=1))
    assert np.all(np.asarray(result["sigma"])[:2] > 0)
    for field in ("mu", "mu_star", "sigma", "mu_star_conf"):
        equal(result[field][2], 0)
    assert np.all(np.isfinite(result["mu_star_conf"]))
    assert np.all(np.asarray(result["mu_star_conf"]) >= 0)


def test_analysis_is_deterministic_and_preserves_random_state(design):
    _, problem, _, X, u = design
    before = np.random.get_state()
    first = analyze(problem, X, u[:, 0] * u[:, 1])
    second = analyze(problem, X, u[:, 0] * u[:, 1])
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
    for field in ("mu", "mu_star", "sigma", "mu_star_conf"):
        np.testing.assert_array_equal(first[field], second[field])


def test_shared_analysis_and_relative_importance_for_all_responses(design):
    configuration, problem, frame, _, u = design
    f = 5 + u[:, 0] + 10 * u[:, 1] - 0.1 * u[:, 2]
    columns = {
        "quality_mean_percent": f, "lithology_match_percent": 100 - f,
        "mean_rmse": 2 * f, "mean_mae": 0.5 * f,
    }
    inputs = AnalysisInputs(
        experiment=SimpleNamespace(configuration=configuration), problem=problem,
        design=frame, runs=pd.DataFrame(columns), merged_sha256="analytical-in-memory",
    )
    result = analyze_morris(inputs)
    for response, scale in (("interface_match", 1), ("lithology_match", -1),
                            ("mean_rmse", 2), ("mean_mae", 0.5)):
        subset = result.relative_importance.query("response == @response")
        assert subset["parameter"].tolist() == ["delta", "log10_smoothing", "sampling_sigma"]
        subset = subset.set_index("parameter").loc[problem["names"]]
        equal(subset["mu"], scale * np.array([1, 10, -0.1]))
        equal(subset["mu_star"], abs(scale) * np.array([1, 10, 0.1]))
        equal(subset["morris_sigma"], 0)
        equal(subset["mu_star_conf"], 0)
        equal(subset["relative_mu_star"], [0.1, 1, 0.01])


def test_design_geometry_and_reproducibility(design):
    configuration, problem, frame, _, u = design
    assert len(frame) == 40 and problem["num_vars"] == 3
    second_problem, second_rows = generate_design(configuration)
    assert second_problem == problem
    pd.testing.assert_frame_equal(frame, pd.DataFrame(second_rows), check_exact=True)
    changes = np.abs(np.diff(u.reshape(10, 4, 3), axis=1))
    moved = changes > ATOL
    assert (moved.sum(axis=2) == 1).all()
    assert (moved.sum(axis=1) == 1).all()
    equal(changes[moved], 2 / 3)


def test_shape_diagnostic_recovers_known_amplitude_phase_and_plane():
    from thesis_AHS.scenarios import resolve_scenario
    from validation.validate_rbf_smoothing import shape_diagnostics

    scenario = resolve_scenario("gentle_fold")
    X, Y = np.meshgrid(np.linspace(10, 990, 50), np.linspace(10, 990, 50), indexing="ij")
    z = 400 + 0.03 * X + 0.02 * Y + 72 * np.sin(2 * np.pi * X / scenario.wavelength + np.radians(10))
    result = shape_diagnostics({"X": X, "Y": Y, "pred_lower": z, "pred_upper": z + 200}, scenario)
    for interface in ("lower", "upper"):
        equal(result[f"{interface}_harmonic_amplitude"], 72)
        equal(result[f"{interface}_amplitude_ratio_truth"], 0.9)
        equal(result[f"{interface}_phase_error_degrees"], 10)
        equal(result[f"{interface}_harmonic_residual_rmse"], 0)
        equal(result[f"{interface}_plane_x_slope"], 0.03)


def test_flat_surface_has_no_meaningful_harmonic_phase():
    from thesis_AHS.scenarios import resolve_scenario
    from validation.validate_rbf_smoothing import shape_diagnostics

    X, Y = np.meshgrid(np.linspace(10, 990, 50), np.linspace(10, 990, 50), indexing="ij")
    output = shape_diagnostics({"X": X, "Y": Y, "pred_lower": np.full_like(X, 400), "pred_upper": np.full_like(X, 600)}, resolve_scenario("tight_fold"))
    for interface in ("lower", "upper"):
        equal(output[f"{interface}_harmonic_amplitude"], 0)
        assert output[f"{interface}_phase_error_degrees"] is None


def diagnostic_row(**overrides):
    row = {
        "scenario": "gentle_fold", "delta": 150.0, "sampling_sigma": 0.0,
        "sampling_seed": 0, "smoothing": 1000.0, "sampling_aliasing": False,
        "interface_match": 90.0, "lithology_match": 99.0, "mean_rmse": 10.0, "mean_mae": 8.0,
    }
    for interface in ("lower", "upper"):
        row.update({f"{interface}_harmonic_amplitude": 80.0,
                    f"{interface}_amplitude_ratio_truth": 1.0,
                    f"{interface}_phase_error_degrees": 0.0})
    return {**row, **overrides}


def test_diagnostic_comparisons_do_not_cross_sampling_conditions():
    from validation.validate_rbf_smoothing import add_comparisons

    # Deliberately shuffled: the second condition has a different baseline error.
    rows = [diagnostic_row(delta=300, smoothing=10000, mean_rmse=105),
            diagnostic_row(), diagnostic_row(delta=300, mean_rmse=100),
            diagnostic_row(smoothing=10000, mean_rmse=11)]
    add_comparisons(rows)
    equal(rows[0]["change_mean_rmse"], 5)
    equal(rows[0]["mean_rmse_increase_fraction"], 0.05)
    equal(rows[3]["change_mean_rmse"], 1)
    equal(rows[3]["mean_rmse_increase_fraction"], 0.1)


@pytest.mark.parametrize("overrides", [
    {"lower_harmonic_amplitude": 71.0}, {"interface_match": 79.0},
    {"mean_rmse": 12.1}, {"upper_phase_error_degrees": 16.0},
    {"upper_amplitude_ratio_truth": 0.79},
])
def test_predeclared_diagnostic_rejection_criteria(overrides):
    from validation.validate_rbf_smoothing import add_comparisons

    rows = [diagnostic_row(), diagnostic_row(smoothing=10000, **overrides)]
    add_comparisons(rows)
    assert rows[0]["candidate_bound_screen_pass"]
    assert not rows[1]["candidate_bound_screen_pass"]


def test_aliased_cases_are_flagged_and_excluded_from_bound_decision():
    from validation.validate_rbf_smoothing import add_comparisons

    rows = [diagnostic_row(scenario="tight_fold", delta=300, sampling_aliasing=True)]
    add_comparisons(rows)
    assert rows[0]["candidate_bound_screen_pass"] is None
    assert rows[0]["relative_smoothing_screen_pass"] is None
