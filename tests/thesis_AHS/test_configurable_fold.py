"""Analytical geometry, full-domain validation and unchanged sampling contracts."""

from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from thesis_AHS.configuration import load_configuration, validate_configuration
from thesis_AHS.configuration_v2 import resolve_sampling_configuration
from thesis_AHS.geometry import resolve_geometry, sample_configurable_geometry
from thesis_AHS.ground_truth.configurable_fold import ConfigurableFold
from thesis_AHS.parameter_registry import GEOMETRY_PARAMETERS, REGISTRY, scalar_problem
from thesis_AHS.sampling_design import generate_sampling_design
from thesis_AHS.scenarios import resolve_scenario
from test_sampling_fixed_count import sampling_config


ROOT = Path(__file__).resolve().parents[2]


def fold(**updates):
    values = dict(wavelength=1000., fold_steepness=.5, fold_axis_azimuth=0.,
                  tilt_x=0., tilt_y=0., stack_thickness=200., base_elevation=400.,
                  origin=[0., 0.], domain=[0., 1000., 0., 1000., 0., 1000.])
    values.update(updates)
    return ConfigurableFold(**values)


def geometry_configuration(**updates):
    config = sampling_config()
    config.update(purpose="geometry_validation", conditions={})
    config["geometry"] = {
        "family": "configurable_sinusoidal_fold",
        "settings": {"base_elevation": 400., "origin": [0., 0.]},
        "domain": [0., 1000., 0., 1000., 0., 1000.],
    }
    config["fixed"].update(fold().input_values)
    config["fixed"].update(updates)
    return config


def test_deterministic_analytical_spot_checks():
    geometry = fold()
    x = np.array([0., 250., 500., 750., 1000.])
    lower, upper = geometry.interfaces(x, np.zeros(5))
    expected = 400+geometry.amplitude*np.array([0., 1., 0., -1., 0.])
    np.testing.assert_allclose(lower, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(upper-lower, 200, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(lower, geometry.interfaces(x, np.zeros(5))[0])


def test_wavelength_period_and_fixed_steepness_transformation():
    for wavelength in (200., 600., 1200.):
        geometry = fold(wavelength=wavelength)
        assert geometry.amplitude == .5*wavelength/(2*math.pi)
        assert geometry.physical_values["global_max_fold_slope"] == .5
        assert 2*math.pi*geometry.amplitude/wavelength == pytest.approx(.5)
        assert geometry.gradient(0, 0)[0] == pytest.approx(.5)
        if wavelength <= 1000:
            np.testing.assert_allclose(geometry.interfaces(0, 500)[0], geometry.interfaces(wavelength, 500)[0], atol=1e-12, rtol=0)


@pytest.mark.parametrize("angle, expected", [(0., .5), (45., .5), (90., .5)])
def test_azimuth_spot_checks_and_axis_invariance(angle, expected):
    geometry = fold(fold_axis_azimuth=angle, origin=[500., 500.])
    axis, normal = np.asarray(geometry.axis), np.asarray(geometry.normal)
    point = np.array([500., 500.]) + 250*normal
    assert geometry.interfaces(*point)[0] == pytest.approx(400+geometry.amplitude)
    np.testing.assert_allclose(geometry.folded_component(*(point+80*axis)), geometry.folded_component(*point), atol=1e-12, rtol=0)
    gradient = geometry.gradient(500, 500)
    assert math.hypot(*gradient) == pytest.approx(expected)
    assert np.dot(gradient, axis) == pytest.approx(0., abs=1e-15)
    assert np.dot(gradient, normal) == pytest.approx(.5)


def test_cardinal_axis_convention():
    assert fold(fold_axis_azimuth=0).axis == (0., 1.)
    assert fold(fold_axis_azimuth=0).normal == (1., 0.)
    assert fold(fold_axis_azimuth=90).axis == (1., 0.)
    assert fold(fold_axis_azimuth=90).normal == (0., -1.)


def test_regional_tilt_plane_and_cylindrical_generators():
    geometry = fold(tilt_x=.08, tilt_y=-.03, fold_axis_azimuth=45., origin=[500., 500.])
    x, y = np.array([350., 500., 650.]), np.array([550., 500., 450.])
    lower, _ = geometry.interfaces(x, y)
    np.testing.assert_allclose(lower-400-geometry.folded_component(x, y), .08*(x-500)-.03*(y-500), atol=1e-12, rtol=0)
    ax, ay = geometry.axis
    advanced = geometry.interfaces(x+50*ax, y+50*ay)[0]
    np.testing.assert_allclose(advanced-lower, 50*(.08*ax-.03*ay), atol=1e-12, rtol=0)
    assert geometry.physical_values["axis_inclination_degrees"] == pytest.approx(math.degrees(math.atan(.08*ax-.03*ay)))


def test_cross_axis_tilt_preserves_full_height_along_horizontal_axis():
    theta = math.radians(45)
    geometry = fold(fold_axis_azimuth=45, tilt_x=.1*math.cos(theta), tilt_y=-.1*math.sin(theta))
    x, y = 400., 600.
    ax, ay = geometry.axis
    np.testing.assert_allclose(geometry.interfaces(x+100*ax, y+100*ay), geometry.interfaces(x, y), atol=1e-12, rtol=0)


def test_flat_fold_and_tilt_are_distinct():
    geometry = fold(fold_steepness=0, tilt_x=.1, tilt_y=.05)
    assert geometry.amplitude == 0
    assert geometry.interfaces(100, 200)[0] == 420
    diagnostics = geometry.domain_diagnostics()
    assert diagnostics["lower_min"] == 400
    assert diagnostics["lower_max"] == 550
    assert diagnostics["maximum_total_slope"] == pytest.approx(math.hypot(.1, .05))


@pytest.mark.parametrize("thickness", [25., 100., 300.])
def test_positive_vertical_thickness_and_ordering(thickness):
    geometry = fold(stack_thickness=thickness)
    x, y = np.meshgrid(np.linspace(0, 1000, 31), np.linspace(0, 1000, 29))
    lower, upper = geometry.interfaces(x, y)
    assert np.all(upper > lower)
    np.testing.assert_allclose(upper-lower, thickness, atol=1e-12, rtol=0)
    assert geometry.domain_diagnostics()["minimum_separation"] == thickness


@pytest.mark.parametrize("angle", [0., 17., 45., 90., 137.])
@pytest.mark.parametrize("tilt_x, tilt_y", [(0., 0.), (.1, -.04), (-.07, .09)])
def test_full_domain_extrema_and_max_slope_enclose_dense_grid(angle, tilt_x, tilt_y):
    geometry = fold(wavelength=317., fold_axis_azimuth=angle, tilt_x=tilt_x, tilt_y=tilt_y)
    x, y = np.meshgrid(np.linspace(0, 1000, 401), np.linspace(0, 1000, 403))
    lower, upper = geometry.interfaces(x, y)
    dx, dy = geometry.gradient(x, y)
    report = geometry.validate_full_domain()
    assert lower.min() >= report["lower_min"]-1e-10
    assert lower.max() <= report["lower_max"]+1e-10
    assert upper.max() <= report["upper_max"]+1e-10
    assert np.max(np.hypot(dx, dy)) <= report["maximum_total_slope"]+1e-12
    assert report["domain_valid"]
    assert report["minimum_upward_normal_z"] > 0


def test_exact_extrema_between_coarse_grid_locations():
    geometry = fold(wavelength=100., fold_steepness=2., base_elevation=100.)
    report = geometry.domain_diagnostics()
    assert report["lower_min"] == pytest.approx(100-geometry.amplitude)
    assert report["lower_max"] == pytest.approx(100+geometry.amplitude)
    # A sparse four-corner or observation-only check would miss the excursion.
    with pytest.raises(ValueError, match="full-domain"):
        fold(wavelength=100., fold_steepness=2., base_elevation=20.)


def test_many_wavelengths_use_bounded_stationary_candidates():
    geometry = fold(wavelength=.1, fold_steepness=.5)
    assert geometry.domain_diagnostics()["lower_min"] == pytest.approx(400-geometry.amplitude)
    assert len(geometry._edge_values((0., 0.), (1000., 0.))) <= 6


def test_fixed_geometry_uses_actual_extrema_not_unattainable_global_amplitude():
    geometry = fold(wavelength=10000., stack_thickness=100.)
    assert geometry.amplitude > 400
    assert geometry.domain_diagnostics()["domain_valid"]
    assert geometry.domain_diagnostics()["lower_min"] == 400
    assert geometry.domain_diagnostics()["lower_max"] == pytest.approx(400+geometry.amplitude*math.sin(2*math.pi/10))


def test_maximum_slope_accounts_for_domain_phase_interval():
    geometry = fold(wavelength=10000., fold_steepness=.1, origin=[-2500., 0.])
    assert geometry.domain_diagnostics()["maximum_total_slope"] == pytest.approx(.1*abs(math.cos(.7*math.pi)))


def test_steep_but_non_overturned_height_field():
    geometry = fold(fold_steepness=8., wavelength=100.)
    assert geometry.domain_diagnostics()["maximum_total_slope"] == 8
    assert geometry.domain_diagnostics()["minimum_upward_normal_z"] > 0


@pytest.mark.parametrize("updates", [
    {"wavelength": 0}, {"wavelength": -1}, {"wavelength": float("nan")},
    {"wavelength": 1e-10}, {"fold_steepness": -1}, {"fold_steepness": float("inf")},
    {"fold_axis_azimuth": -1}, {"fold_axis_azimuth": 180}, {"fold_axis_azimuth": True},
    {"stack_thickness": 0}, {"stack_thickness": -1}, {"stack_thickness": 1e-20},
    {"stack_thickness": 600}, {"base_elevation": 10}, {"base_elevation": 1000},
    {"tilt_x": float("inf")}, {"tilt_y": -1}, {"origin": [0]},
    {"domain": [0, 1000, 0, 1000]}, {"domain": [0, 1000, 0, 1000, 500, 200]},
])
def test_invalid_geometry_rejected(updates):
    with pytest.raises(ValueError):
        fold(**updates)


@pytest.mark.parametrize("x, y", [(float("nan"), 10), (0, float("inf")), (-1, 500), (500, 1001)])
def test_invalid_evaluation_coordinates(x, y):
    with pytest.raises(ValueError):
        fold().interfaces(x, y)


@pytest.mark.parametrize("scenario_name", ["flat", "gentle_fold", "tight_fold"])
def test_historical_scenarios_match_without_redirecting(scenario_name):
    scenario = resolve_scenario(scenario_name)
    geometry = fold(wavelength=scenario.wavelength,
                    fold_steepness=2*math.pi*scenario.amplitude/scenario.wavelength,
                    base_elevation=scenario.z0, stack_thickness=scenario.thickness)
    x, y = np.meshgrid(np.linspace(0, 1000, 67), np.linspace(0, 1000, 71))
    for expected, actual in zip(scenario.interfaces(x, y), geometry.interfaces(x, y)):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    assert scenario.interfaces.__func__.__module__ == "thesis_AHS.scenarios"


def test_schema_resolution_retains_inputs_derived_values_and_units(tmp_path):
    config = geometry_configuration()
    config["factors"] = [{"name": "wavelength", "bounds": [600., 1200.]}, {"name": "n_locations", "bounds": [10, 50]}]
    for factor in config["factors"]:
        del config["fixed"][factor["name"]]
    values = {"wavelength": 800., "n_locations": .5}
    path = tmp_path / "geometry.json"
    path.write_text(json.dumps(config))
    assert load_configuration(path) == config
    assert scalar_problem(config["factors"]) == {"num_vars": 2, "names": ["wavelength", "n_locations"], "bounds": [[600., 1200.], [0., 1.]]}
    result = resolve_sampling_configuration(config, values)
    assert result["design_values"] == values
    assert result["physical_values"]["n_locations"] == 30
    assert result["geometry"]["input_values"]["fold_steepness"] == .5
    assert result["geometry"]["physical_values"]["amplitude"] == pytest.approx(.5*800/(2*math.pi))
    assert result["geometry"]["units"]["tilt_x"] == "Z / X model unit"
    assert result["geometry"]["units"]["amplitude"] == "model Z units"


def test_factor_space_rejected_before_any_xy_generation(monkeypatch):
    config = geometry_configuration()
    config["factors"] = [{"name": "fold_steepness", "bounds": [.5, 4.]}]
    del config["fixed"]["fold_steepness"]
    import thesis_AHS.sampling_design as sampling
    monkeypatch.setattr(sampling, "generate_sampling_design", lambda *a, **k: pytest.fail("Sampling must not start for an invalid factor box"))
    with pytest.raises(ValueError, match="factor box"):
        sample_configurable_geometry(config, {"fold_steepness": .5})


def test_joint_factor_box_is_certified_and_values_not_dropped():
    config = geometry_configuration()
    ranges = {"wavelength": [500., 1000.], "fold_steepness": [.1, .8], "fold_axis_azimuth": [0., 90.], "tilt_x": [-.02, .02], "tilt_y": [-.02, .02], "stack_thickness": [100., 250.]}
    config["factors"] = [{"name": name, "bounds": bounds} for name, bounds in ranges.items()]
    for name in ranges:
        del config["fixed"][name]
    validate_configuration(config)
    for side in (0, 1):
        geometry = resolve_geometry(config, {name: bounds[side] for name, bounds in ranges.items()})
        assert geometry.domain_diagnostics()["domain_valid"]
    with pytest.raises(ValueError):
        resolve_geometry(config, {name: 10000 for name in ranges})


@pytest.mark.parametrize("problem", ["amplitude", "missing", "duplicate", "geometry_in_phase_a", "unknown_family", "domain_mismatch", "unknown_setting", "historical_condition"])
def test_invalid_schema_definitions(problem):
    config = geometry_configuration()
    if problem == "amplitude":
        config["fixed"]["amplitude"] = 80
    elif problem == "missing":
        del config["fixed"]["tilt_x"]
    elif problem == "duplicate":
        config["factors"] = [{"name": "wavelength", "bounds": [500, 1000]}]
    elif problem == "geometry_in_phase_a":
        config["purpose"] = "sampling_validation"
    elif problem == "unknown_family":
        config["geometry"]["family"] = "overturned_fold"
    elif problem == "domain_mismatch":
        config["geometry"]["domain"][1] = 900
    elif problem == "unknown_setting":
        config["geometry"]["settings"]["hinge_shape"] = 2
    else:
        config["conditions"] = {"scenario": "gentle_fold"}
    with pytest.raises(ValueError):
        validate_configuration(config)


def test_sampling_reused_across_geometries_and_noise_is_observational():
    config = geometry_configuration(completeness=.4, noise_z_std=5.)
    geometry, design, observations = sample_configurable_geometry(config)
    other = deepcopy(config)
    other["fixed"].update(fold_axis_azimuth=45., tilt_x=.04)
    second_geometry, second_design, second_observations = sample_configurable_geometry(other)
    np.testing.assert_array_equal(design.xy, second_design.xy)
    np.testing.assert_array_equal(observations.complete_mask, second_observations.complete_mask)
    np.testing.assert_array_equal(observations.z_error, second_observations.z_error)
    assert observations.counts["n_total_observations"] == 35
    assert observations.counts["n_lower_observations"] == 10
    lower, upper = geometry.interfaces(observations.xy[:, 0], observations.xy[:, 1])
    np.testing.assert_array_equal(observations.z_true, np.where(observations.interface == "lower", lower, upper))
    np.testing.assert_array_equal(observations.z_observed, observations.z_true+observations.z_error)
    assert not np.array_equal(observations.z_true, second_observations.z_true)


def test_phase_a_layout_matches_geometry_sampling_exactly():
    legacy_sampling = generate_sampling_design(sampling_config())
    _, design, _ = sample_configurable_geometry(geometry_configuration())
    np.testing.assert_array_equal(legacy_sampling.xy, design.xy)


def test_geometry_validation_is_pure_and_foundation_is_lightweight():
    config = geometry_configuration()
    original = deepcopy(config)
    result = validate_configuration(config)
    result["geometry"]["settings"]["base_elevation"] = 1
    assert config == original
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys; import thesis_AHS.geometry; import thesis_AHS.configuration_v2; "
                    "assert not any(n.split('.')[0] in {'numpy','scipy','SALib','core','matplotlib'} for n in sys.modules)"],
                   cwd=ROOT, check=True, capture_output=True, text=True)


def test_geometry_definitions_cannot_enter_production_preparation(tmp_path):
    from thesis_AHS.execution.prepare import prepare_experiment
    path = tmp_path / "geometry.json"
    path.write_text(json.dumps(geometry_configuration()))
    with pytest.raises(ValueError, match="production model preparation is not enabled"):
        prepare_experiment(path, tmp_path / "must_not_exist")
    assert not (tmp_path / "must_not_exist").exists()


def test_validation_script_exports_headless_artifacts_and_refuses_overwrite(tmp_path, monkeypatch):
    from validation import validate_configurable_fold as validation
    monkeypatch.setattr(validation, "validation_configurations", lambda: [("reference", validation.example_configuration(completeness=.4, noise_z_std=5.))])
    rows, manifest = validation.run_validation(tmp_path)
    assert manifest["valid_cases"] == 1
    assert manifest["wbgeo_evaluations"] == 0
    assert rows[0]["n_total_observations"] == 35
    for name in ("reference_2d.png", "reference_3d.png"):
        assert (tmp_path / "cases" / name).read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "orientation_comparison.png").exists()
    assert len(json.loads((tmp_path / "rejected_controls.json").read_text())) == 2
    original = (tmp_path / "summary.csv").read_bytes()
    with pytest.raises(ValueError, match="already exist"):
        validation.run_validation(tmp_path)
    assert (tmp_path / "summary.csv").read_bytes() == original
