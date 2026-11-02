"""Phase C method applicability, backend routing and tiny numerical checks."""

from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import RBFInterpolator

from core.structural_modeling_components.interpolator_functions.interpolator_parameters import RBFParams, OKParams, UKParams
from thesis_AHS.configuration import validate_configuration
from thesis_AHS.configuration_v2 import resolve_sampling_configuration
from thesis_AHS.interpolation_v2 import observation_frame, run_interpolation_v2
from thesis_AHS.geometry import sample_configurable_geometry
from thesis_AHS.parameter_registry import REGISTRY, scalar_problem
from thesis_AHS.evaluation import evaluate_reconstruction
from validation.validate_interpolation_capabilities import tiny_inputs, backend_field, kriging_parameters, example_configuration


@pytest.mark.parametrize("degree", [None, 1, 2, 3])
def test_degree_model_accepts_admissible_conditions(degree):
    assert RBFParams(degree=degree).degree == degree


@pytest.mark.parametrize("degree", [-2, -1, 0, 1.0, 1.5, True, "2"])
def test_degree_model_rejects_inadmissible_tps_conditions(degree):
    with pytest.raises(ValueError):
        RBFParams(degree=degree)


@pytest.mark.parametrize("scale", [0., -1., float("inf"), float("nan")])
def test_invalid_vertical_metric(scale):
    with pytest.raises(ValueError):
        RBFParams(a_z=scale)


def test_default_degree_and_identity_reproduce_independent_scipy():
    data, grid = tiny_inputs()
    values = data["formation"].map({"rock1": 1., "rock2": 2.}).to_numpy()
    xx, yy, zz = np.meshgrid(grid.gridx, grid.gridy, grid.gridz, indexing="ij")
    queries = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    expected = RBFInterpolator(data[["X", "Y", "Z"]].to_numpy(), values, kernel="thin_plate_spline", smoothing=.02, epsilon=None, neighbors=None)(queries).reshape(grid.resolution).T
    for params in ({"smoothing": .02}, {"smoothing": .02, "degree": 1}, {"smoothing": .02, "a_z": 1.}):
        np.testing.assert_array_equal(backend_field("rbf", params), expected)


@pytest.mark.parametrize("scale", [.5, 1., 2.])
@pytest.mark.parametrize("degree", [None, 2])
def test_rbf_forwarding_and_transformed_queries_without_mutation(monkeypatch, scale, degree):
    module = import_module("core.structural_modeling_components.interpolator_functions.radial_basis_function")
    data, grid = tiny_inputs()
    data_before = data.copy(deep=True)
    xx, yy, zz = np.meshgrid(grid.gridx, grid.gridy, grid.gridz, indexing="ij")
    grid.grid_coordinates = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    original_query = grid.grid_coordinates.copy()
    captured = {}
    class Spy:
        def __init__(self, coords, values, **kwargs):
            captured.update(coords=coords.copy(), kwargs=kwargs)
        def __call__(self, query):
            captured["query"] = query.copy()
            return np.zeros(len(query))
    monkeypatch.setattr(module, "RBFInterpolator", Spy)
    backend_field("rbf", {"smoothing": .037, "degree": degree, "a_z": scale}, data, grid)
    expected = data[["X", "Y", "Z"]].to_numpy().copy()
    expected[:, 2] *= scale
    queries = original_query.copy(); queries[:, 2] *= scale
    np.testing.assert_array_equal(captured["coords"], expected)
    np.testing.assert_array_equal(captured["query"], queries)
    assert captured["kwargs"]["smoothing"] == .037
    assert captured["kwargs"].get("degree") == degree
    assert ("degree" in captured["kwargs"]) == (degree is not None)
    pd.testing.assert_frame_equal(data, data_before)
    np.testing.assert_array_equal(grid.grid_coordinates, original_query)


@pytest.mark.parametrize("problem", ["count", "rank"])
def test_polynomial_support_rejected_before_scipy_fit(monkeypatch, problem):
    module = import_module("core.structural_modeling_components.interpolator_functions.radial_basis_function")
    data, grid = tiny_inputs()
    if problem == "count":
        data = data.iloc[[0, 1, 2, 12, 13, 14]].copy()
    else:
        data.loc[data.formation == "rock1", "Z"] = .3
        data.loc[data.formation == "rock2", "Z"] = .6
    monkeypatch.setattr(module, "RBFInterpolator", lambda *args, **kwargs: pytest.fail("SciPy must not be called with invalid polynomial support"))
    with pytest.raises(ValueError, match="observations|rank deficient"):
        backend_field("rbf", {"degree": 2}, data, grid)


def test_degree_and_anisotropy_have_measurable_backend_effects():
    reference = backend_field("rbf", {"smoothing": .02})
    for params in ({"smoothing": .02, "degree": 2}, {"smoothing": .02, "a_z": .5}, {"smoothing": .02, "a_z": 2}):
        assert np.max(np.abs(backend_field("rbf", params)-reference)) > 1e-6


@pytest.mark.parametrize("method, constructor", [("ordinary_kriging", "OrdinaryKriging3D"), ("universal_kriging", "UniversalKriging3D")])
def test_all_kriging_values_reach_backend(monkeypatch, method, constructor):
    module = import_module("core.structural_modeling_components.interpolator_functions."+method)
    captured = {}
    class Spy:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
        def execute(self, style, x, y, z, **kwargs):
            captured["execute"] = kwargs
            return np.zeros((len(z), len(y), len(x))), None
    monkeypatch.setattr(module, constructor, Spy)
    params = kriging_parameters(range=1.7, sill=2., nugget=.2)
    if method == "universal_kriging":
        params["drift_terms"] = ["regional_linear"]
    backend_field(method, params)
    assert captured["variogram_parameters"] == [2., 1.7, .2]
    for name in ("anisotropy_scaling_y", "anisotropy_scaling_z", "anisotropy_angle_x", "anisotropy_angle_y", "anisotropy_angle_z"):
        assert captured[name] == params[name]
    assert captured["execute"]["backend"] == "vectorized"
    if method == "universal_kriging":
        assert captured["drift_terms"] == ["regional_linear"]


@pytest.mark.parametrize("cls", [OKParams, UKParams])
def test_kriging_default_rotations_preserve_zero_convention(cls):
    params = cls()
    assert [params.anisotropy_angle_x, params.anisotropy_angle_y, params.anisotropy_angle_z] == [0, 0, 0]
    with pytest.raises(ValueError):
        cls(anisotropy_angle_z=float("nan"))


@pytest.mark.parametrize("method", ["ordinary_kriging", "universal_kriging"])
@pytest.mark.parametrize("scale", [.1, 10.])
def test_proportional_sill_nugget_mean_invariance(method, scale):
    reference = backend_field(method, kriging_parameters())
    field = backend_field(method, kriging_parameters(sill=scale, nugget=.1*scale))
    np.testing.assert_allclose(field, reference, atol=1e-10, rtol=0)


@pytest.mark.parametrize("method", ["ordinary_kriging", "universal_kriging"])
def test_nugget_fraction_and_rotation_are_not_silently_ignored(method):
    reference = backend_field(method, kriging_parameters())
    fraction_changed = backend_field(method, kriging_parameters(nugget=.4))
    rotation_changed = backend_field(method, kriging_parameters(anisotropy_angle_x=0, anisotropy_angle_y=0, anisotropy_angle_z=0))
    assert np.max(np.abs(reference-fraction_changed)) > 1e-6
    assert np.max(np.abs(reference-rotation_changed)) > 1e-6


@pytest.mark.parametrize("method, bad", [("rbf", "sill"), ("rbf", "range"), ("ordinary_kriging", "degree"), ("ordinary_kriging", "kernel"), ("universal_kriging", "kernel"), ("universal_kriging", "a_z")])
def test_invalid_parameter_method_combinations(method, bad):
    config = example_configuration(method)
    config["fixed"][bad] = 1
    with pytest.raises(ValueError):
        validate_configuration(config)


@pytest.mark.parametrize("method", ["ordinary_kriging", "universal_kriging"])
@pytest.mark.parametrize("model", ["gaussian", "spherical", "exponential"])
def test_supported_variogram_conditions(method, model):
    config = example_configuration(method)
    config["interpolation"]["conditions"]["variogram_model"] = model
    assert validate_configuration(config) == config


@pytest.mark.parametrize("model", ["linear", "power", "hole-effect", "custom", "unknown"])
def test_unsupported_variogram_parameterizations_fail_clearly(model):
    config = example_configuration("ordinary_kriging")
    config["interpolation"]["conditions"]["variogram_model"] = model
    with pytest.raises(ValueError, match="variograms"):
        validate_configuration(config)


@pytest.mark.parametrize("drift", [[], ["regional_linear"]])
def test_explicit_uk_drift_supported(drift):
    config = example_configuration("universal_kriging")
    config["interpolation"]["conditions"]["drift_terms"] = drift
    assert validate_configuration(config) == config


@pytest.mark.parametrize("drift", ["regional_linear", ["unsupported"], ["specified"], ["functional"], ["regional_linear", "regional_linear"]])
def test_unsupported_or_underspecified_drift_rejected(drift):
    config = example_configuration("universal_kriging")
    config["interpolation"]["conditions"]["drift_terms"] = drift
    with pytest.raises(ValueError, match="drift_terms"):
        validate_configuration(config)


@pytest.mark.parametrize("name", ["degree", "kernel", "epsilon", "neighbors", "variogram_model", "drift_terms"])
def test_conditions_and_fixed_settings_are_not_scalar_factors(name):
    with pytest.raises(ValueError):
        scalar_problem([{"name": name, "bounds": [1, 2]}])


def test_registry_metadata_and_smoothing_resolution():
    p = REGISTRY["log10_smoothing"]
    assert p.methods == ("rbf",) and p.transform == "power10" and p.usage == "sa_factor"
    config = example_configuration("rbf")
    config["factors"] = [{"name": "log10_smoothing", "bounds": [1., 3.]}]
    del config["fixed"]["log10_smoothing"]
    result = resolve_sampling_configuration(config, {"log10_smoothing": 2.5})
    assert result["interpolation"]["input_values"]["log10_smoothing"] == 2.5
    assert result["interpolation"]["physical_values"]["smoothing"] == 10**2.5
    assert result["interpolation"]["physical_values"]["a_z"] == 1
    assert result["interpolation"]["production_bounds_approved"] is False


@pytest.mark.parametrize("change", ["degree_float", "degree_zero", "epsilon", "neighbors", "bad_scale", "overflow_smoothing", "missing", "nugget_over_sill", "unsafe_box", "degree_count"])
def test_invalid_configurations(change):
    config = example_configuration("ordinary_kriging" if change in {"nugget_over_sill", "unsafe_box"} else "rbf")
    if change == "degree_float": config["interpolation"]["conditions"]["degree"] = 1.0
    elif change == "degree_zero": config["interpolation"]["conditions"]["degree"] = 0
    elif change == "epsilon": config["interpolation"]["settings"]["epsilon"] = 1.
    elif change == "neighbors": config["interpolation"]["settings"]["neighbors"] = 20
    elif change == "bad_scale": config["fixed"]["a_z"] = 0
    elif change == "overflow_smoothing": config["fixed"]["log10_smoothing"] = 400
    elif change == "missing": del config["fixed"]["a_z"]
    elif change == "nugget_over_sill": config["fixed"]["nugget"] = 2.
    elif change == "unsafe_box":
        del config["fixed"]["nugget"]
        config["factors"] = [{"name": "nugget", "bounds": [0, 2.]}]
    else: config["interpolation"]["conditions"]["degree"] = 5
    with pytest.raises(ValueError): validate_configuration(config)


@pytest.mark.parametrize("method", ["rbf", "ordinary_kriging", "universal_kriging"])
def test_same_geometry_sampling_cross_method_evaluation_contract(method):
    config = example_configuration(method)
    reference_geometry, reference_design, reference_observations = sample_configurable_geometry(example_configuration("rbf"))
    geometry, design, observations = sample_configurable_geometry(config)
    np.testing.assert_array_equal(design.xy, reference_design.xy)
    np.testing.assert_array_equal(observations.z_observed, reference_observations.z_observed)
    original = observation_frame(observations)
    preserved = original.copy(deep=True)
    resolved = resolve_sampling_configuration(config)["interpolation"]
    result = run_interpolation_v2(resolved, original, grid_extent=config["geometry"]["domain"], grid_resolution=(9,7,11))
    assert result.scalar_field.shape == (9,7,11) and np.isfinite(result.scalar_field).all()
    metrics, surfaces = evaluate_reconstruction(result, geometry.interfaces, tolerance=20.)
    assert np.isfinite([metrics.interface_match, metrics.lithology_match, metrics.mean_rmse, metrics.mean_mae]).all()
    pd.testing.assert_frame_equal(original, preserved)
    assert tuple(result.grid.extent) == tuple(config["geometry"]["domain"])


def test_v2_production_preparation_stays_disabled(tmp_path):
    import json
    from thesis_AHS.execution.prepare import prepare_experiment
    path = tmp_path/"capability.json"
    path.write_text(json.dumps(example_configuration("rbf")))
    with pytest.raises(ValueError, match="production model preparation is not enabled"):
        prepare_experiment(path, tmp_path/"not_created")
    assert not (tmp_path/"not_created").exists()


def test_v2_default_degree_rank_preflight_precedes_wbgeo_assembly(monkeypatch):
    from core.structural_modeling_components import general
    config = example_configuration("rbf")
    resolved = resolve_sampling_configuration(config)["interpolation"]
    points, _ = tiny_inputs()
    points["Y"] = points["X"]
    points["Z"] = points["X"]
    monkeypatch.setattr(general, "build_structural_frame", lambda **kwargs: pytest.fail("Invalid v2 polynomial support must be rejected before assembly"))
    with pytest.raises(ValueError, match="rank deficient"):
        run_interpolation_v2(resolved, points, grid_extent=config["geometry"]["domain"], grid_resolution=(9,7,11))
