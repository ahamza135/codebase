"""Native-integration contracts; archived Phase C tests remain unchanged."""

from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import RBFInterpolator

from thesis_AHS.configuration_v2 import resolve_sampling_configuration
from thesis_AHS.interpolation_v2 import (
    UnsupportedNativeInterpolation, native_backend_configuration,
    observation_frame, run_interpolation_v2,
)
from thesis_AHS.interface_extraction import extract_interface
from thesis_AHS.realizations_v2 import observation_identity, sample_realized
from validation.validate_interpolation_capabilities import example_configuration, tiny_inputs, backend_field


def resolved(method="rbf", **updates):
    config = example_configuration(method)
    config["fixed"].update(updates)
    return resolve_sampling_configuration(config)["interpolation"]


@pytest.mark.parametrize("scale", [.5, 1., 2.])
def test_native_rbf_matches_explicit_scipy_metric(scale):
    data, grid = tiny_inputs()
    before = data.copy(deep=True)
    settings = native_backend_configuration(resolved(a_z=scale))["backend_parameters"]
    settings["smoothing"] = .02
    actual = backend_field("rbf", settings, data, grid)
    metric = np.array([1., 1., scale])
    xyz = data[["X", "Y", "Z"]].to_numpy()
    queries = np.stack(np.meshgrid(grid.gridx, grid.gridy, grid.gridz, indexing="ij"), axis=-1).reshape(-1, 3)
    labels = data.formation.map({"rock1": 1., "rock2": 2.}).to_numpy()
    expected = RBFInterpolator(xyz*metric, labels, kernel="thin_plate_spline", smoothing=.02, degree=1)(queries*metric).reshape(grid.resolution).T
    np.testing.assert_array_equal(actual, expected)
    pd.testing.assert_frame_equal(data, before)


@pytest.mark.parametrize("scale", [.5, 1., 2.])
def test_native_rbf_transforms_observations_and_queries_once(monkeypatch, scale):
    module = import_module("core.structural_modeling_components.interpolator_functions.radial_basis_function")
    captured = {}
    class Spy:
        def __init__(self, xyz, values, **kwargs):
            captured.update(xyz=xyz.copy(), kwargs=kwargs)
        def __call__(self, xyz):
            captured["queries"] = xyz.copy()
            return np.zeros(len(xyz))
    monkeypatch.setattr(module, "RBFInterpolator", Spy)
    points, grid = tiny_inputs()
    query = np.stack(np.meshgrid(grid.gridx, grid.gridy, grid.gridz, indexing="ij"), axis=-1).reshape(-1, 3)
    settings = native_backend_configuration(resolved(a_z=scale))["backend_parameters"]
    backend_field("rbf", settings, points, grid)
    metric = np.array([1., 1., scale])
    np.testing.assert_array_equal(captured["xyz"], points[["X", "Y", "Z"]].to_numpy()*metric)
    np.testing.assert_array_equal(captured["queries"], query*metric)
    assert "degree" not in captured["kwargs"]
    assert "a_z" not in settings


@pytest.mark.parametrize("degree", [None, 1])
def test_native_default_degree_explicit_metadata(degree):
    config = example_configuration("rbf")
    config["interpolation"]["conditions"]["degree"] = degree
    native = native_backend_configuration(resolve_sampling_configuration(config)["interpolation"])
    assert native["metadata"]["requested_degree"] == degree
    assert native["metadata"]["effective_degree"] == 1
    assert not native["metadata"]["production_authorized"]


@pytest.mark.parametrize("degree", [2, 3])
def test_archived_degree_remains_readable_but_execution_rejects_before_assembly(monkeypatch, degree):
    from core.structural_modeling_components import general
    config = example_configuration("rbf")
    config["interpolation"]["conditions"]["degree"] = degree
    historical = resolve_sampling_configuration(config)["interpolation"]
    assert historical["physical_values"]["degree"] == degree
    monkeypatch.setattr(general, "build_structural_frame", lambda **kw: pytest.fail("must reject before assembly"))
    with pytest.raises(UnsupportedNativeInterpolation, match="degree 1 only"):
        run_interpolation_v2(historical, tiny_inputs()[0], grid_extent=config["geometry"]["domain"], grid_resolution=(5,4,3))


@pytest.mark.parametrize("method", ["ordinary_kriging", "universal_kriging"])
@pytest.mark.parametrize("fraction", [.005, .05, .20])
def test_native_nugget_uses_native_variogram_helper(method, fraction):
    from core.structural_modeling_components.interpolator_functions.interpolator_parameters import (
        OKParams, UKParams, kriging_variogram_parameters,
    )
    native = native_backend_configuration(resolved(method, nugget=fraction))
    cls = OKParams if method == "ordinary_kriging" else UKParams
    expected = kriging_variogram_parameters(cls(**native["backend_parameters"]))
    assert native["metadata"]["requested_nugget_fraction"] == fraction
    assert native["metadata"]["effective_backend_nugget"] == expected[2]
    assert expected == [1., 1000., fraction+1e-6]
    assert "sill" not in native["backend_parameters"]
    if method == "universal_kriging":
        assert "neighbors" not in native["backend_parameters"]
        assert "drift_terms" not in native["backend_parameters"]


@pytest.mark.parametrize("method, constructor", [("ordinary_kriging", "OrdinaryKriging3D"), ("universal_kriging", "UniversalKriging3D")])
def test_native_kriging_forwarding_includes_jitter_not_obsolete_fields(monkeypatch, method, constructor):
    module = import_module("core.structural_modeling_components.interpolator_functions."+method)
    captured = {}
    class Spy:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
        def execute(self, style, x, y, z, **kwargs):
            return np.zeros((len(z), len(y), len(x))), None
    monkeypatch.setattr(module, constructor, Spy)
    native = native_backend_configuration(resolved(method, nugget=.05, anisotropy_scaling_y=.8, anisotropy_scaling_z=1.4))
    backend_field(method, native["backend_parameters"])
    assert captured["variogram_parameters"] == [1., 1000., .05+1e-6]
    assert captured["anisotropy_scaling_y"] == .8
    assert captured["anisotropy_scaling_z"] == 1.4
    assert all(captured["anisotropy_angle_"+a] == 0. for a in "xyz")
    if method == "universal_kriging":
        assert captured["drift_terms"] == ["regional_linear"]


@pytest.mark.parametrize("method", ["ordinary_kriging", "universal_kriging"])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_supported_nonzero_rotation_forwarded_without_sign_change(method, axis):
    name = "anisotropy_angle_"+axis
    native = native_backend_configuration(resolved(method, **{name: -15.}))
    assert native["backend_parameters"][name] == -15.
    assert native["metadata"]["rotations"][name] == -15.


@pytest.mark.parametrize("method", ["ordinary_kriging", "universal_kriging"])
def test_nonunit_absolute_sill_requires_explicit_adaptation(method):
    with pytest.raises(UnsupportedNativeInterpolation, match="full sill at 1"):
        native_backend_configuration(resolved(method, sill=2.))


def test_empty_historical_uk_drift_is_not_native_linear():
    config = example_configuration("universal_kriging")
    config["interpolation"]["conditions"]["drift_terms"] = []
    with pytest.raises(UnsupportedNativeInterpolation, match="regional_linear"):
        native_backend_configuration(resolve_sampling_configuration(config)["interpolation"])


def test_tampered_resolved_physical_settings_rejected():
    r = resolved()
    r["physical_values"]["a_z"] = 2.
    with pytest.raises(ValueError, match="do not match"):
        native_backend_configuration(r)


@pytest.mark.parametrize("method", ["rbf", "ordinary_kriging", "universal_kriging"])
def test_actual_model_asymmetric_grid_matches_backend_and_keeps_observations(method):
    from core.structural_modeling_components.interpolator_functions.fitted_field import snap_to_isovalues
    config = example_configuration(method)
    geometry, design, obs = sample_realized(config)
    identity = observation_identity(obs)
    points = observation_frame(obs)
    before = points.copy(deep=True)
    r = resolve_sampling_configuration(config)["interpolation"]
    model = run_interpolation_v2(r, points, grid_extent=config["geometry"]["domain"], grid_resolution=(5,4,7))
    native = native_backend_configuration(r)["backend_parameters"]
    raw_zyx = backend_field(method, native, points, model.grid)
    assert raw_zyx.shape == (7,4,5)
    expected = snap_to_isovalues(raw_zyx.transpose(2,1,0), [1.,2.])
    np.testing.assert_allclose(model.scalar_field, expected, atol=1e-12, rtol=0)
    assert model.scalar_field.shape == model.lithology.shape == (5,4,7)
    assert model.scalar_values == {"rock2": 2., "rock1": 1.}
    assert model.element_ids == {"rock2": 2, "rock1": 1}
    assert set(np.unique(model.lithology)) <= {0,1,2}
    pd.testing.assert_frame_equal(points, before)
    assert observation_identity(obs) == identity


def test_native_input_sorting_strings_and_immutability():
    from core.object_components import InputData_StructuralElements
    data, _ = tiny_inputs()
    before = data.copy(deep=True)
    wrapped = InputData_StructuralElements(name="native_test", mapping_object={"Strat_Series1": ("rock2", "rock1")}, surface_points=data)
    pd.testing.assert_frame_equal(data, before)
    assert wrapped.surface_points.formation.tolist() == ["rock2"]*12+["rock1"]*12
    assert not isinstance(wrapped.surface_points.formation.dtype, pd.CategoricalDtype)
    assert all(isinstance(s, str) for s in wrapped.surface_points.formation)
    # Compare observations as a multiset; sorting must preserve every physical row.
    keys = ["formation", "X", "Y", "Z"]
    pd.testing.assert_frame_equal(wrapped.surface_points.sort_values(keys).reset_index(drop=True), data.sort_values(keys).reset_index(drop=True))


def test_native_snapping_exact_zero_and_bracket_with_no_extraction_changes():
    from core.structural_modeling_components.interpolator_functions.fitted_field import snap_to_isovalues
    grid = SimpleNamespace(gridz=np.array([0., 1., 2.]))
    original = np.array([[[0., 1.+1e-10, 2.]]])
    preserved = original.copy()
    snapped = snap_to_isovalues(original, [1.])
    raw_z, _ = extract_interface(original, 1., grid)
    new_z, _ = extract_interface(snapped, 1., grid)
    np.testing.assert_array_equal(new_z, [[1.]])
    assert 0 < float(np.max(np.abs(new_z-raw_z))) < 1e-9
    np.testing.assert_array_equal(original, preserved)
    bracket, _ = extract_interface(np.array([[[0., .8, 2.]]]), 1., grid)
    np.testing.assert_allclose(bracket, [[1.+.2/1.2]], atol=1e-15, rtol=0)


def test_native_lithology_ties_are_on_younger_side(monkeypatch):
    from core.structural_modeling_components import general
    def exact_isovalues(*, grid, **kwargs):
        profile = np.where(grid.gridz < 300., 0., np.where(grid.gridz < 700., 1., 2.))
        return np.broadcast_to(profile[:,None,None], (len(grid.gridz),len(grid.gridy),len(grid.gridx))).copy(), {"rock1": 1., "rock2": 2.}
    monkeypatch.setitem(general.interpolate_dispatch, general.InterpolationMethod.RADIAL_BASIS_FUNCTION, exact_isovalues)
    config = example_configuration("rbf")
    _, _, obs = sample_realized(config)
    model = run_interpolation_v2(resolve_sampling_configuration(config)["interpolation"], observation_frame(obs), grid_extent=config["geometry"]["domain"], grid_resolution=(3,3,3))
    np.testing.assert_array_equal(model.scalar_field[0,0], [0.,1.,2.])
    np.testing.assert_array_equal(model.lithology[0,0], [0,model.element_ids["rock1"],model.element_ids["rock2"]])


def test_native_boundary_preserves_archived_resolution_and_registry():
    from thesis_AHS.parameter_registry import REGISTRY
    historical = resolved()
    before = deepcopy(historical)
    native_backend_configuration(historical)
    assert historical == before
    assert REGISTRY["degree"].minimum == 1
    assert "anisotropy_angle_x" in REGISTRY
    assert REGISTRY["a_z"].methods == ("rbf",)


def test_changed_native_core_still_rejected_by_historical_provenance():
    from thesis_AHS.morris_campaign_v2 import provenance
    with pytest.raises(ValueError, match="Validated scientific source changed"):
        provenance()


@pytest.mark.parametrize("resolution", [(3,3), (3,3,1), (3,3,3.0), (3,3,True)])
def test_nonregular_grid_contract_rejected(resolution):
    config = example_configuration("rbf")
    with pytest.raises(ValueError, match="regular XYZ grid"):
        run_interpolation_v2(resolved(), tiny_inputs()[0], grid_extent=config["geometry"]["domain"], grid_resolution=resolution)


def test_paired_native_candidate_reference_keep_identical_observations(tmp_path):
    from thesis_AHS.paired_reference import evaluate_pair, evaluate_interpolation
    from thesis_AHS.morris_campaign import content_hash
    from thesis_AHS.storage import METRIC_NAMES
    config = example_configuration("rbf")
    config["fixed"]["n_locations"] = 49
    geometry, _, obs = sample_realized(config)
    data_hash = observation_identity(obs)
    candidate = resolved(a_z=2.)
    reference = resolved(a_z=1.)
    identity = {"diagnostic_identity": "task4_native_pair_test", "observations_sha256": data_hash}
    config.update(grid={"extent": config["geometry"]["domain"], "resolution": [5,4,9]},
                  evaluation={"interface_tolerance": 20., "extraction_mode": "linear_crossing_v2", "no_crossing_policy": "fail", "reference_error_floor": 1e-12,
                              "absolute_responses": ["quality_mean_percent", "lithology_match_percent", "mean_rmse", "mean_mae"]})
    state = {"config": config, "geometry": geometry, "observations": obs, "candidate": candidate, "reference": reference,
             "reference_identity": identity, "metadata": {"reference_key": content_hash(identity), "data_identity": {"observations_sha256": data_hash}}}
    seen = []
    def evaluator(s, settings):
        seen.append((id(s["observations"]), observation_identity(s["observations"])))
        return evaluate_interpolation(s, settings)
    result = evaluate_pair(state, tmp_path, {"diagnostic_source": "Task4", "production_authorized": False}, evaluator=evaluator)
    assert seen == [(id(obs),data_hash)]*2
    assert result["candidate_data_sha256"] == result["reference_data_sha256"] == data_hash
    assert result["data_byte_identical"] is True
    assert set(result["candidate"]["metrics"]) == set(METRIC_NAMES)
    assert observation_identity(obs) == data_hash


@pytest.mark.parametrize("method", ["ordinary_kriging", "universal_kriging"])
def test_rotated_candidate_keeps_existing_isotropic_paired_reference(method):
    from thesis_AHS import morris_campaign_v2 as campaign
    from thesis_AHS.storage import read_json
    config=next(c for c in campaign.experiments(read_json(campaign.DEFAULT_CONFIG))[1] if c["interpolation"]["method"]==method)
    problem=campaign.problem_for(config["factors"])
    values={name:(.4 if name=="n_locations" else sum(bounds)/2) for name,bounds in zip(problem["names"],problem["bounds"])}
    values.update(anisotropy_angle_x=20.,anisotropy_angle_y=-15.,anisotropy_angle_z=35.)
    state=campaign.resolve_state(config,values)
    candidate=native_backend_configuration(state["candidate"])
    reference=native_backend_configuration(state["reference"])
    for axis,value in zip("xyz",[20.,-15.,35.]):
        assert candidate["backend_parameters"]["anisotropy_angle_"+axis]==value
        assert reference["backend_parameters"]["anisotropy_angle_"+axis]==0.
    assert reference["backend_parameters"]["anisotropy_scaling_y"]==reference["backend_parameters"]["anisotropy_scaling_z"]==1.
    assert reference["metadata"]["requested_nugget_fraction"]==.05
    assert state["metadata"]["data_identity"]["observations_sha256"]==observation_identity(state["observations"])
