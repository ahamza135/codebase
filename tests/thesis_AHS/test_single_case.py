"""Single-case contracts, scenario fidelity, and separation from orchestration."""

import ast
from copy import deepcopy
from dataclasses import asdict, replace
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from thesis_AHS.configuration import load_configuration
from thesis_AHS.evaluation import extract_interface_z_from_scalar_field
from thesis_AHS.interpolation import run_interpolation
from thesis_AHS.model import CaseConfig, evaluate_case
from thesis_AHS.parameters import build_salib_problem, resolve_parameters
from thesis_AHS.scenarios import SCENARIOS, resolve_scenario


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def configuration():
    return load_configuration(ROOT / "configs/morris_gentle_fold.json")


def test_all_fixed_resolution_does_not_create_a_sensitivity_problem():
    selections = [
        {"name": "log10_smoothing", "active": False, "value": 3.0},
        {"name": "delta", "active": False, "value": 200.0},
        {"name": "sampling_sigma", "active": False, "value": 0.2},
    ]
    assert resolve_parameters(selections, {}) == {
        "interpolation": {"settings": {"smoothing": 1000.0}},
        "sampling": {"delta": 200.0, "sampling_sigma": 0.2},
    }
    with pytest.raises(ValueError, match="At least one"):
        build_salib_problem(selections)


@pytest.mark.parametrize("name", ["flat", "gentle_fold", "tight_fold"])
def test_scenario_constants_and_formulas_match_legacy(name):
    source = ROOT / "thesis_AHS/experiment_sampling_kernel_quality.py"
    scenario_constants = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text(encoding="utf-8-sig")).body
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SCENARIOS" for target in node.targets
        )
    )
    from thesis_AHS.ground_truth.ground_truth import sinfold_two_layer_interfaces

    scenario = resolve_scenario(name)
    expected = scenario_constants[name]
    assert {key: value for key, value in asdict(scenario).items() if key != "name"} == expected
    x, y = np.meshgrid(np.linspace(0, 1000, 11), np.linspace(0, 1000, 7), indexing="ij")
    actual_lower, actual_upper = scenario.interfaces(x, y)
    expected_lower, expected_upper = sinfold_two_layer_interfaces(
        x, y, **{key: expected[key] for key in ("z0", "thickness", "amplitude", "wavelength")}
    )
    np.testing.assert_array_equal(actual_lower, expected_lower)
    np.testing.assert_array_equal(actual_upper, expected_upper)


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="Unknown geological scenario"):
        resolve_scenario("faulted_fold")


def test_case_configuration_uses_only_scientific_sections(configuration):
    minimal = {key: configuration[key] for key in (
        "scenario", "interpolation", "parameters", "sampling", "grid", "evaluation",
    )}
    minimal["evaluation"] = {"interface_tolerance": configuration["evaluation"]["interface_tolerance"]}
    case = CaseConfig.from_configuration(minimal)
    case.validate()
    minimal["parameters"][0]["bounds"][0] = 4.0
    minimal["interpolation"]["settings"]["kernel"] = "cubic"
    assert case.parameters[0]["bounds"] == [2.0, 5.0]
    assert case.interpolation_settings["kernel"] == "thin_plate_spline"


@pytest.mark.parametrize("changes", [
    {"scenario": "faulted_fold"},
    {"interpolation_method": "universal_kriging"},
    {"sampling_strategy": "random"},
    {"sampling_seed": True},
    {"grid_extent": (0, 0, 0, 1000, 0, 1000)},
    {"grid_resolution": (50, 0, 50)},
    {"interface_tolerance": float("nan")},
    {"interpolation_settings": {"kernel": "thin_plate_spline"}},
])
def test_invalid_case_is_rejected_before_interpolation(configuration, changes, monkeypatch):
    model = importlib.import_module("thesis_AHS.model")
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid case reached expensive interpolation.")
    monkeypatch.setattr(model, "run_interpolation", forbidden)
    case = replace(CaseConfig.from_configuration(configuration), **changes)
    with pytest.raises(ValueError):
        evaluate_case(case, {"log10_smoothing": 3.0, "delta": 200.0, "sampling_sigma": 0.2})


def test_adapter_rejects_other_methods_without_running_rbf(monkeypatch):
    adapter = importlib.import_module("thesis_AHS.interpolation")
    def forbidden(*args, **kwargs):
        pytest.fail("Unsupported method reached the RBF adapter.")
    monkeypatch.setattr(adapter, "_run_rbf", forbidden)
    with pytest.raises(ValueError, match="Unsupported interpolation method"):
        adapter.run_interpolation("universal_kriging", {}, None, None, grid_extent=(), grid_resolution=())


def test_adapter_preserves_wbgeo_structure_settings_and_compute_contract(monkeypatch):
    from core.structural_modeling_components import general

    applied = {}
    scalar = np.zeros((50, 50, 50))
    lithology = np.zeros_like(scalar, dtype=int)
    elements = [
        SimpleNamespace(name="rock2", id=2, get_scalar_value=lambda: 2.0),
        SimpleNamespace(name="rock1", id=1, get_scalar_value=lambda: 1.0),
    ]
    group = SimpleNamespace(
        name="Strat_Series1", structural_elements=elements,
        set_interpolation_method=lambda method: applied.update(method=method),
        configure_interpolation_params=lambda **settings: applied.update(settings=settings),
        get_scalar_field=lambda: scalar,
    )
    frame = SimpleNamespace(structural_groups=[group], get_LithBlock=lambda: lithology)
    def build(*, input_data_elements, grid):
        applied["mapping"] = input_data_elements.mapping_object
        applied["grid"] = grid
        return frame
    def compute(actual_frame, *, extract_meshes, verbose):
        assert actual_frame is frame
        assert extract_meshes is False and verbose is False
        return SimpleNamespace(structural_frame=frame)
    monkeypatch.setattr(general, "build_structural_frame", build)
    monkeypatch.setattr(general, "compute_structural_model", compute)
    points = pd.DataFrame({"X": [0.0, 0.0], "Y": [0.0, 0.0], "Z": [400.0, 600.0], "formation": ["rock1", "rock2"]})
    orientations = pd.DataFrame({
        "X": [500.0, 500.0], "Y": [500.0, 500.0], "Z": [600.0, 400.0],
        "G_x": [0.0, 0.0], "G_y": [0.0, 0.0], "G_z": [1.0, 1.0], "formation": ["rock2", "rock1"],
    })
    settings = {"kernel": "thin_plate_spline", "smoothing": 10000.0, "epsilon": None, "neighbors": None}
    result = run_interpolation("rbf", settings, points, orientations,
        grid_extent=(0, 1000, 0, 1000, 0, 1000), grid_resolution=(50, 50, 50))
    assert applied["method"] == "Radial Basis Function"
    assert applied["settings"] == settings
    assert applied["mapping"] == {"Strat_Series1": ("rock2", "rock1")}
    assert tuple(applied["grid"].resolution) == (50, 50, 50)
    assert result.scalar_field is scalar and result.lithology is lithology
    assert result.scalar_values == {"rock2": 2.0, "rock1": 1.0}
    assert result.element_ids == {"rock2": 2, "rock1": 1}


def test_interface_extraction_preserves_first_index_tie_rule():
    field = np.array([[[0.0, 2.0, 4.0]]])
    grid = SimpleNamespace(gridz=np.array([10.0, 30.0, 50.0]))
    np.testing.assert_array_equal(
        extract_interface_z_from_scalar_field(field, 1.0, grid), np.array([[10.0]])
    )


def test_flat_case_runs_without_experiment_sections_files_or_plot_windows(configuration, monkeypatch, tmp_path):
    import matplotlib.pyplot as plt

    minimal = {key: deepcopy(configuration[key]) for key in (
        "scenario", "interpolation", "parameters", "sampling", "grid", "evaluation",
    )}
    minimal["scenario"] = "flat"
    minimal["evaluation"] = {"interface_tolerance": 10.0}
    minimal["parameters"] = [
        {"name": "log10_smoothing", "active": False, "value": 4.0},
        {"name": "delta", "active": False, "value": 200.0},
        {"name": "sampling_sigma", "active": False, "value": 0.0},
    ]
    before = deepcopy(minimal)
    def forbidden(*args, **kwargs):
        pytest.fail("Scientific worker attempted plotting.")
    monkeypatch.setattr(plt, "show", forbidden)
    monkeypatch.setattr(plt, "figure", forbidden)
    monkeypatch.setattr(plt, "savefig", forbidden)
    monkeypatch.chdir(tmp_path)
    result = evaluate_case(minimal, {}, include_artifacts=True)
    assert minimal == before
    assert not list(tmp_path.iterdir())
    assert result.scenario == "flat" and result.n_xy_points == 36
    assert all(np.isfinite(value) for value in asdict(result.metrics).values())
    assert result.metrics.interface_match == 100.0
    np.testing.assert_array_equal(result.artifacts.surfaces["true_lower"], np.full((50, 50), 400.0))
    np.testing.assert_array_equal(result.artifacts.surfaces["true_upper"], np.full((50, 50), 600.0))
