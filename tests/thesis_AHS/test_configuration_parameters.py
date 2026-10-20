"""Configuration failures should be caught before any expensive model execution."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from thesis_AHS.configuration import (
    load_configuration,
    resolve_output_directory,
    validate_configuration,
)
from thesis_AHS.parameters import (
    PARAMETERS,
    ParameterDefinition,
    build_salib_problem,
    resolve_parameters,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def configuration():
    return load_configuration(ROOT / "configs/morris_gentle_fold.json")


def test_active_subset_and_order_determine_problem(configuration):
    selections = deepcopy(configuration["parameters"])
    selections[0] = {"name": "log10_smoothing", "active": False, "value": 3.0}
    selections = [selections[2], selections[0], selections[1]]
    configuration["parameters"] = selections
    validated = validate_configuration(configuration)
    assert build_salib_problem(validated["parameters"]) == {
        "num_vars": 2,
        "names": ["sampling_sigma", "delta"],
        "bounds": [[0.0, 0.4], [150.0, 300.0]],
    }
    assert resolve_parameters(selections, {"delta": 200.0, "sampling_sigma": 0.2}) == {
        "interpolation": {"settings": {"smoothing": 1000.0}},
        "sampling": {"delta": 200.0, "sampling_sigma": 0.2},
    }


def test_registry_extension_does_not_require_problem_engine_changes():
    registry = {
        **PARAMETERS,
        "example_continuous": ParameterDefinition(
            name="example_continuous", target=("example", "value"),
            description="Test-only continuous parameter; not a scientific experiment.",
        ),
    }
    selections = [{"name": "example_continuous", "active": True, "bounds": [1, 3]}]
    assert build_salib_problem(selections, registry=registry) == {
        "num_vars": 1, "names": ["example_continuous"], "bounds": [[1.0, 3.0]],
    }
    assert resolve_parameters(selections, {"example_continuous": 2}, registry=registry) == {
        "example": {"value": 2.0}
    }


@pytest.mark.parametrize("kind", ["integer", "categorical", "boolean"])
def test_noncontinuous_factors_are_not_encoded_as_morris_numbers(kind):
    registry = {
        "unsupported": ParameterDefinition(
            name="unsupported", target=("example",), description="Test-only parameter.",
            parameter_type=kind,
        )
    }
    with pytest.raises(ValueError, match="only continuous"):
        build_salib_problem(
            [{"name": "unsupported", "active": True, "bounds": [0, 1]}], registry=registry
        )


@pytest.mark.parametrize("value, physical", [(2.0, 100.0), (3.0, 1000.0), (5.0, 100000.0)])
def test_logarithmic_smoothing_mapping(configuration, value, physical):
    resolved = resolve_parameters(configuration["parameters"], {
        "log10_smoothing": value, "delta": 150.0, "sampling_sigma": 0.0,
    })
    assert resolved["interpolation"]["settings"]["smoothing"] == physical


@pytest.mark.parametrize("values", [
    {"log10_smoothing": 3, "delta": 150},
    {"log10_smoothing": 3, "delta": 150, "sampling_sigma": 0, "epsilon": 1},
    {"log10_smoothing": 6, "delta": 150, "sampling_sigma": 0},
    {"log10_smoothing": 3, "delta": float("nan"), "sampling_sigma": 0},
])
def test_resolving_rejects_missing_unknown_or_invalid_values(configuration, values):
    with pytest.raises(ValueError):
        resolve_parameters(configuration["parameters"], values)


@pytest.mark.parametrize("name, bounds", [
    ("delta", [0, 300]),
    ("delta", [300, 150]),
    ("sampling_sigma", [-0.1, 0.4]),
    ("log10_smoothing", [2, float("inf")]),
    ("log10_smoothing", [2, float("nan")]),
    ("log10_smoothing", [2, 309]),
    ("log10_smoothing", [-400, 5]),
    ("log10_smoothing", [True, 5]),
])
def test_invalid_parameter_bounds(configuration, name, bounds):
    next(item for item in configuration["parameters"] if item["name"] == name)["bounds"] = bounds
    with pytest.raises(ValueError):
        validate_configuration(configuration)


@pytest.mark.parametrize("change", [
    "unknown", "duplicate", "inactive_without_value", "all_inactive", "missing_parameter",
    "nonboolean_active", "extra_parameter_field",
])
def test_invalid_parameter_selections(configuration, change):
    selections = configuration["parameters"]
    if change == "unknown":
        selections[0]["name"] = "epsilon"
    elif change == "duplicate":
        selections.append(deepcopy(selections[0]))
    elif change == "inactive_without_value":
        selections[0] = {"name": "log10_smoothing", "active": False}
    elif change == "all_inactive":
        configuration["parameters"] = [
            {"name": item["name"], "active": False, "value": item["bounds"][0]}
            for item in selections
        ]
    elif change == "missing_parameter":
        selections.pop()
    elif change == "nonboolean_active":
        selections[0]["active"] = 1
    else:
        selections[0]["transform"] = "identity"
    with pytest.raises(ValueError):
        validate_configuration(configuration)


@pytest.mark.parametrize("path, value", [
    (("schema_version",), True),
    (("scenario",), "faulted_fold"),
    (("interpolation", "method"), "universal_kriging"),
    (("interpolation", "settings", "kernel"), "unknown"),
    (("interpolation", "settings", "epsilon"), 0),
    (("interpolation", "settings", "neighbors"), 2.5),
    (("sampling", "seed"), -1),
    (("sampling", "strategy"), "random"),
    (("sensitivity", "method"), "sobol"),
    (("sensitivity", "levels"), 5),
    (("sensitivity", "trajectories"), 1),
    (("sensitivity", "design_seed"), True),
    (("sensitivity", "analysis", "conf_level"), 1),
    (("sensitivity", "analysis", "num_resamples"), 1),
    (("sensitivity", "analysis", "scaled"), "False"),
    (("grid", "extent"), [0, 0, 0, 1000, 0, 1000]),
    (("grid", "resolution"), [50, 0, 50]),
    (("grid", "resolution"), [50, 50.0, 50]),
    (("evaluation", "interface_tolerance"), -1),
    (("evaluation", "primary_response"), "unknown"),
    (("evaluation", "responses"), ["interface_match", "interface_match"]),
    (("execution", "mode"), "unknown"),
    (("output", "directory"), ""),
    (("output", "case_plot_run_ids"), [41]),
    (("output", "show_plots"), 1),
])
def test_invalid_configuration_fields(configuration, path, value):
    destination = configuration
    for key in path[:-1]:
        destination = destination[key]
    destination[path[-1]] = value
    with pytest.raises(ValueError):
        validate_configuration(configuration)


def test_unknown_configuration_keys_are_not_ignored(configuration):
    configuration["sensitivity"]["design_sead"] = 123
    with pytest.raises(ValueError, match="unknown keys"):
        validate_configuration(configuration)


def test_shape_dependent_kernel_needs_explicit_epsilon(configuration):
    configuration["interpolation"]["settings"]["kernel"] = "gaussian"
    with pytest.raises(ValueError, match="epsilon"):
        validate_configuration(configuration)
    configuration["interpolation"]["settings"]["epsilon"] = 1.0
    validate_configuration(configuration)


def test_hpc_configuration_cannot_show_interactive_plots(configuration):
    configuration["execution"]["mode"] = "hpc"
    validate_configuration(configuration)
    configuration["output"]["show_plots"] = True
    with pytest.raises(ValueError, match="HPC"):
        validate_configuration(configuration)


def test_validation_does_not_share_mutable_state(configuration):
    before = deepcopy(configuration)
    validated = validate_configuration(configuration)
    assert configuration == before
    validated["parameters"][0]["bounds"][0] = 4
    assert configuration == before


def test_json_loader_rejects_duplicate_keys(tmp_path, configuration):
    path = tmp_path / "config.json"
    text = json.dumps(configuration)
    path.write_text(text.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 2'), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_configuration(path)


def test_output_path_is_independent_of_working_directory(tmp_path, monkeypatch):
    path = ROOT / "configs/morris_gentle_fold.json"
    config = load_configuration(path)
    monkeypatch.chdir(tmp_path)
    assert resolve_output_directory(config, path) == (
        ROOT / "results/pipeline/morris_gentle_fold_regression"
    ).resolve()


def test_foundation_imports_do_not_load_wbgeo():
    subprocess.run([
        sys.executable, "-B", "-c",
        "import sys; import thesis_AHS.configuration; "
        "assert not any(n == 'core' or n.startswith('core.') for n in sys.modules); "
        "assert 'SALib' not in sys.modules",
    ], cwd=ROOT, check=True, capture_output=True, text=True)
