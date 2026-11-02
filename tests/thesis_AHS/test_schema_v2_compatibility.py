"""Opt-in v2 dispatch; no changes to legacy configuration or scientific paths."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from thesis_AHS.configuration import load_configuration, validate_configuration
from thesis_AHS.configuration_v2 import resolve_sampling_configuration
from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.sampling_design import generate_sampling_design
from test_sampling_fixed_count import sampling_config


ROOT = Path(__file__).resolve().parents[2]


def test_v2_loader_and_integer_resolution(tmp_path):
    config = sampling_config()
    del config["fixed"]["n_locations"]
    config["factors"] = [{"name": "n_locations", "bounds": [10, 50]}]
    path = tmp_path / "sampling.json"
    path.write_text(json.dumps(config))
    assert load_configuration(path) == config
    resolved = resolve_sampling_configuration(config, {"n_locations": .5})
    assert resolved["design_values"] == {"n_locations": .5}
    assert resolved["physical_values"]["n_locations"] == 30
    assert len(generate_sampling_design(config, {"n_locations": .5}).xy) == 30


def test_production_preparation_explicitly_refuses_sampling_only_v2(tmp_path):
    path = tmp_path / "sampling.json"
    path.write_text(json.dumps(sampling_config()))
    with pytest.raises(ValueError, match="sampling-only"):
        prepare_experiment(path, tmp_path / "must_not_exist")
    assert not (tmp_path / "must_not_exist").exists()


@pytest.mark.parametrize("path, value", [
    (("schema_version",), True), (("purpose",), "production"),
    (("experiment_id",), ""), (("conditions", "scenario"), "new_fold"),
    (("sampling", "generator"), "perturbed_regular_grid"),
    (("sampling", "domain"), [0, 0, 0, 1]),
    (("sampling", "domain"), [0, 1, 0, float("inf")]),
    (("sampling", "candidate_count"), 1), (("sampling", "candidate_count"), 4.0),
    (("replication", "master_seed"), -1), (("replication", "replicate_id"), True),
    (("fixed", "n_locations"), 20.0), (("fixed", "n_locations"), 2),
    (("fixed", "coverage"), 0), (("fixed", "coverage"), 1.1),
    (("fixed", "completeness"), .1), (("fixed", "completeness"), 1.1),
    (("fixed", "noise_z_std"), -1), (("fixed", "arrangement_beta"), float("nan")),
    (("factors",), [{"name": "replicate_id", "bounds": [0, 5]}]),
])
def test_invalid_v2_fields(path, value):
    config = sampling_config()
    destination = config
    for name in path[:-1]:
        destination = destination[name]
    destination[path[-1]] = value
    with pytest.raises(ValueError):
        validate_configuration(config)


def test_v2_rejects_unknown_controls_factor_overlap_and_unsafe_factor_bounds():
    for name in ("sampling_anisotropy", "noise_xy_std", "delta", "sampling_sigma"):
        config = sampling_config()
        config["fixed"][name] = 1
        with pytest.raises(ValueError):
            validate_configuration(config)
    config = sampling_config()
    config["factors"] = [{"name": "n_locations", "bounds": [10, 20]}]
    with pytest.raises(ValueError):
        validate_configuration(config)
    del config["fixed"]["n_locations"]
    config["fixed"]["completeness"] = .2
    with pytest.raises(ValueError, match="three complete"):
        validate_configuration(config)


def test_missing_or_extra_design_coordinates_rejected():
    for values in ({"n_locations": 20}, {"replicate_id": 1}):
        with pytest.raises(ValueError):
            resolve_sampling_configuration(sampling_config(), values)


def test_schema_v1_configuration_is_unchanged_and_isolated():
    for filename in ("morris_gentle_fold.json", "morris_tight_fold.json", "sobol_gentle_fold_smoothing_v2.json", "sobol_tight_fold_smoothing_v2.json", "optimization_gentle_fold_sampling_v1.json"):
        path = ROOT / "configs" / filename
        original = json.loads(path.read_text(encoding="utf-8-sig"))
        assert original["schema_version"] == 1
        assert load_configuration(path) == original
    from thesis_AHS.parameters import PARAMETERS
    assert set(PARAMETERS) == {"log10_smoothing", "delta", "sampling_sigma"}


def test_v2_validation_is_pure_and_foundation_import_is_lightweight():
    config = sampling_config()
    original = deepcopy(config)
    validated = validate_configuration(config)
    validated["fixed"]["n_locations"] = 80
    assert config == original
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys; import thesis_AHS.configuration_v2; import thesis_AHS.parameter_registry; "
                    "assert not any(n.split('.')[0] in {'numpy','scipy','SALib','core','matplotlib'} for n in sys.modules)"],
                   cwd=ROOT, check=True, capture_output=True, text=True)


def test_sampling_validation_exports_and_refuses_overwrite(tmp_path, monkeypatch):
    from validation import validate_sampling_redesign as validation
    monkeypatch.setattr(validation, "validation_configurations", lambda: [sampling_config(completeness=.4, noise_z_std=5.)])
    rows, manifest = validation.run_validation(tmp_path)
    assert manifest["wbgeo_evaluations"] == 0
    assert rows[0]["n_total_observations"] == 35
    assert (tmp_path / "cases/case_01.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "cases/case_01_observations.csv").exists()
    summary = (tmp_path / "summary.csv").read_bytes()
    with pytest.raises(ValueError, match="already exist"):
        validation.run_validation(tmp_path)
    assert (tmp_path / "summary.csv").read_bytes() == summary
