"""Frozen experiment inputs and validation for independent per-run results."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import io
import json
import math
import os
from pathlib import Path
import platform
import tempfile

from thesis_AHS.configuration import expected_evaluations, validate_configuration
from thesis_AHS.parameters import build_salib_problem, resolve_parameters


METRIC_NAMES = (
    "rmse_lower", "mae_lower", "quality_lower_percent", "rmse_upper", "mae_upper",
    "quality_upper_percent", "quality_mean_percent", "lithology_match_percent", "mean_rmse", "mean_mae",
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCIENTIFIC_SOURCES = (
    "thesis_AHS/model.py", "thesis_AHS/scenarios.py", "thesis_AHS/interpolation.py",
    "thesis_AHS/evaluation.py", "thesis_AHS/parameters.py", "thesis_AHS/sampling.py",
    "thesis_AHS/metrics.py", "thesis_AHS/ground_truth/ground_truth.py",
    "core/object_components.py", "core/structural_modeling_components/general.py",
    "core/structural_modeling_components/interpolator_functions/radial_basis_function.py",
    "core/structural_modeling_components/interpolator_functions/interpolator_parameters.py",
    "core/structural_modeling_components/structural_objects/structural_objects.py",
    "core/structural_modeling_components/structural_objects/grids/grid_classes.py",
)


class ExperimentValidationError(ValueError):
    """Stored inputs or outputs are inconsistent with the prepared experiment."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read_json(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ExperimentValidationError(f"Duplicate JSON key in {path}: {key}")
            value[key] = item
        return value
    def invalid_constant(value):
        raise ExperimentValidationError(f"Nonfinite JSON constant in {path}: {value}")
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=invalid_constant)
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentValidationError(f"Cannot read {path}: {error}") from error


def atomic_write(path, content, *, replace=False):
    """Publish a complete file. Callers own the directory or hold its run lock."""
    path = Path(path)
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def csv_bytes(rows):
    if not rows:
        raise ValueError("Cannot write an empty table.")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def scientific_provenance():
    packages = {}
    for name in ("numpy", "scipy", "pandas", "SALib", "matplotlib", "pydantic", "py_api_wbgeo"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(), "packages": packages,
        "source_sha256": {name: sha256((PROJECT_ROOT / name).read_bytes()) for name in SCIENTIFIC_SOURCES},
    }


def experiment_fingerprint(configuration_hash, design_hash, provenance, scenario_definition):
    identity = [configuration_hash, design_hash, provenance, scenario_definition]
    return sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode("utf-8"))


@dataclass(frozen=True)
class PreparedExperiment:
    directory: Path
    configuration: dict
    manifest: dict

    @property
    def run_ids(self):
        return self.manifest["run_ids"]


def load_experiment(directory, *, verify_environment=False):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ExperimentValidationError("Unsupported experiment manifest.")
    try:
        configuration_hash = sha256((directory / "configuration.json").read_bytes())
        design_hash = sha256((directory / "design.csv").read_bytes())
        if configuration_hash != manifest["configuration_sha256"] or design_hash != manifest["design_sha256"]:
            raise ExperimentValidationError("Frozen configuration or design hash mismatch.")
        configuration = validate_configuration(read_json(directory / "configuration.json"))
        problem = build_salib_problem(configuration["parameters"])
        count = expected_evaluations(configuration)
        if manifest["experiment_id"] != configuration["experiment_id"] or manifest["problem"] != problem:
            raise ExperimentValidationError("Experiment identity or parameter problem mismatch.")
        if manifest["run_ids"] != list(range(1, count + 1)):
            raise ExperimentValidationError("Manifest has invalid run IDs or design size.")
        fingerprint = experiment_fingerprint(configuration_hash, design_hash, manifest["provenance"], manifest["scenario_definition"])
        if fingerprint != manifest["experiment_fingerprint"]:
            raise ExperimentValidationError("Experiment fingerprint mismatch.")
        if verify_environment and scientific_provenance() != manifest["provenance"]:
            raise ExperimentValidationError("Scientific source or dependency versions differ from preparation.")
    except (KeyError, TypeError, OSError) as error:
        raise ExperimentValidationError(f"Invalid prepared experiment: {error}") from error
    return PreparedExperiment(directory, configuration, manifest)


def expected_parameters(configuration, row):
    active = {item["name"]: row[item["name"]] for item in configuration["parameters"] if item["active"]}
    resolved = resolve_parameters(configuration["parameters"], active)
    design = {item["name"]: float(active[item["name"]] if item["active"] else item["value"]) for item in configuration["parameters"]}
    physical = {**resolved["interpolation"]["settings"], **resolved["sampling"]}
    return active, design, physical


def read_design(experiment, *, run_id=None):
    """Stream design rows; a run-ID lookup returns only its selected row."""
    if run_id is not None and (type(run_id) is not int or run_id not in experiment.run_ids):
        raise ExperimentValidationError(f"Unknown run ID: {run_id!r}")
    rows = []
    with (experiment.directory / "design.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for raw in reader:
            try:
                candidate_id = int(raw["run"])
                if run_id is not None and candidate_id != run_id:
                    continue
                row = {key: int(value) if key == "run" else float(value) for key, value in raw.items()}
                _, design, physical = expected_parameters(experiment.configuration, row)
                if row != {"run": candidate_id, **design, **physical}:
                    raise ExperimentValidationError("Saved design row does not match parameter mapping.")
            except (KeyError, TypeError, ValueError) as error:
                raise ExperimentValidationError(f"Invalid design row: {raw}") from error
            if run_id is not None:
                return row
            rows.append(row)
    if run_id is not None:
        raise ExperimentValidationError(f"Design contains no row for run {run_id}.")
    if [row["run"] for row in rows] != experiment.run_ids:
        raise ExperimentValidationError("Design has duplicate, missing or reordered run IDs.")
    settings = experiment.configuration["sensitivity"]
    if settings["method"] == "sobol":
        from thesis_AHS.sobol_design import validate_sobol_blocks
        problem = build_salib_problem(experiment.configuration["parameters"])
        try:
            validate_sobol_blocks(problem, [[row[name] for name in problem["names"]] for row in rows],
                                  settings["base_sample_size"], settings["calc_second_order"])
        except ValueError as error:
            raise ExperimentValidationError(str(error)) from error
    return rows


def result_path(experiment, run_id):
    return experiment.directory / "runs" / f"run_{run_id:04d}.json"


@contextmanager
def run_lock(experiment, run_id):
    path = experiment.directory / ".locks" / f"run_{run_id:04d}.lock"
    path.parent.mkdir(exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise FileExistsError(f"Run {run_id} is locked by another execution: {path}") from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(f"pid={os.getpid()} started_at={utc_now()}\n")
        yield
    finally:
        path.unlink()


def validate_result(record, experiment, row):
    """Reject stale, foreign or malformed results before skipping or merging."""
    configuration = experiment.configuration
    _, design, physical = expected_parameters(configuration, row)
    expected = {
        "schema_version": 1, "experiment_id": configuration["experiment_id"],
        "experiment_fingerprint": experiment.manifest["experiment_fingerprint"],
        "run_id": row["run"], "scenario": configuration["scenario"],
        "interpolation_method": configuration["interpolation"]["method"],
        "kernel": configuration["interpolation"]["settings"]["kernel"],
        "design_parameters": design, "physical_parameters": physical,
        "sampling_seed": configuration["sampling"]["seed"],
        "interpolation_settings": {**configuration["interpolation"]["settings"], "smoothing": physical["smoothing"]},
        "grid_extent": configuration["grid"]["extent"],
        "grid_resolution": configuration["grid"]["resolution"],
        "interface_tolerance": configuration["evaluation"]["interface_tolerance"],
    }
    if not isinstance(record, dict):
        raise ExperimentValidationError("Result must be a JSON object.")
    for key, value in expected.items():
        if record.get(key) != value:
            raise ExperimentValidationError(f"Run {row['run']}: result {key} does not match frozen design/configuration.")
    for key in ("run_id", "sampling_seed", "schema_version", "attempt"):
        if type(record.get(key)) is not int:
            raise ExperimentValidationError(f"Invalid integer field: {key}")
    if record["attempt"] < 1 or not isinstance(record.get("previous_attempts"), list):
        raise ExperimentValidationError("Invalid attempt history.")
    runtime = record.get("runtime_seconds")
    if type(runtime) not in (int, float) or not math.isfinite(runtime) or runtime < 0:
        raise ExperimentValidationError("Invalid runtime_seconds.")
    try:
        started, finished = (datetime.fromisoformat(record[key]) for key in ("started_at", "finished_at"))
        if started.utcoffset() is None or finished.utcoffset() is None or finished < started:
            raise ValueError("Invalid timestamp order or timezone.")
    except (KeyError, TypeError, ValueError) as error:
        raise ExperimentValidationError("Invalid result timestamps.") from error
    if record.get("status") == "success":
        if type(record.get("n_xy_points")) is not int or record["n_xy_points"] <= 0:
            raise ExperimentValidationError("Invalid sample count.")
        metrics = record.get("metrics")
        if not isinstance(metrics, dict) or set(metrics) != set(METRIC_NAMES):
            raise ExperimentValidationError("Missing or unexpected reconstruction metrics.")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in metrics.values()):
            raise ExperimentValidationError("Metrics must be finite numbers.")
        if record.get("error") is not None:
            raise ExperimentValidationError("Successful result contains an error.")
    elif record.get("status") == "failed":
        if record.get("metrics") is not None or record.get("n_xy_points") is not None:
            raise ExperimentValidationError("Failed result must not contain completed metrics.")
        if not isinstance(record.get("error"), dict) or not all(isinstance(record["error"].get(key), str) for key in ("type", "message", "traceback")):
            raise ExperimentValidationError("Failed result lacks error information.")
    else:
        raise ExperimentValidationError("Unknown result status.")
    return record
