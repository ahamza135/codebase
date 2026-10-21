"""Validated saved analysis inputs and the established Morris analysis."""

from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import dataclass
from datetime import datetime
import math

import numpy as np
import pandas as pd

from thesis_AHS.parameters import build_salib_problem, resolve_parameters
from thesis_AHS.responses import RESPONSES
from thesis_AHS.storage import (
    METRIC_NAMES, ExperimentValidationError, PreparedExperiment,
    expected_parameters, load_experiment, read_design, sha256,
)


@dataclass(frozen=True)
class AnalysisInputs:
    experiment: PreparedExperiment
    problem: dict
    design: pd.DataFrame
    runs: pd.DataFrame
    merged_sha256: str


@dataclass(frozen=True)
class MorrisResult:
    inputs: AnalysisInputs
    rankings: pd.DataFrame
    relative_importance: pd.DataFrame


def _finite(value, field):
    try:
        number = float(value)
    except (ValueError, TypeError) as error:
        raise ExperimentValidationError(f"Invalid merged {field}: {value!r}") from error
    if not math.isfinite(number):
        raise ExperimentValidationError(f"Merged {field} must be finite.")
    return number


def _integer(value, field, minimum=0):
    try:
        number = int(value)
    except (ValueError, TypeError) as error:
        raise ExperimentValidationError(f"Invalid merged integer {field}: {value!r}") from error
    if str(number) != str(value) or number < minimum:
        raise ExperimentValidationError(f"Invalid merged integer {field}: {value!r}")
    return number


def load_analysis_inputs(experiment_directory) -> AnalysisInputs:
    """Validate complete merged data against the immutable design and identity.

    CSV numbers are parsed with Python float, preserving the exact round trip
    written by the merger. Blank timing fields remain unknown for archival data.
    No per-run JSON or scientific model imports are required for reanalysis.
    """
    experiment = load_experiment(experiment_directory)
    configuration = experiment.configuration
    problem = build_salib_problem(configuration["parameters"])
    design_rows = read_design(experiment)
    with (experiment.directory / "design.csv").open(encoding="utf-8", newline="") as stream:
        columns = next(csv.reader(stream))
    if [name for name in columns if name in problem["names"]] != problem["names"]:
        raise ExperimentValidationError("Saved design factor order differs from the configured parameter order.")
    path = experiment.directory / "merged" / "runs.csv"
    if not path.is_file():
        raise ExperimentValidationError("Analysis requires complete merged/runs.csv; partial tables cannot be analyzed.")
    expected_ids = experiment.run_ids
    by_id = {row["run"]: row for row in design_rows}
    validated = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ExperimentValidationError("Duplicate merged CSV columns.")
        required = {
            "run", "experiment_id", "experiment_fingerprint", "status", "scenario",
            "interpolation_method", "kernel", "sampling_seed", "n_xy_points", "epsilon", "neighbors",
            *METRIC_NAMES, *(name for row in design_rows[:1] for name in row),
        }
        if not required.issubset(fields):
            raise ExperimentValidationError(f"Merged table lacks required columns: {sorted(required - set(fields))}")
        seen = set()
        for raw in reader:
            if None in raw or any(value is None for value in raw.values()):
                raise ExperimentValidationError("Malformed merged CSV row.")
            run_id = _integer(raw["run"], "run", 1)
            if run_id not in by_id or run_id in seen:
                raise ExperimentValidationError(f"Unknown or duplicate merged run ID: {run_id}")
            seen.add(run_id)
            if raw["status"] != "success":
                raise ExperimentValidationError(f"Incomplete experiment: run {run_id} is not successful.")
            identity = {
                "experiment_id": configuration["experiment_id"],
                "experiment_fingerprint": experiment.manifest["experiment_fingerprint"],
                "scenario": configuration["scenario"],
                "interpolation_method": configuration["interpolation"]["method"],
                "kernel": configuration["interpolation"]["settings"]["kernel"],
            }
            if any(raw[key] != value for key, value in identity.items()):
                raise ExperimentValidationError(f"Merged identity mismatch for run {run_id}.")
            row = {**identity, "run": run_id, "status": "success"}
            _, design, physical = expected_parameters(configuration, by_id[run_id])
            for name, value in {**design, **physical}.items():
                row[name] = _finite(raw[name], name)
                if row[name] != value:
                    raise ExperimentValidationError(f"Merged parameter {name} differs from design for run {run_id}.")
            row["sampling_seed"] = _integer(raw["sampling_seed"], "sampling_seed")
            if row["sampling_seed"] != configuration["sampling"]["seed"]:
                raise ExperimentValidationError("Merged sampling seed differs from configuration.")
            row["n_xy_points"] = _integer(raw["n_xy_points"], "n_xy_points", 1)
            for name in ("epsilon", "neighbors"):
                value = configuration["interpolation"]["settings"][name]
                row[name] = None if raw[name] == "" else _finite(raw[name], name)
                if row[name] != value:
                    raise ExperimentValidationError(f"Merged {name} differs from configuration.")
            row.update({name: _finite(raw[name], name) for name in METRIC_NAMES})
            runtime = raw.get("runtime_seconds", "")
            row["runtime_seconds"] = None if runtime == "" else _finite(runtime, "runtime_seconds")
            if row["runtime_seconds"] is not None and row["runtime_seconds"] < 0:
                raise ExperimentValidationError("Merged runtime cannot be negative.")
            row["started_at"], row["finished_at"] = raw.get("started_at") or None, raw.get("finished_at") or None
            if (row["started_at"] is None) != (row["finished_at"] is None):
                raise ExperimentValidationError("Merged timing must contain both timestamps or neither.")
            if row["started_at"] is not None:
                try:
                    start, finish = (datetime.fromisoformat(row[key]) for key in ("started_at", "finished_at"))
                    if start.utcoffset() is None or finish.utcoffset() is None or finish < start:
                        raise ValueError("Invalid timestamp order or timezone.")
                except ValueError as error:
                    raise ExperimentValidationError("Invalid merged timestamps.") from error
            row["data_origin"] = raw.get("data_origin") or "per_run_results"
            validated.append(row)
    if [row["run"] for row in validated] != expected_ids:
        missing = [run_id for run_id in expected_ids if run_id not in seen]
        raise ExperimentValidationError(f"Merged table is incomplete or not in design order; missing run IDs: {missing}")
    design = pd.DataFrame(design_rows)
    if configuration["sensitivity"]["method"] == "morris":
        X = design[problem["names"]].to_numpy(dtype=float)
        low, high = np.array(problem["bounds"], dtype=float).T
        normalized = (X - low) / (high - low)
        k = problem["num_vars"]
        steps = np.abs(np.diff(normalized.reshape(-1, k + 1, k), axis=1))
        changed = steps > 1e-12
        expected_step = configuration["sensitivity"]["levels"] / (2 * (configuration["sensitivity"]["levels"] - 1))
        if not (np.all(changed.sum(axis=2) == 1) and np.all(changed.sum(axis=1) == 1)
                and np.allclose(steps[changed], expected_step, rtol=0, atol=1e-12)):
            raise ExperimentValidationError("Saved rows do not form complete Morris trajectories.")
    return AnalysisInputs(experiment, problem, design, pd.DataFrame(validated), sha256(path.read_bytes()))


def add_relative_importance(rankings):
    relative = rankings.copy()
    maxima = relative.groupby("response", sort=False)["mu_star"].transform("max")
    relative["relative_mu_star"] = np.divide(
        relative["mu_star"].to_numpy(), maxima.to_numpy(),
        out=np.zeros(len(relative)), where=maxima.to_numpy() > 0,
    )
    return relative


def analyze_morris(inputs: AnalysisInputs) -> MorrisResult:
    from SALib.analyze import morris

    configuration = inputs.experiment.configuration
    settings = configuration["sensitivity"]
    X = inputs.design[inputs.problem["names"]].to_numpy(dtype=float)
    rankings = []
    for response_name in configuration["evaluation"]["responses"]:
        response = RESPONSES[response_name]
        state = np.random.get_state()
        try:
            np.random.seed(settings["analysis"]["seed"])
            indices = morris.analyze(
                deepcopy(inputs.problem), X, inputs.runs[response.column].to_numpy(dtype=float),
                num_levels=settings["levels"], print_to_console=False, **settings["analysis"],
            )
        finally:
            np.random.set_state(state)
        ranking = pd.DataFrame({
            "response": response_name, "response_label": response.label,
            "response_direction": response.direction, "parameter": inputs.problem["names"],
            "mu": indices["mu"], "mu_star": indices["mu_star"],
            "morris_sigma": indices["sigma"], "mu_star_conf": indices["mu_star_conf"],
        })
        if not np.isfinite(ranking[["mu", "mu_star", "morris_sigma", "mu_star_conf"]].to_numpy()).all():
            raise ExperimentValidationError(f"Nonfinite Morris statistics for {response_name}.")
        ranking["rank"] = ranking["mu_star"].rank(method="min", ascending=False).astype(int)
        rankings.append(ranking.sort_values("mu_star", ascending=False, kind="stable").reset_index(drop=True))
    rankings = pd.concat(rankings, ignore_index=True)
    return MorrisResult(inputs, rankings, add_relative_importance(rankings))
