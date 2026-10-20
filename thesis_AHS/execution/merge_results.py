"""Validate independent results and merge them in saved design order."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from thesis_AHS.storage import (
    ExperimentValidationError, atomic_write, csv_bytes, load_experiment,
    read_design, read_json, result_path, validate_result,
)


class IncompleteExperimentError(ExperimentValidationError):
    def __init__(self, missing, failed):
        self.missing = tuple(missing)
        self.failed = tuple(failed)
        super().__init__(f"Incomplete experiment: missing run IDs {list(missing)}; failed run IDs {list(failed)}.")


@dataclass(frozen=True)
class MergeReport:
    path: Path
    run_ids: tuple[int, ...]
    missing: tuple[int, ...]
    failed: tuple[int, ...]


@dataclass(frozen=True)
class ResultCollection:
    experiment: object
    design: list
    records: dict
    missing: tuple[int, ...]
    failed: tuple[int, ...]


def collect_results(experiment_directory):
    """Read and validate existing results without publishing any merged files."""
    experiment = load_experiment(experiment_directory)
    design = read_design(experiment)
    by_id = {row["run"]: row for row in design}
    results = {}
    paths = {}
    for path in sorted((experiment.directory / "runs").glob("*.json")):
        record = read_json(path)
        run_id = record.get("run_id") if isinstance(record, dict) else None
        if type(run_id) is not int or run_id not in by_id:
            raise ExperimentValidationError(f"Unknown or invalid run ID in {path.name}: {run_id!r}")
        if run_id in results:
            raise ExperimentValidationError(f"Duplicate result for run ID {run_id}.")
        results[run_id] = record
        paths[run_id] = path
    for run_id, record in results.items():
        if paths[run_id] != result_path(experiment, run_id):
            raise ExperimentValidationError(f"Result filename does not match run ID {run_id}.")
        validate_result(record, experiment, by_id[run_id])
    missing = tuple(row["run"] for row in design if row["run"] not in results)
    failed = tuple(row["run"] for row in design if row["run"] in results and results[row["run"]]["status"] == "failed")
    return ResultCollection(experiment, design, results, missing, failed)


def merge_results(experiment_directory, *, allow_incomplete=False):
    collected = collect_results(experiment_directory)
    experiment, design, results = collected.experiment, collected.design, collected.records
    missing, failed = collected.missing, collected.failed
    if (missing or failed) and not allow_incomplete:
        raise IncompleteExperimentError(missing, failed)
    rows = []
    for design_row in design:
        record = results.get(design_row["run"])
        if record is None or record["status"] != "success":
            continue
        rows.append({
            "run": record["run_id"], "experiment_id": record["experiment_id"],
            "experiment_fingerprint": record["experiment_fingerprint"], "status": record["status"],
            "scenario": record["scenario"], "interpolation_method": record["interpolation_method"],
            "kernel": record["kernel"], **record["design_parameters"], **record["physical_parameters"],
            "sampling_seed": record["sampling_seed"], "n_xy_points": record["n_xy_points"],
            "epsilon": record["interpolation_settings"]["epsilon"],
            "neighbors": record["interpolation_settings"]["neighbors"], **record["metrics"],
            "runtime_seconds": record["runtime_seconds"], "started_at": record["started_at"],
            "finished_at": record["finished_at"], "attempt": record["attempt"],
        })
    if not rows:
        raise ExperimentValidationError("No successful results to merge.")
    filename = "partial_runs.csv" if missing or failed else "runs.csv"
    path = experiment.directory / "merged" / filename
    atomic_write(path, csv_bytes(rows), replace=True)
    return MergeReport(path, tuple(row["run"] for row in rows), missing, failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--allow-incomplete", action="store_true", help="Write an explicitly partial preview instead of a complete table.")
    arguments = parser.parse_args(argv)
    try:
        report = merge_results(arguments.experiment, allow_incomplete=arguments.allow_incomplete)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Merge refused: {error}\n")
    print(f"Merged {len(report.run_ids)} runs in design order: {report.path}")
    print(f"Missing run IDs: {list(report.missing)}; failed run IDs: {list(report.failed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
