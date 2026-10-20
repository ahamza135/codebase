"""Execute one saved design row and publish one independent JSON result."""

import argparse
from dataclasses import asdict, dataclass
import time
import traceback

from thesis_AHS.storage import (
    atomic_write, expected_parameters, json_bytes, load_experiment, read_design,
    read_json, result_path, run_lock, utc_now, validate_result,
)


@dataclass(frozen=True)
class RunOutcome:
    action: str
    record: dict


def _evaluate_case(configuration, values):
    from thesis_AHS.model import evaluate_case

    return evaluate_case(configuration, values, include_artifacts=False)


def run_single_case(experiment_directory, run_id, *, resume=False, retry_failed=False):
    experiment = load_experiment(experiment_directory, verify_environment=True)
    row = read_design(experiment, run_id=run_id)
    path = result_path(experiment, run_id)
    with run_lock(experiment, run_id):
        previous = None
        if path.exists():
            previous = validate_result(read_json(path), experiment, row)
            if previous["status"] == "success":
                if resume:
                    return RunOutcome("skipped", previous)
                raise FileExistsError(f"Run {run_id} already succeeded; use --resume to skip it.")
            if not retry_failed:
                if resume:
                    return RunOutcome("failed_existing", previous)
                raise FileExistsError(f"Run {run_id} previously failed; use --retry-failed to execute it again.")
        configuration = experiment.configuration
        active, design, physical = expected_parameters(configuration, row)
        history = [] if previous is None else [*previous["previous_attempts"], {
            key: previous[key] for key in ("attempt", "status", "started_at", "finished_at", "runtime_seconds", "error")
        }]
        record = {
            "schema_version": 1, "experiment_id": configuration["experiment_id"],
            "experiment_fingerprint": experiment.manifest["experiment_fingerprint"],
            "run_id": run_id, "status": "failed", "attempt": len(history) + 1,
            "previous_attempts": history, "scenario": configuration["scenario"],
            "interpolation_method": configuration["interpolation"]["method"],
            "kernel": configuration["interpolation"]["settings"]["kernel"],
            "design_parameters": design, "physical_parameters": physical,
            "sampling_seed": configuration["sampling"]["seed"],
            "interpolation_settings": {**configuration["interpolation"]["settings"], "smoothing": physical["smoothing"]},
            "grid_extent": configuration["grid"]["extent"],
            "grid_resolution": configuration["grid"]["resolution"],
            "interface_tolerance": configuration["evaluation"]["interface_tolerance"],
            "n_xy_points": None, "metrics": None, "started_at": utc_now(),
        }
        start = time.perf_counter()
        try:
            result = _evaluate_case(configuration, active)
            record.update(
                status="success", scenario=result.scenario,
                interpolation_method=result.interpolation_method, kernel=result.kernel,
                design_parameters=dict(result.design_parameters), physical_parameters=dict(result.physical_parameters),
                sampling_seed=result.sampling_seed, n_xy_points=result.n_xy_points,
                interpolation_settings=dict(result.interpolation_settings),
                grid_extent=list(result.grid_extent), grid_resolution=list(result.grid_resolution),
                interface_tolerance=result.interface_tolerance, metrics=asdict(result.metrics), error=None,
                runtime_seconds=time.perf_counter() - start, finished_at=utc_now(),
            )
            validate_result(record, experiment, row)
        except Exception as error:
            # Rebuild identity from the frozen inputs if an invalid worker result
            # was returned; partial numerical outputs are not successful results.
            record.update(
                status="failed", scenario=configuration["scenario"],
                interpolation_method=configuration["interpolation"]["method"],
                kernel=configuration["interpolation"]["settings"]["kernel"],
                design_parameters=design, physical_parameters=physical,
                sampling_seed=configuration["sampling"]["seed"], n_xy_points=None, metrics=None,
                interpolation_settings={**configuration["interpolation"]["settings"], "smoothing": physical["smoothing"]},
                grid_extent=configuration["grid"]["extent"], grid_resolution=configuration["grid"]["resolution"],
                interface_tolerance=configuration["evaluation"]["interface_tolerance"],
                error={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()},
                runtime_seconds=time.perf_counter() - start, finished_at=utc_now(),
            )
        validate_result(record, experiment, row)
        atomic_write(path, json_bytes(record), replace=previous is not None)
        return RunOutcome("executed", record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--resume", action="store_true", help="Skip an existing valid successful result.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry a failed result and retain its error history.")
    arguments = parser.parse_args(argv)
    try:
        outcome = run_single_case(arguments.experiment, arguments.run_id, resume=arguments.resume, retry_failed=arguments.retry_failed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Run refused: {error}\n")
    print(f"Run {arguments.run_id}: {outcome.action}, status={outcome.record['status']}")
    if outcome.record["status"] == "failed":
        print(outcome.record["error"]["message"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
