"""Sequential local execution through the independent run-ID implementation."""

import argparse

from thesis_AHS.execution.run_single_case import run_single_case
from thesis_AHS.storage import load_experiment


def run_local(experiment_directory, *, resume=None, retry_failed=False, progress=print):
    experiment = load_experiment(experiment_directory, verify_environment=True)
    if resume is None:
        resume = experiment.configuration["execution"]["resume"]
    summary = {"executed": 0, "skipped": 0, "failed": 0, "blocked": 0}
    for index, run_id in enumerate(experiment.run_ids, start=1):
        try:
            outcome = run_single_case(experiment.directory, run_id, resume=resume, retry_failed=retry_failed)
        except FileExistsError as error:
            summary["blocked"] += 1
            progress(f"[{index}/{len(experiment.run_ids)}] run {run_id}: blocked: {error}")
            continue
        if outcome.action == "executed":
            summary["executed"] += 1
        elif outcome.action == "skipped":
            summary["skipped"] += 1
        if outcome.record["status"] == "failed":
            summary["failed"] += 1
        progress(f"[{index}/{len(experiment.run_ids)}] run {run_id}: {outcome.action}, status={outcome.record['status']}")
    progress(f"Local execution summary: {summary}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        summary = run_local(arguments.experiment, resume=arguments.resume, retry_failed=arguments.retry_failed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Local execution refused: {error}\n")
    return int(bool(summary["failed"] or summary["blocked"]))


if __name__ == "__main__":
    raise SystemExit(main())
