"""Read-only identification of completed, failed, missing and locked run IDs."""

import argparse
import json

from thesis_AHS.execution.merge_results import collect_results


def inspect_results(experiment_directory):
    collected = collect_results(experiment_directory)
    experiment = collected.experiment
    locked = [run_id for run_id in experiment.run_ids if (experiment.directory / ".locks" / f"run_{run_id:04d}.lock").exists()]
    pending = set(collected.missing) | set(collected.failed)
    return {
        "experiment_id": experiment.configuration["experiment_id"],
        "expected_runs": len(experiment.run_ids), "all_run_ids": experiment.run_ids,
        "successful_run_ids": [run_id for run_id in experiment.run_ids if run_id in collected.records and collected.records[run_id]["status"] == "success"],
        "failed_run_ids": list(collected.failed), "missing_run_ids": list(collected.missing),
        "locked_run_ids": locked,
        "pending_run_ids": [run_id for run_id in experiment.run_ids if run_id in pending and run_id not in locked],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--ids", choices=["all", "missing", "failed", "pending"], help="Print a comma-separated ID list only; pending excludes locked runs.")
    arguments = parser.parse_args(argv)
    try:
        report = inspect_results(arguments.experiment)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Inspection refused: {error}\n")
    if arguments.ids:
        ids = report[f"{arguments.ids}_run_ids"]
        if arguments.ids in ("missing", "failed"):
            ids = [run_id for run_id in ids if run_id not in report["locked_run_ids"]]
        print(",".join(map(str, ids)))
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
