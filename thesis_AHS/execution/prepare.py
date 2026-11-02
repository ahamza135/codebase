"""Freeze an experiment design; no geological evaluations are executed."""

import argparse
from dataclasses import asdict
from pathlib import Path

from thesis_AHS.configuration import load_configuration, resolve_output_directory
from thesis_AHS.design import generate_design
from thesis_AHS.scenarios import resolve_scenario
from thesis_AHS.storage import (
    atomic_write, csv_bytes, experiment_fingerprint, json_bytes,
    scientific_provenance, sha256, utc_now,
)


def prepare_experiment(configuration_path, experiment_directory=None):
    configuration_path = Path(configuration_path).resolve()
    configuration = load_configuration(configuration_path)
    if configuration["schema_version"] == 2:
        raise ValueError("Schema-v2 Phase A definitions are sampling-only; production model preparation is not enabled.")
    problem, rows = generate_design(configuration)
    configuration_content = json_bytes(configuration)
    design_content = csv_bytes(rows)
    provenance = scientific_provenance()
    scenario = asdict(resolve_scenario(configuration["scenario"]))
    manifest = {
        "schema_version": 1,
        "experiment_id": configuration["experiment_id"],
        "created_at": utc_now(),
        "configuration_source": str(configuration_path),
        "configuration_source_sha256": sha256(configuration_path.read_bytes()),
        "configuration_sha256": sha256(configuration_content),
        "design_sha256": sha256(design_content),
        "problem": problem, "run_ids": [row["run"] for row in rows],
        "scenario_definition": scenario, "provenance": provenance,
    }
    manifest["experiment_fingerprint"] = experiment_fingerprint(
        manifest["configuration_sha256"], manifest["design_sha256"], provenance, scenario,
    )
    directory = Path(experiment_directory).resolve() if experiment_directory is not None else resolve_output_directory(configuration, configuration_path)
    # A fresh directory owns its inputs. An interrupted preparation is visibly
    # incomplete (no manifest), and is never silently reused or overwritten.
    directory.mkdir(parents=True, exist_ok=False)
    atomic_write(directory / "configuration.json", configuration_content)
    atomic_write(directory / "design.csv", design_content)
    (directory / "runs").mkdir()
    atomic_write(directory / "manifest.json", json_bytes(manifest))
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--experiment", help="Override the configured output directory.")
    arguments = parser.parse_args(argv)
    try:
        directory = prepare_experiment(arguments.config, arguments.experiment)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    print(f"Prepared experiment: {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
