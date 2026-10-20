"""Quantitative reports from saved responses and shared Morris statistics."""

from datetime import datetime
from importlib.metadata import version
import json
import math
import platform

import pandas as pd

from thesis_AHS.responses import RESPONSES
from thesis_AHS.storage import atomic_write, csv_bytes, json_bytes


def response_summary(result):
    rows = []
    for name in result.inputs.experiment.configuration["evaluation"]["responses"]:
        response = RESPONSES[name]
        values = result.inputs.runs[response.column]
        rows.append({
            "response": name, "response_label": response.label, "direction": response.direction,
            "count": int(values.count()), "minimum": float(values.min()), "maximum": float(values.max()),
            "mean": float(values.mean()), "standard_deviation": float(values.std(ddof=1)),
            "range": float(values.max() - values.min()),
        })
    return pd.DataFrame(rows)


def best_worst_runs(result):
    configuration = result.inputs.experiment.configuration
    runs = result.inputs.runs
    parameter_names = [item["name"] for item in configuration["parameters"]]
    physical_names = [name for name in result.inputs.design.columns if name not in {"run", *parameter_names}]
    rows = []
    for name in configuration["evaluation"]["responses"]:
        response = RESPONSES[name]
        values = runs[response.column]
        high_is_best = response.direction == "higher_is_better"
        for selection, value in (
            ("best", values.max() if high_is_best else values.min()),
            ("worst", values.min() if high_is_best else values.max()),
        ):
            ties = runs.loc[values == value].sort_values("run", kind="stable")
            chosen = ties.iloc[0]
            rows.append({
                "response": name, "response_label": response.label, "direction": response.direction,
                "selection": selection, "run": int(chosen["run"]), "metric_value": float(value),
                "tied_run_ids": json.dumps([int(value) for value in ties["run"]]), "tied_count": len(ties),
                **{key: float(chosen[key]) for key in [*parameter_names, *physical_names]},
                "sampling_seed": int(chosen["sampling_seed"]), "n_xy_points": int(chosen["n_xy_points"]),
            })
    return pd.DataFrame(rows)


def execution_summary(result):
    inputs = result.inputs
    runs = inputs.runs
    expected = inputs.experiment.run_ids
    successful = runs.loc[runs["status"] == "success"]
    failed = runs.loc[runs["status"] == "failed"]
    recorded = successful["runtime_seconds"].dropna()
    timing = successful.dropna(subset=["started_at", "finished_at"])
    complete_timing = len(timing) == len(successful) and len(timing) > 0
    elapsed = None
    if complete_timing:
        starts = [datetime.fromisoformat(value) for value in timing["started_at"]]
        finishes = [datetime.fromisoformat(value) for value in timing["finished_at"]]
        elapsed = (max(finishes) - min(starts)).total_seconds()
    available_sum = float(math.fsum(recorded)) if len(recorded) else None
    return {
        "experiment_id": inputs.experiment.configuration["experiment_id"],
        "expected_runs": len(expected), "successful_runs": len(successful), "failed_runs": len(failed),
        "missing_runs": len(set(expected) - set(runs["run"])),
        "failed_run_ids": [int(value) for value in failed["run"]],
        "missing_run_ids": [value for value in expected if value not in set(runs["run"])],
        "runtime_recorded_runs": len(recorded),
        "summed_model_runtime_seconds": available_sum if len(recorded) == len(successful) else None,
        "available_model_runtime_sum_seconds": available_sum,
        "elapsed_run_window_seconds": elapsed,
        "runtime_scope": "Latest successful result per run; earlier attempt runtimes are not present in the merged table.",
        "elapsed_timing_definition": "Earliest recorded start to latest recorded finish, including gaps; distinct from summed model runtime.",
        "timing_note": "Complete recorded timing available." if complete_timing and len(recorded) == len(successful) else "Original timing is wholly or partly unavailable; missing values are not treated as zero.",
        "data_origins": sorted(set(runs["data_origin"])),
        "input_sha256": {
            "configuration": inputs.experiment.manifest["configuration_sha256"],
            "design": inputs.experiment.manifest["design_sha256"], "merged_runs": inputs.merged_sha256,
        },
        "analysis_settings": inputs.experiment.configuration["sensitivity"],
        "analysis_environment": {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "SALib")}},
    }


def summary_text(result, responses, extremes, execution):
    configuration = result.inputs.experiment.configuration
    lines = [
        f"Experiment: {configuration['experiment_id']}",
        f"Scenario: {configuration['scenario']}",
        f"Interpolation method: {configuration['interpolation']['method']}",
        f"Kernel: {configuration['interpolation']['settings']['kernel']}",
        "Active parameters and design-space ranges:",
    ]
    for parameter in configuration["parameters"]:
        if parameter["active"]:
            lines.append(f"  {parameter['name']}: {parameter['bounds']}")
        else:
            lines.append(f"  {parameter['name']}: fixed at {parameter['value']}")
    lines.extend([
        f"Sampling seed: {configuration['sampling']['seed']}",
        f"Morris settings: {json.dumps(configuration['sensitivity'], sort_keys=True)}",
        f"Number of model evaluations represented: {execution['successful_runs']} / {execution['expected_runs']}",
        f"Data origins: {', '.join(execution['data_origins'])}",
        "This analysis reads saved outputs; it does not run geological models.",
        "", "Measured response statistics (standard deviation uses ddof=1):",
        responses.to_string(index=False), "", "Numerical Morris rankings:",
        "Equal mu_star values share a rank; stable display order does not break statistical ties.",
    ])
    for name in configuration["evaluation"]["responses"]:
        subset = result.relative_importance.loc[result.relative_importance["response"] == name]
        lines.append(f"\n{RESPONSES[name].label} ({RESPONSES[name].direction})")
        lines.append(subset[["rank", "parameter", "mu", "mu_star", "morris_sigma", "mu_star_conf", "relative_mu_star"]].to_string(index=False))
    lines.extend([
        "", "Best and worst measured configurations:",
        "For exact metric ties, the displayed representative has the lowest run ID; all tied IDs are recorded.",
        extremes.to_string(index=False), "", "Execution/runtime summary:",
        json.dumps(execution, indent=2, allow_nan=False), "", "Interpretation notes:",
        "relative_mu_star = mu_star / maximum mu_star within the same response.",
        "Normalized within each response; maximum = 1 for a nonzero response. All-zero effects remain zero.",
        "This normalization is NOT percentage of explained variance.",
        "Rankings describe these scenarios, parameter bounds, responses and sampled trajectories only.",
        "Numerical ordering alone does not establish statistically separated parameter importance.",
        "mu reports average signed effects; response direction must be considered when interpreting its sign.",
        "Morris sigma measures elementary-effect variability; nonlinearity, interactions, or both may contribute.",
        "No universal ranking or causal interaction claim is inferred automatically.",
    ])
    return "\n".join(lines) + "\n"


def write_reports(result):
    directory = result.inputs.experiment.directory
    responses = response_summary(result)
    extremes = best_worst_runs(result)
    execution = execution_summary(result)
    tables = {
        "morris_rankings.csv": result.rankings,
        "relative_importance.csv": result.relative_importance,
        "response_summary.csv": responses,
        "best_worst_runs.csv": extremes,
    }
    paths = []
    for name, table in tables.items():
        path = directory / "analysis" / name
        atomic_write(path, csv_bytes(table.to_dict(orient="records")), replace=True)
        paths.append(path)
    path = directory / "analysis/execution_summary.json"
    atomic_write(path, json_bytes(execution), replace=True)
    paths.append(path)
    path = directory / "summary.txt"
    atomic_write(path, summary_text(result, responses, extremes, execution).encode("utf-8"), replace=True)
    paths.append(path)
    return paths
