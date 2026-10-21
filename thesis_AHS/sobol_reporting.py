"""Quantitative Sobol reports; indices are never rescaled or clipped."""

import csv
import io
import json

import pandas as pd

from thesis_AHS.reporting import best_worst_runs, execution_summary, response_summary
from thesis_AHS.storage import atomic_write, json_bytes


def _csv(table):
    """Keep headers for empty tables and blank explicitly undefined estimates."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(table.columns), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table.astype(object).where(pd.notna(table), None).to_dict(orient="records"))
    return stream.getvalue().encode("utf-8")


def write_sobol_reports(result):
    directory = result.inputs.experiment.directory
    configuration = result.inputs.experiment.configuration
    responses, extremes, execution = response_summary(result), best_worst_runs(result), execution_summary(result)
    tables = {
        "sobol_indices.csv": result.indices,
        "sobol_interactions.csv": result.interactions,
        "sobol_rankings.csv": result.rankings,
        "sobol_convergence.csv": result.convergence,
        "response_summary.csv": responses,
        "best_worst_runs.csv": extremes,
    }
    paths = []
    for name, table in tables.items():
        path = directory / "analysis" / name
        atomic_write(path, _csv(table), replace=True)
        paths.append(path)
    execution["sensitivity_method"] = "sobol"
    execution["undefined_sobol_rows"] = int(result.indices["status"].eq("undefined").sum())
    path = directory / "analysis/execution_summary.json"
    atomic_write(path, json_bytes(execution), replace=True)
    paths.append(path)
    lines = [
        f"Experiment: {configuration['experiment_id']}", f"Scenario: {configuration['scenario']}",
        f"Interpolation method: {configuration['interpolation']['method']}",
        f"Kernel: {configuration['interpolation']['settings']['kernel']}",
        f"Sobol settings: {json.dumps(configuration['sensitivity'], sort_keys=True)}",
        "Independent uniform distributions in design space (physical smoothing is log-uniform).",
        "Active parameters and design-space ranges:",
    ]
    lines.extend(f"  {item['name']}: {item['bounds'] if item['active'] else 'fixed at ' + str(item['value'])}"
                 for item in configuration["parameters"])
    lines.extend([
        f"Sampling seed: {configuration['sampling']['seed']}",
        f"Number of model evaluations represented: {execution['successful_runs']} / {execution['expected_runs']}",
        f"Data origins: {', '.join(execution['data_origins'])}",
        "This analysis reads saved outputs; it does not run geological models.",
        "", "Measured response statistics (sample standard deviation, ddof=1):", responses.to_string(index=False),
        "", "Sobol indices and rankings (rank_ST is the primary ordering):", result.rankings.to_string(index=False),
        "", "Pairwise interactions:", result.interactions.to_string(index=False),
        "", "Complete-prefix convergence diagnostics:", result.convergence.to_string(index=False),
        "", "Best and worst measured configurations (lowest run ID resolves an exact tie):", extremes.to_string(index=False),
        "", "Execution/runtime summary:", json.dumps(execution, indent=2, allow_nan=False),
        "", "Interpretation notes:",
        "S1 measures a factor's first-order variance contribution; ST includes all interactions involving it.",
        "S2 measures the pairwise contribution, excluding first-order contributions.",
        "Indices are not normalized by a maximum and are not clipped to [0, 1].",
        "Negative finite-sample estimates are retained; they do not imply negative physical variance.",
        "*_conf are SALib bootstrap confidence half-widths at the configured confidence level.",
        "Undefined indices are blank in CSV files with status/reason; constant-response indices are not zero.",
        "ST-S1 indicates interaction participation; no confidence interval is inferred by subtracting marginal intervals.",
        "Ranks are numerical orderings, not proof of statistically separated importance. Exact ties share a rank.",
        "Convergence uses ordered complete N prefixes, without rerunning models; nested estimates are correlated.",
        "Bootstrap intervals do not quantify all randomized quasi-Monte Carlo integration error.",
        "Results are conditional on the selected bounds, uniform design-space distributions and fixed sampling seed.",
        "Review stability, uncertainty and Morris screening together; no automatic scientific conclusion is made.",
    ])
    path = directory / "summary.txt"
    atomic_write(path, ("\n".join(lines) + "\n").encode("utf-8"), replace=True)
    paths.append(path)
    return paths
