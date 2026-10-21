"""Variance-based SALib analysis of complete saved designs and responses only."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from thesis_AHS.configuration import expected_evaluations
from thesis_AHS.parameters import build_salib_problem
from thesis_AHS.responses import RESPONSES
from thesis_AHS.sobol_design import block_size, validate_sobol_blocks
from thesis_AHS.storage import ExperimentValidationError


@dataclass(frozen=True)
class SobolResult:
    inputs: object
    indices: pd.DataFrame
    interactions: pd.DataFrame
    rankings: pd.DataFrame
    convergence: pd.DataFrame


def convergence_sizes(base_sample_size):
    """Use complete powers-of-two prefixes, starting at 64 for production."""
    sizes = []
    size = min(64, base_sample_size)
    while size <= base_sample_size:
        sizes.append(size)
        size *= 2
    return sizes


def _estimate(problem, values, settings):
    from SALib.analyze import sobol

    # SALib normalizes by Y.std() before its own constant-output check. Avoid
    # manufacturing zero indices (or warnings/NaNs with no explanation).
    if np.ptp(values) == 0 or values.std() == 0:
        return None, "constant_response"
    size = block_size(problem["num_vars"], settings["calc_second_order"])
    if np.var(np.r_[values[::size], values[size - 1::size]]) == 0:
        return None, "zero_base_variance"
    state = np.random.get_state()
    try:
        # SALib 1.5.1 treats analysis seed=0 as false and then uses global RNG.
        np.random.seed(settings["analysis"]["seed"])
        estimates = sobol.analyze(
            deepcopy(problem), values, calc_second_order=settings["calc_second_order"],
            print_to_console=False, parallel=False, **settings["analysis"],
        )
    finally:
        np.random.set_state(state)
    return estimates, ""


def _tables(problem, values, settings, response, size):
    estimates, reason = _estimate(problem, values, settings)
    common = {"response": response, "base_N": size, "confidence_level": settings["analysis"]["conf_level"]}
    factors, interactions = [], []
    for index, name in enumerate(problem["names"]):
        row = {**common, "parameter": name}
        row.update({key: float(estimates[key][index]) if estimates is not None else np.nan
                    for key in ("S1", "S1_conf", "ST", "ST_conf")})
        row["status"] = "ok" if np.isfinite([row[key] for key in ("S1", "S1_conf", "ST", "ST_conf")]).all() else "undefined"
        row["reason"] = reason or ("nonfinite_estimate" if row["status"] == "undefined" else "")
        row["ST_minus_S1"] = row["ST"] - row["S1"]
        factors.append(row)
    for first, second in combinations(range(problem["num_vars"]), 2):
        enabled = settings["calc_second_order"]
        row = {**common, "parameter_1": problem["names"][first], "parameter_2": problem["names"][second]}
        row.update({key: float(estimates[key][first, second]) if estimates is not None and enabled else np.nan
                    for key in ("S2", "S2_conf")})
        row["status"] = "not_requested" if not enabled else ("ok" if np.isfinite([row["S2"], row["S2_conf"]]).all() else "undefined")
        row["reason"] = "second_order_disabled" if not enabled else (reason or ("nonfinite_estimate" if row["status"] == "undefined" else ""))
        interactions.append(row)
    return factors, interactions


def analyze_sobol(inputs):
    """Analyze full data, then complete N prefixes without model evaluations.

    The entry point also checks completeness for in-memory analytical callers;
    file-based callers first receive the shared merged-table validation.
    """
    configuration = inputs.experiment.configuration
    settings = configuration["sensitivity"]
    if settings["method"] != "sobol":
        raise ExperimentValidationError("Sobol analysis requires a Sobol configuration.")
    problem = build_salib_problem(configuration["parameters"])
    if inputs.problem != problem:
        raise ExperimentValidationError("Sobol parameter problem differs from configuration.")
    count = expected_evaluations(configuration)
    expected_ids = list(range(1, count + 1))
    if (inputs.experiment.run_ids != expected_ids or len(inputs.design) != count
            or len(inputs.runs) != count or inputs.design["run"].tolist() != expected_ids
            or inputs.runs["run"].tolist() != expected_ids or not inputs.runs["status"].eq("success").all()):
        raise ExperimentValidationError("Sobol requires every successful run in exact saved design order; no dropping or imputation.")
    if [column for column in inputs.design.columns if column in problem["names"]] != problem["names"]:
        raise ExperimentValidationError("Sobol design parameter order differs from configuration.")
    samples = inputs.design[problem["names"]].to_numpy(dtype=float)
    try:
        validate_sobol_blocks(problem, samples, settings["base_sample_size"], settings["calc_second_order"])
    except ValueError as error:
        raise ExperimentValidationError(str(error)) from error
    all_factors, all_interactions, convergence = [], [], []
    size_per_block = block_size(problem["num_vars"], settings["calc_second_order"])
    for response in configuration["evaluation"]["responses"]:
        values = inputs.runs[RESPONSES[response].column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ExperimentValidationError(f"Sobol response {response} contains missing or nonfinite values.")
        previous = {}
        for size in convergence_sizes(settings["base_sample_size"]):
            factors, interactions = _tables(problem, values[:size * size_per_block], settings, response, size)
            for row in factors:
                for kind in ("S1", "ST"):
                    key = (kind, row["parameter"], "")
                    value = row[kind]
                    convergence.append({
                        "response": response, "base_N": size, "evaluations": size * size_per_block,
                        "index": kind, "parameter_1": row["parameter"], "parameter_2": "",
                        "estimate": value, "confidence_half_width": row[kind + "_conf"],
                        "change_from_previous_N": value - previous.get(key, np.nan),
                        "status": row["status"], "reason": row["reason"],
                    })
                    previous[key] = value
            for row in interactions:
                if not settings["calc_second_order"]:
                    continue
                key = ("S2", row["parameter_1"], row["parameter_2"])
                convergence.append({
                    "response": response, "base_N": size, "evaluations": size * size_per_block,
                    "index": "S2", "parameter_1": row["parameter_1"], "parameter_2": row["parameter_2"],
                    "estimate": row["S2"], "confidence_half_width": row["S2_conf"],
                    "change_from_previous_N": row["S2"] - previous.get(key, np.nan),
                    "status": row["status"], "reason": row["reason"],
                })
                previous[key] = row["S2"]
            if size == settings["base_sample_size"]:
                all_factors.extend(factors)
                all_interactions.extend(interactions)
    indices = pd.DataFrame(all_factors)
    interaction_columns = ["response", "base_N", "confidence_level", "parameter_1", "parameter_2", "S2", "S2_conf", "status", "reason"]
    interactions = pd.DataFrame(all_interactions, columns=interaction_columns)
    rankings = indices.copy()
    for kind in ("S1", "ST"):
        rankings[f"rank_{kind}"] = rankings.groupby("response", sort=False)[kind].rank(method="min", ascending=False)
    rankings = rankings.sort_values(["response", "rank_ST"], kind="stable", na_position="last").reset_index(drop=True)
    return SobolResult(inputs, indices, interactions, rankings, pd.DataFrame(convergence))
