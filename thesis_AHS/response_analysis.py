"""Response-specific full-design eligibility with unchanged SALib Morris maths."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

from thesis_AHS.morris_campaign import validate_design
from thesis_AHS.response_contract import REGISTRY, VERSION, array_hash, content_hash
from thesis_AHS.sensitivity import analyze_morris


def experiment_binding(problem, normalized_design, *, experiment_id, method, condition_id,
                       variogram, replicate_id, source_manifest_sha256):
    if replicate_id not in (0, 1, 2):
        raise ValueError("Predeclared replicate IDs are 0,1,2")
    return {"response_version": VERSION, "experiment_id": experiment_id, "method": method,
            "condition_id": condition_id, "variogram": variogram, "replicate_id": replicate_id,
            "factor_names": list(problem["names"]), "normalized_design_sha256": array_hash(normalized_design),
            "source_manifest_sha256": source_manifest_sha256}


def analyze_responses(problem, normalized_design, rows, binding, responses, *, settings):
    """Keep every row and independently refuse unavailable response vectors.

    Repeated vertices in distinct trajectories are valid; run IDs are unique.
    The design and SALib inputs are normalized, so effects retain response units.
    Invalid trajectory/task identities reject the whole table before statistics.
    """
    x = np.asarray(normalized_design, dtype=float)
    k = problem["num_vars"]
    if (len(problem["names"]) != k or len(set(problem["names"])) != k
            or problem.get("bounds") != [[0., 1.]]*k or k < 1):
        raise ValueError("Declared ordered normalized problem required")
    if (binding.get("response_version") != VERSION or binding.get("factor_names") != problem["names"]
            or binding.get("normalized_design_sha256") != array_hash(x)):
        raise ValueError("Experiment/design binding differs")
    if settings["analysis"] != {"seed": 123, "num_resamples": 1000, "conf_level": .95, "scaled": False} or settings["levels"] != 6:
        raise ValueError("Reviewed unscaled bootstrap settings required")
    check = validate_design(x, problem, settings)
    if check["trajectories"] < 2:
        raise ValueError("At least two trajectories required")
    if len(rows) != len(x) or [r.get("run_id") for r in rows] != list(range(1, len(x)+1)):
        raise ValueError("Complete unique design-ordered run IDs required")
    digest = content_hash(binding)
    if any(r.get("experiment_binding_sha256") != digest or r.get("design_values") != list(values)
           for r, values in zip(rows, x)):
        raise ValueError("Foreign experiment/replicate or reordered design values")
    if len(set(responses)) != len(responses):
        raise ValueError("Duplicate declared response names")
    eligibility = []; rankings = []
    for name in responses:
        if name not in REGISTRY:
            raise ValueError("Unregistered response: "+name)
        spec = REGISTRY[name]
        good = []; reasons = Counter()
        for row in rows:
            value = row.get("responses", {}).get(name)
            reason = row.get("response_reasons", {}).get(name)
            status = row.get("field_status")
            if status != "finite_valid_field":
                reason = reason or status or "missing_data"
            if (value is None or isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value)
                    or (spec.minimum is not None and value < spec.minimum)
                    or (spec.maximum is not None and value > spec.maximum)):
                reason = reason or "missing_or_invalid_response"
            good.append(reason is None)
            if reason:
                reasons[reason] += 1
        complete = int(np.all(np.array(good).reshape(-1,k+1),axis=1).sum())
        entry = {**binding, "response": name, "units": spec.units, "availability": spec.availability,
                 "required_rows": len(x), "valid_rows": sum(good), "required_trajectories": check["trajectories"],
                 "complete_trajectories": complete, "eligible": all(good), "null_reasons": dict(reasons),
                 "constant": None, "rows_removed": 0}
        if all(good):
            y = np.array([r["responses"][name] for r in rows], dtype=float)
            temporary = {"sensitivity": deepcopy(settings), "evaluation": {"responses": ["mean_rmse"]}}
            inputs = SimpleNamespace(experiment=SimpleNamespace(configuration=temporary), problem=problem,
                design=pd.DataFrame(x,columns=problem["names"]), runs=pd.DataFrame({"mean_rmse": y}))
            ranking = analyze_morris(inputs).rankings
            constant = bool(np.all(y == y[0])); entry["constant"] = constant
            if constant and not np.all(ranking[["mu","mu_star","morris_sigma","mu_star_conf"]].to_numpy() == 0):
                raise ValueError("Constant response must have zero elementary effects")
            for record in ranking.to_dict("records"):
                record.update(response=name,response_label=name,response_direction="see_response_definition",
                              units=spec.units,constant=constant,rank=None if constant else record["rank"],
                              meaningful_ranking=not constant, **binding)
                rankings.append(record)
        eligibility.append(entry)
    return {"schema": "native_response_morris_v1", "eligibility": eligibility, "rankings": rankings,
            "rows": deepcopy(rows), "production_authorized": False,
            "interpretation": "mu_star is response-scaled importance, never explained variance"}


def worker_analysis_row(record, task, binding, normalized_values):
    """Bridge verified worker results to full-design analysis without dropping rows."""
    from thesis_AHS.execution.run_response_case import validate_worker_record
    validate_worker_record(record, task, binding["source_manifest_sha256"])
    if (task["experiment_id"] != binding["experiment_id"]
            or task["reference_binding"]["data"]["replication"]["replicate_id"] != binding["replicate_id"]
            or task["reference_binding"]["data"]["method"] != binding["method"]
            or task["reference_binding"]["data"]["condition"].get("variogram_model") != binding["variogram"]
            or task["design_problem"]["names"] != binding["factor_names"]
            or task["normalized_design_values"] != list(normalized_values)):
        raise ValueError("Worker belongs to another condition/replicate experiment")
    return {"run_id": task["run_id"], "experiment_binding_sha256": content_hash(binding),
            "design_values": list(normalized_values), "field_status": record["field_status"],
            "responses": deepcopy(record["responses"]), "response_reasons": deepcopy(record["response_reasons"]),
            "reference_key": task["reference_key"], "worker_record_sha256": record["record_sha256"]}


def replicate_summary(analyses, *, declared_replicates=(0, 1, 2)):
    """Descriptive agreement only; three replicates are not a population CI."""
    groups = {}
    seen = set()
    for analysis in analyses:
        for entry in analysis["eligibility"]:
            identity = (entry["method"],entry["condition_id"],entry["variogram"],entry["response"])
            unique = identity+(entry["replicate_id"],)
            if unique in seen or entry["replicate_id"] not in declared_replicates:
                raise ValueError("Duplicate/undeclared replicate analysis")
            seen.add(unique); groups.setdefault(identity, []).append((entry, analysis["rankings"]))
    summaries = []
    for identity, entries in groups.items():
        good = [entry for entry,_ in entries if entry["eligible"]]
        statistics = {}
        for entry, rankings in entries:
            if not entry["eligible"]:
                continue
            for r in rankings:
                if r["response"] == entry["response"]:
                    statistics.setdefault(r["parameter"], []).append(r)
        summaries.append({"method": identity[0], "condition_id": identity[1], "variogram": identity[2],
            "response": identity[3], "declared_replicates": list(declared_replicates),
            "eligible_replicates": sorted(e["replicate_id"] for e in good),
            "missing_analyses": sorted(set(declared_replicates)-{e["replicate_id"] for e,_ in entries}),
            "valid_analysis_coverage": len(good)/len(declared_replicates),
            "descriptive_parameter_agreement": {p:{"mu_star_min": min(r["mu_star"] for r in rs),
                "mu_star_max": max(r["mu_star"] for r in rs), "ranks": [r["rank"] for r in rs],
                "replicate_ids": [r["replicate_id"] for r in rs]} for p,rs in statistics.items()},
            "interpretation": "Descriptive rank/magnitude agreement, not a population confidence interval"})
    return summaries
