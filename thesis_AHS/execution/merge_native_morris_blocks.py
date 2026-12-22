"""Read-only full Morris merge, primary-response analysis and thesis tables.

Every declared row stays in its original experiment/trajectory order. Accepted
bundles are validated through the existing controller once per margin; this
module neither resolves geological states nor invokes an interpolation fit.
"""

from collections import Counter
from io import StringIO
from pathlib import Path
import argparse
import csv
import json

from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.response_analysis import replicate_summary, worker_analysis_row
from thesis_AHS.response_contract import REGISTRY, content_hash, error_result
from thesis_AHS.response_pairing import paired_responses
from thesis_AHS.response_reporting import (
    PRIMARY_RESPONSES, PRIMARY_PAIRED, DIAGNOSTICS, STRICT_DESCRIPTIVE,
    analyze_primary_responses, reporting_policy, summarize_response_rows,
)
from thesis_AHS.storage import atomic_write, json_bytes, read_json, utc_now


def _missing_row(task, binding, values, status):
    return {"run_id": task["run_id"], "experiment_binding_sha256": content_hash(binding),
            "design_values": list(values), "field_status": "missing_data",
            "responses": dict.fromkeys(REGISTRY),
            "response_reasons": dict.fromkeys(REGISTRY, "candidate_infrastructure_"+status)}


def _outcome(row):
    if row["field_status"] != "finite_valid_field":
        return ("missing_or_corrupt" if any(str(reason).startswith("candidate_infrastructure_")
                for reason in row["response_reasons"].values()) else "nongeological_failure")
    return "finite_complete" if row["responses"].get("strict_reconstruction_indicator") == 1 else "finite_incomplete"


def _verify_native_binding(evidence, binding, source):
    execution = evidence.get("execution")
    if execution is not None and (execution.get("observations_sha256") != binding["data"]["observations_sha256"]
            or execution.get("source_manifest_sha256") != source):
        raise ValueError("Within-Linux native execution observation/source binding differs")


def _flatten(entry, catalog_row, row, evidence, reference_status):
    task = catalog_row["task"]
    record = {k: entry[k] for k in ("experiment_id", "condition_id", "method", "variogram", "replicate_id")}
    record.update(run_id=task["run_id"], trajectory_index=catalog_row["trajectory_index"],
                  step_index=catalog_row["step_index"], reference_key=task["reference_key"],
                  task_sha256=content_hash(task), field_status=row["field_status"],
                  outcome=_outcome(row), reference_status=reference_status,
                  worker_record_sha256=row.get("worker_record_sha256"),
                  accepted_marker=None if evidence is None else evidence["accepted_marker"],
                  accepted_marker_sha256=None if evidence is None else evidence["accepted_marker_sha256"])
    for name in PRIMARY_RESPONSES+DIAGNOSTICS+STRICT_DESCRIPTIVE:
        record[name] = row["responses"].get(name)
        record[name+"_reason"] = row["response_reasons"].get(name)
    for name, value in task["design_values"].items():
        record["design_"+name] = value
    for name, value in catalog_row["ordered_physical_values"]:
        record["physical_"+name] = value
    execution = {} if evidence is None else evidence.get("execution") or {}
    for name in ("total_native_evaluation_seconds", "evaluation_cpu_seconds", "constructor_seconds",
                 "prediction_seconds", "peak_process_rss_bytes"):
        record[name] = execution.get(name)
    return record


def analyze_merged_rows(experiments, rows):
    """Check complete declared order, then analyze four full primary vectors.

    The input is already validated accepted data or an explicit null row from
    the reader below. This seam also supports small constructor-guarded tests.
    """
    expected = [(e["entry"]["experiment_id"], r["task"]["run_id"])
                for e in experiments for r in e["entry"]["rows"]]
    actual = [(r["experiment_id"], r["run_id"]) for r in rows]
    if len(set(expected)) != len(expected) or actual != expected:
        raise ValueError("Complete unique original experiment/run order required")
    experiment_ids = [e["entry"]["experiment_id"] for e in experiments]
    if len(set(experiment_ids)) != len(experiment_ids):
        raise ValueError("Duplicate experiment declaration")
    analyses = []; summaries = []; offset = 0
    for experiment in experiments:
        entry = experiment["entry"]; count = len(entry["rows"])
        selected = rows[offset:offset+count]; offset += count
        analysis_rows = [r["analysis_row"] for r in selected]
        analysis = analyze_primary_responses(experiment["problem"], experiment["design"],
            analysis_rows, experiment["binding"], settings=entry["analysis_settings"])
        # Relative importance is normalized to this experiment/response maximum;
        # it is never a fraction of explained variance or a pooled replicate.
        for response in PRIMARY_RESPONSES:
            group = [r for r in analysis["rankings"] if r["response"] == response]
            maximum = max((r["mu_star"] for r in group), default=0.)
            for record in group:
                record["relative_mu_star"] = record["mu_star"]/maximum if maximum > 0 else 0.
        analyses.append(analysis)
        summaries.append({**{k: entry[k] for k in ("experiment_id", "condition_id", "method", "variogram", "replicate_id")},
                          **summarize_response_rows(analysis_rows)})
    return analyses, summaries, replicate_summary(analyses)


def build_report(plan):
    """Read each declared accepted reference/candidate once; never fit a model."""
    from thesis_AHS.execution.native_morris_blocks import read_catalog, controller_for_catalog
    from thesis_AHS.execution.report_morris_pilot import _accepted_evidence, _numeric_summary

    catalog = read_catalog(plan)
    controller = controller_for_catalog(plan, catalog)
    catalog.verify_source()
    references = {}; reference_rows = []; accepted = []; missing = []; failures = []
    for key in catalog.references:
        status, result = controller.reference_state(key)
        evidence = None
        base = {"kind": "reference", "reference_key": key, "status": status}
        if result is None:
            missing.append({**base, "reason": "reference_infrastructure_"+status})
        else:
            evidence = _accepted_evidence(controller, controller.reference_item(key))
            _verify_native_binding(evidence, catalog.references[key], catalog.source)
            accepted.append({**base, **evidence})
            if result["field_status"] != "finite_valid_field":
                failures.append({**base, "field_status": result["field_status"],
                    "status_detail": result.get("status_detail"), "response_reasons": result["response_reasons"]})
        references[key] = (status, result, evidence)
        reference_rows.append({**base, "field_status": "missing_data" if result is None else result["field_status"],
            "responses": dict.fromkeys(REGISTRY) if result is None else result["responses"],
            "response_reasons": dict.fromkeys(REGISTRY, "reference_infrastructure_"+status) if result is None else result["response_reasons"],
            "accepted_marker": None if evidence is None else evidence["accepted_marker"],
            "accepted_marker_sha256": None if evidence is None else evidence["accepted_marker_sha256"]})

    rows = []; flat = []; representatives = []; pairing_review = []
    for experiment in catalog.experiments:
        entry = experiment["entry"]; binding = experiment["binding"]
        for catalog_row, values in zip(entry["rows"], experiment["design"]):
            task = catalog_row["task"]; identity = (task["experiment_id"], task["run_id"])
            item = controller.candidate_item(*identity)
            status, reference, reference_evidence = references[task["reference_key"]]
            record = None; evidence = None; error = None
            try:
                record = controller.ledger.read(item, controller.candidate_validator(*identity))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                error = "corrupt_candidate: "+str(exc)
            base = {"kind": "candidate", "experiment_id": identity[0], "run_id": identity[1],
                    "reference_key": task["reference_key"]}
            if record is None:
                state = "corrupt" if error else controller.ledger.phase(item)
                analysis_row = _missing_row(task, binding, values, state)
                missing.append({**base, "status": state, "reason": error or "candidate_infrastructure_"+state})
            else:
                analysis_row = worker_analysis_row(record, task, binding, values)
                evidence = _accepted_evidence(controller, item)
                _verify_native_binding(evidence, task["reference_binding"], catalog.source)
                accepted.append({**base, "status": controller.outcome(record["pair"]["candidate"]), **evidence})
                candidate = record["pair"]["candidate"]
                if candidate["field_status"] != "finite_valid_field":
                    failures.append({**base, "field_status": candidate["field_status"],
                        "status_detail": candidate.get("status_detail"), "response_reasons": candidate["response_reasons"]})
                if reference is None:
                    # Preserve absolute candidate results even when a reference
                    # bundle later becomes unavailable; pairs become explicit null.
                    unavailable = error_result("corrupt_output" if status == "corrupt" else "missing_data",
                                               "controller_reference_"+status)
                    pair = paired_responses(candidate, unavailable, candidate_binding=task["reference_binding"],
                                            reference_binding_record=task["reference_binding"])
                    analysis_row["responses"].update(pair["responses"])
                    analysis_row["response_reasons"].update(pair["response_reasons"])
                elif record["pair"]["reference"] != reference:
                    raise ValueError("Accepted candidate differs from its actual matched reference: "+str(identity))
                if not record["pair"]["binding_verified"]:
                    raise ValueError("Within-Linux candidate/reference truth/grid binding differs: "+str(identity))
                if (reference_evidence is not None and reference_evidence.get("execution") is not None
                        and evidence.get("execution") is not None
                        and evidence["execution"].get("geometry_sha256") != reference_evidence["execution"].get("geometry_sha256")):
                    raise ValueError("Within-Linux candidate/reference native geometry binding differs: "+str(identity))
            rows.append({"experiment_id": identity[0], "run_id": identity[1], "analysis_row": analysis_row})
            flat.append(_flatten(entry, catalog_row, analysis_row, evidence, status))
            if entry["replicate_id"] == 0 and identity[1] == 1:
                representatives.append({"condition_id": entry["condition_id"],
                    "experiment_id": identity[0], "run_id": identity[1],
                    "candidate": evidence, "reference": reference_evidence})

    analyses, summaries, stability = analyze_merged_rows(catalog.experiments, rows)
    for entry in summaries:
        entry["outcome_counts"] = dict(Counter(r["outcome"] for r in flat
                                               if r["experiment_id"] == entry["experiment_id"]))
    summary = summarize_response_rows([r["analysis_row"] for r in rows])
    metrics = {name: _numeric_summary(accepted, name) for name in (
        "total_native_evaluation_seconds", "evaluation_cpu_seconds", "constructor_seconds",
        "prediction_seconds", "peak_process_rss_bytes")}
    output_root = Path(plan["paths"]["output_root"])
    startup_paths = sorted((output_root/"worker_processes").glob("*.json"))+sorted((output_root/"blocks").glob("*/started.json"))
    startups = [{"path": str(p), "record": read_json(p)} for p in startup_paths]
    block_execution = [{"path": str(p), "record": read_json(p)} for p in sorted((output_root/"blocks").glob("*/completed.json"))]
    report = sealed({"schema": "task10b_full_morris_report_v1", "reported_at": utc_now(),
        "plan_sha256": plan["identity_sha256"], "catalog_sha256": catalog.identity,
        "source_manifest_sha256": catalog.source, "policy": reporting_policy(),
        "candidate_count": len(rows), "reference_count": len(references), "accepted_margins": len(accepted),
        "missing_or_corrupt_count": len(missing), "terminal_nongeological_failure_count": len(failures),
        "pairing_review": pairing_review, "candidate_summary": summary,
        "experiment_summaries": summaries, "analyses": analyses,
        "replicate_summaries": stability, "reference_status_counts": dict(Counter(r[0] for r in references.values())),
        "execution_metrics": metrics, "worker_startup": startups, "block_execution": block_execution,
        "per_margin_execution": accepted,
        "memory_scope": "Per-margin process lifetime high-water RSS; not per-fit incremental memory or scheduler job peak.",
        "runtime_scope": "Evaluator sums exclude queueing, startup and scheduler overhead; worker startup records remain separate.",
        "representative_selection": "For each condition: original replicate 0, run 1 and its exact matched reference; no outcome-based replacement.",
        "representatives": representatives, "rows_removed": 0, "fits_performed_by_merge": 0,
        "requires_targeted_review": bool(missing or pairing_review or any(
            not e["eligible"] for analysis in analyses for e in analysis["eligibility"])),
        "interpretation": "Each full response/condition/replicate analyzed separately; mu_star is not explained variance; strict errors are complete-case descriptive only."})
    missing_report = sealed({"schema": "task10b_full_morris_missing_review_v1", "plan_sha256": plan["identity_sha256"],
        "missing_or_corrupt": missing, "terminal_nongeological_failures": failures,
        "pairing_review": pairing_review, "retry_authorized": False,
        "policy": "Accepted scientific failures and finite incompleteness are terminal. Missing/corrupt/ambiguous IDs require separate bounded review; no automatic retry."})
    return report, flat, reference_rows, missing_report


def _csv_bytes(rows, *, columns=()):
    rows = list(rows)
    columns = list(dict.fromkeys([*columns, *(k for row in rows for k in row)]))
    if not columns: return b""
    stream = StringIO(newline=""); writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, sort_keys=True, separators=(",", ":")) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode("utf-8")


def write_report(output, report, rows, reference_rows, missing, *, figures=False):
    """Publish a new report directory; never replace source/results/reports."""
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    atomic_write(output/"Full_Morris_Report.json", json_bytes(report))
    atomic_write(output/"Missing_Runs.json", json_bytes(missing))
    atomic_write(output/"runs.csv", _csv_bytes(rows))
    atomic_write(output/"references.json", json_bytes(reference_rows))
    rankings = [r for analysis in report["analyses"] for r in analysis["rankings"]]
    eligibility = [r for analysis in report["analyses"] for r in analysis["eligibility"]]
    atomic_write(output/"morris_rankings.csv", _csv_bytes(rankings, columns=("experiment_id", "condition_id",
        "method", "variogram", "replicate_id", "response", "parameter", "mu", "mu_star", "morris_sigma",
        "mu_star_conf", "rank", "relative_mu_star")))
    atomic_write(output/"response_eligibility.csv", _csv_bytes(eligibility))
    atomic_write(output/"replicate_stability.json", json_bytes(report["replicate_summaries"]))
    descriptions = [{**{k: e[k] for k in ("experiment_id", "condition_id", "method", "variogram", "replicate_id")},
                     "response": name, **values} for e in report["experiment_summaries"]
                    for name, values in e["responses"].items()]
    atomic_write(output/"response_descriptions.csv", _csv_bytes(descriptions))
    completeness = [{**{k: e[k] for k in ("experiment_id", "condition_id", "method", "variogram", "replicate_id")},
                     **e["outcomes"], "outcome_counts": e["outcome_counts"],
                     "declared_rows": e["declared_rows"]} for e in report["experiment_summaries"]]
    atomic_write(output/"completeness.csv", _csv_bytes(completeness))
    runtime = [{**{k: v for k, v in e.items() if k not in ("execution", "stage")},
                **(e.get("execution") or {})} for e in report["per_margin_execution"]]
    atomic_write(output/"runtime.csv", _csv_bytes(runtime, columns=("kind", "experiment_id", "run_id", "reference_key")))
    atomic_write(output/"worker_startup.csv", _csv_bytes([{"path": e["path"], **e["record"]} for e in report["worker_startup"]]))
    atomic_write(output/"block_execution.csv", _csv_bytes([{"path": e["path"], **e["record"]} for e in report["block_execution"]]))
    lines = ["Full Morris campaign; actual accepted records; no fitting or automatic retries",
        f"Candidates {report['candidate_count']}; references {report['reference_count']}; accepted margins {report['accepted_margins']}",
        f"Missing/corrupt {report['missing_or_corrupt_count']}; terminal nongeological failures {report['terminal_nongeological_failure_count']}",
        f"Eligible full primary vectors {sum(e['eligible'] for e in eligibility)}/{len(eligibility)}; no rows removed",
        "Each experiment and replicate remains separate; mu_star is not explained variance."]
    for entry in report["experiment_summaries"]:
        lines.append(entry["experiment_id"]+": "+str(entry["outcomes"]))
        for name, values in entry["responses"].items():
            lines.append(f"  {name}: {values['defined_rows']}/{values['required_rows']}; mean={values['mean']}; null reasons={values['missing_reason_counts']}")
    lines.append("Strict RMSE/MAE describe complete cases only; no Morris indices are calculated for them.")
    atomic_write(output/"summary.txt", ("\n".join(lines)+"\n").encode("utf-8"))
    if figures:
        from thesis_AHS.execution.report_morris_pilot import representative_figures
        atomic_write(output/"Figure_Inventory.json", json_bytes(representative_figures(report, output/"figures")))
    return {"output": str(output.resolve()), "report_sha256": report["identity_sha256"],
            "candidate_count": report["candidate_count"], "reference_count": report["reference_count"],
            "eligible_primary_vectors": sum(e["eligible"] for e in eligibility),
            "requires_targeted_review": report["requires_targeted_review"], "fits": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args(argv)
    from thesis_AHS.execution.native_morris_blocks import load_plan, verify_plan_runtime
    plan = load_plan(args.plan, expected_sha256=args.plan_sha256)
    verify_plan_runtime(plan)
    print(json.dumps(write_report(args.output, *build_report(plan), figures=args.figures), indent=2))


if __name__ == "__main__":
    main()
