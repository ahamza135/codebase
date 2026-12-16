"""Read-only Morris-pilot merge and diagnostic report; never fits or ranks."""

from collections import Counter
from pathlib import Path
import argparse
import math
import re
from statistics import mean

from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.response_reporting import (
    PRIMARY_ABSOLUTE, PRIMARY_PAIRED, DIAGNOSTICS, STRICT_DESCRIPTIVE, summarize_response_rows,
)
from thesis_AHS.storage import atomic_write, json_bytes, read_json, utc_now


def _reference_summary(status, result):
    if result is None:
        names = PRIMARY_ABSOLUTE + PRIMARY_PAIRED + DIAGNOSTICS + STRICT_DESCRIPTIVE
        return {"field_status": "missing_data", "responses": dict.fromkeys(names),
                "response_reasons": dict.fromkeys(names, "reference_infrastructure_"+status)}
    return {"field_status": result["field_status"], "responses": result["responses"],
            "response_reasons": result["response_reasons"]}


def _accepted_evidence(controller, item):
    """The caller already read this item through its real ledger validator."""
    from thesis_AHS.execution.response_transactions import digest
    marker_path = controller.ledger.item(item) / "accepted.json"
    marker = read_json(marker_path); check_seal(marker)
    stage = marker_path.parent / "attempts" / f"{marker['generation']:04d}" / "stage"
    execution = stage / "native_execution.json"
    report = {"accepted_marker": str(marker_path), "accepted_marker_sha256": digest(marker_path),
              "stage": str(stage), "execution": None, "execution_reason": None}
    if not execution.is_file():
        report["execution_reason"] = "accepted_bundle_has_no_native_execution_metrics"
    elif marker["files_sha256"].get(execution.name) != digest(execution):
        raise ValueError("Accepted native execution metrics hash differs")
    else:
        report["execution"] = read_json(execution)
    return report


def _numeric_summary(records, name):
    values = [r["execution"][name] for r in records if r.get("execution") is not None
              and isinstance(r["execution"].get(name), (int, float))
              and not isinstance(r["execution"][name], bool) and math.isfinite(r["execution"][name])]
    return {"defined_margins": len(values), "required_accepted_margins": len(records),
            "minimum": min(values) if values else None, "maximum": max(values) if values else None,
            "mean": mean(values) if values else None,
            "sum": None if name == "peak_process_rss_bytes" else (sum(values) if values else None)}


def _build_report(declaration, controllers):
    merges = [c.merge(responses=[]) for c in controllers]
    merged = [row for merge in merges for row in merge["rows"]]
    declared = [t for t in declaration["tasks"] if t["kind"] == "candidate"]
    expected = [(t["experiment_id"], t["run_id"]) for t in declared]
    actual = [(r["experiment_id"], r["run_id"]) for r in merged]
    if len(actual) != len(set(actual)) or len(expected) != len(set(expected)) or actual != expected:
        raise ValueError("Merge must retain every declared candidate identity exactly once")
    if any(analysis["rankings"] for merge in merges for analysis in merge["analyses"]):
        raise ValueError("Diagnostic pilot report must not perform Morris rankings")
    missing_candidates = []; missing_references = []; failures = []; accepted = []; conditions = []
    all_references = {}; representatives = []
    for controller_index, controller in enumerate(controllers):
        for experiment in controller.catalog.experiments:
            entry = experiment["entry"]; experiment_id = entry["experiment_id"]
            rows = [r for r in merged if r["experiment_id"] == experiment_id]
            analysis_rows = [r["analysis_row"] for r in rows]
            candidate_summary = summarize_response_rows(analysis_rows)
            reference_keys = list(dict.fromkeys(r["catalog_row"]["task"]["reference_key"] for r in rows))
            reference_rows = []; reference_outcomes = Counter()
            for key in reference_keys:
                status, result = controller.reference_state(key)
                reference_rows.append(_reference_summary(status, result)); reference_outcomes[status] += 1
                identity = (controller_index, key)
                if identity in all_references:
                    continue
                all_references[identity] = {"status": status, "result": result}
                item = controller.reference_item(key)
                base = {"catalog_index": controller_index, "condition_id": entry["condition_id"],
                        "kind": "reference", "reference_key": key, "status": status}
                if result is None:
                    missing_references.append({**base, "reason": "reference_infrastructure_"+status})
                else:
                    evidence = _accepted_evidence(controller, item)
                    accepted.append({**base, **evidence})
                    if result["field_status"] != "finite_valid_field":
                        failures.append({**base, "field_status": result["field_status"],
                            "status_detail": result.get("status_detail"), "response_reasons": result["response_reasons"]})
            reference_summary = summarize_response_rows(reference_rows)
            reference_summary["responses"] = {k:v for k,v in reference_summary["responses"].items() if k not in PRIMARY_PAIRED}
            reference_summary["paired_responses_not_applicable"] = True
            paired_defined = sum(all(r["field_status"] == "finite_valid_field"
                and r["responses"].get(name) is not None and r["response_reasons"].get(name) is None
                for name in PRIMARY_PAIRED) for r in analysis_rows)
            for row in rows:
                base = {"catalog_index": controller_index, "condition_id": entry["condition_id"],
                    "kind": "candidate", "experiment_id": experiment_id, "run_id": row["run_id"],
                    "reference_key": row["catalog_row"]["task"]["reference_key"]}
                if row["record"] is None:
                    missing_candidates.append({**base, "field_status": row["analysis_row"]["field_status"],
                        "infrastructure_error": row["infrastructure_error"],
                        "response_reasons": row["analysis_row"]["response_reasons"]})
                else:
                    accepted.append({**base, **_accepted_evidence(controller, controller.candidate_item(experiment_id, row["run_id"]))})
                    candidate = row["record"]["pair"]["candidate"]
                    if candidate["field_status"] != "finite_valid_field":
                        failures.append({**base, "field_status": candidate["field_status"],
                            "status_detail": candidate.get("status_detail"), "response_reasons": candidate["response_reasons"]})
            first = next((r for r in rows if r["run_id"] == 1), None)
            if first is not None:
                candidate = next((r for r in accepted if r["kind"] == "candidate" and r["experiment_id"] == experiment_id and r["run_id"] == 1), None)
                reference = next((r for r in accepted if r["kind"] == "reference" and r["catalog_index"] == controller_index and r["reference_key"] == first["catalog_row"]["task"]["reference_key"]), None)
                representatives.append({"condition_id": entry["condition_id"], "candidate": candidate, "reference": reference})
            conditions.append({"condition_id": entry["condition_id"], "experiment_id": experiment_id,
                "method": entry["method"], "replicate_id": entry["replicate_id"],
                "declared_candidates": len(rows), "unique_matched_references": len(reference_keys),
                "reference_outcomes": dict(reference_outcomes), "candidates": candidate_summary,
                "references": reference_summary, "paired_primary_both_defined": paired_defined,
                "paired_primary_required": len(rows),
                "primary_response_all_pilot_rows_defined": {name:candidate_summary["responses"][name]["all_declared_rows_defined"]
                                                          for name in PRIMARY_ABSOLUTE+PRIMARY_PAIRED}})
    expected_references = {(t["catalog_index"], t["reference_key"]) for t in declaration["tasks"] if t["kind"] == "reference"}
    if set(all_references) != expected_references:
        raise ValueError("Every declared reference identity must be included exactly once")
    root = Path(declaration["paths"]["output_root"])
    process_records = [{"path": str(p), "record": read_json(p)} for p in sorted((root/"worker_processes").glob("*.json"))]
    files = [p for p in root.rglob("*") if p.is_file()] if root.exists() else []
    metrics = {name:_numeric_summary(accepted, name) for name in (
        "total_native_evaluation_seconds", "evaluation_cpu_seconds", "constructor_seconds", "prediction_seconds", "peak_process_rss_bytes")}
    missing = sealed({"schema": "morris_pilot_missing_review_v1", "declaration_sha256": declaration["identity_sha256"],
        "missing_candidates": missing_candidates, "missing_references": missing_references,
        "terminal_nongeological_failures": failures, "retry_authorized": False,
        "policy": "Read-only review list. Missing/corrupt IDs require exact terminal job and owner evidence plus separate approval; accepted scientific outcomes are not automatic rerun IDs."})
    summary = summarize_response_rows([r["analysis_row"] for r in merged])
    report = sealed({"schema": "morris_pilot_diagnostic_report_v1", "reported_at": utc_now(),
        "declaration_sha256": declaration["identity_sha256"], "source_manifest_sha256": declaration["source_manifest_sha256"],
        "declared_candidates": len(declared), "unique_reference_margins": len(all_references),
        "declared_fit_cap": declaration["limits"]["max_fits"], "fit_slots_consumed": sum(p.is_dir() for p in (root/"fit_ledger").glob("fit_*")),
        "candidate_summary": summary, "conditions": conditions,
        "missing_candidate_count": len(missing_candidates), "missing_reference_count": len(missing_references),
        "terminal_nongeological_failures": len(failures), "accepted_margins": len(accepted),
        "execution_metrics": metrics, "per_margin_execution": accepted, "worker_startup": process_records,
        "memory_scope": "Each fit records process lifetime high-water RSS; not per-fit incremental memory or scheduler allocation.",
        "startup_scope": "Actual worker process startup wall/CPU/RSS records remain separate from per-fit evaluator timing; no queue/import estimate from D4.",
        "requires_targeted_review": bool(missing_candidates or missing_references or failures
            or any(not summary["responses"][name]["all_declared_rows_defined"] for name in PRIMARY_ABSOLUTE+PRIMARY_PAIRED)),
        "results_disk_bytes_before_this_report": sum(p.stat().st_size for p in files), "results_disk_files": len(files),
        "disk_scope": "Logical result-file bytes, excluding separate cache/source/environment and filesystem metadata.",
        "representatives": representatives, "ranking_performed": False, "production_ready": False,
        "decision": "Diagnostic only. Finite incompleteness does not block primary coverage/lithology; null primary responses, broken pairing, corruption or missing IDs require targeted review. No automatic retries or promotion."})
    return report, merges, missing


def build_report(declaration):
    from thesis_AHS.execution.native_campaign_worker import controllers_for_declaration
    return _build_report(declaration, controllers_for_declaration(declaration, native=False))


def representative_figures(report, output):
    """Use actual first candidate/matched-reference arrays; never create fields."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output); output.mkdir(exist_ok=False)
    outcomes = []
    for pair in report["representatives"]:
        name = pair["condition_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name): raise ValueError("Invalid figure condition ID")
        paths = [None if pair[k] is None else Path(pair[k]["stage"]) for k in ("reference", "candidate")]
        if any(p is None or not (p/"full_field.npz").is_file() or not (p/"all_extraction_evidence.npz").is_file() for p in paths):
            outcomes.append({"condition_id": name, "saved": False, "reason": "missing_actual_reference_or_candidate_field"}); continue
        figures = [plt.figure(figsize=(12, 5)), plt.figure(figsize=(12, 5))]
        for index, (label, stage) in enumerate(zip(("reference", "candidate"), paths), 1):
            with np.load(stage/"full_field.npz", allow_pickle=False) as f, np.load(stage/"all_extraction_evidence.npz", allow_pickle=False) as e:
                x, y = np.meshgrid(f["x"], f["y"], indexing="ij"); mid = len(f["y"])//2
                a = figures[0].add_subplot(1, 2, index); b = figures[1].add_subplot(1, 2, index, projection="3d")
                for horizon, color in (("lower", "tab:blue"), ("upper", "tab:orange")):
                    a.plot(f["x"], f["true_"+horizon][:, mid], color="black", linewidth=1)
                    a.plot(f["x"], e["selected_"+horizon][:, mid], color=color, label=horizon)
                    b.plot_wireframe(x, y, f["true_"+horizon], color="black", linewidth=.3, rstride=5, cstride=5)
                    b.plot_surface(x, y, e["selected_"+horizon], color=color, alpha=.65)
                a.set(title=label+"; middle-Y section", xlabel="X", ylabel="Z", ylim=(0, 1000)); a.legend()
                b.set(title=label, xlabel="X", ylabel="Y", zlabel="Z", zlim=(0, 1000))
        saved = []
        for figure, suffix in zip(figures, ("2d", "3d")):
            figure.suptitle(name+"; analytical truth in black; missing depths remain gaps")
            figure.tight_layout(); path = output/(name+"_"+suffix+".png"); figure.savefig(path, dpi=140); plt.close(figure); saved.append(str(path))
        outcomes.append({"condition_id": name, "saved": True, "files": saved})
    return outcomes


def write_report(output, report, merges, missing, *, figures=False):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    for index, merge in enumerate(merges): atomic_write(output/f"Merged_{index}.json", json_bytes(merge))
    atomic_write(output/"Pilot_Report.json", json_bytes(report))
    atomic_write(output/"Missing_Runs.json", json_bytes(missing))
    lines = ["Morris pilot diagnostic report; no rankings or automatic retries",
        f"Candidates: {report['declared_candidates']}; references: {report['unique_reference_margins']}; fit cap: {report['declared_fit_cap']}",
        f"Accepted margins: {report['accepted_margins']}; missing candidate/reference: {report['missing_candidate_count']}/{report['missing_reference_count']}",
        f"Terminal nongeological failures: {report['terminal_nongeological_failures']}",
        f"Candidate outcomes: {report['candidate_summary']['outcomes']}"]
    for name in PRIMARY_ABSOLUTE+PRIMARY_PAIRED+STRICT_DESCRIPTIVE:
        response = report["candidate_summary"]["responses"][name]
        lines.append(f"{name}: {response['defined_rows']}/{response['required_rows']} defined; mean={response['mean']}; reasons={response['missing_reason_counts']}")
    lines.append("Memory is process lifetime high-water RSS; startup and per-fit timing remain separate in Pilot_Report.json.")
    lines.append(f"Result file bytes before reporting: {report['results_disk_bytes_before_this_report']}")
    atomic_write(output/"Pilot_Summary.txt", ("\n".join(lines)+"\n").encode("utf-8"))
    if figures: atomic_write(output/"Figure_Inventory.json", json_bytes(representative_figures(report, output/"figures")))
    return {"output": str(output.resolve()), "report_sha256": report["identity_sha256"],
            "declared_candidates": report["declared_candidates"], "references": report["unique_reference_margins"],
            "accepted_margins": report["accepted_margins"], "missing_candidates": report["missing_candidate_count"],
            "missing_references": report["missing_reference_count"], "ranking_performed": False, "fits": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args(argv)
    report, merges, missing = build_report(read_json(args.declaration))
    import json
    print(json.dumps(write_report(args.output, report, merges, missing, figures=args.figures), indent=2))


if __name__ == "__main__": main()
