"""Read-only merge of a tuning, held-out or Sobol campaign. No fits, no index analysis.

Every declared reference and candidate becomes exactly one row. Missing or
damaged records are listed with their reason and keep null responses.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from thesis_AHS.execution.block_campaigns import HELDOUT_ID
from thesis_AHS.execution.native_sobol_blocks import HALVES, SOBOL
from thesis_AHS.execution.merge_native_morris_blocks import _csv_bytes, _verify_native_binding
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.response_reporting import DIAGNOSTICS, PRIMARY_ABSOLUTE, PRIMARY_PAIRED, STRICT_DESCRIPTIVE
from thesis_AHS.storage import atomic_write, json_bytes, utc_now

METRICS = ("total_native_evaluation_seconds", "evaluation_cpu_seconds", "constructor_seconds", "prediction_seconds",
           "peak_process_rss_bytes")
READ_ERRORS = (ValueError, KeyError, TypeError, OSError)


def _flat(entry, catalog_row, kind, result, status, evidence, pair=None):
    """One CSV row. result is None for a missing or damaged record."""
    task = catalog_row["task"]; metadata = task["resolved_metadata"]
    responses = {} if result is None else result["responses"]
    reasons = {} if result is None else result["response_reasons"]
    row = {"kind": kind, "case_id": catalog_row["case_id"], "condition_id": entry["condition_id"],
           "setting_id": None if kind == "reference" else catalog_row["setting_id"], "experiment_id": entry["experiment_id"],
           "run_id": None if kind == "reference" else task["run_id"], "replicate_id": entry["replicate_id"],
           "reference_key": task["reference_key"], "outcome": status,
           "field_status": "missing_data" if result is None else result["field_status"],
           "status_detail": None if result is None else result.get("status_detail")}
    for name in PRIMARY_ABSOLUTE + DIAGNOSTICS + STRICT_DESCRIPTIVE:
        row[name] = responses.get(name)
        row[name + "_reason"] = reasons.get(name) if result is not None else "infrastructure_" + status
    for name in PRIMARY_PAIRED:
        row[name] = None if pair is None else pair["responses"][name]
        row[name + "_reason"] = ("not_applicable" if kind == "reference" else "infrastructure_" + status if result is None
                                 else "matched_reference_unavailable" if pair is None else pair["response_reasons"][name])
    data = task["reference_binding"]["data"]
    physical = catalog_row["ordered_physical_values"]
    if catalog_row["row_kind"] == SOBOL and kind == "reference":
        # No anchor row here: catalog_row is a candidate, so take the settings the reference was fitted with.
        physical = task["reference_binding"]["requested_reference"]["physical_values"].items()
    elif catalog_row["row_kind"] == SOBOL:
        row.update({"design_" + k: v for k, v in task["design_values"].items()})
    row.update({"input_" + k: v for k, v in data["shared_inputs"].items()})
    row.update({"count_" + k: v for k, v in metadata["counts"].items()})
    row["realized_mean_data_spacing"] = metadata["spacing"]["realized_mean_data_spacing"]
    row.update({"physical_" + k: v for k, v in physical if k != "realized_mean_data_spacing"})
    execution = (evidence or {}).get("execution") or {}
    row.update({name: execution.get(name) for name in METRICS})
    row["accepted_marker_sha256"] = None if evidence is None else evidence["accepted_marker_sha256"]
    return row


def build_report(plan):
    """Read each accepted record once through the existing ledger validators."""
    from thesis_AHS.execution.native_case_blocks import ANCHOR
    from thesis_AHS.execution.native_morris_blocks import controller_for_catalog, read_catalog
    from thesis_AHS.execution.report_morris_pilot import _accepted_evidence
    catalog = read_catalog(plan); controller = controller_for_catalog(plan, catalog)
    rows = []; missing = []; no_native_record = 0
    for experiment in catalog.experiments:
        entry = experiment["entry"]; candidates = entry["rows"]; references = {}
        if plan["campaign_id"] not in HALVES:  # Tuning and held-out: the leading anchor only declares the reference.
            if candidates[0]["row_kind"] != ANCHOR:
                raise ValueError("Exactly one leading anchor per experiment required")
            candidates = candidates[1:]
        if any(r["row_kind"] == ANCHOR for r in candidates):
            raise ValueError("Exactly one leading anchor per experiment required")
        for catalog_row in entry["rows"]:
            key = catalog_row["task"]["reference_key"]
            if key in references:
                continue
            reference = reference_evidence = None; reason = None
            item = controller.reference_item(key); status = controller.ledger.phase(item)
            try:
                record = controller.ledger.read(item, controller.reference_validator(key))
                if record is not None:
                    evidence = _accepted_evidence(controller, item)
                    _verify_native_binding(evidence, catalog.references[key], catalog.source)
                    reference, reference_evidence, status = record["result"], evidence, controller.outcome(record["result"])
            except READ_ERRORS as error:
                status, reason = "corrupt", type(error).__name__ + ": " + str(error)
            if reference is None:
                missing.append({"kind": "reference", "experiment_id": entry["experiment_id"], "run_id": None,
                                "reference_key": key, "status": status, "reason": reason or status})
            elif reference_evidence["execution"] is None:
                no_native_record += 1
            references[key] = reference, reference_evidence
            rows.append(_flat(entry, catalog_row, "reference", reference, status, reference_evidence))
        for catalog_row in candidates:
            key = catalog_row["task"]["reference_key"]; binding = catalog.references[key]; reference, reference_evidence = references[key]
            task = catalog_row["task"]; identity = task["experiment_id"], task["run_id"]
            result = pair = accepted = None; reason = None
            item = controller.candidate_item(*identity); status = controller.ledger.phase(item)
            try:
                record = controller.ledger.read(item, controller.candidate_validator(*identity))
                if record is not None:
                    evidence = _accepted_evidence(controller, item)
                    _verify_native_binding(evidence, binding, catalog.source)
                    if reference is not None and record["pair"]["reference"] != reference:
                        raise ValueError("Accepted candidate differs from its accepted matched reference")
                    if not record["pair"]["binding_verified"]:
                        raise ValueError("Candidate/reference truth or grid differs")
                    executions = evidence["execution"], reference_evidence and reference_evidence["execution"]
                    if None not in executions and len({e.get("geometry_sha256") for e in executions}) != 1:
                        raise ValueError("Candidate/reference geometry differs")
                    # Without its reference a candidate keeps its own values, but no paired difference.
                    result, accepted = record["pair"]["candidate"], evidence
                    pair = None if reference is None else record["pair"]
                    status = controller.outcome(result)
            except READ_ERRORS as error:
                status, reason = "corrupt", type(error).__name__ + ": " + str(error)
            if result is None:
                missing.append({"kind": catalog_row["row_kind"], "experiment_id": identity[0], "run_id": identity[1],
                                "reference_key": key, "status": status, "reason": reason or status})
            elif accepted["execution"] is None:
                no_native_record += 1
            rows.append(_flat(entry, catalog_row, catalog_row["row_kind"], result, status, accepted, pair))
    kinds = Counter(r["kind"] for r in rows)
    if (kinds["reference"], len(rows) - kinds["reference"]) != (plan["counts"]["reference"], plan["counts"]["candidate"]):
        raise ValueError("Every declared row must stay in the output")
    report = {"schema": "native_case_report_v1", "reported_at": utc_now(), "campaign_id": plan["campaign_id"],
        "plan_sha256": plan["identity_sha256"], "catalog_sha256": catalog.identity, "source_manifest_sha256": catalog.source,
        "design_sha256": plan["design_sha256"], "preparation_mode": plan["preparation_mode"],
        "tuned_settings": plan["tuned_settings"], "tuning_selection": plan["tuning_selection"], "row_counts": dict(kinds),
        "outcome_counts": {k: dict(Counter(r["outcome"] for r in rows if r["kind"] == k)) for k in kinds},
        "accepted_without_native_record": no_native_record,
        "all_fits_have_native_records": not missing and no_native_record == 0,
        "missing_or_corrupt": missing, "rows_removed": 0, "fits_performed_by_merge": 0, "rows": rows}
    if plan["campaign_id"] == HELDOUT_ID:
        from thesis_AHS.heldout_analysis import BOOTSTRAP, contrasts, describe_references
        cases = list(dict.fromkeys(r["case_id"] for r in rows))
        report["heldout_analysis"] = {"bootstrap": BOOTSTRAP, "direction": "first minus second, paired by case",
            "improvement_rule": "coverage interval above 0 and mean lithology difference not negative",
            "contrasts": contrasts(rows, plan["tuned_settings"], cases),
            "reference_settings": describe_references(rows, list(dict.fromkeys(r["condition_id"] for r in rows)))}
    return sealed(report)


def summary_text(report):
    lines = [f"Campaign {report['campaign_id']}; merge without fits",
             f"Rows {len(report['rows'])} {report['row_counts']}; missing or damaged {len(report['missing_or_corrupt'])}"]
    if not report["all_fits_have_native_records"]:
        lines.append("NOT A COMPLETE NATIVE RESULT: records are missing or have no native execution record (for example synthetic tests).")
    lines += [f"Outcomes {kind}: {counts}" for kind, counts in report["outcome_counts"].items()]
    analysis = report.get("heldout_analysis")
    if analysis:
        for c in analysis["contrasts"]:
            lines.append(f"[{c['role']}] {c['first']} - {c['second']}: {c['status']}; improvement={c['improvement']}"
                         + (f" ({c['note']})" if c["note"] else ""))
            for name, r in c["responses"].items():
                lines.append(f"  {name}: undefined {r['undefined_cases']}/{r['cases']}" if r["status"] == "incomplete" else
                    f"  {name}: mean {r['mean_difference']:.4f} [{r['interval_low']:.4f}, {r['interval_high']:.4f}], median "
                    f"{r['median_difference']:.4f}, won/tied/lost {r['cases_won']}/{r['cases_tied']}/{r['cases_lost']}, "
                    f"worst {r['worst_difference']:.4f} ({r['worst_case_id']})")
        lines.append("Conditions at reference settings are descriptive; tuned and untuned conditions are not ranked together.")
    return "\n".join(lines) + "\n"


def write_report(output, report):
    """Publish a new directory; never replace an earlier report."""
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    atomic_write(output / "Case_Report.json", json_bytes(report))
    atomic_write(output / "runs.csv", _csv_bytes(report["rows"]))
    atomic_write(output / "Missing_Runs.json", json_bytes(report["missing_or_corrupt"]))
    atomic_write(output / "summary.txt", summary_text(report).encode("utf-8"))
    analysis = report.get("heldout_analysis")
    if analysis:
        atomic_write(output / "contrasts.csv", _csv_bytes(
            {**{k: v for k, v in c.items() if k != "responses"}, "response": name, **values, "contrast_status": c["status"]}
            for c in analysis["contrasts"] for name, values in c["responses"].items()))
        atomic_write(output / "reference_settings.csv", _csv_bytes(analysis["reference_settings"]))
    return {"output": str(output.resolve()), "report_sha256": report["identity_sha256"], "rows": len(report["rows"]),
            "missing_or_corrupt": len(report["missing_or_corrupt"]), "fits": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True); parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    from thesis_AHS.execution.native_morris_blocks import load_plan, verify_plan_runtime
    plan = load_plan(args.plan, expected_sha256=args.plan_sha256)
    if plan["schema"] != "native_case_blocks_v1":
        raise ValueError("Tuning, held-out or Sobol plan required")
    verify_plan_runtime(plan)
    print(json.dumps(write_report(args.output, build_report(plan)), indent=2))


if __name__ == "__main__":
    main()
