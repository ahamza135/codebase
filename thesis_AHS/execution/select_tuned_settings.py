"""Choose at most one tuned setting per condition from the merged tuning results. No fits."""
import argparse
import json
import math
from pathlib import Path

from thesis_AHS.execution.block_campaigns import TUNING_ID
from thesis_AHS.execution.native_case_blocks import SELECTION_SCHEMA, TUNED_CONDITIONS, load_design
from thesis_AHS.execution.response_transactions import publish
from thesis_AHS.heldout_analysis import exact
from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import read_json, utc_now

COVERAGE = "within_tolerance_mean_percent"
LITHOLOGY = "finite_field_lithology_match_percent"
RULES = {"nonfinite_field": "all 24 fields are finite",
         "lower_mean_lithology": "mean lithology match >= reference mean",
         "lower_minimum_lithology": "lowest lithology match >= lowest reference value",
         "more_incomplete_fields": "number of incomplete fields <= number with the reference"}


class SelectionReviewRequired(ValueError):
    """The tuning results cannot decide; a person has to look at the listed rows."""


def _finite(row):
    return row["field_status"] == "finite_valid_field"


def _mean(values):
    return exact(math.fsum(values) / len(values))  # Equal cell counts give equal means.


def _summary(rows):
    coverage = [r[COVERAGE] for r in rows if _finite(r)]; lithology = [r[LITHOLOGY] for r in rows if _finite(r)]
    full = len(coverage) == len(rows)
    return {"cases": len(rows), "finite_fields": len(coverage),
            "incomplete_fields": sum(_finite(r) and r["strict_reconstruction_indicator"] != 1 for r in rows),
            "mean_coverage": _mean(coverage) if full else None, "mean_lithology_match": _mean(lithology) if full else None,
            "minimum_coverage": min(coverage) if full else None, "minimum_lithology_match": min(lithology) if full else None}


def select_condition(references, candidates, settings):
    """references: case -> row. candidates: setting ID -> case -> row. Exact comparisons, no tolerance."""
    cases = list(references)
    bad = [c for c in cases if not _finite(references[c])]
    if bad:
        raise SelectionReviewRequired("Nonfinite reference fields: " + ", ".join(bad))
    if set(candidates) != {s["setting_id"] for s in settings} or any(set(v) != set(cases) for v in candidates.values()):
        raise ValueError("Every setting needs every case exactly once")
    reference = _summary(list(references.values())); table = []
    for setting in settings:
        by_case = candidates[setting["setting_id"]]; values = _summary([by_case[c] for c in cases]); excluded = []
        if values["finite_fields"] != len(cases):
            excluded.append("nonfinite_field")
        else:
            if not values["mean_lithology_match"] >= reference["mean_lithology_match"]:
                excluded.append("lower_mean_lithology")
            if not values["minimum_lithology_match"] >= reference["minimum_lithology_match"]:
                excluded.append("lower_minimum_lithology")
        if not values["incomplete_fields"] <= reference["incomplete_fields"]:
            excluded.append("more_incomplete_fields")
        record = {**setting, **values, "allowed": not excluded, "excluded_by": excluded}
        for name, response in (("coverage", COVERAGE), ("lithology_match", LITHOLOGY)):
            change = [exact(by_case[c][response] - references[c][response]) for c in cases if _finite(by_case[c])]
            record["cases_worse_" + name] = sum(d < 0 for d in change)
            record["largest_loss_" + name] = max([0., *(-d for d in change)])
        table.append(record)
    allowed = [r for r in table if r["allowed"]]
    best = min(allowed, key=lambda r: (-r["mean_coverage"], -r["mean_lithology_match"], r["setting_id"])) if allowed else None
    result = {"reference": reference, "settings_table": table, "allowed_settings": len(allowed),
              "best_allowed_setting_id": best and best["setting_id"]}
    if best is None or not best["mean_coverage"] > reference["mean_coverage"]:
        return {"decision": "keep_reference", "setting_id": None, "settings": None, "parameters_at_tested_limit": [],
                "reason": "no improvement found: " + ("no allowed setting" if best is None else
                          "best allowed mean coverage is not above the reference mean"), **result}
    names = [n for n in settings[0] if n != "setting_id"]
    return {"decision": "tuned", "setting_id": best["setting_id"], "settings": {n: best[n] for n in names},
            "parameters_at_tested_limit": [n for n in names if best[n] in (min(s[n] for s in settings), max(s[n] for s in settings))],
            "reason": "highest mean coverage among allowed settings, above the reference mean", **result}


def select_settings(report):
    """Input: the sealed report of merge_native_case_blocks for the tuning campaign."""
    check_seal(report); design = load_design()
    if (report.get("schema") != "native_case_report_v1" or report.get("campaign_id") != TUNING_ID
            or report.get("design_sha256") != content_hash(design)):
        raise ValueError("Merged results of the tuning campaign required")
    if report["missing_or_corrupt"]:
        raise SelectionReviewRequired(f"{len(report['missing_or_corrupt'])} missing or damaged tuning records")
    conditions = {}
    for condition in TUNED_CONDITIONS:
        rows = [r for r in report["rows"] if r["condition_id"] == condition]
        references = {r["case_id"]: r for r in rows if r["kind"] == "reference"}; candidates = {}
        for r in rows:
            if r["kind"] == "tuning":
                if r["case_id"] in candidates.setdefault(r["setting_id"], {}):
                    raise ValueError("Duplicate tuning row")
                candidates[r["setting_id"]][r["case_id"]] = r
        if list(references) != [c["case_id"] for c in design["tuning_cases"]] or len(rows) != 24 * 65:
            raise ValueError("Exactly 24 references and 1,536 tuning rows required: " + condition)
        conditions[condition] = select_condition(references, candidates, design["tuning_settings"][condition])
    return sealed({"schema": SELECTION_SCHEMA, "created_at": utc_now(), "design_sha256": report["design_sha256"],
        "tuning_plan_sha256": report["plan_sha256"], "tuning_report_sha256": report["identity_sha256"],
        "tuning_preparation_mode": report["preparation_mode"],
        "all_fits_have_native_records": report["all_fits_have_native_records"],
        "rules": RULES, "objective": "highest " + COVERAGE + "; ties: higher mean lithology match, then lower setting_id",
        "conditions": conditions, "fits_performed": 0})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True, type=Path); p.add_argument("--output", required=True, type=Path)
    a = p.parse_args(argv)
    selection = select_settings(read_json(a.report)); publish(a.output, selection)
    print(json.dumps({"output": str(a.output.resolve()), "identity_sha256": selection["identity_sha256"],
        "conditions": {c: {k: v[k] for k in ("decision", "setting_id", "settings", "parameters_at_tested_limit", "reason")}
                       for c, v in selection["conditions"].items()}}, indent=2))


if __name__ == "__main__":
    main()
