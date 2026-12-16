"""Predeclared seven-pair cross-platform audit from actual saved native evidence.

Reads fields only; never interpolates. A failed or boundary-sensitive criterion
requires review and never widens tolerances or manufactures missing outputs.
"""

from copy import deepcopy
from pathlib import Path
import argparse
import json
import numpy as np

from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.response_contract import VERSION, array_hash, classify_field, content_hash
from thesis_AHS.storage import read_json

OBSERVATIONS = ("site_ids", "interface", "xy", "z_true", "z_error", "z_observed", "complete_mask")


def physical_input_binding(plan):
    """Strip platform provenance only; keep every declared scientific input."""
    pairs = []
    for p in plan["pairs"]:
        row = p["row"]; task = row["task"]; binding = task["reference_binding"]
        pairs.append({"catalog_index": p["catalog_index"], "experiment_id": p["experiment_id"],
            "condition_id": p["condition_id"], "replicate_id": p["replicate_id"], "run_id": p["run_id"],
            "design_values": task["design_values"], "ordered_design_values": row["ordered_design_values"],
            "candidate_settings": task["candidate_settings"], "effective_candidate": row["effective_candidate"],
            "effective_reference": p["effective_reference"], "reference_settings": binding["requested_reference"],
            "data": binding["data"], "grid": binding["grid"], "evaluation": binding["evaluation"],
            "observations": row["observations"], "geometry_sha256": p["geometry_sha256"],
            "geometry_physical_values": p["geometry_physical_values"]})
    return {"schema": "task10b_seven_pair_physical_inputs_v1", "pairs": pairs,
            "maximum_backend_fits": 14, "selection": "exact Task10A row 1 in seven declared conditions"}


def comparison_protocol():
    return sealed({"schema": "task10b_native_numeric_protocol_v1", "predeclared": True,
        "scalar_field": {"atol": 5e-8, "rtol": 5e-9, "units": "dimensionless native scalar values"},
        "selected_depth": {"atol": 1e-4, "rtol": 1e-8, "units": "model Z units"},
        "analytical_truth": {"atol": 1e-10, "rtol": 1e-13, "units": "model Z units"},
        "continuous_responses": {"atol": 1e-4, "rtol": 1e-8},
        "rationale": "Float64 cross-platform BLAS/LAPACK and conditioning can amplify last-bit roundoff. Field tolerance is about 1e-8 at isovalues 1/2. Depth absolute tolerance 1e-4 is 1e-7 of the 1000-unit domain, 5e-6 of 20-unit grid spacing and 1e-5 of tolerance 10; this is a proposed numerical agreement criterion, not a conditioning guarantee. Failures require review, never post-hoc relaxation.",
        "exact": ["seven pair and margin identities", "categorical/requested/effective settings", "ordered design values/seeds", "observation values and canonical hashes", "XYZ axes/grid ordering", "NaN/finite/valid masks", "selected crossing counts/root multiplicity", "null availability and exact reasons", "coverage counts", "lithology labels"],
        "numeric": ["all full scalar values", "analytical truth values", "all jointly selected depths", "continuous strict and paired responses"],
        "quantiles": [0., .5, .9, .99, 1.],
        "threshold_policy": "Report all scalar samples within field tolerance of 1 or 2, all selected depths within depth tolerance of the inclusive |error|=10 boundary, and any changed crossing/valid/root/lithology/coverage decisions. Every categorical mismatch fails exact acceptance, including near-boundary mismatches. Near-boundary labels explain sensitivity, never waive a failure. Missing crossings remain NaN; never snap, impute or recompute with a changed threshold.",
        "failure_policy": "Any failed criterion, incomplete export, absent input, corrupt accepted bundle, nongeological failure or categorical mismatch requires review before further fits/production. Finite incomplete historical margins are legitimate if identical masks/null reasons and numeric evidence agree; missing Linux outputs cannot pass.",
        "paired_policy": "Candidate minus matched reference and relative/log responses retain their declared floors/null reasons. Compare every paired response; no replacement reference or partial-trajectory Morris analysis.",
        "report_scope": "This selected seven-pair panel does not estimate full-domain sensitivity, production failure rates or method ranking."})


def _equal(left, right):
    a, b = np.asarray(left), np.asarray(right)
    return np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fc" and b.dtype.kind in "fc" else np.array_equal(a, b)


def _npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k].copy() for k in archive.files}


def windows_export(task10a):
    """Validate actual fourteen accepted bundles and bind all original evidence."""
    root = Path(task10a); plan = read_json(root / "Smoke_Plan.json")
    check_seal(plan)
    results = read_json(root / "Native_Pair_Results.json")
    acceptance = read_json(root / "Native_Acceptance.json")
    ledger = read_json(root / "Backend_Fit_Ledger.json")
    if len(plan["pairs"]) != 7 or len(results) != 7 or len(ledger) != 14 or acceptance["backend_fit_budget_used"] != 14:
        raise ValueError("Historical seven-pair/fourteen-fit evidence differs")
    records = []
    for p, pair in zip(plan["pairs"], results):
        if pair["condition"] != p["condition_id"] or pair["experiment_id"] != p["experiment_id"]:
            raise ValueError("Reordered/foreign historical pair")
        for kind in ("reference", "candidate"):
            margin = pair["margins"][kind]; stage = Path(margin["stage"])
            item = stage.parents[2]
            marker_path = item / "accepted.json"; marker = read_json(marker_path)
            check_seal(marker)
            if marker["files_sha256"] != {f.relative_to(stage).as_posix(): digest(f) for f in sorted(stage.rglob("*")) if f.is_file()}:
                raise ValueError("Historical accepted evidence changed")
            for name, key in (("full_field.npz", "full_field_sha256"), ("all_extraction_evidence.npz", "all_extraction_evidence_sha256")):
                if digest(stage/name) != margin[key]:
                    raise ValueError("Historical field/extraction digest changed")
            full = _npz(stage / "full_field.npz")
            extraction = _npz(stage / "all_extraction_evidence.npz")
            result, actual = classify_field(full["scalar_field"], [full[k] for k in "xyz"],
                [full["true_lower"], full["true_upper"]], version=VERSION, model_lithology=full["model_lithology"])
            if result != margin["result"] or set(actual) != set(extraction) or any(not np.array_equal(actual[k], extraction[k], equal_nan=True) for k in actual):
                raise ValueError("Saved actual field no longer reproduces accepted extraction/response")
            for name in OBSERVATIONS:
                if not np.array_equal(full["observation_"+name], np.asarray(p["row"]["observations"][name])):
                    raise ValueError("Actual historical observations differ from Smoke_Plan")
            files = {f.name: {"path": str(f.resolve()), "sha256": digest(f), "bytes": f.stat().st_size}
                     for f in sorted(stage.iterdir()) if f.is_file()}
            entered = next(slot for slot in ledger if slot["entered"]["identity"] == [p["catalog_index"], p["experiment_id"], kind])
            args = root/"task10a_local_native_diagnostic"/"fit_ledger"/entered["slot"]/"backend_arguments.json"
            if digest(args) != entered["files_sha256"]["backend_arguments.json"] or read_json(args) != entered["backend_arguments"]:
                raise ValueError("Historical actual constructor evidence changed")
            files["backend_arguments.json"] = {"path": str(args.resolve()), "sha256": digest(args), "bytes": args.stat().st_size}
            if read_json(stage/"native_execution.json") != margin["execution"]:
                raise ValueError("Historical actual execution diagnostics differ")
            records.append({"condition": pair["condition"], "experiment_id": pair["experiment_id"], "margin": kind,
                "catalog_index": p["catalog_index"], "run_id": p["run_id"], "reference_key": pair["reference_key"],
                "status": margin["outcome"], "stage": str(stage), "reference_binding": p["row"]["task"]["reference_binding"], "accepted_marker": {"path": str(marker_path), "sha256": digest(marker_path)},
                "result": result, "execution": margin["execution"], "files": files,
                "array_identities": {k: {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": (content_hash(a.tolist()) if a.dtype.kind in "OUS" else array_hash(a)), "hash_encoding": ("canonical_json_values" if a.dtype.kind in "OUS" else "canonical_little_endian_float64")} for k, a in full.items()}})
    return sealed({"schema": "task10b_native_pilot_export_v1", "platform": "Windows Task10A actual accepted evidence",
        "plan_path": str((root/"Smoke_Plan.json").resolve()), "plan_file_sha256": digest(root/"Smoke_Plan.json"),
        "plan_identity_sha256": plan["identity_sha256"], "physical_input_binding_sha256": content_hash(physical_input_binding(plan)),
        "fit_count": 14, "records": records,
        "source_manifest_sha256": plan["source_manifest_sha256"],
        "historical_evidence": {name: {"path": str(root/name), "sha256": digest(root/name)} for name in
            ("Native_Acceptance.json", "Backend_Fit_Ledger.json", "Native_Pair_Results.json", "Native_Fit_Results.csv")}})


def _reclassify_margin(full, extraction, result, protocol=None):
    """Audit saved arrays against evaluator semantics without any interpolation."""
    actual, evidence = classify_field(full["scalar_field"], [full[k] for k in "xyz"],
        [full["true_lower"], full["true_upper"]], version=VERSION, model_lithology=full["model_lithology"])
    if protocol is None:
        if actual != result or set(evidence) != set(extraction) or any(not np.array_equal(evidence[k], extraction[k], equal_nan=True) for k in evidence):
            raise ValueError("Saved actual field does not reproduce its own result/extraction")
        return {"pass": True, "policy": "exact reclassification on export platform"}
    criteria = {}
    for key in ("schema", "response_version", "definition_sha256", "field_status", "axis_order", "axis_units", "shape",
                "tolerance_model_units", "field_sha256", "grid_sha256", "truth_sha256", "response_reasons", "strict_metrics_reason", "horizons", "diagnostics"):
        criteria[key] = {"pass": actual.get(key) == result.get(key), "policy": "exact"}
    for key, value in actual["responses"].items():
        other = result["responses"].get(key)
        criteria["response_"+key] = ({"pass": value is None and other is None} if value is None or other is None
            else numeric_difference(value, other, protocol["continuous_responses"]))
    criteria["extraction_keys"] = {"pass": set(evidence) == set(extraction)}
    for key in set(evidence) & set(extraction):
        criteria["evidence_"+key] = (numeric_difference(evidence[key], extraction[key], protocol["selected_depth"])
            if key.startswith("selected_") else {"pass": bool(np.array_equal(evidence[key], extraction[key], equal_nan=True)), "policy": "exact"})
    return {"pass": all(v["pass"] for v in criteria.values()), "criteria": criteria,
            "policy": "reclassification after retrieval: exact categorical/hash evidence; predeclared numeric tolerance for derived values"}


def export_declared(declaration):
    """Export accepted native pilot evidence through real controller validators."""
    from thesis_AHS.execution.native_campaign_worker import controllers_for_declaration
    controllers = controllers_for_declaration(declaration)
    records = []
    refs = {(t["catalog_index"], t["reference_key"]): t for t in declaration["tasks"] if t["kind"] == "reference"}
    for task in declaration["tasks"]:
        controller = controllers[task["catalog_index"]]
        item = {k: v for k, v in task.items() if k != "catalog_index"}
        if task["kind"] == "candidate":
            experiment_id, run_id = task["experiment_id"], task["run_id"]
            validator = controller.candidate_validator(experiment_id, run_id)
        else:
            experiment_id, run_id = controller.catalog.dependents[task["reference_key"]][0]
            validator = controller.reference_validator(task["reference_key"])
        exp = next(e["entry"] for e in controller.catalog.experiments if e["entry"]["experiment_id"] == experiment_id)
        base = {"condition": exp["condition_id"], "experiment_id": experiment_id, "margin": task["kind"],
                "catalog_index": task["catalog_index"], "run_id": run_id}
        record = controller.ledger.read(item, validator)
        if record is None:
            records.append({**base, "status": controller.ledger.phase(item), "result": None,
                            "missing_reason": "no_accepted_native_evidence"})
            continue
        marker_path = controller.ledger.item(item)/"accepted.json"; marker = read_json(marker_path)
        stage = controller.ledger.item(item)/"attempts"/f"{marker['generation']:04d}"/"stage"
        result = record["result"] if task["kind"] == "reference" else record["pair"]["candidate"]
        audit = (_reclassify_margin(_npz(stage/"full_field.npz"), _npz(stage/"all_extraction_evidence.npz"), result)
                 if result["field_status"] == "finite_valid_field" else {"pass": False, "reason": "nongeological_failure_no_fabricated_field"})
        files = {p.name: {"path": str(p), "sha256": digest(p), "bytes": p.stat().st_size} for p in stage.iterdir() if p.is_file()}
        arguments = Path(declaration["paths"]["output_root"])/"fit_ledger"/f"fit_{declaration['tasks'].index(task)+1:06d}"/"backend_arguments.json"
        if arguments.is_file():
            files["backend_arguments.json"] = {"path": str(arguments), "sha256": digest(arguments), "bytes": arguments.stat().st_size}
        records.append({**base, "status": controller.outcome(result), "stage": str(stage), "result": result,
            "execution": read_json(stage/"native_execution.json"), "reference_binding": controller.catalog.task(experiment_id, run_id)["reference_binding"],
            "paired": record.get("pair"), "source_platform_reclassification": audit,
            "accepted_marker": {"path": str(marker_path), "sha256": digest(marker_path)},
            "files": files})
    order = list(dict.fromkeys(r["condition"] for r in records))
    records.sort(key=lambda r: (order.index(r["condition"]), 0 if r["margin"] == "reference" else 1))
    return sealed({"schema": "task10b_native_pilot_export_v1", "platform": "actual declared native execution",
        "declaration_sha256": declaration["identity_sha256"], "source_manifest_sha256": declaration["source_manifest_sha256"],
        "physical_input_binding_sha256": declaration.get("pilot_input_binding_sha256"), "records": records,
        "fit_count": len(list((Path(declaration["paths"]["output_root"])/"fit_ledger").glob("fit_*")))})


def numeric_difference(left, right, tolerance):
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape:
        return {"pass": False, "reason": "shape_mismatch", "left_shape": list(a.shape), "right_shape": list(b.shape)}
    masks_equal = np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(np.isfinite(a), np.isfinite(b)) and not np.isinf(a).any() and not np.isinf(b).any()
    finite = np.isfinite(a) & np.isfinite(b)
    delta = np.abs(a[finite]-b[finite])
    allowed = tolerance["atol"] + tolerance["rtol"] * np.abs(a[finite])
    return {"pass": bool(masks_equal and np.all(delta <= allowed)), "mask_equal": bool(masks_equal),
        "compared_values": int(finite.sum()), "left_nan_count": int(np.isnan(a).sum()), "right_nan_count": int(np.isnan(b).sum()),
        "max_absolute_difference": float(delta.max()) if delta.size else None,
        "absolute_difference_quantiles": np.quantile(delta, [0., .5, .9, .99, 1.]).tolist() if delta.size else [],
        "exceedance_count": int(np.sum(delta > allowed))}


def compare_exports(windows, linux, protocol):
    for value in (windows, linux, protocol):
        check_seal(value)
    keys = lambda e: [(r["condition"], r["margin"]) for r in e["records"]]
    if len(windows["records"]) != 14 or len(linux["records"]) != 14 or keys(windows) != keys(linux):
        raise ValueError("Exact ordered fourteen margin export required")
    if windows["physical_input_binding_sha256"] != linux["physical_input_binding_sha256"]:
        raise ValueError("Different physical inputs")
    reports = []
    for w, l in zip(windows["records"], linux["records"]):
        report = {"condition": w["condition"], "margin": w["margin"], "criteria": {}, "boundary_diagnostics": {}}
        criteria = report["criteria"]
        if l.get("result") is None:
            criteria["accepted_evidence"] = {"pass": False, "reason": l.get("missing_reason", "missing_actual_evidence")}
            reports.append(report); continue
        if l["result"]["field_status"] != "finite_valid_field":
            criteria["finite_field"] = {"pass": False, "reason": l["result"]["field_status"]}
            reports.append(report); continue
        data = []
        for row in (w, l):
            for name in ("full_field.npz", "all_extraction_evidence.npz", "native_execution.json", "backend_arguments.json"):
                file = row["files"][name]
                if digest(file["path"]) != file["sha256"]:
                    raise ValueError("Export evidence digest differs")
            data.append((_npz(row["files"]["full_field.npz"]["path"]), _npz(row["files"]["all_extraction_evidence.npz"]["path"])))
        for name in ("requested_settings", "effective_settings", "observations_sha256", "geometry_sha256"):
            criteria["actual_execution_"+name] = {"pass": w["execution"].get(name) == l["execution"].get(name), "policy": "exact actual execution inputs/settings"}
        backend = [read_json(row["files"]["backend_arguments.json"]["path"]) for row in (w, l)]
        criteria["actual_constructor_arguments"] = {"pass": backend[0] == backend[1], "policy": "exact kwargs and ordered transformed coordinate/value array hashes"}
        (wf, we), (lf, le) = data
        criteria["reclassification_windows"] = _reclassify_margin(wf, we, w["result"], protocol)
        criteria["reclassification_linux"] = _reclassify_margin(lf, le, l["result"], protocol)
        for name in [*"xyz", *("observation_"+n for n in OBSERVATIONS)]:
            criteria[name] = {"pass": bool(_equal(wf[name], lf[name])), "policy": "exact"}
        criteria["scalar_field"] = numeric_difference(wf["scalar_field"], lf["scalar_field"], protocol["scalar_field"])
        criteria["lithology_labels"] = {"pass": bool(np.array_equal(wf["model_lithology"], lf["model_lithology"])),
            "mismatch_count": int(np.sum(wf["model_lithology"] != lf["model_lithology"]))}
        for horizon in ("lower", "upper"):
            for name in (horizon+"_valid", horizon+"_within_tolerance"):
                criteria[name] = {"pass": bool(np.array_equal(we[name], le[name])), "mismatch_count": int(np.sum(we[name] != le[name]))}
            criteria["selected_"+horizon] = numeric_difference(we["selected_"+horizon], le["selected_"+horizon], protocol["selected_depth"])
            criteria["true_"+horizon] = numeric_difference(wf["true_"+horizon], lf["true_"+horizon], protocol["analytical_truth"])
            err = np.abs(we["selected_"+horizon]-wf["true_"+horizon])
            band = protocol["selected_depth"]["atol"] + protocol["selected_depth"]["rtol"]*np.abs(we["selected_"+horizon])
            report["boundary_diagnostics"][horizon+"_within_10_band"] = int(np.sum(np.abs(err-10.) <= band))
        field = wf["scalar_field"]
        report["boundary_diagnostics"]["scalar_near_isovalues"] = {str(v): int(np.sum(np.abs(field-v) <= protocol["scalar_field"]["atol"]+protocol["scalar_field"]["rtol"]*abs(v))) for v in (1., 2.)}
        wr, lr = w["result"], l["result"]
        for name in ("field_status", "response_reasons", "strict_metrics_reason", "horizons", "diagnostics"):
            criteria["result_"+name] = {"pass": wr[name] == lr[name], "policy": "exact"}
        for name, value in wr["responses"].items():
            other = lr["responses"].get(name)
            criteria["response_"+name] = ({"pass": value is None and other is None, "policy": "exact_null"}
                if value is None or other is None else numeric_difference(value, other, protocol["continuous_responses"]))
        reports.append(report)
    # Paired responses use original contract and retain exact null/reason policy.
    from thesis_AHS.response_pairing import paired_responses
    paired = []
    for offset in range(0, 14, 2):
        rows = windows["records"][offset:offset+2], linux["records"][offset:offset+2]
        if any(r.get("result") is None for side in rows for r in side):
            paired.append({"condition": rows[0][0]["condition"], "pass": False, "reason": "missing_margin"}); continue
        p = [paired_responses(side[1]["result"], side[0]["result"], candidate_binding=side[1]["reference_binding"], reference_binding_record=side[0]["reference_binding"]) for side in rows]
        tests = {name: ({"pass": value is None and p[1]["responses"][name] is None} if value is None or p[1]["responses"][name] is None
                       else numeric_difference(value, p[1]["responses"][name], protocol["continuous_responses"])) for name, value in p[0]["responses"].items()}
        tests["reasons"] = {"pass": p[0]["response_reasons"] == p[1]["response_reasons"]}
        paired.append({"condition": rows[0][0]["condition"], "criteria": tests, "pass": all(t["pass"] for t in tests.values())})
    passed = all(all(v["pass"] for v in r["criteria"].values()) for r in reports) and all(p["pass"] for p in paired)
    return sealed({"schema": "task10b_native_comparison_v1", "protocol_sha256": protocol["identity_sha256"],
        "windows_export_sha256": windows["identity_sha256"], "linux_export_sha256": linux["identity_sha256"],
        "pass": passed, "requires_review": not passed, "margins": reports, "paired": paired})


def matched_figures(windows, linux, output):
    """Actual matched 2D and 3D surfaces; NaNs retain visible missing gaps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(output); out.mkdir(exist_ok=False)
    for condition in dict.fromkeys(r["condition"] for r in windows["records"]):
        figure = plt.figure(figsize=(14, 10)); figure3 = plt.figure(figsize=(14, 10))
        i = 0
        for label, export in (("Windows", windows), ("Linux", linux)):
            for margin in ("reference", "candidate"):
                i += 1
                row = next(r for r in export["records"] if r["condition"] == condition and r["margin"] == margin)
                if not row.get("result"):
                    raise ValueError("Figures require actual accepted margins")
                f = _npz(row["files"]["full_field.npz"]["path"]); e = _npz(row["files"]["all_extraction_evidence.npz"]["path"])
                x, y = np.meshgrid(f["x"], f["y"], indexing="ij"); mid = len(f["y"])//2
                axis = figure.add_subplot(2, 2, i); axis3 = figure3.add_subplot(2, 2, i, projection="3d")
                for h, color in (("lower", "tab:blue"), ("upper", "tab:orange")):
                    axis.plot(f["x"], f["true_"+h][:, mid], color="black", linewidth=1)
                    axis.plot(f["x"], e["selected_"+h][:, mid], color=color, label=h)
                    axis3.plot_wireframe(x, y, f["true_"+h], color="black", linewidth=.3, rstride=5, cstride=5)
                    axis3.plot_surface(x, y, e["selected_"+h], color=color, alpha=.65)
                axis.set(xlabel="X", ylabel="Z", ylim=(0, 1000), title=f"{label} {margin}; Y={f['y'][mid]:g}")
                axis.legend(); axis3.set(xlabel="X", ylabel="Y", zlabel="Z", zlim=(0, 1000), title=f"{label} {margin}")
        for fig, suffix in ((figure, "2d"), (figure3, "3d")):
            fig.suptitle(condition+"; analytical truth in black; missing depths are gaps"); fig.tight_layout()
            fig.savefig(out/f"{condition}_{suffix}.png", dpi=140); plt.close(fig)


def relocate_export(export, old_root, new_root):
    """Rebind retrieved paths in a new manifest after validating every byte."""
    from pathlib import PurePosixPath, PureWindowsPath
    check_seal(export)
    old = PureWindowsPath(old_root) if ":" in old_root else PurePosixPath(old_root)
    destination = Path(new_root).resolve()
    result = deepcopy(export)
    def target(value):
        original = PureWindowsPath(value) if ":" in value else PurePosixPath(value)
        relative = original.relative_to(old)
        if ".." in relative.parts:
            raise ValueError("Unsafe retrieved evidence path")
        path = (destination/Path(*relative.parts)).resolve()
        if not path.is_relative_to(destination):
            raise ValueError("Retrieved evidence escapes reviewed root")
        return path
    for row in result["records"]:
        if not row.get("result"):
            continue
        for evidence in [*row["files"].values(), row["accepted_marker"]]:
            path = target(evidence["path"])
            if digest(path) != evidence["sha256"]:
                raise ValueError("Retrieved evidence hash changed: "+str(path))
            evidence["path"] = str(path)
        row["stage"] = str(target(row["stage"]))
        marker = read_json(row["accepted_marker"]["path"]); check_seal(marker)
        stage = Path(row["stage"])
        if marker["files_sha256"] != {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}:
            raise ValueError("Retrieved accepted bundle is incomplete/corrupt")
    result["relocated_from"] = {"export_identity_sha256": export["identity_sha256"], "old_root": str(old), "new_root": str(destination), "all_evidence_hashes_verified": True}
    return sealed(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); commands = parser.add_subparsers(dest="command", required=True)
    w = commands.add_parser("windows-inputs"); w.add_argument("--task10a", required=True); w.add_argument("--output", required=True)
    x = commands.add_parser("export"); x.add_argument("--declaration", required=True); x.add_argument("--output", required=True)
    r = commands.add_parser("relocate"); r.add_argument("--input", required=True); r.add_argument("--old-root", required=True); r.add_argument("--new-root", required=True); r.add_argument("--output", required=True)
    for name in ("compare", "figures"):
        c = commands.add_parser(name); c.add_argument("--windows", required=True); c.add_argument("--linux", required=True); c.add_argument("--output", required=True)
        if name == "compare": c.add_argument("--protocol", required=True)
    args = parser.parse_args(argv)
    if args.command == "windows-inputs": publish(args.output, windows_export(args.task10a))
    elif args.command == "export": publish(args.output, export_declared(read_json(args.declaration)))
    elif args.command == "relocate": publish(args.output, relocate_export(read_json(args.input), args.old_root, args.new_root))
    elif args.command == "compare": publish(args.output, compare_exports(read_json(args.windows), read_json(args.linux), read_json(args.protocol)))
    else: matched_figures(read_json(args.windows), read_json(args.linux), args.output)


if __name__ == "__main__":
    main()
