"""Opt-in November 2026 scientific revision; v1 files and APIs are immutable.

Only SALib's existing Morris generator/validator is reused. No estimator is
implemented here. Frozen rows retain latent, input, physical and realized data.
"""

from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import numpy as np

from thesis_AHS import morris_campaign as v1
from thesis_AHS.realizations_v2 import sample_realized, mean_spacing, observation_identity, realization
from thesis_AHS.storage import PROJECT_ROOT, atomic_write, csv_bytes, json_bytes, read_json, sha256, utc_now


FORMAT = "expanded_morris_campaign_v2"
PURPOSE = "expanded_morris_design_v2"
REVISION = "supervisor_review_november_2026_v2"
FINAL_REVISION = "supervisor_review_november_2026_v2_stability_final"
DEFAULT_CONFIG = PROJECT_ROOT/"configs/morris_expanded_schema_v2_v2.json"
FINAL_CONFIG = PROJECT_ROOT/"configs/morris_expanded_schema_v2_v2_final.json"
ABSOLUTE = ["quality_mean_percent","lithology_match_percent","mean_rmse","mean_mae"]
RELATIVE = ["relative_rmse","relative_mae","log_relative_rmse","log_relative_mae"]
EVALUATION = {"interface_tolerance":10.,"extraction_mode":"linear_crossing_v2","no_crossing_policy":"fail",
              "primary_absolute_response":"quality_mean_percent","primary_interpolation_responses":["log_relative_rmse","log_relative_mae"],
              "absolute_responses":ABSOLUTE,"interpolation_responses":RELATIVE,"reference_error_floor":1e-12,
              "relative_error_policy":"log((candidate+epsilon)/(reference+epsilon)) only when either error <= epsilon; raw ratios null when reference <= epsilon"}
REASONS = ["sub-cell interface evaluation","randomized coverage-window realization","randomized fold phase",
           "spacing-relative Kriging range","paired reference/relative responses","supervisor review dated November 2026"]
SOURCES = ("thesis_AHS/interface_extraction.py","thesis_AHS/realizations_v2.py","thesis_AHS/morris_campaign_v2.py",
           "thesis_AHS/paired_reference.py","thesis_AHS/execution/prepare_morris_campaign_v2.py",
           "thesis_AHS/execution/run_campaign_case_v2.py","configs/morris_expanded_schema_v2_v2.json",
           "configs/morris_expanded_schema_v2_v2_final.json","validation/finalize_morris_v2.py")


def revision_fields(config):
    """The precursor remains readable; only the approved final revision changes bounds."""
    extra={"scientific_revision","range_calibration","realization_policy","supersession"}
    revision=config.get("scientific_revision")
    if revision == FINAL_REVISION:
        extra.add("stability_review")
        review=config.get("stability_review",{})
        if (review.get("approved") is not True or review.get("previous_bounds") != [0.,.20]
                or review.get("approved_bounds") != [.005,.20]
                or review.get("parameter") != "nugget_fraction"
                or review.get("methods") != ["ordinary_kriging","universal_kriging"]
                or not review.get("rationale") or not review.get("not_an_accuracy_optimum") is True):
            raise ValueError("Explicit approved common OK/UK stability revision required.")
        for key in ("precursor_manifest_sha256","pilot_plan_sha256","pilot_decision_sha256"):
            digest=review.get(key,"")
            if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Anchored precursor and targeted-pilot hashes required.")
    elif revision != REVISION:
        raise ValueError("Unknown v2 scientific revision.")
    return extra


def problem_for(factors):
    translated=deepcopy(factors)
    for f in translated:
        if f["name"] == "range_spacing_ratio": f["name"] = "range"
    result=v1.problem_for(translated)
    result["names"]=[f["name"] for f in factors]
    if len(set(result["names"])) != result["num_vars"]: raise ValueError("Duplicate scalar factors.")
    return result


def _legacy_evaluation():
    return read_json(v1.DEFAULT_CONFIG)["evaluation"]


def bridge(config):
    """Validation bridge to existing Phase A/B/C, not a scientific substitute.
    A placeholder absolute-range interval is used ONLY for old schema checking;
    every actual range is resolved from realized XYZ spacing in resolve_state.
    """
    c={k:deepcopy(config[k]) for k in v1.MODEL_KEYS}
    c["purpose"]=v1.PURPOSE; c["evaluation"]=_legacy_evaluation()
    for f in c["factors"]:
        if f["name"] == "range_spacing_ratio":f.update(name="range",bounds=[300.,1200.])
    return v1.validate_experiment(c)


def validate_calibration(calibration):
    median=calibration["median_spacing"]
    if not math.isfinite(median) or median <= 0: raise ValueError("Positive finite calibration spacing required.")
    if (calibration["ratio_bounds"] != [300./median,1200./median]
            or calibration["reference_range_ratio"] != 1000./median
            or calibration["row_count"] != 6840 or calibration["models_evaluated"] != 0):
        raise ValueError("Exact measured-median range transformation required; no rounding/clipping.")
    if calibration.get("range_scientific_review") != "accepted_without_clipping_v2":
        raise ValueError("Induced physical ranges must be reviewed before freeze.")


def validate_experiment(config):
    extra=revision_fields(config)
    if set(config) != v1.MODEL_KEYS|extra or config["purpose"] != PURPOSE:
        raise ValueError("Explicit v2 scientific experiment envelope required.")
    if config["evaluation"] != EVALUATION or config["realization_policy"] != "replicate_coverage_and_phase_v2":
        raise ValueError("V2 production requires sub-cell extraction, strict crossings and paired responses.")
    if config["supersession"] != REASONS: raise ValueError("V2 supersession reasons must be explicit.")
    validate_calibration(config["range_calibration"])
    if type(config["sampling"]["candidate_count"]) is not int or config["sampling"]["candidate_count"] != 64:
        raise ValueError("K=64 globally; no condition override.")
    old=bridge(config);names=problem_for(config["factors"])["names"]
    expected=["range_spacing_ratio" if n=="range" else n for n in v1.names_for_method(old["interpolation"]["method"])]
    if names != expected: raise ValueError("V2 factor order/applicability differs.")
    if "range_spacing_ratio" in names:
        if next(f["bounds"] for f in config["factors"] if f["name"]=="range_spacing_ratio") != config["range_calibration"]["ratio_bounds"]:
            raise ValueError("Range-ratio bounds differ from exact calibration.")
        approved=[.005,.20] if config["scientific_revision"]==FINAL_REVISION else [0.,.20]
        if next(f["bounds"] for f in config["factors"] if f["name"]=="nugget_fraction") != approved:
            raise ValueError("Nugget bounds differ from the declared scientific revision.")
    return deepcopy(config)


def experiments(raw):
    extra=revision_fields(raw)
    if set(raw) != v1.CAMPAIGN_KEYS|extra or raw["format"] != FORMAT: raise ValueError("Not a v2 campaign.")
    old={k:deepcopy(raw[k]) for k in v1.CAMPAIGN_KEYS}
    old["format"]=v1.FORMAT;old["evaluation"]=_legacy_evaluation()
    old["method_factors"]["kriging"][0]={"name":"range","bounds":[300.,1200.]}
    _,configs=v1.experiments(old)
    for c in configs:
        c.update(purpose=PURPOSE,evaluation=deepcopy(raw["evaluation"]),**{k:deepcopy(raw[k]) for k in extra})
        if c["interpolation"]["method"] != "rbf":
            c["factors"][11]={"name":"range_spacing_ratio","bounds":list(raw["range_calibration"]["ratio_bounds"])}
    # Reject unknown input factors/overrides rather than hiding them in bridge.
    expected_common=read_json(v1.DEFAULT_CONFIG)["common_factors"]
    expected_methods=read_json(v1.DEFAULT_CONFIG)["method_factors"]
    expected_methods["kriging"][0]={"name":"range_spacing_ratio","bounds":list(raw["range_calibration"]["ratio_bounds"])}
    if raw["scientific_revision"]==FINAL_REVISION:
        expected_methods["kriging"][1]["bounds"]=[.005,.20]
    if raw["common_factors"] != expected_common or raw["method_factors"] != expected_methods:
        raise ValueError("Only the approved revision's range/nugget changes may alter factor bounds/order.")
    return deepcopy(raw),[validate_experiment(c) for c in configs]


def geometry_certificate(plan):
    proof=v1.geometry_domain_proof(plan["geometry"],plan["common_factors"])
    proof.update(phase_fraction_domain=[0.,1.],phase_upper_endpoint_excluded=True,
                 maximum_phase_magnitude_bound=proof["maximum_phase_magnitude_bound"]+2*math.pi,
                 all_phase_valid=True,phase_reason="|sin(q+phase)|<=1 for every phase; derivatives retain the same slope bound; the regional plane is unchanged")
    from thesis_AHS.ground_truth.configurable_fold import MAX_PHASE_MAGNITUDE
    if proof["maximum_phase_magnitude_bound"] > MAX_PHASE_MAGNITUDE:raise ValueError("Phase safety guard exceeded.")
    return proof


def resolve_state(config,values,*,unit_cache=None):
    old=bridge(config);problem=problem_for(config["factors"])
    if set(values) != set(problem["names"]):raise ValueError("Exact v2 scalar design values required.")
    for name,value,bounds in zip(problem["names"],[values[n] for n in problem["names"]],problem["bounds"]):
        if type(value) not in (int,float) or not math.isfinite(value) or not bounds[0]-2e-12 <= value <= bounds[1]+2e-12:
            raise ValueError(f"Invalid/out-of-bounds v2 design coordinate: {name}")
    translated={"range" if k=="range_spacing_ratio" else k:v for k,v in values.items()}
    if "range" in translated: translated["range"]=translated["range"]*config["range_calibration"]["median_spacing"]
    case,old_resolved=v1.resolved_case(old,translated)
    geometry,design,obs=sample_realized(case,unit_cache=unit_cache)
    spacing=mean_spacing(design,obs)
    method=case["interpolation"]["method"]
    if method != "rbf":case["fixed"]["range"]=values["range_spacing_ratio"]*spacing["realized_mean_data_spacing"]
    from thesis_AHS.interpolation_v2 import resolve_definition
    candidate=resolve_definition(case["interpolation"],case["fixed"])
    reference_fixed=deepcopy(case["fixed"])
    if method == "rbf":reference_fixed.update(log10_smoothing=3.,a_z=1.)
    else:
        reference_fixed.update(range=config["range_calibration"]["reference_range_ratio"]*spacing["realized_mean_data_spacing"],
            sill=1.,nugget=.05,anisotropy_scaling_y=1.,anisotropy_scaling_z=1.,
            anisotropy_angle_x=0.,anisotropy_angle_y=0.,anisotropy_angle_z=0.)
    reference=resolve_definition(case["interpolation"],reference_fixed)
    # Only shared data/geometry controls enter this identity. No candidate
    # interpolation inputs or experiment ID are allowed to poison reference reuse.
    data={"method":method,"condition":case["interpolation"]["conditions"],"replication":case["replication"],
          "realization":design.resolved["realization"],"sampling":design.resolved["resolved_sampling"],
          "sampling_definition":case["sampling"],"geometry_definition":case["geometry"],
          "shared_inputs":{k:case["fixed"][k] for k in v1.COMMON},"observations_sha256":observation_identity(obs)}
    reference_identity={"scientific_revision":REVISION,"data":data,"reference_interpolation":reference,
                        "grid":config["grid"],"evaluation":config["evaluation"]}
    key=v1.content_hash(reference_identity)
    metadata={"design_values":dict(values),"input_values":{**old_resolved["input_values"],**({"range_spacing_ratio":values["range_spacing_ratio"]} if method!="rbf" else {})},
              "physical_values":dict(candidate["physical_values"]),"resolved_geometry":design.resolved["geometry"],
              "resolved_sampling":design.resolved["resolved_sampling"],"realization":design.resolved["realization"],
              "spacing":spacing,"counts":obs.counts,"data_identity":data,"reference_key":key,
              "reference_interpolation":reference,"candidate_count":64}
    if method != "rbf":
        metadata["input_values"].pop("range",None)
        metadata["physical_values"].update(range_spacing_ratio=values["range_spacing_ratio"],
            realized_mean_data_spacing=spacing["realized_mean_data_spacing"])
    return {"config":config,"case":case,"geometry":geometry,"design":design,"observations":obs,
            "candidate":candidate,"reference":reference,"metadata":metadata,"reference_identity":reference_identity}


def factor_table(config):
    rows=v1.factor_table(bridge(config))
    if config["interpolation"]["method"] != "rbf":
        rows[11].update(factor="range_spacing_ratio",transformation="ratio_times_realized_xyz_mean_nn_spacing",
            design_lower=config["range_calibration"]["ratio_bounds"][0],design_upper=config["range_calibration"]["ratio_bounds"][1],
            units="dimensionless",physical_lower=None,physical_upper=None,
            physical_range_note="Data-state dependent. See range_calibration in campaign manifest; no clipping.")
    return rows


def provenance():
    return {"parent_scientific_provenance":v1.provenance(),"scientific_revision":REVISION,
            "v2_source_sha256":{p:sha256((PROJECT_ROOT/p).read_bytes()) for p in SOURCES}}


def validate_parent_archive(parent,calibration):
    """Verify read-only archived coordinates, never authorize old execution.

    Historical native Git/OS/package provenance is retained, not impersonated.
    The approved calibration anchors the exact old manifest SHA. All identities
    and file hashes are checked, while current execution uses provenance() above.
    No verify_native=False bypass or historical manifest rewrite is introduced.
    """
    parent=Path(parent);raw=(parent/"campaign_manifest.json").read_bytes()
    if sha256(raw)!=calibration["source_manifest_sha256"]:raise ValueError("Calibration parent manifest differs.")
    manifest=read_json(parent/"campaign_manifest.json")
    if (manifest["format"]!=v1.FORMAT or manifest["identity_sha256"]!=v1.content_hash({k:v for k,v in manifest.items() if k!="identity_sha256"})
            or manifest["provenance"]["validated_scientific_revision"]!=v1.VALIDATED_REVISION):
        raise ValueError("Archived parent identity/scientific provenance differs.")
    for name,digest in manifest["files"].items():
        if sha256((parent/name).read_bytes())!=digest:raise ValueError("Archived parent file changed: "+name)
    for entry in manifest["experiments"]:
        if entry["directory"]!="experiments/"+entry["experiment_id"]:raise ValueError("Unexpected archived child path.")
        path=parent/entry["directory"];child=read_json(path/"manifest.json")
        if (sha256((path/"manifest.json").read_bytes())!=entry["manifest_sha256"]
                or child["identity_sha256"]!=v1.content_hash({k:v for k,v in child.items() if k!="identity_sha256"})
                or child["provenance"]!=manifest["provenance"]):raise ValueError("Archived child identity/provenance differs.")
        for name,digest in child["files"].items():
            if sha256((path/name).read_bytes())!=digest:raise ValueError("Archived child file changed: "+name)
        if entry["method"]!="rbf" and child["files"]["design.csv"]!=calibration["source_design_hashes"][entry["directory"]+"/design.csv"]:
            raise ValueError("Archived calibration design differs.")
    if len(manifest["experiments"])!=24 or manifest["total_runs"]!=8520:raise ValueError("Archived campaign size differs.")
    return manifest


def _workload(configs,reference_counts):
    report=v1.workload_report([bridge(c) for c in configs])
    for method,row in report["methods"].items():
        row["candidate_evaluations"]=row["evaluations"];row["unique_reference_evaluations"]=reference_counts.get(method,0)
        row["combined_evaluations"]=row["evaluations"]+row["unique_reference_evaluations"]
        row["combined_worker_core_hours"]=row["combined_evaluations"]*row["observed_mean_seconds"]/3600
        row["combined_allocated_single_core_hours"]=row["combined_evaluations"]*row["observed_slurm_elapsed_mean_seconds"]/3600
        row["candidate_worker_core_hours"]=row["worker_core_hours"]
        row["candidate_allocated_single_core_hours"]=row["allocated_single_core_hours"]
        row.update(evaluations=row["combined_evaluations"],projected_core_hours=row["combined_worker_core_hours"],
                   worker_core_hours=row["combined_worker_core_hours"],allocated_single_core_hours=row["combined_allocated_single_core_hours"])
    report.update(candidate_evaluations=report["total_evaluations"],unique_reference_evaluations=sum(reference_counts.values()))
    report["combined_evaluations"]=report["candidate_evaluations"]+report["unique_reference_evaluations"]
    report["combined_worker_core_hours"]=sum(m["combined_worker_core_hours"] for m in report["methods"].values())
    report["combined_allocated_single_core_hours"]=sum(m["combined_allocated_single_core_hours"] for m in report["methods"].values())
    report["combined_allocation_with_contingency_core_hours"]=1.25*report["combined_allocated_single_core_hours"]
    report["candidate_worker_core_hours"]=report["worker_core_hours"]
    report["candidate_allocated_single_core_hours"]=report["allocated_single_core_hours"]
    report.update(total_evaluations=report["combined_evaluations"],projected_core_hours=report["combined_worker_core_hours"],
                  worker_core_hours=report["combined_worker_core_hours"],allocated_single_core_hours=report["combined_allocated_single_core_hours"],
                  allocation_with_contingency_core_hours=report["combined_allocation_with_contingency_core_hours"])
    report["projection_caveat"]="Pilot means extrapolated; paired-reference cache contention, new metrics/realizations and retries may alter overhead. Queue waiting excluded. No candidate/reference coalescing assumed."
    return report


def prepare(config_path,parent,directory,*,progress=print):
    plan,configs=experiments(read_json(config_path)); parent=Path(parent);directory=Path(directory)
    validate_parent_archive(parent,plan["range_calibration"])
    native=provenance();directory.mkdir(parents=True,exist_ok=False)
    atomic_write(directory/"campaign_configuration.json",json_bytes(plan))
    atomic_write(directory/"geometry_domain_proof.json",json_bytes(geometry_certificate(plan)))
    records=[];designs={};units={};states={};references={};reference_counts={}
    for config in configs:
        problem=problem_for(config["factors"]);signature=v1.content_hash([problem,config["sensitivity"]])
        if signature not in designs:designs[signature]=v1.generate_morris(problem,config["sensitivity"])
        x=designs[signature];rows=[];resolved=[];ref_keys=[]
        for i,point in enumerate(x,1):
            values=dict(zip(problem["names"],map(float,point)))
            # Reuse computation for unchanged data state, not the candidate
            # interpolation settings. resolve_state must resolve each candidate.
            state=resolve_state(config,values,unit_cache=units);meta=state["metadata"]
            key=meta["reference_key"];references[key]=state["reference_identity"]
            rows.append({"run":i,"trajectory":(i-1)//(problem["num_vars"]+1)+1,"step":(i-1)%(problem["num_vars"]+1),**values})
            resolved.append({"run":i,"resolved":json.dumps(meta,separators=(",",":"),allow_nan=False)})
            ref_keys.append(key)
            states[meta["data_identity"]["observations_sha256"]]=True
            if config["interpolation"]["method"] == "rbf":
                from core.structural_modeling_components.interpolator_functions.radial_basis_function import _metric_coordinates,_validate_polynomial_support
                xyz=np.column_stack((state["observations"].xy,state["observations"].z_observed))
                _validate_polynomial_support(_metric_coordinates(xyz,state["candidate"]["physical_values"]["a_z"]),
                    config["interpolation"]["conditions"]["degree"],"thin_plate_spline",None)
        path=directory/"experiments"/config["experiment_id"]
        files={"configuration.json":json_bytes(config),"design.csv":csv_bytes(rows),
               "resolved_parameters.csv":csv_bytes(resolved),"factor_table.json":json_bytes(factor_table(config))}
        for name,data in files.items():atomic_write(path/name,data)
        child={"format":FORMAT,"experiment_id":config["experiment_id"],"run_ids":list(range(1,len(x)+1)),
               "problem":problem,"candidate_count":64,"reference_keys":ref_keys,"realization":realization(config["replication"]),
               "files":{n:sha256(d) for n,d in files.items()},"provenance":native,"production_authorized":False}
        child["identity_sha256"]=v1.content_hash(child)
        atomic_write(path/"manifest.json",json_bytes(child))
        records.append({"experiment_id":config["experiment_id"],"directory":"experiments/"+config["experiment_id"],
            "method":config["interpolation"]["method"],"condition":config["interpolation"]["conditions"],
            "replicate_id":config["replication"]["replicate_id"],"runs":len(x),"manifest_sha256":sha256((path/"manifest.json").read_bytes()),
            "design_sha256":sha256(files["design.csv"])})
        progress(f"Frozen {config['experiment_id']}: {len(x)} candidate rows; model fits=0")
    for identity in references.values():
        method=identity["data"]["method"];reference_counts[method]=reference_counts.get(method,0)+1
    atomic_write(directory/"reference_catalog.json",json_bytes(references))
    workload=_workload(configs,reference_counts)
    atomic_write(directory/"workload_report.json",json_bytes(workload))
    manifest={"format":FORMAT,"campaign_id":plan["campaign_id"],"scientific_revision":plan["scientific_revision"],"created_at":utc_now(),
              "supersession":REASONS,"range_calibration":plan["range_calibration"],"geometry_domain_proof":geometry_certificate(plan),
              "candidate_count":64,"parent_campaign_manifest_sha256":plan["range_calibration"]["source_manifest_sha256"],
              "provenance":native,"experiments":records,"candidate_evaluations":workload["candidate_evaluations"],
              "unique_reference_evaluations":len(references),"combined_evaluations":workload["combined_evaluations"],
              "files":{p.name:sha256(p.read_bytes()) for p in directory.iterdir() if p.is_file()},
              "model_evaluations_executed":0,"sbatch_calls":0,"production_authorized":False}
    if plan["scientific_revision"]==FINAL_REVISION:
        manifest.update(stability_review=deepcopy(plan["stability_review"]),scientific_ready_for_production=False)
    manifest["identity_sha256"]=v1.content_hash(manifest)
    atomic_write(directory/"campaign_manifest.json",json_bytes(manifest))
    return directory


def dry_run(directory,*,verify_realizations=True):
    directory=Path(directory);manifest=read_json(directory/"campaign_manifest.json")
    if manifest["format"] != FORMAT or v1.content_hash({k:v for k,v in manifest.items() if k!="identity_sha256"}) != manifest["identity_sha256"]:
        raise ValueError("V2 identity differs.")
    if manifest["provenance"] != provenance():raise ValueError("V2 source/environment changed; prepare anew, no override.")
    for name,digest in manifest["files"].items():
        if sha256((directory/name).read_bytes()) != digest:raise ValueError("Frozen campaign file changed: "+name)
    plan,configs=experiments(read_json(directory/"campaign_configuration.json"));expected_refs={};units={};matched={};total=0
    reference_catalog=read_json(directory/"reference_catalog.json")
    for entry,config in zip(manifest["experiments"],configs,strict=True):
        path=directory/entry["directory"];child=read_json(path/"manifest.json")
        if sha256((path/"manifest.json").read_bytes()) != entry["manifest_sha256"] or child["identity_sha256"] != v1.content_hash({k:v for k,v in child.items() if k!="identity_sha256"}):raise ValueError("Child identity changed.")
        if child["provenance"] != manifest["provenance"] or child["candidate_count"] != 64:raise ValueError("Child provenance/K differs.")
        for name,digest in child["files"].items():
            if sha256((path/name).read_bytes()) != digest:raise ValueError("Frozen child changed.")
        if read_json(path/"configuration.json") != config:raise ValueError("Condition/configuration changed.")
        with (path/"design.csv").open(newline="") as f:rows=list(csv.DictReader(f))
        with (path/"resolved_parameters.csv").open(newline="") as f:resolved=list(csv.DictReader(f))
        problem=problem_for(config["factors"])
        if child["problem"] != problem or list(rows[0])[3:] != problem["names"]:raise ValueError("Factor order changed.")
        x=np.array([[float(r[n]) for n in problem["names"]] for r in rows]);v1.validate_design(x,problem,config["sensitivity"])
        if [int(r["run"]) for r in rows] != child["run_ids"] or len(resolved)!=len(rows):raise ValueError("Missing/reordered rows.")
        design_key=v1.content_hash([problem,config["sensitivity"]]);digest=sha256((path/"design.csv").read_bytes())
        if design_key in matched and matched[design_key]!=digest:raise ValueError("Matched replicate designs differ.")
        matched[design_key]=digest
        for i,row in enumerate(rows):
            meta=json.loads(resolved[i]["resolved"]);key=meta["reference_key"]
            if int(resolved[i]["run"])!=i+1 or child["reference_keys"][i]!=key:raise ValueError("Resolved row order/reference differs.")
            if verify_realizations:
                state=resolve_state(config,{n:float(row[n]) for n in problem["names"]},unit_cache=units)
                if state["metadata"]!=meta or reference_catalog[key]!=state["reference_identity"]:raise ValueError("Realized physical inputs/data/reference differ.")
            expected_refs[key]=config["interpolation"]["method"]
        total+=len(rows)
    expected_count=sum(c["sensitivity"]["optimal_trajectories"]*(len(c["factors"])+1) for c in configs)
    if set(expected_refs)!=set(reference_catalog) or total!=expected_count or total!=manifest["candidate_evaluations"] or len(expected_refs)!=manifest["unique_reference_evaluations"]:
        raise ValueError("Candidate/reference catalog count mismatch.")
    result_jsons=list(directory.rglob("run_*.json"))
    if result_jsons or manifest["production_authorized"] is not False or manifest["model_evaluations_executed"] or manifest["sbatch_calls"]:
        raise ValueError("Design-only directory has execution/authorization artifacts.")
    return {"valid":True,"experiments":len(configs),"candidate_evaluations":total,"unique_reference_evaluations":len(expected_refs),
            "combined_evaluations":total+len(expected_refs),"matched_coordinate_designs":len(matched),
            "factor_tables":{e["experiment_id"]:factor_table(c) for e,c in zip(manifest["experiments"],configs)},
            "conditions":plan["conditions"],"geometry_certificate":geometry_certificate(plan),
            "workload":read_json(directory/"workload_report.json"),"production_result_jsons":0,"sbatch_calls":0,"production_authorized":False,
            "scientific_ready_for_production":manifest.get("scientific_ready_for_production",False)}


def analyze_response_table(config,design,rows):
    """Feed each response through the UNCHANGED shared SALib analysis call.
    A temporary response-column adapter avoids modifying historical registries.
    Undefined raw ratios cause refusal, never row removal or imputation.
    """
    from types import SimpleNamespace
    import pandas as pd
    from thesis_AHS.sensitivity import analyze_morris
    config=validate_experiment(config);problem=problem_for(config["factors"])
    x=np.asarray(design,dtype=float);v1.validate_design(x,problem,config["sensitivity"])
    if len(rows)!=len(x) or [r.get("run") for r in rows]!=list(range(1,len(x)+1)) or any(r.get("status")!="success" for r in rows):
        raise ValueError("Complete successful design-ordered rows required; no dropping or imputation.")
    rankings=[]
    for response in ABSOLUTE+RELATIVE:
        y=np.array([r[response] if r[response] is not None else float("nan") for r in rows],dtype=float)
        if not np.isfinite(y).all():raise ValueError(f"Undefined/nonfinite response {response}; inspect paired zero-reference diagnostics.")
        # The numerical estimator is independent of the column's display label.
        temporary={"sensitivity":config["sensitivity"],"evaluation":{"responses":["mean_rmse"]}}
        inputs=SimpleNamespace(experiment=SimpleNamespace(configuration=temporary),problem=problem,
            design=pd.DataFrame(x,columns=problem["names"]),runs=pd.DataFrame({"mean_rmse":y}))
        result=analyze_morris(inputs).rankings.copy();result["response"]=response
        result["response_label"]=response
        result["response_direction"]="maximize" if response in ABSOLUTE[:2] else "minimize"
        result["response_family"]="interpolation_focused" if response in RELATIVE else "absolute"
        rankings.append(result)
    return pd.concat(rankings,ignore_index=True)
