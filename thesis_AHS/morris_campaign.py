"""Freeze and audit expanded schema-v2 Morris inputs. No model execution API.

SALib generates the trajectories. Existing Phase A/B/C code resolves and checks
their observations; the Phase D evidence layer remains the selection endpoint.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess

from thesis_AHS.morris_campaign_parameters import (
    COMMON, LOCATION_MAPPING, PARAMETERS, factor_table, location_level,
    names_for_method, problem_for, resolve_inputs,
)
from thesis_AHS.storage import PROJECT_ROOT, atomic_write, csv_bytes, json_bytes, read_json, sha256, scientific_provenance, utc_now


FORMAT="expanded_morris_campaign_v1"
PURPOSE="expanded_morris_design"
# 0-2: Morris campaign; 101-124: tuning cases; 201-248: held-out cases.
DECLARED_REPLICATES=frozenset((0,1,2,*range(101,125),*range(201,249)))
DEFAULT_CONFIG=PROJECT_ROOT/"configs/morris_expanded_schema_v2_v1.json"
DEFAULT_CALIBRATION=PROJECT_ROOT/"configs/validation/claix_schema_v2_pilot_calibration.json"
VALIDATED_REVISION="82af1b7f898b2409eb8ee53eebdaf80e8f404804"
ENVIRONMENT={**{k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")},
             "MPLBACKEND":"Agg","PYVISTA_OFF_SCREEN":"true"}
MODEL_KEYS={"schema_version","purpose","experiment_id","conditions","sampling","geometry","factors","fixed",
            "replication","interpolation","integer_mapping","sensitivity","grid","evaluation","execution"}
CAMPAIGN_KEYS={"format","campaign_id","validated_scientific_revision","pilot_acceptance","sampling","geometry",
               "common_factors","method_factors","conditions","integer_mapping","replication","sensitivity","grid",
               "evaluation","resources","environment","execution_authorized"}


def content_hash(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode())


def validate_sensitivity(settings):
    from thesis_AHS.configuration import _validate_sensitivity
    if not isinstance(settings,dict) or settings.get("method") != "morris" or settings.get("local_optimization") is not True:
        raise ValueError("Expanded screening requires SALib Morris with local_optimization=true.")
    copy=deepcopy(settings); copy.pop("local_optimization")
    selected=copy.get("optimal_trajectories")
    if type(selected) is not int or not 2 <= selected < copy.get("trajectories",0):
        raise ValueError("Require 2 <= optimal_trajectories < candidate trajectories.")
    copy["optimal_trajectories"]=None
    _validate_sensitivity(copy)  # Preserve the legacy validator's historical contract.
    if settings["levels"] != 6: raise ValueError("The approved ordinal mapping requires six Morris levels.")


def geometry_domain_proof(definition,factors,fixed=None):
    """Sufficient analytic enclosure for ALL parameters and ALL XY, not corners."""
    from thesis_AHS.geometry import validate_geometry_factor_space
    from thesis_AHS.ground_truth.configurable_fold import MAX_PHASE_MAGNITUDE
    validate_geometry_factor_space(definition,factors,fixed or {})
    bounds={f["name"]:f["bounds"] for f in factors}
    base=definition["settings"]["base_elevation"]; ox,oy=definition["settings"]["origin"]
    xmin,xmax,ymin,ymax,zmin,zmax=definition["domain"]
    dx=(xmin-ox,xmax-ox); dy=(ymin-oy,ymax-oy)
    amp=bounds["wavelength"][1]*bounds["fold_steepness"][1]/(2*math.pi)
    plane_x=[x*t for x in dx for t in bounds["tilt_x"]]
    plane_y=[y*t for y in dy for t in bounds["tilt_y"]]
    low=base-amp+min(plane_x)+min(plane_y)
    high=base+amp+max(plane_x)+max(plane_y)+bounds["stack_thickness"][1]
    slope=bounds["fold_steepness"][1]+math.hypot(max(map(abs,bounds["tilt_x"])),max(map(abs,bounds["tilt_y"])))
    phase=2*math.pi*math.hypot(max(map(abs,dx)),max(map(abs,dy)))/bounds["wavelength"][0]
    passed=(zmin <= low <= high <= zmax and bounds["stack_thickness"][0] > 0 and phase <= MAX_PHASE_MAGNITUDE)
    result=dict(passed=passed,method="analytic sufficient envelope over the complete joint parameter box and XY rectangle",
        fixed_settings=definition["settings"],domain=definition["domain"],maximum_amplitude=amp,
        plane_min=min(plane_x)+min(plane_y),plane_max=max(plane_x)+max(plane_y),
        all_interfaces_z_lower_bound=low,all_interfaces_z_upper_bound=high,
        minimum_vertical_separation=bounds["stack_thickness"][0],maximum_total_slope_bound=slope,
        minimum_upward_normal_z_bound=1/math.hypot(1.,slope),maximum_phase_magnitude_bound=phase,
        reasoning="|sin|<=1; A=steepness*wavelength/(2*pi); enclose the regional plane independently; upper=lower+positive thickness. Finite height fields have upward normal z>0.")
    if not passed: raise ValueError(f"Joint geometry domain not certified: {result}; no design may be generated or rows dropped.")
    return result


def _canonical_template(config):
    """A Phase C factor-box validator only; never use this linearized box to sample."""
    from thesis_AHS.configuration_v2 import validate_configuration_v2
    factors=[]
    for f in config["factors"]:
        spec=PARAMETERS[f["name"]]; lo,hi=f["bounds"]
        if spec.transformation == "power2": lo,hi=2.**lo,2.**hi
        if spec.transformation == "fraction_times_fixed_sill": lo,hi=lo*config["fixed"]["sill"],hi*config["fixed"]["sill"]
        factors.append({"name":spec.target,"bounds":[lo,hi]})
    return validate_configuration_v2({k:deepcopy(config[k]) for k in
        ("schema_version","experiment_id","conditions","sampling","geometry","fixed","replication","interpolation")} |
        {"purpose":"interpolation_validation","factors":factors})


def validate_experiment(raw):
    if not isinstance(raw,dict) or set(raw) != MODEL_KEYS or raw.get("purpose") != PURPOSE or type(raw["schema_version"]) is not int or raw["schema_version"] != 2:
        raise ValueError("Invalid expanded Morris design-only configuration.")
    config=deepcopy(raw); method=config["interpolation"]["method"]
    if not isinstance(config["experiment_id"],str) or not config["experiment_id"].replace("_","").isalnum(): raise ValueError("Safe new experiment ID required.")
    problem=problem_for(config["factors"])
    if tuple(problem["names"]) != names_for_method(method): raise ValueError("Expanded factor count/order or method applicability differs.")
    if config["integer_mapping"] != {"n_locations":LOCATION_MAPPING} or config["factors"][0]["bounds"] != [12,49]:
        raise ValueError("Explicit six-state integer mapping with physical endpoints 12 and 49 required.")
    validate_sensitivity(config["sensitivity"])
    if config["grid"] != {"extent":[0,1000,0,1000,0,1000],"resolution":[50,50,50]}:
        raise ValueError("Approved model grid must be retained.")
    if config["geometry"]["domain"] != config["grid"]["extent"]: raise ValueError("Geometry/grid domains differ.")
    if config["evaluation"] != {"interface_tolerance":10.,"primary_response":"interface_match","responses":["interface_match","lithology_match","mean_rmse","mean_mae"]}:
        raise ValueError("Retain the four separate responses and tolerance 10.")
    execution=config["execution"]
    resource={"partition":"c23ms","cpus_per_task":1,"memory_mib":900 if method=="rbf" else 2048}
    if execution != {**resource,"environment":ENVIRONMENT,"production_authorized":False}:
        raise ValueError("Require approved one-CPU normal-partition resources, headless thread limits and no execution authorization.")
    if config["sampling"]["candidate_count"] != 64 or config["replication"]["master_seed"] != 0:
        raise ValueError("candidate_count=64 and master_seed=0 must stay fixed.")
    if type(config["replication"]["replicate_id"]) is not int or config["replication"]["replicate_id"] not in DECLARED_REPLICATES:
        raise ValueError("Only replicate IDs 0-2 (Morris), 101-124 (tuning) and 201-248 (held-out) are declared.")
    if config["fixed"] != ({} if method=="rbf" else {"sill":1.}): raise ValueError("Only Kriging sill=1 is fixed outside the declared conditions.")
    _canonical_template(config)  # Includes minimum observation counts and method-specific constraints.
    geometry_domain_proof(config["geometry"],config["factors"],config["fixed"])
    return config


def experiments(raw):
    if not isinstance(raw,dict) or set(raw) != CAMPAIGN_KEYS or raw["format"] != FORMAT:
        raise ValueError("Unsupported expanded Morris campaign.")
    plan=deepcopy(raw)
    if plan["validated_scientific_revision"] != VALIDATED_REVISION or not isinstance(plan["campaign_id"],str) or not plan["campaign_id"].replace("_","").isalnum():
        raise ValueError("Campaign identity/validated revision invalid.")
    if plan["execution_authorized"] is not False or plan["environment"] != ENVIRONMENT:
        raise ValueError("Preparation only; production authorization must remain false.")
    acceptance=plan["pilot_acceptance"]
    if acceptance.get("successful_cases") != 15 or acceptance.get("technical_ready_for_expanded_morris_design") is not True or acceptance.get("production_authorized") is not False or acceptance.get("kriging_memory_mib") != 2048:
        raise ValueError("Pilot acceptance evidence and 2-GiB Kriging policy required.")
    if plan["replication"] != {"master_seed":0,"replicate_ids":[0,1,2]}: raise ValueError("Declare three matched sampling replicates, not SA dimensions.")
    conditions=plan["conditions"]
    expected={("rbf","thin_plate_spline",d) for d in (1,2)} | {(m,v,None) for m in ("ordinary_kriging","universal_kriging") for v in ("gaussian","spherical","exponential")}
    actual=[]; ids=[]; configs=[]
    for c in conditions:
        if set(c) != {"id","method","conditions","settings"}: raise ValueError("Invalid experimental condition.")
        if not isinstance(c["id"],str) or not c["id"].replace("_","").isalnum(): raise ValueError("Condition ID must be a safe name.")
        ids.append(c["id"]); method=c["method"]
        actual.append((method,c["conditions"].get("kernel",c["conditions"].get("variogram_model")),c["conditions"].get("degree")))
        if method=="universal_kriging" and c["conditions"].get("drift_terms") != ["regional_linear"]: raise ValueError("UK requires explicit regional_linear drift.")
        for rep in plan["replication"]["replicate_ids"]:
            config=dict(schema_version=2,purpose=PURPOSE,experiment_id=f"{plan['campaign_id']}_{c['id']}_rep{rep}",
                conditions={},sampling=plan["sampling"],geometry=plan["geometry"],
                factors=plan["common_factors"]+plan["method_factors"]["rbf" if method=="rbf" else "kriging"],
                fixed={} if method=="rbf" else {"sill":1.},replication={"master_seed":0,"replicate_id":rep},
                interpolation={k:c[k] for k in ("method","conditions","settings")},integer_mapping=plan["integer_mapping"],
                sensitivity=plan["sensitivity"],grid=plan["grid"],evaluation=plan["evaluation"],
                execution={**plan["resources"][method],"environment":plan["environment"],"production_authorized":False})
            configs.append(validate_experiment(config))
    if len(actual) != len(expected) or set(actual) != expected or len(ids) != len(set(ids)):
        raise ValueError("Need exactly two isolated RBF degree conditions and three variograms each for OK and UK.")
    return plan,configs


def resolved_case(config, values):
    from thesis_AHS.configuration_v2 import resolve_sampling_configuration,validate_configuration_v2
    inputs,canonical=resolve_inputs(config,values)
    case={k:deepcopy(config[k]) for k in ("schema_version","experiment_id","conditions","sampling","geometry","replication","interpolation")}
    case.update(purpose="interpolation_validation",factors=[],fixed=canonical)
    case=validate_configuration_v2(case)
    resolved=resolve_sampling_configuration(case)
    physical={**resolved["physical_values"],**resolved["interpolation"]["physical_values"],
              "amplitude":resolved["geometry"]["physical_values"]["amplitude"]}
    return case,dict(design_values=dict(values),input_values=inputs,physical_values=physical,
                     geometry=resolved["geometry"],interpolation=resolved["interpolation"])


def generate_morris(problem,settings):
    import numpy as np
    from SALib.sample import morris
    validate_sensitivity(settings)
    state=np.random.get_state()
    try:
        np.random.seed(settings["design_seed"])
        X=morris.sample(deepcopy(problem),N=settings["trajectories"],num_levels=settings["levels"],
            optimal_trajectories=settings["optimal_trajectories"],local_optimization=settings["local_optimization"],seed=settings["design_seed"])
    finally: np.random.set_state(state)
    validate_design(X,problem,settings)
    return X


def validate_design(X,problem,settings):
    import numpy as np
    X=np.asarray(X,dtype=float); d=problem["num_vars"]; levels=settings["levels"]
    expected=settings["optimal_trajectories"]*(d+1)
    if X.shape != (expected,d) or not np.isfinite(X).all(): raise ValueError("Wrong design shape/nonfinite rows; never drop rows.")
    bounds=np.asarray(problem["bounds"]); u=(X-bounds[:,0])/(bounds[:,1]-bounds[:,0])
    if np.any(u < -2e-12) or np.any(u > 1+2e-12) or not np.allclose(u*(levels-1),np.rint(u*(levels-1)),atol=2e-12,rtol=0):
        raise ValueError("Design outside its declared bounds or Morris lattice.")
    for block in u.reshape(-1,d+1,d):
        changes=np.diff(block,axis=0); moved=np.abs(changes)>2e-12
        if not np.all(moved.sum(axis=1)==1) or not np.all(moved.sum(axis=0)==1) or not np.allclose(np.abs(changes[moved]),levels/(2*(levels-1)),atol=2e-12,rtol=0):
            raise ValueError("Invalid Morris trajectory structure/step; row count alone is insufficient.")
    # Repeated vertices across trajectories are legitimate; report, never deduplicate.
    unique=len(np.unique(np.rint(u*(levels-1)).astype(int),axis=0))
    return {"expected_rows":expected,"actual_rows":len(X),"factors":d,"trajectories":len(X)//(d+1),
            "duplicate_vertices_across_trajectories":len(X)-unique,"rows_removed":0,"structure_valid":True}


def observation_preflight(case,cache):
    import numpy as np
    from thesis_AHS.geometry import sample_configurable_geometry
    key=content_hash({"sampling":case["sampling"],"geometry":case["geometry"],"replication":case["replication"],
                      "common":{k:case["fixed"][k] for k in COMMON}})
    if key not in cache:
        geometry,design,obs=sample_configurable_geometry(case)
        if obs.observed_ordering_violations or not np.all((obs.z_observed >= case["geometry"]["domain"][4]) & (obs.z_observed <= case["geometry"]["domain"][5])):
            raise ValueError("Invalid observed Z/order in a declared row; no filtering or scientific adjustment is allowed.")
        snapshot={"xy":obs.xy.tolist(),"site_ids":obs.site_ids.tolist(),"interface":obs.interface.tolist(),
                  "z_true":obs.z_true.tolist(),"z_error":obs.z_error.tolist(),"z_observed":obs.z_observed.tolist()}
        check={**obs.counts,"observations_sha256":content_hash(snapshot),"sampling_input_sha256":key,
               "observed_z_min":float(obs.z_observed.min()),"observed_z_max":float(obs.z_observed.max()),
               **{k:v for k,v in geometry.domain_diagnostics().items() if k in {"lower_min","lower_max","upper_min","upper_max","minimum_separation","domain_valid"}}}
        cache[key]=(check,np.column_stack((obs.xy,obs.z_observed)))
    check,coords=cache[key]
    if case["interpolation"]["method"] == "rbf":
        from core.structural_modeling_components.interpolator_functions.radial_basis_function import _metric_coordinates,_validate_polynomial_support
        p=case["interpolation"]; _validate_polynomial_support(_metric_coordinates(coords,case["fixed"]["a_z"]),p["conditions"]["degree"],p["conditions"]["kernel"],p["settings"]["neighbors"])
    return dict(check)


def provenance():
    from importlib.metadata import version,PackageNotFoundError
    from validation.claix_schema_v2_pilot import SOURCES
    def git(*args): return subprocess.run(["git","-C",str(PROJECT_ROOT),*args],capture_output=True,check=True).stdout
    # New design/configuration code is expected to change. Every unchanged
    # scientific implementation still has to match the validated revision.
    pinned=[p for p in SOURCES if p != "thesis_AHS/configuration_v2.py"]
    canonical={}
    for p in pinned:
        committed=git("show",f"{VALIDATED_REVISION}:{p}").replace(b"\r\n",b"\n")
        if (PROJECT_ROOT/p).read_bytes().replace(b"\r\n",b"\n") != committed: raise ValueError(f"Validated scientific source changed: {p}")
        canonical[p]=sha256(committed)
    sources=[*SOURCES,"thesis_AHS/storage.py","thesis_AHS/screening_selection.py","thesis_AHS/morris_campaign.py",
             "thesis_AHS/morris_campaign_parameters.py","thesis_AHS/execution/prepare_morris_campaign.py",
             "configs/validation/claix_schema_v2_pilot_calibration.json"]
    packages={}
    for name in ("SALib","numpy","scipy","pandas","matplotlib","pykrige","pyvista","vtk","pydantic"):
        try: packages[name]=version(name)
        except PackageNotFoundError: packages[name]=None
    return {"git_revision":git("rev-parse","HEAD").decode().strip(),"validated_scientific_revision":VALIDATED_REVISION,
            "validated_git_content_sha256":canonical,"source_sha256":{p:sha256((PROJECT_ROOT/p).read_bytes()) for p in sources},
            "source_content_sha256":{p:sha256((PROJECT_ROOT/p).read_bytes().replace(b"\r\n",b"\n")) for p in sources},
            "packages":packages,"legacy_scientific_provenance":scientific_provenance()}


def workload_report(configs,pilot_results=None):
    import csv
    import statistics
    evidence=[]
    calibration=read_json(DEFAULT_CALIBRATION) if pilot_results is None else None
    if calibration:
        if calibration.get("format") != "claix_pilot_runtime_calibration_v1" or calibration.get("queue_wait_included") is not False or calibration.get("cpus_per_case") != 1:
            raise ValueError("Invalid single-core measured pilot calibration.")
        for group in ("worker_mean_seconds","slurm_elapsed_mean_seconds"):
            if set(calibration[group]) != {"rbf","ordinary_kriging","universal_kriging"} or not all(type(t) in (int,float) and math.isfinite(t) and t>0 for t in calibration[group].values()):
                raise ValueError("All three measured positive runtime means are required.")
        if calibration["allocation_contingency_fraction"] != .25: raise ValueError("Approved allocation contingency is 25%.")
    if pilot_results is not None:
        with Path(pilot_results).open(newline="",encoding="utf-8-sig") as stream: evidence=list(csv.DictReader(stream))
        if not evidence or len(evidence) != 15: raise ValueError("Runtime projection requires all 15 successful pilot rows.")
        ids=[int(r["run_id"]) for r in evidence]
        if sorted(ids) != list(range(1,16)): raise ValueError("Pilot runtime evidence has duplicate/missing run IDs.")
        for row in evidence:
            t=float(row["runtime_seconds"])
            if row["status"] != "success" or not math.isfinite(t) or t <= 0: raise ValueError("Use successful positive measured pilot runtimes only.")
    counts={}; rows=[]
    for c in configs:
        method=c["interpolation"]["method"]; d=len(c["factors"]); s=c["sensitivity"]; n=s["optimal_trajectories"]*(d+1)
        counts[method]=counts.get(method,0)+n
        rows.append(dict(experiment_id=c["experiment_id"],method=method,replicate_id=c["replication"]["replicate_id"],
                         factors=d,candidate_trajectories=s["trajectories"],selected_trajectories=s["optimal_trajectories"],
                         candidate_design_rows=s["trajectories"]*(d+1),prepared_evaluations=n,**{k:c["execution"][k] for k in ("cpus_per_task","memory_mib","partition")}))
    methods={}
    for method,n in counts.items():
        times=[float(r["runtime_seconds"]) for r in evidence if r["method"]==method]
        if evidence and len(times) != 5: raise ValueError(f"Need five measured pilot runtimes for {method}.")
        mean=statistics.mean(times) if times else calibration["worker_mean_seconds"][method]
        elapsed=calibration["slurm_elapsed_mean_seconds"][method] if calibration else None
        methods[method]={"evaluations":n,"pilot_cases":len(times) if times else calibration["cases_per_method"],"observed_mean_seconds":mean,
            "observed_median_seconds":statistics.median(times) if times else None,
            "observed_min_seconds":min(times) if times else None,"observed_max_seconds":max(times) if times else None,
            "projected_core_hours":n*mean/3600,
            "worker_core_hours":n*mean/3600,
            "observed_slurm_elapsed_mean_seconds":elapsed,
            "allocated_single_core_hours":n*elapsed/3600 if elapsed is not None else None,
            "projection_using_slowest_pilot_case_core_hours":n*max(times)/3600 if times else None}
    worker=sum(m["worker_core_hours"] for m in methods.values())
    allocated=sum(m["allocated_single_core_hours"] for m in methods.values()) if calibration else None
    return {"experiments":rows,"methods":methods,"total_evaluations":sum(counts.values()),
            "projected_core_hours":worker,"worker_core_hours":worker,"allocated_single_core_hours":allocated,
            "allocation_contingency_fraction":.25,"allocation_with_contingency_core_hours":allocated*1.25 if allocated is not None else None,
            "runtime_source":calibration["source"] if calibration else "Caller-supplied completed pilot CSV",
            "calibration":calibration,"runtime_evidence_sha256":sha256(Path(pilot_results or DEFAULT_CALIBRATION).read_bytes()),
            "runtime_projection_status":"measured-pilot-based estimate",
            "queue_wait_seconds":None,"queue_wait_included":False,
            "projection_limitation":"Worker time measures scientific execution; Slurm elapsed includes allocated startup/overhead; neither includes queue waiting. Allocation is elapsed times one CPU, not necessarily the site's billed quota units. Expanded conditions and retries can differ from the pilot.",
            "model_evaluations_executed":0,"jobs_submitted":0}


def prepare_campaign(configuration_path,directory,*,pilot_results=None,progress=print):
    import numpy as np
    plan,configs=experiments(read_json(configuration_path))
    proof=geometry_domain_proof(plan["geometry"],plan["common_factors"])
    native=provenance()  # Check source/environment before SALib or publishing.
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=False)
    atomic_write(directory/"campaign_configuration.json",json_bytes(plan))
    atomic_write(directory/"geometry_domain_proof.json",json_bytes(proof))
    designs={}; sample_cache={}; records=[]
    for c in configs:
        problem=problem_for(c["factors"]); key=content_hash([problem,c["sensitivity"]])
        if key not in designs:
            progress(f"Generating SALib design for D={problem['num_vars']}; geological model evaluations=0")
            designs[key]=generate_morris(problem,c["sensitivity"])
        X=designs[key]; structure=validate_design(X,problem,c["sensitivity"])
        rows=[]; physical_rows=[]; preflight=[]
        for run_id,x in enumerate(X,1):
            values=dict(zip(problem["names"],map(float,x))); case,resolved=resolved_case(c,values)
            rows.append({"run":run_id,"trajectory":(run_id-1)//(problem["num_vars"]+1)+1,"step":(run_id-1)%(problem["num_vars"]+1),**values})
            physical_rows.append({"run":run_id,"n_locations_level":location_level(values["n_locations"],c["integer_mapping"]["n_locations"])[0],
                **{f"input__{k}":v for k,v in resolved["input_values"].items()},
                **{f"physical__{k}":json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in resolved["physical_values"].items()}})
            preflight.append({"run":run_id,**observation_preflight(case,sample_cache)})
        path=directory/"experiments"/c["experiment_id"]
        files={"configuration.json":json_bytes(c),"design.csv":csv_bytes(rows),"physical_parameters.csv":csv_bytes(physical_rows),
               "observation_preflight.csv":csv_bytes(preflight),"factor_table.json":json_bytes(factor_table(c))}
        hashes={}
        for name,data in files.items(): atomic_write(path/name,data); hashes[name]=sha256(data)
        manifest={"format":FORMAT,"experiment_id":c["experiment_id"],"campaign_id":plan["campaign_id"],"problem":problem,
            "run_ids":list(range(1,len(X)+1)),"files":hashes,"design_validation":structure,"provenance":native,
            "replicate_id":c["replication"]["replicate_id"],"production_authorized":False,"model_evaluations_executed":0}
        manifest["identity_sha256"]=content_hash(manifest)
        atomic_write(path/"manifest.json",json_bytes(manifest))
        records.append(dict(experiment_id=c["experiment_id"],directory=str(path.relative_to(directory)).replace("\\","/"),
            manifest_sha256=sha256((path/"manifest.json").read_bytes()),design_sha256=hashes["design.csv"],
            method=c["interpolation"]["method"],condition=c["interpolation"]["conditions"],replicate_id=c["replication"]["replicate_id"],runs=len(X)))
        progress(f"Validated/frozen {c['experiment_id']}: {len(X)} rows; models=0")
    report=workload_report(configs,pilot_results)
    atomic_write(directory/"workload_report.json",json_bytes(report))
    atomic_write(directory/"run_counts.csv",csv_bytes(report["experiments"]))
    files={p.name:sha256(p.read_bytes()) for p in directory.iterdir() if p.is_file()}
    manifest={"format":FORMAT,"campaign_id":plan["campaign_id"],"created_at":utc_now(),"files":files,"experiments":records,
        "provenance":native,"total_runs":report["total_evaluations"],"unique_designs_generated":len(designs),
        "unique_observation_sets_checked":len(sample_cache),"production_authorized":False,"model_evaluations_executed":0,
        "replicate_mean_policy":"Match identical design rows within each method/condition; analyze each replicate and the arithmetic mean response separately. SALib trajectory bootstrap and between-realization variation are distinct.",
        "phase_d_handoff":"screening_selection.screening_source + build_selection per method/condition; no decisions exist before responses."}
    manifest["identity_sha256"]=content_hash(manifest)
    atomic_write(directory/"campaign_manifest.json",json_bytes(manifest))
    validate_frozen_campaign(directory)
    return directory


def validate_frozen_campaign(directory,*,verify_native=True):
    import csv
    import numpy as np
    directory=Path(directory); m=read_json(directory/"campaign_manifest.json")
    if m.get("format") != FORMAT or content_hash({k:v for k,v in m.items() if k!="identity_sha256"}) != m["identity_sha256"]:
        raise ValueError("Campaign manifest identity invalid.")
    if verify_native and provenance() != m["provenance"]: raise ValueError("Frozen campaign source/environment differs; regenerate in a new directory, never override checks.")
    if m["production_authorized"] is not False or m["model_evaluations_executed"] != 0: raise ValueError("Design-only campaign required.")
    for name,expected in m["files"].items():
        if sha256((directory/name).read_bytes()) != expected: raise ValueError(f"Campaign file hash mismatch: {name}")
    plan,expected_configs=experiments(read_json(directory/"campaign_configuration.json"))
    if m["campaign_id"] != plan["campaign_id"] or len(m["experiments"]) != len(expected_configs): raise ValueError("Campaign condition/replicate identities differ.")
    matched={}; total=0
    for entry,expected in zip(m["experiments"],expected_configs):
        if entry["directory"] != "experiments/"+expected["experiment_id"]:
            raise ValueError("Child path must be its declared isolated experiment directory.")
        path=directory/entry["directory"]
        if sha256((path/"manifest.json").read_bytes()) != entry["manifest_sha256"]: raise ValueError("Child manifest hash mismatch.")
        child=read_json(path/"manifest.json")
        if content_hash({k:v for k,v in child.items() if k!="identity_sha256"}) != child["identity_sha256"] or child["provenance"] != m["provenance"]:
            raise ValueError("Child identity/provenance mismatch.")
        for name,sha in child["files"].items():
            if sha256((path/name).read_bytes()) != sha: raise ValueError(f"Frozen file mismatch: {name}")
        c=read_json(path/"configuration.json")
        if c != expected or c["experiment_id"] != entry["experiment_id"]: raise ValueError("Condition/replicate isolation mismatch.")
        problem=problem_for(c["factors"])
        if child["problem"] != problem: raise ValueError("Frozen factor order/problem mismatch.")
        with (path/"design.csv").open(newline="") as stream: rows=list(csv.DictReader(stream))
        if [int(r["run"]) for r in rows] != child["run_ids"]: raise ValueError("Design order/run IDs mismatch.")
        X=np.array([[float(r[n]) for n in problem["names"]] for r in rows]); validate_design(X,problem,c["sensitivity"])
        if any(int(r["trajectory"]) != i//(problem["num_vars"]+1)+1 or int(r["step"]) != i%(problem["num_vars"]+1) for i,r in enumerate(rows)):
            raise ValueError("Trajectory/step identifiers do not follow saved design order.")
        with (path/"physical_parameters.csv").open(newline="") as stream: physical=list(csv.DictReader(stream))
        with (path/"observation_preflight.csv").open(newline="") as stream: checks=list(csv.DictReader(stream))
        if len(physical) != len(rows) or len(checks) != len(rows): raise ValueError("Physical/preflight row missing.")
        for i,row in enumerate(rows):
            _,resolved=resolved_case(c,{n:float(row[n]) for n in problem["names"]})
            if int(physical[i]["run"]) != i+1 or int(checks[i]["run"]) != i+1: raise ValueError("Physical/preflight row order mismatch.")
            level,n=location_level(float(row["n_locations"]),c["integer_mapping"]["n_locations"])
            if int(physical[i]["n_locations_level"]) != level: raise ValueError("Integer lattice level differs.")
            for name,value in resolved["input_values"].items():
                if float(physical[i][f"input__{name}"]) != value: raise ValueError("Analysis/input values differ from design.")
            from thesis_AHS.parameter_transforms import complete_location_count
            complete=complete_location_count(n,resolved["input_values"]["completeness"])
            expected_counts={"n_locations":n,"n_complete":complete,"n_incomplete":n-complete,
                             "n_upper_observations":n,"n_lower_observations":complete,"n_total_observations":n+complete}
            if any(int(checks[i][k]) != v for k,v in expected_counts.items()) or checks[i]["domain_valid"] != "True":
                raise ValueError("Preflight observation counts/domain validity differ.")
            for name,value in resolved["physical_values"].items():
                saved=physical[i][f"physical__{name}"]
                # csv emits None as empty; structured values are explicit JSON.
                if isinstance(value,(list,dict)): equal=json.loads(saved)==value
                elif value is None: equal=saved==""
                elif isinstance(value,str): equal=saved==value
                else: equal=float(saved)==value
                if not equal: raise ValueError("Resolved physical transform differs from saved design.")
        key=content_hash([problem,c["sensitivity"]]); hashed=sha256((path/"design.csv").read_bytes())
        if child["files"]["design.csv"] != entry["design_sha256"] or (key in matched and matched[key] != hashed):
            raise ValueError("Matched replicate/condition designs differ.")
        matched[key]=hashed; total+=len(rows)
    if total != m["total_runs"] or total != workload_report(expected_configs)["total_evaluations"]: raise ValueError("Campaign run count mismatch.")
    return {"valid":True,"experiments":len(expected_configs),"total_runs":total,"matched_designs":len(matched),
            "geometry_domain_proof":geometry_domain_proof(plan["geometry"],plan["common_factors"]),
            "model_evaluations_executed":0,"jobs_submitted":0,"production_authorized":False}


def matched_replicate_responses(configurations,designs,run_tables):
    """Prepare separate response vectors and matched means; never estimate indices.

    Tables must already be complete, successful and design ordered. The mean
    response is a different target, not a fourth realization. SALib's trajectory
    bootstrap must be applied separately to each subsequent analysis target.
    """
    import numpy as np
    from thesis_AHS.configuration import RESPONSE_COLUMNS
    if len(configurations) != 3 or len(designs) != 3 or len(run_tables) != 3: raise ValueError("Exactly three matched replicates required.")
    signatures=[]; ids=[]; matrices=[]; expected=None
    columns=[RESPONSE_COLUMNS[r] for r in configurations[0]["evaluation"]["responses"]]
    for c,design,table in zip(configurations,designs,run_tables):
        c=validate_experiment(c); ids.append(c["replication"]["replicate_id"])
        signature=deepcopy(c); signature.pop("experiment_id"); signature["replication"].pop("replicate_id")
        signatures.append(content_hash(signature))
        X=np.asarray(design,dtype=float); validate_design(X,problem_for(c["factors"]),c["sensitivity"])
        if expected is not None and not np.array_equal(X,expected): raise ValueError("Replicate design order/coordinates differ.")
        expected=X
        if len(table) != len(X) or [r.get("run") for r in table] != list(range(1,len(X)+1)):
            raise ValueError("Missing/duplicate/out-of-order runs; never drop or impute rows.")
        if any(r.get("status","success") != "success" for r in table): raise ValueError("Failed replicate rows cannot enter mean analysis.")
        y=np.array([[r[col] for col in columns] for r in table],dtype=float)
        if not np.isfinite(y).all(): raise ValueError("Nonfinite response; no imputation allowed.")
        matrices.append(y)
    if sorted(ids) != [0,1,2] or len(set(signatures)) != 1: raise ValueError("Unmatched method/condition/factor bounds/replicates.")
    cube=np.stack(matrices); mean=cube.mean(axis=0); std=cube.std(axis=0,ddof=1)
    rows=lambda a:[{"run":i+1,**dict(zip(columns,map(float,row)))} for i,row in enumerate(a)]
    return {"replicate_ids":ids,"per_replicate":{str(rep):rows(y) for rep,y in zip(ids,matrices)},
            "matched_mean":rows(mean),"realization_sample_std":rows(std),
            "mean_is_an_additional_realization":False,
            "uncertainty_note":"Trajectory bootstrap half-widths do not measure realization uncertainty; analyze each replicate and the matched-mean response separately. Three realizations provide a limited robustness check."}
