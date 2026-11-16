"""Bounded all-fixed schema-v2 technical validation; no SA or production runner.

prepare/validate perform analytical geometry and sampling checks only. run calls
the unchanged Phase A/B/C functions for one frozen, independently stored case.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

from thesis_AHS.storage import PROJECT_ROOT, SCIENTIFIC_SOURCES, METRIC_NAMES, atomic_write, csv_bytes, json_bytes, read_json, scientific_provenance, sha256, utc_now


FORMAT = "claix_schema_v2_technical_pilot_v1"
COMMIT = "82af1b7f898b2409eb8ee53eebdaf80e8f404804"
DEFAULT_PLAN = PROJECT_ROOT/"configs/validation/claix_schema_v2_pilot_v1.json"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
SOURCES = tuple(dict.fromkeys((*SCIENTIFIC_SOURCES,
    "thesis_AHS/configuration.py", "thesis_AHS/configuration_v2.py", "thesis_AHS/parameter_registry.py",
    "thesis_AHS/parameter_transforms.py", "thesis_AHS/sampling_design.py", "thesis_AHS/sampling_observations.py",
    "thesis_AHS/sampling_diagnostics.py", "thesis_AHS/geometry.py", "thesis_AHS/ground_truth/configurable_fold.py",
    "thesis_AHS/interpolation_v2.py", "core/structural_modeling_components/interpolator_functions/ordinary_kriging.py",
    "core/structural_modeling_components/interpolator_functions/universal_kriging.py")))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def configuration(plan, case):
    from thesis_AHS.configuration_v2 import validate_configuration_v2
    common = {"run_id", "method", "n_locations", "geometry", "completeness", "noise_z_std"}
    method = case.get("method")
    specific = {"a_z", "degree"} if method == "rbf" else {"kriging_profile"}
    if set(case) not in (common|specific, common|specific|{"repeat_of"}):
        raise ValueError("Pilot case has unsupported controls; declare fixed validation cases only.")
    if method not in {"rbf", "ordinary_kriging", "universal_kriging"}:
        raise ValueError("Unsupported pilot method.")
    if type(case["n_locations"]) is not int or not 3 <= case["n_locations"] <= 64:
        raise ValueError("Technical pilot is bounded to 3..64 locations per case.")
    fixed = {**plan["sampling_fixed"], **plan["geometry_profiles"][case["geometry"]],
             **{k:case[k] for k in ("n_locations", "completeness", "noise_z_std")}}
    if method == "rbf":
        definition = {"method":method, "conditions":{"kernel":"thin_plate_spline", "degree":case["degree"]},
                      "settings":{"epsilon":None, "neighbors":None}}
        fixed.update(plan["rbf_fixed"], a_z=case["a_z"])
    else:
        conditions = {"variogram_model":"gaussian"}
        if method == "universal_kriging": conditions["drift_terms"] = ["regional_linear"]
        definition = {"method":method, "conditions":conditions, "settings":{"neighbors":None}}
        fixed.update(plan["kriging_fixed"], **plan["kriging_profiles"][case["kriging_profile"]])
    return validate_configuration_v2({"schema_version":2, "purpose":"interpolation_validation",
        "experiment_id":f"{plan['pilot_id']}_case_{case['run_id']:04d}", "conditions":{},
        "sampling":deepcopy(plan["sampling"]), "replication":deepcopy(plan["replication"]),
        "geometry":deepcopy(plan["geometry"]), "factors":[], "fixed":fixed, "interpolation":definition})


def scientific_case_hash(config):
    return digest({k:v for k,v in config.items() if k != "experiment_id"})


def checked_plan(raw):
    expected = {"format", "scientific_revision", "pilot_id", "grid_resolution", "interface_tolerance",
                "replication", "sampling", "geometry", "geometry_profiles", "sampling_fixed", "rbf_fixed", "kriging_fixed", "kriging_profiles", "cases"}
    if not isinstance(raw, dict) or set(raw) != expected or raw["format"] != FORMAT or raw["scientific_revision"] != COMMIT:
        raise ValueError("Not the pinned schema-v2 technical pilot plan; SA/production definitions are unsupported.")
    plan = deepcopy(raw)
    if not isinstance(plan["pilot_id"], str) or not plan["pilot_id"].strip(): raise ValueError("pilot_id required.")
    if plan["grid_resolution"] != [50,50,50] or plan["interface_tolerance"] != 10.:
        raise ValueError("Pilot retains the representative 50x50x50 grid and tolerance 10.")
    if not isinstance(plan["cases"], list) or not 12 <= len(plan["cases"]) <= 18:
        raise ValueError("Technical pilot must contain 12..18 explicit cases.")
    if [c.get("run_id") for c in plan["cases"]] != list(range(1,len(plan["cases"])+1)) or any(type(c["run_id"]) is not int for c in plan["cases"]):
        raise ValueError("Pilot run IDs must be consecutive, unique integers in case-table order.")
    configs = [configuration(plan,c) for c in plan["cases"]]
    methods = {c["interpolation"]["method"] for c in configs}
    if len(methods) != 3 or len({c["geometry"] for c in plan["cases"]}) < 2:
        raise ValueError("Pilot must exercise all three methods and at least two geology profiles.")
    repeats = set()
    for c, config in zip(plan["cases"], configs):
        if "repeat_of" in c:
            n = c["repeat_of"]
            if type(n) is not int or not 1 <= n < c["run_id"] or scientific_case_hash(config) != scientific_case_hash(configs[n-1]):
                raise ValueError("repeat_of must identify an earlier identical scientific case.")
            repeats.add(c["method"])
    if repeats != methods: raise ValueError("Require one independent deterministic reference repeat per method.")
    return plan, configs


def precheck(config, resolution):
    from thesis_AHS.geometry import sample_configurable_geometry
    from thesis_AHS.sampling_diagnostics import sampling_diagnostics
    from core.structural_modeling_components import general
    geometry, design, obs = sample_configurable_geometry(config)
    settings = design.resolved["interpolation"]
    if settings["method"] == "rbf":
        import numpy as np
        from thesis_AHS.interpolation_v2 import observation_frame
        from core.structural_modeling_components.interpolator_functions.radial_basis_function import _metric_coordinates, _validate_polynomial_support
        coords = observation_frame(obs)[["X","Y","Z"]].to_numpy()
        p = settings["physical_values"]
        _validate_polynomial_support(_metric_coordinates(coords,p["a_z"]),p["degree"],p["kernel"],p["neighbors"])
    if obs.observed_ordering_violations:
        raise ValueError("Pilot observations contain noise-induced interface ordering violations.")
    snapshot = {"xy":design.xy.tolist(), "observation_xy":obs.xy.tolist(), "interface":obs.interface.tolist(),
                "site_ids":obs.site_ids.tolist(), "z_true":obs.z_true.tolist(), "z_error":obs.z_error.tolist(), "z_observed":obs.z_observed.tolist()}
    queries = math.prod(n+2*general._SURFACE_PADDING_CELLS for n in resolution)
    return {"counts":obs.counts, "sampling_diagnostics":sampling_diagnostics(design),
            "geometry_diagnostics":geometry.domain_diagnostics(), "resolved":design.resolved,
            "snapshot":snapshot, "snapshot_sha256":digest(snapshot), "padded_query_points":queries,
            "one_query_observation_matrix_mib":queries*obs.counts["n_total_observations"]*8/2**20,
            "memory_note":"One float64 matrix only, NOT total RSS; vectorized Kriging holds several matrices. Measure MaxRSS."}


def input_differences(a,b, *, atol=1e-8,rtol=1e-8):
    import numpy as np
    if a["counts"] != b["counts"]: return {"passed":False,"reason":"observation counts differ"}
    diffs = {}
    for key in a["snapshot"]:
        x,y = a["snapshot"][key],b["snapshot"][key]
        if key in {"interface","site_ids"}:
            if x != y: return {"passed":False,"reason":f"{key} differs"}
        else:
            x,y = np.asarray(x),np.asarray(y)
            if x.shape != y.shape or not np.allclose(x,y,atol=atol,rtol=rtol): return {"passed":False,"reason":f"{key} differs"}
            diffs[key] = float(np.max(np.abs(x-y)))
    return {"passed":True,"maximum_absolute_differences":diffs}


def provenance():
    def git(*args): return subprocess.run(["git","-C",str(PROJECT_ROOT),*args],check=True,capture_output=True).stdout
    if git("rev-parse","HEAD").decode().strip() != COMMIT: raise ValueError(f"Pilot requires scientific revision {COMMIT}.")
    content = {}
    for path in SOURCES:
        committed = git("show",f"{COMMIT}:{path}").replace(b"\r\n",b"\n")
        if (PROJECT_ROOT/path).read_bytes().replace(b"\r\n",b"\n") != committed:
            raise ValueError(f"Scientific source differs from pinned revision: {path}")
        content[path] = sha256(committed)
    packages = {}
    for name in ("pykrige","pyvista","vtk","meshio","scikit-image","LoopStructural","gempy","gempy_engine","pydantic_numpy"):
        try: packages[name] = version(name)
        except PackageNotFoundError: packages[name] = None
    return {"legacy_scientific_provenance":scientific_provenance(), "packages":packages, "commit":COMMIT,
            "git_content_sha256":content, "raw_source_sha256":{p:sha256((PROJECT_ROOT/p).read_bytes()) for p in SOURCES},
            "runner_sha256":sha256(Path(__file__).read_bytes()),
            "runner_content_sha256":sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")),
            "storage_sha256":sha256((PROJECT_ROOT/"thesis_AHS/storage.py").read_bytes())}


def case_rows(plan,configs,checks):
    return [{"run_id":c["run_id"],"method":c["method"],"geometry_profile":c["geometry"],"repeat_of":c.get("repeat_of"),
        **{k:config["fixed"][k] for k in ("n_locations","completeness","noise_z_std")},
        **checks[c["run_id"]]["counts"],
        "replication":json.dumps(config["replication"],sort_keys=True),
        "interpolation":json.dumps(checks[c["run_id"]]["resolved"]["interpolation"],sort_keys=True),
        "geometry":json.dumps(checks[c["run_id"]]["resolved"]["geometry"],sort_keys=True),
        "sampling":json.dumps({**config["sampling"],**{k:config["fixed"][k] for k in ("arrangement_beta","coverage")}},sort_keys=True),
        "one_matrix_mib":checks[c["run_id"]]["one_query_observation_matrix_mib"]}
        for c,config in zip(plan["cases"],configs)]


def prepare(plan_path, directory, *, dry_run=False):
    plan,configs = checked_plan(read_json(plan_path))
    checks = {c["run_id"]:precheck(config,plan["grid_resolution"]) for c,config in zip(plan["cases"],configs)}
    native = None if dry_run else provenance()
    path = Path(directory); path.mkdir(parents=True,exist_ok=False)
    atomic_write(path/"plan.json",json_bytes(plan))
    atomic_write(path/"pilot_cases.csv",csv_bytes(case_rows(plan,configs,checks)))
    atomic_write(path/"dry_run.json",json_bytes(checks))
    case_hashes = {}
    for c,config in zip(plan["cases"],configs):
        name = f"cases/case_{c['run_id']:04d}.json"; data = json_bytes(config)
        atomic_write(path/name,data); case_hashes[name] = sha256(data)
    manifest = {"format":FORMAT,"pilot_id":plan["pilot_id"],"dry_run_only":dry_run,
        "run_ids":[c["run_id"] for c in plan["cases"]],"created_at":utc_now(),"provenance":native,
        "plan_sha256":sha256((path/"plan.json").read_bytes()),"plan_content_sha256":digest(plan),
        "case_files":case_hashes,"dry_run_sha256":sha256((path/"dry_run.json").read_bytes()),
        "case_table_sha256":sha256((path/"pilot_cases.csv").read_bytes()),
        "production_execution_enabled":False,"models_executed_during_preparation":0}
    manifest["identity_sha256"] = digest(manifest)
    atomic_write(path/"manifest.json",json_bytes(manifest))
    if not dry_run: (path/"runs").mkdir()
    return path


def load(directory, *, verify_native=False):
    path = Path(directory); manifest = read_json(path/"manifest.json")
    if manifest.get("format") != FORMAT or manifest.get("dry_run_only") is not False:
        raise ValueError("Not a prepared pilot; validation-only outputs cannot execute.")
    if digest({k:v for k,v in manifest.items() if k != "identity_sha256"}) != manifest["identity_sha256"]:
        raise ValueError("Pilot manifest identity mismatch.")
    for name,key in (("plan.json","plan_sha256"),("dry_run.json","dry_run_sha256"),("pilot_cases.csv","case_table_sha256")):
        if sha256((path/name).read_bytes()) != manifest[key]: raise ValueError(f"Frozen pilot hash mismatch: {name}")
    plan,configs = checked_plan(read_json(path/"plan.json"))
    if manifest["run_ids"] != [c["run_id"] for c in plan["cases"]] or manifest["plan_content_sha256"] != digest(plan):
        raise ValueError("Pilot run IDs or plan identity mismatch.")
    expected_files = {f"cases/case_{c['run_id']:04d}.json" for c in plan["cases"]}
    if set(manifest["case_files"]) != expected_files: raise ValueError("Frozen pilot case list differs.")
    for name,expected in manifest["case_files"].items():
        if sha256((path/name).read_bytes()) != expected: raise ValueError(f"Frozen case hash mismatch: {name}")
    if any(read_json(path/f"cases/case_{i:04d}.json") != config for i,config in enumerate(configs,1)):
        raise ValueError("Frozen case disagrees with the declared pilot plan.")
    if verify_native and provenance() != manifest["provenance"]:
        raise ValueError("Native source/environment differs from preparation; no provenance override is supported.")
    return plan,configs,read_json(path/"dry_run.json"),manifest


def _evaluate(config,resolution,tolerance):
    from thesis_AHS.geometry import sample_configurable_geometry
    from thesis_AHS.interpolation_v2 import observation_frame,run_interpolation_v2
    from thesis_AHS.evaluation import evaluate_reconstruction
    geometry,design,obs = sample_configurable_geometry(config)
    reconstruction = run_interpolation_v2(design.resolved["interpolation"],observation_frame(obs),
        grid_extent=config["geometry"]["domain"],grid_resolution=tuple(resolution))
    metrics,_ = evaluate_reconstruction(reconstruction,geometry.interfaces,tolerance)
    return asdict(metrics)


def validate_record(record,config,check,manifest,run_id):
    if (record.get("format") != FORMAT or record.get("run_id") != run_id
            or record.get("pilot_identity_sha256") != manifest["identity_sha256"]
            or record.get("configuration") != config or record.get("provenance") != manifest["provenance"]
            or record.get("counts") != check["counts"] or record.get("status") not in {"success","failed"}):
        raise ValueError("Foreign or inconsistent pilot result.")
    if record.get("resolved") != check["resolved"]: raise ValueError("Pilot resolved inputs differ.")
    if type(record.get("runtime_seconds")) not in (float,int) or not math.isfinite(record["runtime_seconds"]) or record["runtime_seconds"] < 0:
        raise ValueError("Invalid runtime.")
    if record["environment"] != {**{k:"1" for k in THREADS},"MPLBACKEND":"Agg","PYVISTA_OFF_SCREEN":"true"}:
        raise ValueError("Pilot requires single-threaded headless execution.")
    if record["status"] == "success":
        metrics = record.get("metrics")
        if (not isinstance(metrics,dict) or set(metrics) != set(METRIC_NAMES)
                or not all(type(v) in (int,float) and math.isfinite(v) and v >= 0 for v in metrics.values())):
            raise ValueError("Incomplete/nonfinite/negative pilot metrics.")
        if any(metrics[k] > 100 for k in metrics if k.endswith("percent")):
            raise ValueError("Quality metric outside 0..100 percent.")
        if record.get("error") is not None: raise ValueError("Successful result contains an error.")
    elif not isinstance(record.get("error"),dict) or not record["error"].get("message") or record.get("metrics") is not None:
        raise ValueError("Failed cases need explicit errors and no numerical metrics.")


def run(directory,run_id, *, resume=False,retry_failed=False):
    environment = {k:os.environ.get(k) for k in (*THREADS,"MPLBACKEND","PYVISTA_OFF_SCREEN")}
    if environment != {**{k:"1" for k in THREADS},"MPLBACKEND":"Agg","PYVISTA_OFF_SCREEN":"true"}:
        raise ValueError("Set all four thread limits to 1 and enable headless execution before running.")
    plan,configs,checks,manifest = load(directory,verify_native=True)
    if type(run_id) is not int or run_id not in manifest["run_ids"]: raise ValueError("Unknown pilot run ID.")
    config,check = configs[run_id-1],checks[str(run_id)]
    path = Path(directory)/f"runs/run_{run_id:04d}.json"; lock = path.with_suffix(".lock")
    with lock.open("x"): pass
    try:
        previous = None
        if path.exists():
            previous = read_json(path); validate_record(previous,config,check,manifest,run_id)
            if previous["status"] == "success":
                if resume: return previous
                raise FileExistsError("Successful pilot result exists; --resume skips it, never overwrites it.")
            if not retry_failed: raise FileExistsError("Failed result exists; explicitly use --retry-failed.")
        record = {"format":FORMAT,"run_id":run_id,"pilot_identity_sha256":manifest["identity_sha256"],
            "configuration":config,"resolved":check["resolved"],"counts":check["counts"],"provenance":manifest["provenance"],
            "sampling_diagnostics":check["sampling_diagnostics"],"geometry_diagnostics":check["geometry_diagnostics"],
            "environment":environment,"status":"failed","metrics":None,"started_at":utc_now(),
            "attempt":1 if previous is None else previous["attempt"]+1,
            "previous_attempts":[] if previous is None else [*previous["previous_attempts"],{k:previous[k] for k in ("attempt","status","error","runtime_seconds","started_at","finished_at","slurm")}],
            "slurm":{k:os.environ.get(k) for k in ("SLURM_JOB_ID","SLURM_ARRAY_JOB_ID","SLURM_ARRAY_TASK_ID","SLURM_CPUS_PER_TASK","SLURM_MEM_PER_CPU")}}
        started = time.perf_counter()
        try:
            actual = precheck(config,plan["grid_resolution"])
            if not input_differences(check,actual)["passed"]: raise ValueError("Sampling/geometry inputs differ from native preparation.")
            record["metrics"] = _evaluate(config,plan["grid_resolution"],plan["interface_tolerance"])
            record.update(status="success",error=None,runtime_seconds=time.perf_counter()-started)
            validate_record(record,config,check,manifest,run_id)
        except Exception as error:
            record.update(status="failed",metrics=None,error={"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()})
        record.update(finished_at=utc_now(),runtime_seconds=time.perf_counter()-started)
        validate_record(record,config,check,manifest,run_id)
        atomic_write(path,json_bytes(record),replace=previous is not None)
        return record
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action",required=True)
    for action in ("validate","prepare"):
        p = subs.add_parser(action); p.add_argument("--plan",type=Path,default=DEFAULT_PLAN); p.add_argument("--experiment",required=True)
    p = subs.add_parser("run"); p.add_argument("--experiment",required=True); p.add_argument("--run-id",type=int,required=True); p.add_argument("--resume",action="store_true"); p.add_argument("--retry-failed",action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action in {"validate","prepare"}:
            path = prepare(args.plan,args.experiment,dry_run=args.action=="validate")
            print(f"Wrote {path}; analytical sampling checks only, zero interpolation fits. Production remains disabled.")
            return 0
        record = run(args.experiment,args.run_id,resume=args.resume,retry_failed=args.retry_failed)
        print(f"Pilot {args.run_id}: {record['status']}, runtime={record['runtime_seconds']:.3f}s")
        if record["error"]: print(record["error"]["message"])
        return 0 if record["status"] == "success" else 1
    except (OSError,ValueError,KeyError,TypeError,subprocess.CalledProcessError) as error:
        parser.exit(1,f"Pilot refused: {error}\n")


if __name__ == "__main__": raise SystemExit(main())
