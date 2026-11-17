"""Independent schema-v2 case storage around the validated pilot evaluator.

No scheduler commands or sensitivity estimators live here. Frozen design inputs
stay immutable; mutable operational state and attempt journals are separate.
"""

from contextlib import contextmanager
import csv
import math
import os
from pathlib import Path
import socket
import time
import traceback
import uuid

from thesis_AHS import morris_campaign as campaign
from thesis_AHS.storage import METRIC_NAMES,PROJECT_ROOT,atomic_write,json_bytes,read_json,sha256,utc_now


WORKFLOW_SOURCES=("thesis_AHS/campaign_execution.py","thesis_AHS/execution/run_campaign_case.py",
                  "hpc/claix_campaign.py","hpc/claix_morris_chunk.sh","validation/claix_schema_v2_pilot.py")


def workflow_hashes():
    return {p:sha256((PROJECT_ROOT/p).read_bytes()) for p in WORKFLOW_SOURCES}


def prepare_state(campaign_directory,state_directory):
    directory=Path(campaign_directory).resolve()
    campaign.validate_frozen_campaign(directory)
    m=read_json(directory/"campaign_manifest.json")
    state=Path(state_directory).resolve()
    if state==directory or directory in state.parents: raise ValueError("Operational state must be outside the frozen campaign.")
    state.mkdir(parents=True,exist_ok=False)
    binding={"format":"morris_campaign_execution_v1","campaign_manifest_sha256":sha256((directory/"campaign_manifest.json").read_bytes()),
        "campaign_id":m["campaign_id"],"provenance":m["provenance"],"workflow_sources":workflow_hashes(),"created_at":utc_now()}
    binding["identity_sha256"]=campaign.content_hash(binding)
    atomic_write(state/"binding.json",json_bytes(binding))
    for name in ("runs","attempts","submissions","logs","recovery"): (state/name).mkdir()
    atomic_write(state/"authorization_template.json",json_bytes({"authorized":False,"binding_sha256":binding["identity_sha256"],
        "approved_by":"","reason":"Production execution has not been authorized."}))
    return state


def load_binding(directory,state,*,verify_native=True):
    directory=Path(directory).resolve(); state=Path(state).resolve()
    b=read_json(state/"binding.json"); m=read_json(directory/"campaign_manifest.json")
    if (b.get("format")!="morris_campaign_execution_v1" or campaign.content_hash({k:v for k,v in b.items() if k!="identity_sha256"})!=b["identity_sha256"]
            or sha256((directory/"campaign_manifest.json").read_bytes())!=b["campaign_manifest_sha256"]
            or b["campaign_id"]!=m["campaign_id"] or b["provenance"]!=m["provenance"]): raise ValueError("Campaign/state binding mismatch.")
    if campaign.content_hash({k:v for k,v in m.items() if k!="identity_sha256"})!=m["identity_sha256"]: raise ValueError("Campaign identity mismatch.")
    if verify_native and (b["provenance"]!=campaign.provenance() or b["workflow_sources"]!=workflow_hashes()):
        raise ValueError("Native source/environment/workflow differs from preparation; no override is available.")
    for name,expected in m["files"].items():
        if sha256((directory/name).read_bytes())!=expected: raise ValueError(f"Frozen campaign input changed: {name}")
    return b,m


def require_authorization(state,binding):
    auth=read_json(Path(state)/"authorization.json")
    if (set(auth)!={"authorized","binding_sha256","approved_by","reason"} or auth["authorized"] is not True
            or auth["binding_sha256"]!=binding["identity_sha256"] or not all(isinstance(auth[k],str) and auth[k].strip() for k in ("approved_by","reason"))):
        raise ValueError("A separately approved, binding-specific execution authorization is required.")
    return auth


def case_inputs(directory,experiment_id,run_id,manifest):
    if type(run_id) is not int: raise ValueError("run_id must be an integer.")
    matches=[e for e in manifest["experiments"] if e["experiment_id"]==experiment_id]
    if len(matches)!=1: raise ValueError("Unknown experiment ID.")
    entry=matches[0]
    if entry["directory"]!="experiments/"+experiment_id: raise ValueError("Unexpected experiment path.")
    path=Path(directory)/entry["directory"]
    if sha256((path/"manifest.json").read_bytes())!=entry["manifest_sha256"]: raise ValueError("Child manifest hash differs.")
    child=read_json(path/"manifest.json")
    if child["provenance"]!=manifest["provenance"] or run_id not in child["run_ids"]: raise ValueError("Unknown run ID or child provenance differs.")
    for name,expected in child["files"].items():
        if sha256((path/name).read_bytes())!=expected: raise ValueError(f"Frozen child input changed: {name}")
    config=campaign.validate_experiment(read_json(path/"configuration.json"))
    with (path/"design.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    row=rows[run_id-1]
    if int(row["run"])!=run_id: raise ValueError("Saved design order differs.")
    values={factor["name"]:float(row[factor["name"]]) for factor in config["factors"]}
    case,resolved=campaign.resolved_case(config,values)
    with (path/"observation_preflight.csv").open(newline="") as f: check=list(csv.DictReader(f))[run_id-1]
    if int(check["run"])!=run_id: raise ValueError("Observation row differs.")
    counts={k:int(check[k]) for k in ("n_locations","n_complete","n_incomplete","n_upper_observations","n_lower_observations","n_total_observations")}
    return config,case,resolved,check,counts


def result_path(state,experiment_id,run_id):
    return Path(state)/"runs"/experiment_id/f"run_{run_id:04d}.json"


@contextmanager
def exclusive_lock(path,metadata):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        f.write(json_bytes(metadata).decode()); f.flush(); os.fsync(f.fileno())
    try: yield
    finally:
        # Only release our own lock. A killed owner leaves its identity intact.
        if path.exists() and read_json(path)==metadata: path.unlink()


def validate_result(r,binding,experiment_id,run_id,resolved=None,counts=None):
    if (r.get("format")!="morris_campaign_case_v1" or r.get("binding_sha256")!=binding["identity_sha256"]
            or r.get("experiment_id")!=experiment_id or r.get("run_id")!=run_id or r.get("status") not in {"success","failed"}
            or r.get("provenance")!=binding["provenance"]): raise ValueError("Foreign/inconsistent case result.")
    if resolved is not None and r["resolved"]!=resolved: raise ValueError("Result design/physical parameters differ.")
    if counts is not None and r["counts"]!=counts: raise ValueError("Result observation counts differ.")
    t=r.get("runtime_seconds")
    unavailable=r["status"]=="failed" and t is None and r.get("runtime_measurement_unavailable") is True
    if not unavailable and (type(t) not in (int,float) or not math.isfinite(t) or t<0): raise ValueError("Invalid runtime.")
    if r["status"]=="success":
        metrics=r.get("metrics")
        if not isinstance(metrics,dict) or set(metrics)!=set(METRIC_NAMES) or not all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in metrics.values()): raise ValueError("Invalid numerical metrics.")
        if any(v>100 for k,v in metrics.items() if k.endswith("percent")) or r.get("error") is not None: raise ValueError("Invalid quality/error fields.")
    elif r.get("metrics") is not None or not isinstance(r.get("error"),dict) or not r["error"].get("message"):
        raise ValueError("Failed results require explicit errors and no partial metrics.")
    return r


def evaluate(case,resolution,tolerance):
    # This is the exact scientific composition validated in the CLAIX pilot.
    from validation.claix_schema_v2_pilot import _evaluate
    return _evaluate(case,resolution,tolerance)


def run_case(directory,state,experiment_id,run_id,*,resume=True,retry_failed=False):
    binding,manifest=load_binding(directory,state); require_authorization(state,binding)
    if {k:os.environ.get(k) for k in campaign.ENVIRONMENT}!=campaign.ENVIRONMENT: raise ValueError("Single-threaded headless environment required.")
    config,case,resolved,check,counts=case_inputs(directory,experiment_id,run_id,manifest)
    slurm={k:os.environ.get(k) for k in ("SLURM_JOB_ID","SLURM_ARRAY_JOB_ID","SLURM_ARRAY_TASK_ID","SLURM_CPUS_PER_TASK","SLURM_MEM_PER_CPU")}
    if slurm["SLURM_JOB_ID"] and (slurm["SLURM_CPUS_PER_TASK"]!="1" or slurm["SLURM_MEM_PER_CPU"]!=str(config["execution"]["memory_mib"])):
        raise ValueError("Slurm CPU/memory allocation disagrees with frozen resources.")
    path=result_path(state,experiment_id,run_id); token=uuid.uuid4().hex
    lock={"attempt_id":token,"experiment_id":experiment_id,"run_id":run_id,"binding_sha256":binding["identity_sha256"],
          "pid":os.getpid(),"hostname":socket.gethostname(),"created_at":utc_now(),"slurm":slurm}
    with exclusive_lock(path.with_suffix(".lock"),lock):
        previous=validate_result(read_json(path),binding,experiment_id,run_id,resolved,counts) if path.exists() else None
        if previous and previous["status"]=="success":
            if resume:return previous
            raise FileExistsError("Successful result is immutable; use resume.")
        if previous and not retry_failed: raise FileExistsError("Explicit retry_failed is required.")
        attempt=Path(state)/"attempts"/experiment_id/f"run_{run_id:04d}"/token
        atomic_write(attempt.with_suffix(".started.json"),json_bytes(lock))
        r={"format":"morris_campaign_case_v1","binding_sha256":binding["identity_sha256"],"experiment_id":experiment_id,
           "run_id":run_id,"attempt_id":token,"previous_attempt_id":previous["attempt_id"] if previous else None,
           "provenance":binding["provenance"],"resolved":resolved,"counts":counts,"replication":case["replication"],
           "method":case["interpolation"]["method"],"conditions":case["interpolation"]["conditions"],
           "started_at":utc_now(),"slurm":slurm,"environment":campaign.ENVIRONMENT}
        start=time.perf_counter()
        try:
            actual=campaign.observation_preflight(case,{})
            if any(str(v)!=check[k] for k,v in actual.items()): raise ValueError("Native observations differ from frozen preflight.")
            metrics=evaluate(case,config["grid"]["resolution"],config["evaluation"]["interface_tolerance"])
            r.update(status="success",metrics=metrics,error=None,runtime_seconds=time.perf_counter()-start)
            validate_result(r,binding,experiment_id,run_id,resolved,counts)
        except Exception as error:
            r.update(status="failed",metrics=None,error={"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()},runtime_seconds=time.perf_counter()-start)
        r["finished_at"]=utc_now(); validate_result(r,binding,experiment_id,run_id,resolved,counts)
        atomic_write(attempt.with_suffix(".finished.json"),json_bytes(r))
        atomic_write(path,json_bytes(r),replace=previous is not None)
        return r
