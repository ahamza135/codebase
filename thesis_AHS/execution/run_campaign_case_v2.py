"""Independent paired v2 case command. Preparation grants no authorization."""

import argparse
import csv
import math
from pathlib import Path
import time
import traceback
import uuid

from thesis_AHS import morris_campaign_v2 as campaign
from thesis_AHS import morris_campaign as v1
from thesis_AHS.campaign_execution import exclusive_lock,require_authorization
from thesis_AHS.paired_reference import evaluate_pair
from thesis_AHS.storage import atomic_write,json_bytes,read_json,sha256,utc_now


def validate_record(record,binding,experiment_id,run_id,resolved):
    if (record.get('format')!='paired_morris_case_v2' or record.get('binding_sha256')!=binding['identity_sha256']
            or record.get('provenance')!=binding['provenance'] or record.get('experiment_id')!=experiment_id
            or record.get('run_id')!=run_id or record.get('resolved')!=resolved['metadata']
            or record.get('status') not in {'success','failed'}):raise ValueError('Foreign/inconsistent v2 result.')
    runtime=record.get('runtime_seconds')
    if type(runtime) not in (int,float) or not math.isfinite(runtime) or runtime<0:raise ValueError('Invalid case runtime.')
    if record['status']=='success':
        from thesis_AHS.paired_reference import _check_metrics
        pair=record['paired'];_check_metrics(pair['candidate']['metrics']);_check_metrics(pair['reference']['metrics'])
        expected=resolved['metadata']['data_identity']['observations_sha256']
        if (pair['candidate_data_sha256']!=expected or pair['reference_data_sha256']!=expected
                or pair['reference_key']!=resolved['metadata']['reference_key'] or not pair['data_byte_identical']
                or record.get('error') is not None):raise ValueError('Paired result/data identity differs.')
    elif record.get('paired') is not None or not isinstance(record.get('error'),dict) or not record['error'].get('message'):
        raise ValueError('Failed result requires explicit error and no partial paired metrics.')
    return record


def prepare_state(directory,state):
    directory=Path(directory);state=Path(state)
    campaign.dry_run(directory)
    if directory.resolve() in state.resolve().parents or directory.resolve()==state.resolve():raise ValueError("State must be outside immutable campaign.")
    state.mkdir(parents=True,exist_ok=False)
    binding={"format":"paired_v2_state","campaign_manifest_sha256":sha256((directory/"campaign_manifest.json").read_bytes()),
             "provenance":campaign.provenance(),"created_at":utc_now()}
    binding["identity_sha256"]=v1.content_hash(binding)
    atomic_write(state/"binding.json",json_bytes(binding))
    atomic_write(state/"authorization_template.json",json_bytes({"authorized":False,"binding_sha256":binding["identity_sha256"],"approved_by":"","reason":"No v2 production authorization."}))
    return state


def run_case(directory,state,experiment_id,run_id,*,retry_failed=False,retry_reference=False):
    directory=Path(directory);state=Path(state);binding=read_json(state/"binding.json")
    if (v1.content_hash({k:v for k,v in binding.items() if k!="identity_sha256"})!=binding["identity_sha256"]
            or binding["provenance"]!=campaign.provenance()
            or sha256((directory/"campaign_manifest.json").read_bytes())!=binding["campaign_manifest_sha256"]):
        raise ValueError("V2 state/source binding changed.")
    require_authorization(state,binding)
    import os
    if {k:os.environ.get(k) for k in v1.ENVIRONMENT}!=v1.ENVIRONMENT:raise ValueError("Single-threaded headless environment required.")
    manifest=read_json(directory/"campaign_manifest.json")
    entries=[e for e in manifest["experiments"] if e["experiment_id"]==experiment_id]
    if len(entries)!=1 or type(run_id) is not int:raise ValueError("Unknown experiment/run ID.")
    entry=entries[0];folder=directory/entry["directory"]
    if sha256((folder/"manifest.json").read_bytes())!=entry["manifest_sha256"]:raise ValueError("Child manifest changed.")
    child=read_json(folder/"manifest.json")
    for name,digest in child["files"].items():
        if sha256((folder/name).read_bytes())!=digest:raise ValueError("Frozen child input changed.")
    if run_id not in child["run_ids"]:raise ValueError("Unknown run ID.")
    config=campaign.validate_experiment(read_json(folder/"configuration.json"))
    with (folder/"design.csv").open(newline="") as f:row=list(csv.DictReader(f))[run_id-1]
    resolved=campaign.resolve_state(config,{f["name"]:float(row[f["name"]]) for f in config["factors"]})
    with (folder/"resolved_parameters.csv").open(newline="") as f:saved=list(csv.DictReader(f))[run_id-1]
    import json
    if int(row["run"])!=run_id or resolved["metadata"]!=json.loads(saved["resolved"]):raise ValueError("Native realized state differs from frozen data.")
    path=state/"runs"/experiment_id/f"run_{run_id:04d}.json";token=uuid.uuid4().hex
    slurm={k:os.environ.get(k) for k in ("SLURM_JOB_ID","SLURM_ARRAY_JOB_ID","SLURM_ARRAY_TASK_ID","SLURM_CPUS_PER_TASK","SLURM_MEM_PER_CPU")}
    if slurm["SLURM_JOB_ID"] and (slurm["SLURM_CPUS_PER_TASK"]!="1" or slurm["SLURM_MEM_PER_CPU"]!=str(config["execution"]["memory_mib"])):raise ValueError("Allocation differs from frozen resource policy.")
    owner={"attempt_id":token,"binding_sha256":binding["identity_sha256"],"created_at":utc_now(),"slurm":slurm}
    with exclusive_lock(path.with_suffix(".lock"),owner):
        previous=read_json(path) if path.exists() else None
        if previous:validate_record(previous,binding,experiment_id,run_id,resolved)
        if previous and previous["status"]=="success":return previous
        if previous and not retry_failed:raise FileExistsError("Explicit failed retry required.")
        attempt=state/"attempts"/experiment_id/f"run_{run_id:04d}"/token
        atomic_write(attempt.with_suffix(".started.json"),json_bytes(owner))
        record={**owner,"format":"paired_morris_case_v2","experiment_id":experiment_id,"run_id":run_id,"resolved":resolved["metadata"],
                "previous_attempt_id":previous["attempt_id"] if previous else None,"provenance":binding["provenance"]}
        start=time.perf_counter()
        try:record.update(status="success",paired=evaluate_pair(resolved,state/"references",binding["provenance"],retry_reference=retry_reference),error=None)
        except Exception as error:record.update(status="failed",paired=None,error={"type":type(error).__name__,"message":str(error),"diagnostics":getattr(error,"diagnostics",None),"traceback":traceback.format_exc()})
        record.update(runtime_seconds=time.perf_counter()-start,finished_at=utc_now())
        validate_record(record,binding,experiment_id,run_id,resolved)
        atomic_write(attempt.with_suffix(".finished.json"),json_bytes(record));atomic_write(path,json_bytes(record),replace=previous is not None)
        return record


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--campaign",required=True,type=Path);p.add_argument("--state",required=True,type=Path)
    p.add_argument("--experiment-id",required=True);p.add_argument("--run-id",required=True,type=int);p.add_argument("--retry-failed",action="store_true");p.add_argument("--retry-reference",action="store_true")
    a=p.parse_args(argv);r=run_case(a.campaign,a.state,a.experiment_id,a.run_id,retry_failed=a.retry_failed,retry_reference=a.retry_reference)
    print(r["status"]);return 0 if r["status"]=="success" else 1


if __name__=="__main__":raise SystemExit(main())
