"""Bounded CLAIX submission control. Default action is a read-only preview.

At most one campaign chunk may be active. Array elements count individually
towards the user's submission budget. No model algorithm is implemented here.
"""

import argparse
import csv
import getpass
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

from thesis_AHS import campaign_execution as execution
from thesis_AHS import morris_campaign as campaign
from thesis_AHS.storage import atomic_write,json_bytes,read_json,sha256,utc_now


TERMINAL={"COMPLETED","FAILED","CANCELLED","OUT_OF_MEMORY","TIMEOUT","NODE_FAIL","PREEMPTED","BOOT_FAIL","DEADLINE","REVOKED"}


def command(args):
    return subprocess.run(args,check=True,capture_output=True,text=True).stdout


def queue_rows(text):
    rows=[]
    for line in text.splitlines():
        if not line.strip():continue
        values=line.strip().split("|")
        if len(values)!=3 or not re.fullmatch(r"\d+(?:_\d+)?(?:\+\d+)?",values[0]):
            raise ValueError("Need expanded squeue task rows; compressed/unknown job IDs are unsafe to count.")
        rows.append(dict(job_id=values[0],state=values[1],name=values[2]))
    if len({r["job_id"] for r in rows})!=len(rows):raise ValueError("Duplicate queue task rows.")
    return rows


def live_queue():
    return queue_rows(command(["squeue","--user",getpass.getuser(),"--array","--noheader","--format=%i|%T|%j"]))


def prefix(binding):return "ahs-"+binding["identity_sha256"][:10]+"-"


def previous_allocations(state):
    mapping={}
    for path in (Path(state)/"submissions").glob("*.receipt.json"):
        receipt=read_json(path)
        if receipt.get("status") not in {"accepted","reconciled"}:continue
        for task in receipt.get("run_mapping",[]):
            mapping.setdefault((task["experiment_id"],task["run_id"]),[]).append(task["slurm_job_id"])
    return mapping


def logical_job_id(record):
    slurm=record.get("slurm",{})
    parent,task=slurm.get("SLURM_ARRAY_JOB_ID"),slurm.get("SLURM_ARRAY_TASK_ID")
    return f"{parent}_{task}" if parent and task else slurm.get("SLURM_JOB_ID")


def unjournaled_allocations(state,experiment_id,run_id,jobs,binding,resolved,counts):
    """An older failed result cannot stand in for a later allocated retry."""
    accounted=set()
    for p in (Path(state)/"attempts"/experiment_id/f"run_{run_id:04d}").glob("*.finished.json"):
        record=execution.validate_result(read_json(p),binding,experiment_id,run_id,resolved,counts)
        accounted.add(logical_job_id(record))
    return [job for job in jobs if job not in accounted]


def tasks(directory,manifest):
    for e in manifest["experiments"]:
        if e["directory"]!="experiments/"+e["experiment_id"]:raise ValueError("Unexpected frozen child path.")
        p=Path(directory)/e["directory"]
        if sha256((p/"manifest.json").read_bytes())!=e["manifest_sha256"]:raise ValueError("Child manifest changed.")
        m=read_json(p/"manifest.json")
        c=read_json(p/"configuration.json")
        if sha256((p/"configuration.json").read_bytes())!=m["files"]["configuration.json"]:raise ValueError("Frozen resources changed.")
        for run_id in m["run_ids"]:yield {"experiment_id":e["experiment_id"],"run_id":run_id,"resource":c["execution"]}


def preview(directory,state,queue,*,chunk_size=20,max_running=10,submit_limit=100,reserve=10,retry_failed=False,walltime="00:10:00"):
    if any(type(v) is not int for v in (chunk_size,max_running,submit_limit,reserve)) or not 1<=chunk_size<=50 or not 1<=max_running<=80 or not 0<=reserve<submit_limit or submit_limit>100:
        raise ValueError("Use chunk 1..50, concurrency 1..80 and verified default-project submit limit <=100 with headroom.")
    if not re.fullmatch(r"\d{2}:\d{2}:\d{2}",walltime):raise ValueError("Walltime must be HH:MM:SS.")
    binding,manifest=execution.load_binding(directory,state)
    selected=[];completed=failed=locked=0;resources=None;total=0;unpublished=[]
    allocated=previous_allocations(state)
    active=[r for r in queue if r["name"].startswith(prefix(binding))]
    unresolved=[]
    for p in (Path(state)/"submissions").glob("*.intent.json"):
        receipt=p.with_name(p.name.replace(".intent.json",".receipt.json"))
        if not receipt.exists() or read_json(receipt).get("status") not in {"accepted","rejected","reconciled"}:unresolved.append(p.name)
    slots=max(0,submit_limit-reserve-len(queue))
    budget=min(chunk_size,slots)
    for task in tasks(directory,manifest):
        total+=1;path=execution.result_path(state,task["experiment_id"],task["run_id"])
        if path.with_suffix(".lock").exists():locked+=1;continue
        if path.exists():
            _,_,resolved,_,counts=execution.case_inputs(directory,task["experiment_id"],task["run_id"],manifest)
            r=execution.validate_result(read_json(path),binding,task["experiment_id"],task["run_id"],resolved,counts)
            if r["status"]=="success":completed+=1;continue
            failed+=1
            pending=unjournaled_allocations(state,task["experiment_id"],task["run_id"],
                allocated.get((task["experiment_id"],task["run_id"]),[]),binding,resolved,counts)
            if pending:
                unpublished.append({"experiment_id":task["experiment_id"],"run_id":task["run_id"],"slurm_jobs":pending})
                continue
            if not retry_failed:continue
        elif (task["experiment_id"],task["run_id"]) in allocated:
            unpublished.append({"experiment_id":task["experiment_id"],"run_id":task["run_id"],
                                "slurm_jobs":allocated[(task["experiment_id"],task["run_id"])]})
            continue  # Terminal/killed-before-start tasks need an audit record first.
        # Keep every chunk in one experiment/resource condition. A new preview
        # skips completed IDs and cannot accidentally submit a different design.
        if resources is None:resources=task["resource"];experiment=task["experiment_id"]
        if len(selected)<budget and task["experiment_id"]==experiment:selected.append({k:task[k] for k in ("experiment_id","run_id")})
    blocked=[]
    if active:blocked.append("An existing campaign chunk is still active; no additional chunk may be submitted.")
    if unresolved:blocked.append("Unresolved submission intent: reconcile its unique job name before retrying.")
    if not slots:blocked.append("No submitted-job headroom available.")
    if blocked:selected=[]
    return {"format":"claix_campaign_submission_plan_v1","binding_sha256":binding["identity_sha256"],
        "campaign_manifest_sha256":binding["campaign_manifest_sha256"],"total_manifest_runs":total,
        "completed_runs_skipped":completed,"failed_runs":failed,"locked_runs":locked,"active_campaign_tasks":active,
        "unresolved_intents":unresolved,"unpublished_allocated_runs":unpublished,"user_submitted_task_count":len(queue),"submit_limit":submit_limit,"reserve":reserve,
        "available_task_slots":slots,"chunk_size":len(selected),"max_running":min(max_running,len(selected)),
        "selected":selected,"resource":resources,"retry_failed":retry_failed,"walltime":walltime,"blocked":blocked,
        "production_authorized":False,"sbatch_called":False}


def sbatch_command(directory,state,chunk,plan,job_name):
    r=plan["resource"];count=len(plan["selected"])
    if not count:raise ValueError("No tasks to submit.")
    return ["sbatch","--parsable",f"--job-name={job_name}","--nodes=1","--ntasks=1","--cpus-per-task=1",
            f"--partition={r['partition']}",f"--mem-per-cpu={r['memory_mib']}M",f"--time={plan['walltime']}",
            f"--array=1-{count}%{plan['max_running']}",f"--output={Path(state).resolve()}/logs/%A_%a.out",
            f"--error={Path(state).resolve()}/logs/%A_%a.err",str(campaign.PROJECT_ROOT/"hpc/claix_morris_chunk.sh"),
            str(Path(directory).resolve()),str(Path(state).resolve()),str(chunk.resolve()),sha256(chunk.read_bytes())]


def submit_next(directory,state,*,execute=False,queue_provider=live_queue,**options):
    binding,_=execution.load_binding(directory,state)
    if not execute:return preview(directory,state,queue_provider(),**options)
    execution.require_authorization(state,binding)
    lock={"token":uuid.uuid4().hex,"pid":os.getpid(),"hostname":execution.socket.gethostname(),"created_at":utc_now()}
    with execution.exclusive_lock(Path(state)/"controller.lock",lock):
        plan=preview(directory,state,queue_provider(),**options)
        if not plan["selected"]:return plan
        token=uuid.uuid4().hex;name=prefix(binding)+token[:12]
        chunk=Path(state)/"submissions"/f"{token}.chunk.json"
        dispatch={"format":"claix_campaign_chunk_v1","binding_sha256":binding["identity_sha256"],"selected":plan["selected"],
                  "resource":plan["resource"],"retry_failed":plan["retry_failed"],"workflow_sources":binding["workflow_sources"]}
        atomic_write(chunk,json_bytes(dispatch))
        args=sbatch_command(directory,state,chunk,plan,name)
        intent={"job_name":name,"created_at":utc_now(),"command":args,"chunk_sha256":sha256(chunk.read_bytes()),"plan":plan}
        intent_path=chunk.with_name(f"{token}.intent.json")
        atomic_write(intent_path,json_bytes(intent))  # Before the irreversible scheduler call.
        try:output=command(args).strip()
        except Exception as error:
            # A lost response can mean acceptance. Preserve an unresolved intent
            # and stop; never guess that it is safe to submit the same tasks again.
            atomic_write(chunk.with_name(f"{token}.submission_error.json"),json_bytes({"error":str(error),"created_at":utc_now()}))
            raise RuntimeError("Submission outcome uncertain/rejected; reconcile the recorded unique job name before another attempt.") from error
        job=output.split(";")[0]
        if not re.fullmatch(r"\d+",job):raise ValueError("Ambiguous sbatch response; intent retained for reconciliation.")
        receipt={"status":"accepted","job_id":job,"job_name":name,"created_at":utc_now(),"raw_stdout":output,
                 "run_mapping":[{**t,"slurm_job_id":f"{job}_{i}"} for i,t in enumerate(plan["selected"],1)]}
        atomic_write(chunk.with_name(f"{token}.receipt.json"),json_bytes(receipt))
        return {**plan,"sbatch_called":True,"job_id":job,"receipt":receipt}


def execute_task(directory,state,chunk_path,chunk_sha,task_id):
    chunk_path=Path(chunk_path)
    if sha256(chunk_path.read_bytes())!=chunk_sha:raise ValueError("Dispatch mapping hash differs.")
    dispatch=read_json(chunk_path);binding,_=execution.load_binding(directory,state)
    if dispatch["binding_sha256"]!=binding["identity_sha256"] or dispatch["workflow_sources"]!=binding["workflow_sources"]:
        raise ValueError("Dispatch provenance differs.")
    if type(task_id) is not int or not 1<=task_id<=len(dispatch["selected"]):raise ValueError("Invalid chunk task ID.")
    if chunk_path.resolve().parent!=(Path(state)/"submissions").resolve():raise ValueError("Dispatch must belong to the bound submission journal.")
    intent=read_json(chunk_path.with_name(chunk_path.name.replace(".chunk.json",".intent.json")))
    if (intent["chunk_sha256"]!=chunk_sha or os.environ.get("SLURM_ARRAY_TASK_ID")!=str(task_id)
            or os.environ.get("SLURM_JOB_NAME")!=intent["job_name"]):raise ValueError("Scheduler task/intent mapping differs.")
    task=dispatch["selected"][task_id-1]
    return execution.run_case(directory,state,task["experiment_id"],task["run_id"],retry_failed=dispatch["retry_failed"])


def terminal_accounting(job_id,queue):
    if any(r["job_id"]==job_id for r in queue):raise ValueError("Job is still active; lock cannot be recovered.")
    text=command(["sacct","--jobs",job_id,"--noheader","--parsable2","--format=JobID%60,State%40,ExitCode,Elapsed,MaxRSS,AllocCPUS"])
    rows=[]
    for line in text.splitlines():
        values=line.strip().split("|")
        if len(values)>=6:rows.append(dict(zip(("JobID","State","ExitCode","Elapsed","MaxRSS","AllocCPUS"),values[:6])))
    exact=[r for r in rows if r["JobID"]==job_id]
    if len(exact)!=1 or any(r["State"].split()[0].rstrip("+") not in TERMINAL for r in rows) or not rows:
        raise ValueError("Final allocation/step accounting is unavailable or nonterminal; refuse age-based recovery.")
    return rows


def recover_run(directory,state,experiment_id,run_id,*,execute=False,queue_provider=live_queue):
    binding,m=execution.load_binding(directory,state)
    _,_,resolved,_,counts=execution.case_inputs(directory,experiment_id,run_id,m)
    path=execution.result_path(state,experiment_id,run_id);lock_path=path.with_suffix(".lock")
    lock=read_json(lock_path) if lock_path.exists() else None
    if lock is None:
        jobs=previous_allocations(state).get((experiment_id,run_id),[])
        previous=execution.validate_result(read_json(path),binding,experiment_id,run_id,resolved,counts) if path.exists() else None
        if previous and previous["status"]=="success":raise ValueError("Successful result is immutable.")
        pending=unjournaled_allocations(state,experiment_id,run_id,jobs,binding,resolved,counts)
        if len(pending)!=1:raise ValueError("No unique unjournaled allocation to recover; inspect existing attempt journals.")
        job=pending[0]; rows=terminal_accounting(job,queue_provider())
        result={"recoverable":True,"job_id":job,"accounting":rows,"performed":False,"worker_start_unavailable":True}
        if not execute:return result
        synthetic={"attempt_id":uuid.uuid4().hex,"experiment_id":experiment_id,"run_id":run_id,
                   "binding_sha256":binding["identity_sha256"],"pid":os.getpid(),"hostname":execution.socket.gethostname(),
                   "created_at":utc_now(),"slurm":{"SLURM_JOB_ID":job},"origin":"terminal allocation without a worker result"}
        with execution.exclusive_lock(lock_path,synthetic):
            if (read_json(path) if path.exists() else None)!=previous:raise ValueError("Result changed during recovery; inspect it first.")
            attempt=Path(state)/"attempts"/experiment_id/f"run_{run_id:04d}"/synthetic["attempt_id"]
            atomic_write(attempt.with_suffix(".started.json"),json_bytes(synthetic))
            failed=scheduler_failure(binding,experiment_id,run_id,resolved,counts,synthetic,rows)
            failed["previous_attempt_id"]=previous["attempt_id"] if previous else None
            atomic_write(attempt.with_suffix(".finished.json"),json_bytes(failed));atomic_write(path,json_bytes(failed),replace=previous is not None)
            result["performed"]=True
            atomic_write(Path(state)/"recovery"/f"{uuid.uuid4().hex}.json",json_bytes(result))
        return result
    if lock["binding_sha256"]!=binding["identity_sha256"] or (lock["experiment_id"],lock["run_id"])!=(experiment_id,run_id):raise ValueError("Lock identity differs.")
    slurm=lock["slurm"];parent,task=slurm.get("SLURM_ARRAY_JOB_ID"),slurm.get("SLURM_ARRAY_TASK_ID")
    job=f"{parent}_{task}" if parent and task else slurm.get("SLURM_JOB_ID")
    if not job or not re.fullmatch(r"\d+(?:_\d+)?",job):raise ValueError("Recovery needs a verifiable scheduler owner; partial/local locks require manual investigation.")
    rows=terminal_accounting(job,queue_provider())
    result={"recoverable":True,"job_id":job,"accounting":rows,"lock":lock,"performed":False}
    if not execute:return result
    # Append accounting and failure history before releasing this exact lock.
    attempt=Path(state)/"attempts"/experiment_id/f"run_{run_id:04d}"/lock["attempt_id"]
    started=attempt.with_suffix(".started.json")
    if not started.exists() or read_json(started)!=lock:raise ValueError("Incomplete lock/attempt journal; investigate manually.")
    finished=attempt.with_suffix(".finished.json")
    if not finished.exists():
        failed=scheduler_failure(binding,experiment_id,run_id,resolved,counts,lock,rows)
        atomic_write(finished,json_bytes(failed))
    record=execution.validate_result(read_json(finished),binding,experiment_id,run_id,resolved,counts)
    if not path.exists():atomic_write(path,json_bytes(record))
    else:
        existing=execution.validate_result(read_json(path),binding,experiment_id,run_id,resolved,counts)
        if existing["status"]!="success" and existing["attempt_id"]!=record["attempt_id"]:atomic_write(path,json_bytes(record),replace=True)
    result["performed"]=True
    atomic_write(Path(state)/"recovery"/f"{uuid.uuid4().hex}.json",json_bytes(result))
    if read_json(lock_path)!=lock:raise ValueError("Lock changed during recovery; refusing removal.")
    lock_path.unlink()
    return result


def scheduler_failure(binding,experiment_id,run_id,resolved,counts,lock,rows):
    return {"format":"morris_campaign_case_v1","binding_sha256":binding["identity_sha256"],"experiment_id":experiment_id,
            "run_id":run_id,"attempt_id":lock["attempt_id"],"previous_attempt_id":None,"provenance":binding["provenance"],
            "resolved":resolved,"counts":counts,"status":"failed","metrics":None,"runtime_seconds":None,
            "runtime_measurement_unavailable":True,"started_at":lock["created_at"],"finished_at":utc_now(),"slurm":lock["slurm"],
            "error":{"type":"SchedulerTermination","message":"Allocation ended without publishing a worker result","accounting":rows}}


def reconcile_intent(directory,state,token,*,execute=False,queue_provider=live_queue):
    binding,_=execution.load_binding(directory,state)
    if not re.fullmatch(r"[a-f0-9]{32}",token):raise ValueError("Invalid intent token.")
    path=Path(state)/"submissions"/f"{token}.intent.json";intent=read_json(path)
    if intent["plan"]["binding_sha256"]!=binding["identity_sha256"]:raise ValueError("Intent binding differs.")
    if any(r["name"]==intent["job_name"] for r in queue_provider()):raise ValueError("Matching job is active; wait for completion.")
    # Query a generous window beginning before the durable intent. If there is
    # no accounting, absence is not proof of rejection: leave blocked for admin review.
    text=command(["sacct","--user",getpass.getuser(),"--name",intent["job_name"],"--starttime",intent["created_at"][:10],
                  "--noheader","--parsable2","--format=JobID%60,State%40,ExitCode,Elapsed,MaxRSS,AllocCPUS"])
    job_ids=sorted({line.split("|")[0].strip() for line in text.splitlines() if re.fullmatch(r"\d+(?:_\d+)?",line.split("|")[0].strip())})
    if not job_ids:raise ValueError("No conclusive accounting; keep intent blocked and ask the cluster administrator to establish submission outcome.")
    rows=[r for job in job_ids for r in terminal_accounting(job,[])]
    task_jobs=[j for j in job_ids if "_" in j]
    parents={j.split("_")[0] for j in task_jobs}
    if len(parents)!=1 or sorted(int(j.split("_")[1]) for j in task_jobs)!=list(range(1,len(intent["plan"]["selected"])+1)):
        raise ValueError("Accounting does not identify exactly the submitted task mapping.")
    parent=next(iter(parents))
    result={"status":"reconciled","job_name":intent["job_name"],"accounting":rows,"created_at":utc_now(),
            "run_mapping":[{**task,"slurm_job_id":f"{parent}_{i}"} for i,task in enumerate(intent["plan"]["selected"],1)]}
    if execute:
        atomic_write(path.with_name(f"{token}.receipt.json"),json_bytes(result))
    return result


def recover_controller(directory,state,*,execute=False):
    execution.load_binding(directory,state)
    path=Path(state)/"controller.lock";lock=read_json(path)
    if os.name!="posix" or not Path("/proc").is_dir() or lock.get("hostname")!=execution.socket.gethostname():
        raise ValueError("Controller recovery requires Linux on the recorded owner host; no timeout-based removal.")
    pid=lock.get("pid")
    if type(pid) is not int or pid<=0 or Path(f"/proc/{pid}").exists():raise ValueError("Controller owner is alive or ownership is uncertain.")
    result={"controller_lock":lock,"owner_pid_absent":True,"performed":execute,"checked_at":utc_now()}
    if execute:
        atomic_write(Path(state)/"recovery"/f"{uuid.uuid4().hex}.controller.json",json_bytes(result))
        if read_json(path)!=lock:raise ValueError("Controller lock changed; refusing removal.")
        path.unlink()
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    for action in ("init","preflight","plan","submit-next","recover-run","recover-controller","reconcile","task"):
        q=sub.add_parser(action);q.add_argument("--campaign",required=True,type=Path);q.add_argument("--state",required=True,type=Path)
        if action in ("plan","submit-next"):
            q.add_argument("--chunk-size",type=int,default=20);q.add_argument("--max-running",type=int,default=10)
            q.add_argument("--submit-limit",type=int,default=100);q.add_argument("--reserve",type=int,default=10)
            q.add_argument("--walltime",default="00:10:00");q.add_argument("--retry-failed",action="store_true");q.add_argument("--empty-queue-for-local-preview",action="store_true")
        if action in ("submit-next","recover-run","recover-controller","reconcile"):q.add_argument("--execute",action="store_true")
        if action=="recover-run":q.add_argument("--experiment-id",required=True);q.add_argument("--run-id",required=True,type=int)
        if action=="reconcile":q.add_argument("--token",required=True)
        if action=="task":q.add_argument("--chunk",required=True,type=Path);q.add_argument("--chunk-sha256",required=True);q.add_argument("--task-id",required=True,type=int)
    a=p.parse_args(argv)
    if a.action=="init":result={"state":str(execution.prepare_state(a.campaign,a.state)),"models_executed":0}
    elif a.action=="preflight":
        result=campaign.validate_frozen_campaign(a.campaign);execution.load_binding(a.campaign,a.state)
        with tempfile.TemporaryFile(dir=a.state) as f:f.write(b"preflight");f.flush();os.fsync(f.fileno())
        result.update(workflow_ready=True,production_authorized=False,write_access=True)
    elif a.action in ("plan","submit-next"):
        if a.empty_queue_for_local_preview and a.action!="plan":p.error("An assumed-empty queue is allowed only for read-only local plan, never submission.")
        provider=(lambda:[]) if a.empty_queue_for_local_preview else live_queue
        options={k:getattr(a,k) for k in ("chunk_size","max_running","submit_limit","reserve","walltime","retry_failed")}
        result=submit_next(a.campaign,a.state,execute=a.action=="submit-next" and a.execute,queue_provider=provider,**options)
    elif a.action=="recover-run":result=recover_run(a.campaign,a.state,a.experiment_id,a.run_id,execute=a.execute)
    elif a.action=="recover-controller":result=recover_controller(a.campaign,a.state,execute=a.execute)
    elif a.action=="reconcile":result=reconcile_intent(a.campaign,a.state,a.token,execute=a.execute)
    else:
        r=execute_task(a.campaign,a.state,a.chunk,a.chunk_sha256,a.task_id);print(r["status"]);return 0 if r["status"]=="success" else 1
    print(json.dumps(result,indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
