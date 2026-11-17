"""Local submission/recovery simulations; no sbatch or scientific model calls."""

from copy import deepcopy
import os
from pathlib import Path
import subprocess

import pytest

from hpc import claix_campaign as slurm
from thesis_AHS import campaign_execution as execution
from thesis_AHS import morris_campaign as campaign
from thesis_AHS.storage import json_bytes,read_json,sha256,METRIC_NAMES


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    root=tmp_path_factory.mktemp("claix_campaign")
    plan=read_json(campaign.DEFAULT_CONFIG);plan["sensitivity"].update(trajectories=8,optimal_trajectories=2)
    config=root/"config.json";config.write_bytes(json_bytes(plan))
    return campaign.prepare_campaign(config,root/"frozen",progress=lambda _:None)


@pytest.fixture
def state(frozen,tmp_path,monkeypatch):
    native=read_json(frozen/"campaign_manifest.json")["provenance"]
    monkeypatch.setattr(campaign,"provenance",lambda:deepcopy(native))
    path=execution.prepare_state(frozen,tmp_path/"state")
    b=read_json(path/"binding.json")
    (path/"authorization.json").write_bytes(json_bytes({"authorized":True,"binding_sha256":b["identity_sha256"],
        "approved_by":"test fixture only","reason":"Mocked execution in a temporary test directory"}))
    for k,v in campaign.ENVIRONMENT.items():monkeypatch.setenv(k,v)
    for k in ("SLURM_JOB_ID","SLURM_ARRAY_JOB_ID","SLURM_ARRAY_TASK_ID","SLURM_MEM_PER_CPU","SLURM_CPUS_PER_TASK","SLURM_JOB_NAME"):
        monkeypatch.delenv(k,raising=False)
    monkeypatch.setattr(execution,"evaluate",lambda *a:{k:1. for k in METRIC_NAMES})
    return path


def first(frozen):
    return read_json(frozen/"campaign_manifest.json")["experiments"][0]["experiment_id"]


def test_state_is_separate_and_requires_explicit_authorization(frozen,state):
    b,m=execution.load_binding(frozen,state)
    assert not read_json(state/"authorization_template.json")["authorized"]
    assert not list(state.rglob("run_*.json"))
    (state/"authorization.json").unlink()
    with pytest.raises(ValueError):execution.run_case(frozen,state,first(frozen),1)


def test_atomic_case_resume_failure_retry_and_audit(frozen,state,monkeypatch):
    exp=first(frozen)
    r=execution.run_case(frozen,state,exp,2)
    path=execution.result_path(state,exp,2);before=path.read_bytes()
    assert r["status"]=="success" and len(r["metrics"])==10
    monkeypatch.setattr(execution,"evaluate",lambda *a:pytest.fail("Success cannot be rerun"))
    assert execution.run_case(frozen,state,exp,2)==r and path.read_bytes()==before
    def fail(*a):raise RuntimeError("mock backend error")
    monkeypatch.setattr(execution,"evaluate",fail)
    failed=execution.run_case(frozen,state,exp,1)
    assert failed["status"]=="failed" and failed["metrics"] is None
    with pytest.raises(FileExistsError):execution.run_case(frozen,state,exp,1)
    monkeypatch.setattr(execution,"evaluate",lambda *a:{k:2. for k in METRIC_NAMES})
    retried=execution.run_case(frozen,state,exp,1,retry_failed=True)
    assert retried["previous_attempt_id"]==failed["attempt_id"]
    attempts=list((state/"attempts"/exp/"run_0001").glob("*.finished.json"))
    assert len(attempts)==2 and {read_json(p)["status"] for p in attempts}=={"success","failed"}
    assert not list((state/"runs").rglob("*.lock"))


@pytest.mark.parametrize("run_id",[0,-1,99999,True])
def test_invalid_ids_never_fit(frozen,state,run_id,monkeypatch):
    monkeypatch.setattr(execution,"evaluate",lambda *a:pytest.fail("Invalid ID cannot fit"))
    with pytest.raises(ValueError):execution.run_case(frozen,state,first(frozen),run_id)


def test_lock_and_native_sources_fail_closed(frozen,state,monkeypatch):
    exp=first(frozen);p=execution.result_path(state,exp,1).with_suffix(".lock");p.parent.mkdir(parents=True);p.write_text("foreign lock")
    with pytest.raises(FileExistsError):execution.run_case(frozen,state,exp,1)
    assert p.read_text()=="foreign lock"
    monkeypatch.setattr(execution,"workflow_hashes",lambda:{"changed":"source"})
    with pytest.raises(ValueError,match="source/environment"):slurm.preview(frozen,state,[])


@pytest.mark.parametrize("count,expected",[(0,20),(75,15),(90,0),(100,0)])
def test_bounded_queue_budget_counts_tasks(frozen,state,count,expected):
    queue=slurm.queue_rows("\n".join(f"{1000+i}_1|PENDING|other" for i in range(count)))
    plan=slurm.preview(frozen,state,queue)
    assert plan["chunk_size"]==expected and plan["user_submitted_task_count"]==count
    assert plan["max_running"]<=10 and not plan["sbatch_called"]


def test_compressed_arrays_are_not_miscounted():
    with pytest.raises(ValueError):slurm.queue_rows("123_[1-2000%10]|PENDING|x")
    with pytest.raises(ValueError):slurm.queue_rows("123_1|PENDING|x\n123_1|PENDING|x")


def test_active_chunk_blocks_all_new_submissions(frozen,state):
    b,_=execution.load_binding(frozen,state)
    plan=slurm.preview(frozen,state,[{"job_id":"71_1","state":"RUNNING","name":slurm.prefix(b)+"abc"}])
    assert plan["selected"]==[] and plan["blocked"]


def test_preview_no_scheduler_calls_and_completed_results_skipped(frozen,state,monkeypatch):
    execution.run_case(frozen,state,first(frozen),1)
    monkeypatch.setattr(slurm,"command",lambda *a:pytest.fail("Offline preview cannot call a scheduler"))
    plan=slurm.submit_next(frozen,state,queue_provider=lambda:[])
    assert plan["selected"][0]["run_id"]==2 and plan["completed_runs_skipped"]==1
    assert not list((state/"submissions").iterdir())


def test_accepted_submission_mapping_and_resources(frozen,state,monkeypatch):
    calls=[]
    def fake(args):calls.append(args);return "71;cluster\n"
    monkeypatch.setattr(slurm,"command",fake)
    plan=slurm.submit_next(frozen,state,execute=True,queue_provider=lambda:[])
    assert len(calls)==1 and calls[0][0]=="sbatch"
    assert "--array=1-20%10" in calls[0] and "--mem-per-cpu=900M" in calls[0] and "--cpus-per-task=1" in calls[0]
    assert plan["receipt"]["run_mapping"][0]["slurm_job_id"]=="71_1"
    again=slurm.preview(frozen,state,[])
    assert len(again["unpublished_allocated_runs"])==20 and again["selected"][0]["run_id"]==21
    rbf=plan["resource"];kriging={**rbf,"memory_mib":2048}
    mapping=next((state/"submissions").glob("*.chunk.json"))
    assert "--mem-per-cpu=2048M" in slurm.sbatch_command(frozen,state,mapping,{**plan,"resource":kriging},"test")


def test_ambiguous_submission_never_automatically_resubmitted(frozen,state,monkeypatch):
    def lost(args):raise RuntimeError("lost scheduler response")
    monkeypatch.setattr(slurm,"command",lost)
    with pytest.raises(RuntimeError,match="reconcile"):slurm.submit_next(frozen,state,execute=True,queue_provider=lambda:[])
    plan=slurm.preview(frozen,state,[])
    assert plan["unresolved_intents"] and plan["selected"]==[]


def test_dispatch_maps_local_array_id_to_manifest_run(frozen,state,monkeypatch):
    execution.run_case(frozen,state,first(frozen),1)
    monkeypatch.setattr(slurm,"command",lambda args:"71\n")
    slurm.submit_next(frozen,state,execute=True,queue_provider=lambda:[],chunk_size=2)
    chunk=next((state/"submissions").glob("*.chunk.json"));intent=read_json(next((state/"submissions").glob("*.intent.json")))
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID","1");monkeypatch.setenv("SLURM_JOB_NAME",intent["job_name"])
    result=slurm.execute_task(frozen,state,chunk,sha256(chunk.read_bytes()),1)
    assert result["run_id"]==2
    with pytest.raises(ValueError):slurm.execute_task(frozen,state,chunk,sha256(chunk.read_bytes()),3)
    with pytest.raises(ValueError):slurm.execute_task(frozen,state,chunk,"wrong",1)


def killed_attempt(frozen,state,monkeypatch):
    exp=first(frozen)
    for k,v in {"SLURM_ARRAY_JOB_ID":"71","SLURM_ARRAY_TASK_ID":"1","SLURM_JOB_ID":"7101",
                "SLURM_CPUS_PER_TASK":"1","SLURM_MEM_PER_CPU":"900"}.items():monkeypatch.setenv(k,v)
    def killed(*a):raise KeyboardInterrupt("simulate process termination")
    monkeypatch.setattr(execution,"evaluate",killed)
    # SIGKILL cannot run finally. Preserve the valid owned lock for simulation.
    original=execution.exclusive_lock
    from contextlib import contextmanager
    @contextmanager
    def retained(path,metadata):
        with original(path,metadata):
            try:yield
            except KeyboardInterrupt:
                (Path(state)/"saved_lock.json").write_bytes(json_bytes(metadata));raise
    monkeypatch.setattr(execution,"exclusive_lock",retained)
    with pytest.raises(KeyboardInterrupt):execution.run_case(frozen,state,exp,1)
    path=execution.result_path(state,exp,1).with_suffix(".lock")
    path.write_bytes((state/"saved_lock.json").read_bytes())
    monkeypatch.setattr(execution,"exclusive_lock",original)
    return exp,path


def test_oom_recovery_requires_terminal_accounting_and_preserves_failure(frozen,state,monkeypatch):
    exp,lock=killed_attempt(frozen,state,monkeypatch)
    queue=[{"job_id":"71_1","state":"RUNNING","name":"test"}]
    with pytest.raises(ValueError,match="active"):slurm.recover_run(frozen,state,exp,1,queue_provider=lambda:queue)
    monkeypatch.setattr(slurm,"command",lambda args:"")
    with pytest.raises(ValueError,match="unavailable"):slurm.recover_run(frozen,state,exp,1,queue_provider=lambda:[])
    monkeypatch.setattr(slurm,"command",lambda args:"71_1|OUT_OF_MEMORY|0:9|00:00:10||1\n71_1.batch|OUT_OF_MEMORY|0:9|00:00:10|900M|1\n")
    assert slurm.recover_run(frozen,state,exp,1,queue_provider=lambda:[])["recoverable"] and lock.exists()
    assert slurm.recover_run(frozen,state,exp,1,execute=True,queue_provider=lambda:[])["performed"]
    failed=read_json(execution.result_path(state,exp,1))
    assert failed["status"]=="failed" and failed["runtime_seconds"] is None and not lock.exists()
    assert failed["error"]["accounting"][1]["MaxRSS"]=="900M"
    assert list((state/"recovery").glob("*.json"))


def test_killed_before_worker_start_is_audited_before_retry(frozen,state,monkeypatch):
    monkeypatch.setattr(slurm,"command",lambda args:"71\n")
    slurm.submit_next(frozen,state,execute=True,queue_provider=lambda:[],chunk_size=1)
    exp=first(frozen)
    assert slurm.preview(frozen,state,[])["unpublished_allocated_runs"]
    monkeypatch.setattr(slurm,"command",lambda args:"71_1|FAILED|1:0|00:00:01||1\n")
    slurm.recover_run(frozen,state,exp,1,execute=True,queue_provider=lambda:[])
    assert read_json(execution.result_path(state,exp,1))["status"]=="failed"
    assert slurm.preview(frozen,state,[],retry_failed=True)["selected"][0]["run_id"]==1
    assert slurm.preview(frozen,state,[])["selected"][0]["run_id"]==2


def test_chunk_shell_is_headless_and_syntax_valid():
    path=campaign.PROJECT_ROOT/"hpc/claix_morris_chunk.sh";text=path.read_text()
    assert all(f"{k}={v}" in text for k,v in campaign.ENVIRONMENT.items())
    assert "sbatch" not in text and "SLURM_ARRAY_TASK_ID" in text
    bash=Path("C:/Program Files/Git/bin/bash.exe")
    if bash.exists():subprocess.run([str(bash),"-n",str(path)],check=True)


def test_preflight_checks_native_inputs_and_writable_state(frozen,state,capsys):
    assert slurm.main(["preflight","--campaign",str(frozen),"--state",str(state)])==0
    import json
    result=json.loads(capsys.readouterr().out)
    assert result["workflow_ready"] and result["write_access"]
    assert result["total_runs"]==852 and not result["production_authorized"]


def test_uncertain_submission_reconciles_only_exact_terminal_task_mapping(frozen,state,monkeypatch):
    def lost(args):raise RuntimeError("lost response")
    monkeypatch.setattr(slurm,"command",lost)
    with pytest.raises(RuntimeError):slurm.submit_next(frozen,state,execute=True,queue_provider=lambda:[],chunk_size=2)
    intent=next((state/"submissions").glob("*.intent.json"));token=intent.name.split(".")[0]
    monkeypatch.setattr(slurm,"command",lambda args:"71_1|FAILED|1:0|00:00:01||1\n")
    with pytest.raises(ValueError,match="exactly"):slurm.reconcile_intent(frozen,state,token,queue_provider=lambda:[])
    rows="71_1|FAILED|1:0|00:00:01||1\n71_2|COMPLETED|0:0|00:00:02||1\n"
    monkeypatch.setattr(slurm,"command",lambda args:rows if "--name" in args else next(r for r in rows.splitlines() if r.startswith(args[2]+"|"))+"\n")
    result=slurm.reconcile_intent(frozen,state,token,queue_provider=lambda:[])
    assert result["run_mapping"][1]["slurm_job_id"]=="71_2"
    assert not list((state/"submissions").glob("*.receipt.json"))
    slurm.reconcile_intent(frozen,state,token,execute=True,queue_provider=lambda:[])
    plan=slurm.preview(frozen,state,[])
    assert not plan["unresolved_intents"] and len(plan["unpublished_allocated_runs"])==2


def test_unknown_controller_owner_cannot_be_cleared(frozen,state):
    path=state/"controller.lock"
    lock={"pid":os.getpid(),"hostname":"a different host","token":"unknown"}
    path.write_bytes(json_bytes(lock))
    with pytest.raises(ValueError,match="recorded owner host"):slurm.recover_controller(frozen,state,execute=True)
    assert read_json(path)==lock


def test_submission_requires_real_queue_and_separate_authorization(frozen,state,monkeypatch):
    monkeypatch.setattr(slurm,"command",lambda *a:pytest.fail("No scheduler calls authorized"))
    with pytest.raises(SystemExit):slurm.main(["submit-next","--campaign",str(frozen),"--state",str(state),"--execute","--empty-queue-for-local-preview"])
    (state/"authorization.json").unlink()
    with pytest.raises(ValueError):slurm.submit_next(frozen,state,execute=True,queue_provider=lambda:[])


def test_allocated_retry_killed_before_start_cannot_hide_behind_old_failure(frozen,state,monkeypatch):
    exp=first(frozen)
    def fail(*a):raise RuntimeError("first failure")
    monkeypatch.setattr(execution,"evaluate",fail)
    original=execution.run_case(frozen,state,exp,1)
    monkeypatch.setattr(slurm,"command",lambda args:"71\n")
    slurm.submit_next(frozen,state,execute=True,queue_provider=lambda:[],chunk_size=1,retry_failed=True)
    plan=slurm.preview(frozen,state,[],retry_failed=True)
    assert plan["selected"][0]["run_id"]==2
    assert plan["unpublished_allocated_runs"][0]["slurm_jobs"]==["71_1"]
    monkeypatch.setattr(slurm,"command",lambda args:"71_1|OUT_OF_MEMORY|0:9|00:00:01||1\n")
    slurm.recover_run(frozen,state,exp,1,execute=True,queue_provider=lambda:[])
    latest=read_json(execution.result_path(state,exp,1))
    assert latest["previous_attempt_id"]==original["attempt_id"]
    assert latest["slurm"]["SLURM_JOB_ID"]=="71_1"
    assert len(list((state/"attempts"/exp/"run_0001").glob("*.finished.json")))==2
    assert slurm.preview(frozen,state,[],retry_failed=True)["selected"][0]["run_id"]==1


def test_completed_journal_cannot_be_recovered_as_a_failed_missing_result(frozen,state,monkeypatch):
    monkeypatch.setattr(slurm,"command",lambda args:"71\n")
    slurm.submit_next(frozen,state,execute=True,queue_provider=lambda:[],chunk_size=1)
    for k,v in {"SLURM_ARRAY_JOB_ID":"71","SLURM_ARRAY_TASK_ID":"1","SLURM_JOB_ID":"7101",
                "SLURM_CPUS_PER_TASK":"1","SLURM_MEM_PER_CPU":"900"}.items():monkeypatch.setenv(k,v)
    exp=first(frozen);execution.run_case(frozen,state,exp,1)
    execution.result_path(state,exp,1).unlink()  # Simulated missing publication in a test directory only.
    with pytest.raises(ValueError,match="attempt journals"):slurm.recover_run(frozen,state,exp,1,execute=True,queue_provider=lambda:[])
    assert slurm.preview(frozen,state,[],retry_failed=True)["selected"][0]["run_id"]==2
