"""Technical harness tests: analytical inputs and mocked model fits, no pilot sweep."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess

import pytest

from validation import claix_schema_v2_pilot as pilot
from validation import summarize_claix_pilot as summary


@pytest.fixture(scope="module")
def inputs():
    plan, configs = pilot.checked_plan(pilot.read_json(pilot.DEFAULT_PLAN))
    checks = {pilot.scientific_case_hash(c):pilot.precheck(c,plan["grid_resolution"]) for c in configs}
    return plan, configs, checks


@pytest.fixture
def setup(monkeypatch, inputs):
    native = {"commit":pilot.COMMIT,"git_content_sha256":{"source":"canonical"},
              "runner_content_sha256":"canonical-runner","runner_sha256":"Windows-runner",
              "legacy_scientific_provenance":{"python":"3.11.9","packages":{"numpy":"test"}},
              "raw_source_sha256":{"source":"Windows-bytes"}}
    monkeypatch.setattr(pilot,"provenance",lambda:deepcopy(native))
    monkeypatch.setattr(pilot,"precheck",lambda config,resolution:deepcopy(inputs[2][pilot.scientific_case_hash(config)]))
    monkeypatch.setattr(pilot,"_evaluate",lambda *args:{k:float(i+1) for i,k in enumerate(pilot.METRIC_NAMES)})
    for name in pilot.THREADS: monkeypatch.setenv(name,"1")
    monkeypatch.setenv("MPLBACKEND","Agg"); monkeypatch.setenv("PYVISTA_OFF_SCREEN","true")
    for name in ("SLURM_JOB_ID","SLURM_ARRAY_JOB_ID","SLURM_ARRAY_TASK_ID","SLURM_CPUS_PER_TASK","SLURM_MEM_PER_CPU"):
        monkeypatch.delenv(name,raising=False)
    return native


def prepared(tmp_path):
    return pilot.prepare(pilot.DEFAULT_PLAN,tmp_path/"pilot")


def all_runs(directory, monkeypatch):
    for i in [15,1,8,*[j for j in range(1,16) if j not in (15,1,8)]]:
        for key,value in {"SLURM_ARRAY_JOB_ID":"71","SLURM_ARRAY_TASK_ID":str(i),"SLURM_JOB_ID":str(7100+i),
                          "SLURM_CPUS_PER_TASK":"1","SLURM_MEM_PER_CPU":"900"}.items(): monkeypatch.setenv(key,value)
        assert pilot.run(directory,i)["status"] == "success"


def accounting_file(tmp_path, *, memory="500M",state="COMPLETED",cpus="1"):
    path = tmp_path/"accounting.psv"
    text = "JobID|JobIDRaw|State|Elapsed|ElapsedRaw|MaxRSS|ExitCode|AllocCPUS|ReqMem\n"
    for i in range(1,16):
        text += f"71_{i}|{7100+i}|{state}|00:00:20|20||0:0|{cpus}|900Mc\n"
        text += f"71_{i}.batch|{7100+i}.batch|{state}|00:00:20|20|{memory}|0:0|{cpus}|\n"
    path.write_text(text)
    return path


def test_fifteen_cases_cover_requested_capabilities_and_exact_repeats(inputs):
    plan, configs, checks = inputs
    assert len(configs) == 15
    assert {c["interpolation"]["method"] for c in configs} == {"rbf","ordinary_kriging","universal_kriging"}
    assert {c["n_locations"] for c in plan["cases"]} == {12,49}
    assert {c["geometry"] for c in plan["cases"]} == {"G1","G2"}
    for i,j in ((1,5),(6,10),(11,15)):
        assert pilot.scientific_case_hash(configs[i-1]) == pilot.scientific_case_hash(configs[j-1])
        assert pilot.input_differences(checks[pilot.scientific_case_hash(configs[i-1])],checks[pilot.scientific_case_hash(configs[j-1])])["passed"]
    for i,c in enumerate(configs,1):
        counts = checks[pilot.scientific_case_hash(c)]["counts"]
        assert counts["n_locations"] == c["fixed"]["n_locations"]
        assert counts["n_total_observations"] == (78 if i in (3,8,13) else 24 if c["fixed"]["n_locations"] == 12 else 98)


def test_pure_preflight_checks_rank_noise_semantics_and_padded_memory(inputs):
    _,configs,checks = inputs
    for config in configs:
        check = checks[pilot.scientific_case_hash(config)]
        assert check["padded_query_points"] == 54**3
        assert check["one_query_observation_matrix_mib"] == pytest.approx(54**3*check["counts"]["n_total_observations"]*8/2**20)
        snap = check["snapshot"]
        assert all(a+b == pytest.approx(c) for a,b,c in zip(snap["z_true"],snap["z_error"],snap["z_observed"]))
        assert any(snap["z_error"]) == (config["fixed"]["noise_z_std"] > 0)


@pytest.mark.parametrize("mutation",["rows","id","repeat","count","grid","production"])
def test_invalid_plans_rejected(mutation,inputs):
    plan = deepcopy(inputs[0])
    if mutation == "rows": plan["cases"] = plan["cases"][:3]
    elif mutation == "id": plan["cases"][0]["run_id"] = True
    elif mutation == "repeat": plan["cases"][4]["repeat_of"] = 2
    elif mutation == "count": plan["cases"][0]["n_locations"] = 100
    elif mutation == "grid": plan["grid_resolution"] = [20,20,20]
    else: plan["sensitivity"] = {"method":"morris"}
    with pytest.raises(ValueError): pilot.checked_plan(plan)


def test_prepare_and_dry_run_never_fit_and_cannot_overwrite(tmp_path,setup,monkeypatch):
    monkeypatch.setattr(pilot,"_evaluate",lambda *a:pytest.fail("Preparation must not fit interpolation"))
    dry = pilot.prepare(pilot.DEFAULT_PLAN,tmp_path/"dry",dry_run=True)
    with pytest.raises(ValueError,match="validation-only"): pilot.run(dry,1)
    path = prepared(tmp_path)
    plan, configs, checks, manifest = pilot.load(path,verify_native=True)
    assert len(configs) == len(checks) == 15 and not list((path/"runs").iterdir())
    assert manifest["models_executed_during_preparation"] == 0 and not manifest["production_execution_enabled"]
    with pytest.raises(FileExistsError): pilot.prepare(pilot.DEFAULT_PLAN,path)


def test_native_revision_and_environment_guards(tmp_path,setup):
    path = prepared(tmp_path)
    setup["legacy_scientific_provenance"]["python"] = "different"
    with pytest.raises(ValueError,match="source/environment"): pilot.run(path,1)
    assert not list((path/"runs").iterdir())


@pytest.mark.parametrize("filename",["plan.json","cases/case_0001.json","dry_run.json","pilot_cases.csv","manifest.json"])
def test_frozen_input_hashes_enforced(tmp_path,setup,filename):
    path = prepared(tmp_path); target = path/filename
    if filename == "manifest.json":
        value=pilot.read_json(target); value["production_execution_enabled"]=True
        target.write_text(json.dumps(value))
    else: target.write_bytes(target.read_bytes()+b" ")
    with pytest.raises(ValueError,match="hash|identity"): pilot.load(path)


def test_independent_atomic_results_and_resume_skip(tmp_path,setup,monkeypatch):
    path=prepared(tmp_path)
    second=pilot.run(path,2); first=pilot.run(path,1)
    assert second["run_id"] == 2 and first["counts"]["n_total_observations"] == 24
    assert len(first["metrics"]) == 10 and first["runtime_seconds"] >= 0
    assert [p.name for p in path.rglob("*.csv")] == ["pilot_cases.csv"]
    assert not (path/"runs.csv").exists() and not (path/"runs/runs.csv").exists()
    before=(path/"runs/run_0001.json").read_bytes()
    monkeypatch.setattr(pilot,"_evaluate",lambda *a:pytest.fail("Resume cannot rerun success"))
    assert pilot.run(path,1,resume=True) == first
    assert (path/"runs/run_0001.json").read_bytes() == before
    with pytest.raises(FileExistsError): pilot.run(path,1)
    assert not list((path/"runs").glob("*.tmp")) and not list((path/"runs").glob("*.lock"))


def test_explicit_failure_recording_and_retry_history(tmp_path,setup,monkeypatch):
    path=prepared(tmp_path)
    def fail(*a): raise RuntimeError("simulated backend failure")
    monkeypatch.setattr(pilot,"_evaluate",fail)
    assert pilot.main(["run","--experiment",str(path),"--run-id","3","--resume"]) == 1
    failure=pilot.read_json(path/"runs/run_0003.json")
    assert failure["status"] == "failed" and failure["metrics"] is None and "simulated" in failure["error"]["message"]
    with pytest.raises(FileExistsError,match="retry-failed"): pilot.run(path,3,resume=True)
    monkeypatch.setattr(pilot,"_evaluate",lambda *a:{k:1. for k in pilot.METRIC_NAMES})
    result=pilot.run(path,3,resume=True,retry_failed=True)
    assert result["attempt"] == 2 and result["previous_attempts"][0]["status"] == "failed"


@pytest.mark.parametrize("run_id",[0,-1,16,True])
def test_unknown_ids_fail_before_model_execution(tmp_path,setup,run_id):
    path=prepared(tmp_path)
    with pytest.raises(ValueError,match="run ID"): pilot.run(path,run_id)
    assert not list((path/"runs").iterdir())


def test_lock_and_thread_limits(tmp_path,setup,monkeypatch):
    path=prepared(tmp_path); lock=path/"runs/run_0001.lock"; lock.write_text("another task")
    with pytest.raises(FileExistsError): pilot.run(path,1)
    assert lock.read_text() == "another task"
    monkeypatch.setenv("OPENBLAS_NUM_THREADS","2")
    with pytest.raises(ValueError,match="thread limits"): pilot.run(path,2)
    assert not (path/"runs/run_0002.json").exists()


def test_scientific_composition_reuses_existing_adapter_and_metrics(inputs,monkeypatch):
    from dataclasses import fields
    from thesis_AHS.evaluation import CaseMetrics
    import thesis_AHS.evaluation as evaluation
    import thesis_AHS.interpolation_v2 as adapter
    calls=[]
    def interpolation(settings,frame,**kwargs):
        calls.append((settings,frame,kwargs)); return "existing reconstruction"
    def metrics(reconstruction,truth,tolerance):
        assert reconstruction == "existing reconstruction" and tolerance == 10
        return CaseMetrics(**{f.name:1. for f in fields(CaseMetrics)}), None
    monkeypatch.setattr(adapter,"run_interpolation_v2",interpolation)
    monkeypatch.setattr(evaluation,"evaluate_reconstruction",metrics)
    for index in (0,5,10):
        assert set(pilot._evaluate(inputs[1][index],[50,50,50],10)) == set(pilot.METRIC_NAMES)
    assert [c[0]["method"] for c in calls] == ["rbf","ordinary_kriging","universal_kriging"]
    assert all(c[2]["grid_resolution"] == (50,50,50) for c in calls)


@pytest.mark.parametrize("text,expected",[("512K",.5),("500M",500.),("1.5G",1536.),("900Mc",900.),("",None),("0",None),("0K",None)])
def test_accounting_memory_units_and_unknowns(text,expected):
    assert summary.memory_mib(text) == expected


def test_accounting_collects_batch_rss_not_blank_allocation(tmp_path,setup,monkeypatch):
    path=prepared(tmp_path); all_runs(path,monkeypatch)
    accounting=accounting_file(tmp_path)
    report,table,jobs,repeats,comparison=summary.summarize(path,[accounting])
    assert report["status"] == "PASS" and not report["production_authorized"]
    assert [r["run_id"] for r in table] == list(range(1,16))
    assert all(r["MaxRSS_MiB"] == 500 and r["AllocCPUS"] == 1 for r in table)
    assert len(jobs) == 30 and len(repeats) == 30 and all(r["passed"] for r in repeats)
    assert comparison == []
    output=tmp_path/"summary"
    assert summary.write_summary(path,output,[accounting])["status"] == "PASS"
    assert (output/"readiness.json").exists() and (output/"slurm_jobs.csv").exists()
    with pytest.raises(FileExistsError): summary.write_summary(path,output,[accounting])


@pytest.mark.parametrize("problem,expected",[("no-accounting","PENDING"),("unknown-memory","PENDING"),("two-cpus","FAIL"),("oom","FAIL"),("repeat-diff","FAIL")])
def test_readiness_requires_complete_measured_accounting_and_repeats(tmp_path,setup,monkeypatch,problem,expected):
    path=prepared(tmp_path); all_runs(path,monkeypatch)
    accounting=accounting_file(tmp_path,memory="" if problem=="unknown-memory" else "500M",
                               cpus="2" if problem=="two-cpus" else "1",state="OUT_OF_MEMORY" if problem=="oom" else "COMPLETED")
    if problem == "repeat-diff":
        target=path/"runs/run_0005.json"; r=pilot.read_json(target); r["metrics"]["mean_rmse"] += .01; target.write_text(json.dumps(r))
    report,*_=summary.summarize(path,[] if problem=="no-accounting" else [accounting])
    assert report["status"] == expected and not report["technical_ready_for_expanded_morris_design"]


def test_missing_result_oom_and_resource_retry_advice(tmp_path,setup):
    path=prepared(tmp_path); accounting=accounting_file(tmp_path,state="OUT_OF_MEMORY")
    report,*_=summary.summarize(path,[accounting])
    assert report["status"] == "FAIL" and len(report["missing_runs"]) == 15
    advice=summary.resource_advice({"State":"OUT_OF_MEMORY","MaxRSS_MiB":899.,"elapsed_seconds":20})
    assert "c23ms" in advice and "one-CPU" in advice and "not guaranteed" in advice
    advice=summary.resource_advice({"State":"COMPLETED","MaxRSS_MiB":850.,"elapsed_seconds":20})
    assert "c23ms" in advice and "1100M" in advice


def test_duplicate_record_and_conflicting_accounting_rejected(tmp_path,setup,monkeypatch):
    path=prepared(tmp_path); pilot.run(path,1)
    (path/"runs/copied.json").write_bytes((path/"runs/run_0001.json").read_bytes())
    with pytest.raises(ValueError,match="Duplicate"): summary.summarize(path)
    first=accounting_file(tmp_path); second=tmp_path/"conflict.psv"
    second.write_text(first.read_text().replace("500M","600M"))
    with pytest.raises(ValueError,match="Conflicting"): summary.accounting_rows([first,second])


def test_optional_platform_comparison_preserves_native_provenance(tmp_path,setup,monkeypatch):
    local=pilot.prepare(pilot.DEFAULT_PLAN,tmp_path/"local"); all_runs(local,monkeypatch)
    setup["legacy_scientific_provenance"]["python"]="3.11.5"
    setup["raw_source_sha256"]["source"]="Linux-bytes"
    setup["runner_sha256"]="Linux-runner"
    cluster=pilot.prepare(pilot.DEFAULT_PLAN,tmp_path/"cluster"); all_runs(cluster,monkeypatch)
    report,_,_,_,comparison=summary.summarize(cluster,[accounting_file(tmp_path)],local_experiment=local)
    assert report["status"] == "PASS" and len(comparison) == 150
    assert report["native_environments"]["local"] != report["native_environments"]["claix"]
    target=cluster/"runs/run_0002.json"; r=pilot.read_json(target); r["metrics"]["mean_rmse"] += 1e-9; target.write_text(json.dumps(r))
    assert summary.summarize(cluster,[accounting_file(tmp_path)],local_experiment=local)[0]["status"] == "PASS"
    r["metrics"]["mean_rmse"] += .1; target.write_text(json.dumps(r))
    assert summary.summarize(cluster,[accounting_file(tmp_path)],local_experiment=local)[0]["status"] == "FAIL"


def test_real_pinned_scientific_sources_unchanged():
    if subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True,check=True).stdout.strip() != pilot.COMMIT:
        pytest.skip("Requires the pilot scientific revision.")
    identity=pilot.provenance()
    assert identity["commit"] == pilot.COMMIT and len(identity["git_content_sha256"]) == len(pilot.SOURCES)


def test_slurm_wrapper_has_bounded_mapping_headless_limits_and_no_submission():
    path=pilot.PROJECT_ROOT/"hpc/claix_schema_v2_pilot.sh"; text=path.read_text()
    for fragment in ("--cpus-per-task=1","--mem-per-cpu=900M","--partition=devel","module purge","GCCcore/13.3.0","Python/3.11.5",
                     "SLURM_ARRAY_TASK_ID","--run-id \"$task_id\" --resume","MPLBACKEND=Agg","PYVISTA_OFF_SCREEN=true",pilot.COMMIT):
        assert fragment in text
    assert all(name+"=1" in text for name in pilot.THREADS)
    assert "sbatch " not in text and "morris" not in text.lower() and "sobol" not in text.lower()
    bash=Path("C:/Program Files/Git/bin/bash.exe")
    if bash.exists(): subprocess.run([str(bash),"-n",str(path)],check=True)


@pytest.mark.parametrize("task_id,valid",[("1",True),("15",True),("0",False),("16",False),("-1",False),("wrong",False),("",False)])
def test_slurm_task_mapping_executes_only_pilot_command(task_id,valid,monkeypatch):
    import os
    import shutil
    bash=Path("C:/Program Files/Git/bin/bash.exe")
    executable=str(bash) if bash.exists() else shutil.which("bash")
    if not executable: pytest.skip("Bash is needed for wrapper simulation")
    # Stub only the shell environment and final Python invocation, not the wrapper.
    # No modules, venv, cluster, filesystem mutation, or numerical model is used.
    command='''
source() { :; }
module() { :; }
cd() { :; }
git() { printf '%s\\n' '82af1b7f898b2409eb8ee53eebdaf80e8f404804'; }
python() { printf 'ARG:%s\\n' "$@"; printf 'LIMIT:%s\\n' "$OPENBLAS_NUM_THREADS" "$MPLBACKEND" "$PYVISTA_OFF_SCREEN"; }
set -- run /technical-pilot
. "$0"
'''
    monkeypatch.setenv("SLURM_CPUS_PER_TASK","1"); monkeypatch.setenv("SLURM_ARRAY_TASK_ID",task_id)
    result=subprocess.run([executable,"-c",command,str(pilot.PROJECT_ROOT/"hpc/claix_schema_v2_pilot.sh")],
                          env=dict(os.environ),capture_output=True,text=True)
    assert (result.returncode == 0) == valid
    if valid:
        assert f"ARG:--run-id\nARG:{task_id}\nARG:--resume" in result.stdout
        assert "ARG:validation.claix_schema_v2_pilot" in result.stdout
        assert "LIMIT:1\nLIMIT:Agg\nLIMIT:true" in result.stdout
    else: assert "ARG:" not in result.stdout


def test_existing_schema_v2_production_guard_untouched():
    text=(pilot.PROJECT_ROOT/"thesis_AHS/execution/prepare.py").read_text()
    assert 'configuration["schema_version"] == 2' in text and "production model preparation is not enabled" in text
