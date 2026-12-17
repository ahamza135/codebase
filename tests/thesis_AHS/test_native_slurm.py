"""Scheduler-only transcripts and durable state: no native constructors/fields."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import threading
from types import SimpleNamespace

import pytest

from hpc.native_slurm import (CHUNK_SCHEMA, LiveRunner, NativeSlurm, batch_script,
                              command_environment, prepare_artifacts, submission_command, validate_chunk)
from thesis_AHS.execution.response_transactions import publish
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import read_json


@pytest.fixture(autouse=True)
def forbid_native_fits(monkeypatch):
    from scipy.interpolate import RBFInterpolator
    from pykrige.ok3d import OrdinaryKriging3D
    from pykrige.uk3d import UniversalKriging3D
    def forbidden(*args, **kwargs):
        raise AssertionError("No native constructor is authorised in scheduler tests")
    for cls in (RBFInterpolator, OrdinaryKriging3D, UniversalKriging3D):
        monkeypatch.setattr(cls, "__init__", forbidden)


class LedgerStub:
    def __init__(self):
        self.done = set(); self.phases = {}

    def phase(self, item):
        return self.phases.get(content_hash(item), "unstarted")

    def read(self, item, validator):
        return {"validated": True} if content_hash(item) in self.done else None


class ControllerStub:
    """Only the Controller protocol; never creates data or evaluates a model."""
    def __init__(self, number=0):
        self.catalog = SimpleNamespace(identity=str(number + 1) * 64, source="a" * 64, verify_source=lambda: None)
        self.ledger = LedgerStub(); self.refs = {}

    def reference_item(self, key):
        return {"kind": "reference", "reference_key": key, "reference_binding_sha256": content_hash(key)}

    def candidate_item(self, experiment_id, run_id):
        return {"kind": "candidate", "experiment_id": experiment_id, "run_id": run_id,
                "task_sha256": content_hash([experiment_id, run_id])}

    def candidate_validator(self, experiment_id, run_id):
        return lambda _: None

    def reference_state(self, key):
        return self.refs.get(key, "unstarted"), None

    def complete(self, task):
        if task["kind"] == "reference":
            self.refs[task["reference_key"]] = "finite_complete"
        else:
            self.ledger.done.add(content_hash({k: v for k, v in task.items() if k != "catalog_index"}))


def declaration_for(controllers, *, count=3, chunk_size=2):
    tasks = []
    for index, c in enumerate(controllers):
        tasks += [{"catalog_index": index, **c.reference_item(f"ref-{index}-{n}")} for n in range(count)]
        tasks += [{"catalog_index": index, **c.candidate_item(f"experiment-{index}", n + 1)} for n in range(count)]
    return sealed({"schema": "task10b_native_launch_v1", "scope": "native_pilot", "campaign_id": "scheduler-transcript",
                   "scheduler_user": "fxa08040", "catalog_sha256": [c.catalog.identity for c in controllers],
                   "source_manifest_sha256": "a" * 64, "environment_sha256": "b" * 64,
                   "authorization": {"fits": False, "scheduler": False, "production": False},
                   "paths": {"source_root": "/reviewed/source root/codebase", "python": "/state/venv/bin/python",
                             "declaration": "/state/launch.json", "catalog": [f"/state/catalog-{i}.json" for i in range(len(controllers))],
                             "manifest": "/state/source.json", "specification": "/state/specification.json",
                             "output_root": "/state/results", "chunk_root": "/state/chunks", "logs": "/state/logs", "cache_root": "/state/cache/identity-bound"},
                   "resources": {"partition": "devel", "account": "default", "cpus_per_task": 1, "memory_mib": 4096, "walltime_seconds": 600},
                   "limits": {"max_jobs": len(tasks), "max_fits": len(tasks), "max_tasks_per_chunk": chunk_size, "max_running_jobs": 1}, "tasks": tasks})


class TranscriptRunner:
    def __init__(self):
        self.commands = []; self.names = {}; self.next_job = 6602000
        self.queue = ""; self.accounting = ""; self.submit_stdout = None; self.submit_error = None
        self.receipt_returncode = 0; self.scheduler = None

    def __call__(self, args, *, env):
        self.commands.append({"argv": args, "env": env})
        if args[0] == "sbatch":
            # Assert the real durable filesystem ordering at the command boundary.
            intents = self.scheduler._intents()
            assert intents and (intents[-1][0] / "intent.json").exists()
            for task in intents[-1][1]["chunk"]["tasks"]:
                assert (self.scheduler.root / "allocations" / (content_hash(task) + ".json")).exists()
            self.next_job += 1
            name = next(a.split("=", 1)[1] for a in args if a.startswith("--job-name="))
            self.names[str(self.next_job)] = name
            if self.submit_error:
                raise self.submit_error
            return {"returncode": self.receipt_returncode, "stdout": self.submit_stdout if self.submit_stdout is not None else f"{self.next_job};claix\n", "stderr": ""}
        return {"returncode": 0, "stdout": self.queue if args[0] == "squeue" else self.accounting, "stderr": ""}

    def state(self, job, state, *, queue=False, steps=True, exit_code="0:0"):
        name = self.names[job]
        self.queue = f"{job}|{name}|{state}\n" if queue else ""
        self.accounting = f"{job}|{name}|{state}|{exit_code}|\n"
        if steps:
            self.accounting += f"{job}.batch|batch|{state}|{exit_code}|\n{job}.extern|extern|{state}|{exit_code}|\n"


@pytest.fixture
def rig(tmp_path):
    controllers = [ControllerStub()]
    declaration = declaration_for(controllers)
    runner = TranscriptRunner()
    scheduler = NativeSlurm(controllers, declaration, runner=runner, state_root=tmp_path)
    runner.scheduler = scheduler
    return scheduler, runner, controllers, declaration


def script_for(chunk):
    return f"/state/chunks/chunk_{chunk['chunk_index']:06d}.sh"


def submitted(rig):
    scheduler, runner, _, _ = rig
    chunk = scheduler.plan()["chunk"]
    result = scheduler.submit(chunk, script_path=script_for(chunk))
    return chunk, result["receipt"]["job_id"]


def test_repeated_chunks_both_phases_duplicate_polls_and_resume(tmp_path):
    controllers = [ControllerStub(0), ControllerStub(1)]
    declaration = declaration_for(controllers, count=3, chunk_size=2)
    runner = TranscriptRunner(); scheduler = NativeSlurm(controllers, declaration, runner=runner, state_root=tmp_path)
    runner.scheduler = scheduler; phases = []; evidence = []
    for expected_index in range(1, 7):
        plan = scheduler.plan(); chunk = plan["chunk"]
        assert chunk["chunk_index"] == expected_index
        assert chunk["phase"] == ("reference" if expected_index <= 3 else "candidate")
        result = scheduler.submit(chunk, script_path=script_for(chunk)); job = result["receipt"]["job_id"]
        runner.state(job, "PENDING", queue=True, steps=False)
        assert scheduler.poll(expected_index)["status"] == "active"
        assert scheduler.plan()["chunk"] is None
        runner.state(job, "RUNNING", queue=True)
        assert scheduler.poll(expected_index)["status"] == "active"
        for task in chunk["tasks"]:
            controllers[task["catalog_index"]].complete(task)
        runner.state(job, "COMPLETED")
        terminal = scheduler.poll(expected_index)
        assert terminal["successful"]
        before = len(list((scheduler.root / "intents" / f"{expected_index:06d}" / "polls").glob("*.json")))
        assert scheduler.poll(expected_index) == terminal
        assert len(list((scheduler.root / "intents" / f"{expected_index:06d}" / "polls").glob("*.json"))) == before
        phases.append(chunk["phase"]); evidence.append({"chunk": chunk, "receipt": result["receipt"], "terminal": terminal})
        # A fresh controller object resumes the same immutable ledger.
        scheduler = NativeSlurm(controllers, declaration, runner=runner, state_root=tmp_path); runner.scheduler = scheduler
    assert phases == ["reference"] * 3 + ["candidate"] * 3
    assert scheduler.plan()["allocated_fits"] == 12
    assert scheduler.plan()["chunk"] is None
    assert sum(c["argv"][0] == "sbatch" for c in runner.commands) == 6
    assert len(list((scheduler.root / "allocations").glob("*.json"))) == 12
    destination = os.environ.get("TASK10B_SCHEDULER_EVIDENCE")
    if destination:
        publish(destination, {"schema": "task10b_no_fit_scheduler_evidence_v1", "synthetic_transcripts_only": True,
                              "native_constructors_called": 0, "scientific_fields_generated": 0,
                              "chunks": evidence, "commands": runner.commands, "final_plan": scheduler.plan()})


@pytest.mark.parametrize("state", ["PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED"])
def test_active_states_block_followup_chunks(rig, state):
    chunk, job = submitted(rig); scheduler, runner, _, _ = rig
    runner.state(job, state, queue=True)
    assert scheduler.poll(chunk["chunk_index"])["blocked"]
    assert scheduler.plan()["chunk"] is None


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"])
def test_terminal_failure_never_requeues_or_allocates_new_fits(rig, state):
    chunk, job = submitted(rig); scheduler, runner, controllers, _ = rig
    runner.state(job, state, exit_code="1:0")
    terminal = scheduler.poll(chunk["chunk_index"])
    assert terminal["status"] == "terminal_failure"
    for task in chunk["tasks"]:
        controllers[0].complete(task)
    assert scheduler.plan()["chunk"] is None
    with pytest.raises(ValueError):
        scheduler.submit(chunk, script_path=script_for(chunk))
    assert sum(c["argv"][0] == "sbatch" for c in runner.commands) == 1


def test_lost_receipt_accounting_delay_exact_name_reconciliation(rig):
    scheduler, runner, controllers, _ = rig
    runner.submit_error = RuntimeError("connection lost after scheduler allocation")
    chunk = scheduler.plan()["chunk"]
    with pytest.raises(RuntimeError, match="Submission uncertain"):
        scheduler.submit(chunk, script_path=script_for(chunk))
    assert scheduler.plan()["chunk"] is None
    assert scheduler.poll(1)["status"] == "accounting_delayed_or_unknown"
    job = str(runner.next_job); runner.submit_error = None; runner.state(job, "RUNNING", queue=True)
    assert scheduler.poll(1)["status"] == "active"
    receipt = read_json(scheduler.root / "intents" / "000001" / "receipt.json")
    assert receipt["origin"] == "exact_unique_name_reconciliation"
    runner.state(job, "COMPLETED")
    for task in chunk["tasks"]:
        controllers[0].complete(task)
    assert scheduler.poll(1)["successful"]
    assert scheduler.plan()["chunk"]["chunk_index"] == 2
    assert sum(c["argv"][0] == "sbatch" for c in runner.commands) == 1


@pytest.mark.parametrize("receipt,code", [("", 0), ("Submitted batch job 52\n", 0), ("42;claix\n42;claix\n", 0), ("42;claix", 1), ("42_[1-2]", 0)])
def test_malformed_receipt_is_durable_uncertainty(rig, receipt, code):
    scheduler, runner, _, _ = rig
    runner.submit_stdout = receipt; runner.receipt_returncode = code
    chunk = scheduler.plan()["chunk"]
    with pytest.raises(ValueError, match="receipt"):
        scheduler.submit(chunk, script_path=script_for(chunk))
    assert scheduler.plan()["chunk"] is None
    assert (scheduler.root / "intents" / "000001" / "submission_response.json").exists()
    assert not (scheduler.root / "intents" / "000001" / "receipt.json").exists()


def test_missing_accounting_and_batch_step_never_imply_completion(rig):
    chunk, job = submitted(rig); scheduler, runner, _, _ = rig
    assert scheduler.poll(1)["status"] == "accounting_delayed_or_unknown"
    runner.state(job, "COMPLETED", steps=False)
    assert scheduler.poll(1)["status"] == "batch_accounting_delayed"
    assert not (scheduler.root / "intents" / "000001" / "terminal.json").exists()
    assert scheduler.plan()["chunk"] is None


@pytest.mark.parametrize("transcript", ["{job}|{name}|UNKNOWN|0:0|", "{job}|{name}|COMPLETED", "{job}.0|python|COMPLETED|0:0|", "{job}_1|{name}|COMPLETED|0:0|", "999999|{name}|COMPLETED|0:0|", "{job}|foreign-name|COMPLETED|0:0|", "{job}.batch|foreign-name|COMPLETED|0:0|", "{job}|{name}|COMPLETED|0:0|\n{job}|{name}|COMPLETED|0:0|"])
def test_unknown_malformed_or_foreign_accounting_fails_closed_durably(rig, transcript):
    _, job = submitted(rig); scheduler, runner, _, _ = rig
    runner.accounting = transcript.format(job=job, name=runner.names[job])
    with pytest.raises(ValueError):
        scheduler.poll(1)
    assert list((scheduler.root / "intents" / "000001" / "poll_errors").glob("*.json"))
    runner.state(job, "COMPLETED")
    scheduler.poll(1)
    assert scheduler.plan()["chunk"] is None
    assert any("invalid_scheduler_evidence" in reason for reason in scheduler.plan()["blocked"])


def test_duplicate_submission_refused_without_another_command(rig):
    chunk, job = submitted(rig); scheduler, runner, _, _ = rig
    with pytest.raises(ValueError):
        scheduler.submit(chunk, script_path=script_for(chunk))
    assert sum(c["argv"][0] == "sbatch" for c in runner.commands) == 1


def test_completed_scheduler_without_worker_evidence_blocks(rig):
    _, job = submitted(rig); scheduler, runner, _, _ = rig
    runner.state(job, "COMPLETED")
    scheduler.poll(1)
    assert any("worker_evidence_missing" in reason for reason in scheduler.plan()["blocked"])


def test_terminal_evidence_cannot_be_replaced_or_regress(rig):
    _, job = submitted(rig); scheduler, runner, _, _ = rig
    runner.state(job, "COMPLETED"); scheduler.poll(1)
    original = (scheduler.root / "intents" / "000001" / "terminal.json").read_bytes()
    runner.state(job, "FAILED", exit_code="1:0")
    with pytest.raises(ValueError, match="terminal scheduler evidence changed"):
        scheduler.poll(1)
    assert (scheduler.root / "intents" / "000001" / "terminal.json").read_bytes() == original
    runner.state(job, "RUNNING", queue=True)
    with pytest.raises(ValueError, match="contradicted"):
        scheduler.poll(1)


@pytest.mark.parametrize("claim", [None, {"hostname": "remote-unknown", "pid": 9999}, {"hostname": "local-host", "pid": os.getpid()}, {"pid": "partial"}])
def test_partial_remote_live_or_reused_controller_lock_never_evicted(rig, claim):
    scheduler, runner, _, _ = rig
    chunk = scheduler.plan()["chunk"]
    scheduler._initialize(); lock = scheduler.root / "controller.lock"; lock.mkdir()
    if claim:
        publish(lock / "claim.json", claim)
    with pytest.raises(PermissionError, match="ownership unresolved"):
        scheduler.submit(chunk, script_path=script_for(chunk))
    assert lock.exists() and not runner.commands


def test_actual_overlapping_controller_calls_elect_only_one_owner(rig):
    scheduler, runner, _, _ = rig
    chunk = scheduler.plan()["chunk"]; entered = threading.Event(); release = threading.Event()
    def slow(args, *, env):
        entered.set(); assert release.wait(5)
        return runner(args, env=env)
    scheduler.runner = slow
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(scheduler.submit, chunk, script_path=script_for(chunk))
        assert entered.wait(5)
        second = pool.submit(scheduler.submit, chunk, script_path=script_for(chunk))
        with pytest.raises(PermissionError):
            second.result(timeout=5)
        release.set(); first.result(timeout=5)
    assert sum(c["argv"][0] == "sbatch" for c in runner.commands) == 1
    assert len(list((scheduler.root / "owners").glob("*.claim.json"))) == 1


@pytest.mark.parametrize("section,key,value", [("resources", "cpus_per_task", 2), ("resources", "memory_mib", 65537), ("resources", "walltime_seconds", 86401), ("resources", "partition", ""), ("resources", "account", ""), ("limits", "max_running_jobs", 2), ("limits", "max_fits", 5), ("limits", "max_jobs", 15), ("limits", "max_tasks_per_chunk", 21)])
def test_resource_and_fit_budget_refusal(rig, section, key, value):
    _, _, controllers, declaration = rig
    declaration = deepcopy(declaration); declaration[section][key] = value; declaration = sealed(declaration)
    with pytest.raises(ValueError):
        NativeSlurm(controllers, declaration)


def test_job_budget_is_not_silently_extended(rig):
    scheduler, runner, controllers, declaration = rig
    declaration = deepcopy(declaration); declaration["limits"]["max_jobs"] = 1; declaration = sealed(declaration)
    scheduler = NativeSlurm(controllers, declaration, runner=runner, state_root=scheduler.root.parent); runner.scheduler = scheduler
    chunk = scheduler.plan()["chunk"]; job = scheduler.submit(chunk, script_path=script_for(chunk))["receipt"]["job_id"]
    for task in chunk["tasks"]:
        controllers[0].complete(task)
    runner.state(job, "COMPLETED"); scheduler.poll(1)
    assert scheduler.plan()["blocked"] == ["job_budget_exhausted"]


def test_changed_declaration_source_or_task_identity_refused(rig):
    scheduler, runner, controllers, declaration = rig
    altered = deepcopy(declaration); altered["tasks"][0]["reference_binding_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="catalog item"):
        NativeSlurm(controllers, sealed(altered))
    altered = deepcopy(declaration); altered["source_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source identity"):
        NativeSlurm(controllers, sealed(altered))
    scheduler._initialize()
    altered = deepcopy(declaration); altered["campaign_id"] = "changed"
    with pytest.raises(ValueError, match="another launch"):
        NativeSlurm(controllers, sealed(altered), state_root=scheduler.root.parent)


def test_mixed_phase_or_undeclared_chunk_task_refused(rig):
    scheduler, _, _, declaration = rig
    chunk = scheduler.plan()["chunk"]
    chunk["tasks"][0] = next(t for t in declaration["tasks"] if t["kind"] == "candidate")
    with pytest.raises(ValueError):
        validate_chunk(sealed(chunk), declaration)


def test_default_denial_never_calls_subprocess_or_allocates(rig, monkeypatch):
    scheduler, runner, controllers, declaration = rig
    def forbidden(*args, **kwargs):
        raise AssertionError("No Slurm subprocess permitted")
    monkeypatch.setattr(subprocess, "run", forbidden)
    scheduler.runner = LiveRunner(declaration)
    chunk = scheduler.plan()["chunk"]
    with pytest.raises(PermissionError, match="authority is absent"):
        scheduler.submit(chunk, script_path=script_for(chunk))
    assert not scheduler.root.exists()
    with pytest.raises(PermissionError):
        scheduler.poll(1)
    assert not scheduler.root.exists()
    denied = NativeSlurm(controllers, declaration)
    with pytest.raises(PermissionError):
        denied.submit(chunk, script_path=script_for(chunk))


def test_exact_commands_environment_and_shell_syntax(rig):
    scheduler, _, _, declaration = rig
    chunk = scheduler.plan()["chunk"]; name = "n10b-campaign-" + "a" * 16
    command = submission_command(declaration, chunk, job_name=name, script_path=script_for(chunk))
    assert "--no-requeue" in command and "--time=00:10:00" in command and "--cpus-per-task=1" in command
    assert "--export=NONE" in command and not any("array" in arg for arg in command)
    script = batch_script(declaration, chunk, declaration_file_sha256="c" * 64, chunk_file_sha256="d" * 64)
    assert "'/reviewed/source root/codebase'" in script and "env -i" in script
    assert 'SLURM_JOB_ID="$SLURM_JOB_ID"' in script
    environment = command_environment(declaration)
    assert environment["PATH"] == "/usr/local_host/bin:/opt/slurm/current/bin:/usr/bin:/bin"
    assert "export PATH=" + environment["PATH"] in script
    assert "env -i PATH=" + environment["PATH"] in script
    assert all(environment[k].startswith(declaration["paths"]["cache_root"]) for k in ("HOME", "TMPDIR", "TEMP", "TMP", "MPLCONFIGDIR", "XDG_CACHE_HOME", "PIP_CACHE_DIR"))
    assert "LD_LIBRARY_PATH" not in environment and "PYTHONHOME" not in environment
    bash = shutil.which("bash")
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if git_bash.exists():
        bash = str(git_bash)
    if bash:
        result = subprocess.run([bash, "-n"], input=script, text=True, capture_output=True, check=False)
        assert result.returncode == 0, result.stderr


def test_accounting_queries_pin_owner_width_and_start_time(rig):
    _, job = submitted(rig); scheduler, runner, _, _ = rig
    runner.state(job, "RUNNING", queue=True); scheduler.poll(1)
    calls = [c["argv"] for c in runner.commands]
    accounting = next(c for c in calls if c[0] == "sacct")
    assert "--user=fxa08040" in accounting
    assert any(a.startswith("--starttime=") for a in accounting)
    assert any("JobName%128" in a for a in accounting)


def test_corrupt_accepted_candidate_fails_closed_without_replacement_fit(rig):
    scheduler, runner, controllers, declaration = rig
    for task in declaration["tasks"]:
        if task["kind"] == "reference":
            controllers[0].complete(task)
    def corrupt(*args):
        raise ValueError("Accepted candidate bundle is corrupt")
    controllers[0].ledger.read = corrupt
    with pytest.raises(ValueError, match="corrupt"):
        scheduler.plan()
    assert not runner.commands and not scheduler.root.exists()


def test_corrupt_reference_blocks_barrier_and_never_selects_replacement(rig):
    scheduler, runner, controllers, declaration = rig
    task = declaration["tasks"][0]
    controllers[0].refs[task["reference_key"]] = "corrupt"
    controllers[0].ledger.phases[content_hash({k: v for k, v in task.items() if k != "catalog_index"})] = "accepted"
    plan = scheduler.plan()
    assert not plan["reference_barrier_complete"] and plan["chunk"] is None
    assert any("task_attempt_requires_review" in reason for reason in plan["blocked"])
    assert not runner.commands


@pytest.mark.parametrize("phase", ["claimed", "active_or_unverified", "uncertain", "unstarted_reviewed"])
def test_partial_or_staged_worker_attempt_blocks_without_retry(rig, phase):
    scheduler, runner, controllers, declaration = rig
    task = declaration["tasks"][0]
    controllers[0].ledger.phases[content_hash({k: v for k, v in task.items() if k != "catalog_index"})] = phase
    assert scheduler.plan()["chunk"] is None
    assert not runner.commands


def test_source_change_is_refused_before_any_intent(rig):
    scheduler, runner, controllers, declaration = rig
    def changed():
        raise ValueError("Reviewed source bytes changed")
    controllers[0].catalog.verify_source = changed
    with pytest.raises(ValueError, match="source bytes changed"):
        scheduler.plan()
    assert not scheduler.root.exists() and not runner.commands


def test_live_runner_cannot_supply_authority_for_another_declaration(rig):
    _, _, controllers, declaration = rig
    other = deepcopy(declaration); other["authorization"]["scheduler"] = True; other["authorization"]["fits"] = True
    with pytest.raises(ValueError, match="another launch declaration"):
        NativeSlurm(controllers, declaration, runner=LiveRunner(sealed(other), execute_authorized=True))


def test_shuffled_exact_terminal_records_are_idempotent(rig):
    _, job = submitted(rig); scheduler, runner, _, _ = rig
    runner.state(job, "COMPLETED")
    terminal = scheduler.poll(1)
    runner.accounting = "\n".join(reversed(runner.accounting.splitlines())) + "\n"
    assert scheduler.poll(1) == terminal


def test_distinct_exact_name_parents_are_permanently_ambiguous(rig):
    _, job = submitted(rig); scheduler, runner, _, _ = rig
    name = runner.names[job]
    runner.accounting = f"{job}|{name}|COMPLETED|0:0|\n7777777|{name}|COMPLETED|0:0|\n"
    with pytest.raises(ValueError, match="Multiple jobs"):
        scheduler.poll(1)
    assert list((scheduler.root / "intents" / "000001" / "poll_errors").glob("*.json"))


def test_query_failure_keeps_uncertain_intent(rig):
    _, job = submitted(rig); scheduler, runner, _, _ = rig
    def unavailable(args, *, env):
        return {"returncode": 1, "stdout": "", "stderr": "slurmdbd unavailable"}
    scheduler.runner = unavailable
    assert scheduler.poll(1)["status"] == "query_failed"
    assert scheduler.plan()["chunk"] is None



def test_prepare_artifacts_is_immutable_idempotent_and_does_not_allocate(rig, tmp_path, monkeypatch):
    import hpc.native_slurm as module
    scheduler, runner, controllers, declaration = rig
    chunk = scheduler.plan()["chunk"]
    def mapped_path(value):
        if isinstance(value, str) and value.startswith("/"):
            return tmp_path / "virtual-linux" / value.lstrip("/")
        return Path(value)
    monkeypatch.setattr(module, "Path", mapped_path)
    publish(mapped_path(declaration["paths"]["declaration"]), declaration)
    first = prepare_artifacts(declaration, chunk)
    assert prepare_artifacts(declaration, chunk) == first
    assert not runner.commands and not scheduler.root.exists()
    assert Path(first["script_path"]).read_bytes().startswith(b"#!/bin/bash\n")
    # Existing paths cannot be repurposed for another otherwise valid selection.
    changed = deepcopy(chunk); changed["tasks"] = changed["tasks"][:1]; changed = sealed(changed)
    with pytest.raises(ValueError, match="another selection"):
        prepare_artifacts(declaration, changed)



def test_worker_receipt_binds_lost_submission_to_exact_parent(rig):
    scheduler, runner, controllers, declaration = rig
    runner.submit_error = RuntimeError("receipt transport lost")
    chunk = scheduler.plan()["chunk"]
    with pytest.raises(RuntimeError):
        scheduler.submit(chunk, script_path=script_for(chunk))
    path, intent = scheduler._intents()[0]; job = str(runner.next_job)
    publish(path / "worker_receipt.json", sealed({"intent_sha256": intent["identity_sha256"], "job_name": intent["job_name"],
            "job_id": job, "chunk_sha256": chunk["identity_sha256"], "pid": 1234, "hostname": "r23m0124"}))
    runner.state(job, "RUNNING", queue=True)
    assert scheduler.poll(1)["job_id"] == job
    accounting = [command["argv"] for command in runner.commands if command["argv"][0] == "sacct"][-1]
    assert "--jobs=" + job in accounting
    assert read_json(path / "receipt.json")["job_id"] == job
    assert scheduler.plan()["chunk"] is None


def test_conflicting_worker_receipt_refused_on_plan_and_poll(rig):
    chunk, job = submitted(rig); scheduler, runner, _, _ = rig
    path, intent = scheduler._intents()[0]
    publish(path / "worker_receipt.json", sealed({"intent_sha256": intent["identity_sha256"], "job_name": intent["job_name"],
            "job_id": "9999999", "chunk_sha256": chunk["identity_sha256"], "pid": 1234, "hostname": "r23m0124"}))
    with pytest.raises(ValueError, match="Conflicting worker"):
        scheduler.plan()
    with pytest.raises(ValueError, match="Conflicting worker"):
        scheduler.poll(1)
    assert sum(c["argv"][0] == "sbatch" for c in runner.commands) == 1
    assert read_json(path / "receipt.json")["job_id"] == job


def test_partial_intent_allocation_never_recovers_by_absence(rig):
    chunk, job = submitted(rig); scheduler, runner, _, _ = rig
    (scheduler.root / "allocations" / (content_hash(chunk["tasks"][0]) + ".json")).unlink()
    with pytest.raises(ValueError):
        scheduler.plan()
    assert sum(c["argv"][0] == "sbatch" for c in runner.commands) == 1


def test_poll_without_runner_is_read_only_default_denial(rig):
    scheduler, _, _, _ = rig
    scheduler.runner = None
    with pytest.raises(PermissionError, match="No scheduler runner"):
        scheduler.poll(1)
    assert not scheduler.root.exists()
