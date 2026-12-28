"""Synthetic scheduler/accounting evidence only: zero native fits or Slurm calls."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess

import pytest

import hpc.native_morris_array as arrays
from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.storage import read_json, utc_now


@pytest.fixture(autouse=True)
def constructor_guard(monkeypatch):
    from scipy.interpolate import RBFInterpolator
    from pykrige.ok3d import OrdinaryKriging3D
    from pykrige.uk3d import UniversalKriging3D
    calls = []
    def forbidden(*args, **kwargs):
        calls.append("forbidden")
        raise AssertionError("No native fit or actual scheduler command is authorized")
    for cls in (RBFInterpolator, OrdinaryKriging3D, UniversalKriging3D):
        monkeypatch.setattr(cls, "__init__", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    yield calls
    assert calls == []


def plan_for():
    return sealed({"schema": arrays.PLAN_SCHEMA, "campaign_id": "morris_full_20261222",
                   "scheduler_user": "fxa08040", "preparation_mode": "runtime_bound",
                   "binding": {"source_commit": "a" * 40, "source_manifest_sha256": "a" * 64,
                               "environment_sha256": "b" * 64, "dependency_lock_sha256": "c" * 64,
                               "installed_runtime_sha256": "d" * 64, "cache_namespace": "e" * 64},
                   "paths": {"source_root": "/reviewed/source root", "python": "/certified/venv/bin/python",
                             "output_root": "/state/results", "declaration": "/state/authority.json",
                             "logs": "/state/logs", "cache_root": "/state/cache/" + "e" * 64},
                   "resources": {"partition": "c23ms", "account": "default", "cpus_per_task": 1,
                                 "memory_mib": 8192, "walltime_seconds": 3600},
                   "limits": {"max_tasks_per_block": 100, "max_running_jobs": 8, "max_fits": 12720, "max_jobs": 128},
                   "phase_blocks": {phase: [{"block_id": i, "path": f"/state/shards/{phase}_{i:06d}.json",
                                             "sha256": "f" * 64, "task_count": min(100, total - i * 100)}
                                            for i in range(count)]
                                    for phase, (total, count) in arrays.PHASE_COUNTS.items()}})


def reseal(value):
    return sealed({k: v for k, v in value.items() if k != "identity_sha256"})


def authority_for(plan, enabled=True):
    return sealed({"schema": arrays.AUTHORITY_SCHEMA, "plan_identity_sha256": plan["identity_sha256"],
                   "plan_file_sha256": "1" * 64, "approval_text": "SYNTHETIC TEST AUTHORITY ONLY" if enabled else "",
                   "authorization": {k: enabled for k in ("fits", "scheduler", "production")}})


def site_for(plan, phase="reference"):
    return sealed({"schema": "task10b_morris_live_site_review_v1", "plan_identity_sha256": plan["identity_sha256"],
                   "phase": phase, "scheduler_user": "fxa08040", "partition": "c23ms", "account": "default",
                   "checked_at": utc_now(), "partition_up": True, "allocation_valid": True, "quota_ok": True,
                   "evidence": {"path": "/state/site-evidence.txt", "sha256": "9" * 64},
                   "memory_time_ok": True, "other_running_jobs": 0, "other_pending_jobs": 0,
                   "max_running_jobs": 80, "max_submitted_jobs": 100, "max_array_size": 1001})


class FakeRunner:
    def __init__(self):
        self.commands = []; self.queue = ""; self.accounting = ""; self.response = "7100000;claix\n"
        self.error = None; self.before_submit = None

    def __call__(self, arguments, *, env):
        self.commands.append((arguments, env))
        assert env["PATH"] == arrays.SCHEDULER_PATH
        if arguments[0] == "sbatch":
            if self.before_submit:
                self.before_submit()
            if self.error:
                raise self.error
            return {"returncode": 0, "stdout": self.response, "stderr": ""}
        return {"returncode": 0, "stdout": self.queue if arguments[0] == "squeue" else self.accounting, "stderr": ""}


@pytest.fixture
def rig(tmp_path):
    plan = plan_for(); authority = authority_for(plan); runner = FakeRunner()
    scheduler = arrays.MorrisArraySlurm(plan, authority, plan_path="/state/plan.json", plan_file_sha256="1" * 64,
                                       declaration_path="/state/authority.json", declaration_file_sha256="2" * 64,
                                       runner=runner, state_root=tmp_path / "scheduler",
                                       barrier_reader=lambda plan: sealed({"synthetic_barrier": True}))
    return scheduler, runner, plan, authority


def test_full_array_counts_commands_thread_path_and_no_fit_preparation(rig, constructor_guard):
    scheduler, runner, plan, _ = rig
    assert arrays.validate_plan(plan) is plan
    for phase, (fits, blocks) in arrays.PHASE_COUNTS.items():
        prepared = scheduler.prepare(phase)
        assert prepared["array_tasks"] == blocks
        assert sum(b["task_count"] for b in plan["phase_blocks"][phase]) == fits
        assert scheduler.prepare(phase) == prepared
        command = arrays.submission_command(plan, phase, script_path="/state/results/scheduler/" + phase + ".sh")
        assert f"--array=0-{blocks - 1}%8" in command
        assert {"--cpus-per-task=1", "--mem=8192M", "--time=01:00:00", "--partition=c23ms", "--account=default", "--no-requeue"} <= set(command)
        script = Path(prepared["script"]).read_text()
        assert "/usr/bin/env -i" in script and arrays.SCHEDULER_PATH in script
        assert "--block-id \"$SLURM_ARRAY_TASK_ID\"" in script
        assert "--plan-sha256 " + "1" * 64 in script
        assert "--declaration-sha256 " + "2" * 64 in script
        assert "--phase " + phase in script
        for key in arrays.THREAD_ENV:
            assert key + "=1" in script
        assert 'SLURM_MEM_PER_NODE="${SLURM_MEM_PER_NODE:-}"' in script
    assert not runner.commands and constructor_guard == []


@pytest.mark.parametrize("mutation", [
    lambda p: p["resources"].update(cpus_per_task=2),
    lambda p: p["resources"].update(memory_mib=8193),
    lambda p: p["resources"].update(walltime_seconds=3601),
    lambda p: p["resources"].update(account="other"),
    lambda p: p["resources"].update(partition="other"),
    lambda p: p["limits"].update(max_running_jobs=9),
    lambda p: p["phase_blocks"]["reference"][0].update(block_id=1),
    lambda p: p["phase_blocks"]["candidate"][0].update(path=p["phase_blocks"]["reference"][0]["path"]),
    lambda p: p["phase_blocks"]["reference"][0].update(task_count=101),
])
def test_invalid_resources_partition_and_cross_role_bounds_refused(mutation):
    plan = plan_for(); mutation(plan)
    with pytest.raises(ValueError):
        arrays.validate_plan(reseal(plan))


def test_authority_is_separate_and_local_validation_plan_never_executes():
    plan = plan_for()
    arrays.validate_authority(authority_for(plan, False), plan, "1" * 64)
    with pytest.raises(PermissionError):
        arrays.validate_authority(authority_for(plan, False), plan, "1" * 64, require_authorized=True)
    plan["preparation_mode"] = "validation_only"; plan = reseal(plan)
    with pytest.raises(PermissionError, match="Validation-only"):
        arrays.validate_authority(authority_for(plan), plan, "1" * 64, require_authorized=True)
    authority = authority_for(plan); authority["approval_text"] = ""
    with pytest.raises(PermissionError):
        arrays.validate_authority(reseal(authority), plan, "1" * 64)


def test_intent_precedes_one_shot_dispatch_and_candidates_require_barrier(rig):
    scheduler, runner, plan, _ = rig
    scheduler.prepare("reference")
    runner.before_submit = lambda: read_json(scheduler.root / "reference" / "intent.json")
    receipt = scheduler.submit("reference", site_review=site_for(plan))
    assert receipt["job_id"] == "7100000"
    with pytest.raises(FileExistsError):
        scheduler.submit("reference", site_review=site_for(plan))
    scheduler.prepare("candidate")
    runner.accounting = completed_accounting(plan)
    def absent(plan):
        raise ValueError("missing reference barrier")
    scheduler.barrier_reader = absent
    with pytest.raises(ValueError, match="barrier"):
        scheduler.submit("candidate", site_review=site_for(plan, "candidate"))
    assert not (scheduler.root / "candidate" / "intent.json").exists()
    scheduler.barrier_reader = lambda plan: sealed({"synthetic_barrier": True})
    runner.before_submit = None
    assert scheduler.submit("candidate", site_review=site_for(plan, "candidate"))["phase"] == "candidate"
    assert sum(a[0][0] == "sbatch" for a in runner.commands) == 2


def test_candidate_phase_cannot_overlap_active_reference_array(rig):
    scheduler, runner, plan, _ = rig
    scheduler.prepare("reference"); scheduler.submit("reference", site_review=site_for(plan))
    scheduler.prepare("candidate")
    runner.queue = f"7100000_0|{arrays.job_name(plan, 'reference')}|RUNNING\n"
    with pytest.raises(PermissionError, match="Reference array"):
        scheduler.submit("candidate", site_review=site_for(plan, "candidate"))
    assert not (scheduler.root / "candidate" / "intent.json").exists()
    assert sum(a[0][0] == "sbatch" for a in runner.commands) == 1


@pytest.mark.parametrize("response", ["", "Submitted batch job 7100000\n", "7100000\n7100001\n", "7100000_[0-50]\n"])
def test_ambiguous_dispatch_never_resubmits(rig, response):
    scheduler, runner, plan, _ = rig
    scheduler.prepare("reference"); runner.response = response
    with pytest.raises(ValueError, match="receipt"):
        scheduler.submit("reference", site_review=site_for(plan))
    with pytest.raises(FileExistsError):
        scheduler.submit("reference", site_review=site_for(plan))
    assert len(runner.commands) == 1


def test_lost_dispatch_receipt_is_preserved_and_never_retried(rig):
    scheduler, runner, plan, _ = rig
    scheduler.prepare("reference"); runner.error = OSError("synthetic lost connection")
    with pytest.raises(RuntimeError, match="uncertain"):
        scheduler.submit("reference", site_review=site_for(plan))
    assert (scheduler.root / "reference" / "submission_uncertain.json").exists()
    with pytest.raises(FileExistsError):
        scheduler.submit("reference", site_review=site_for(plan))


@pytest.mark.parametrize("field,value", [("partition_up", False), ("quota_ok", False), ("allocation_valid", False),
                                         ("memory_time_ok", False), ("other_pending_jobs", 24),
                                         ("other_running_jobs", 73), ("max_array_size", 50)])
def test_live_limits_quota_other_jobs_checked_before_dispatch(rig, field, value):
    scheduler, runner, plan, _ = rig
    scheduler.prepare("candidate"); review = site_for(plan, "candidate"); review[field] = value
    with pytest.raises((ValueError, PermissionError)):
        scheduler.submit("candidate", site_review=reseal(review))
    assert not runner.commands


def test_stale_live_review_and_wrong_phase_refused(rig):
    scheduler, runner, plan, _ = rig
    review = site_for(plan); review["checked_at"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    with pytest.raises(ValueError, match="stale"):
        arrays.validate_site_review(reseal(review), plan, "reference")
    with pytest.raises(ValueError, match="plan/phase"):
        arrays.validate_site_review(site_for(plan), plan, "candidate")
    assert not runner.commands


def completed_accounting(plan, *, failed=None):
    name = arrays.job_name(plan, "reference"); rows = []
    for index in range(51):
        state = "FAILED" if index == failed else "COMPLETED"; code = "1:0" if index == failed else "0:0"
        rows += [f"7100000_{index}|{name}|{state}|{code}|", f"7100000_{index}.batch|batch|{state}|{code}|"]
    return "\n".join(rows) + "\n"


def test_complete_missing_duplicate_corrupt_and_failed_accounting(rig):
    scheduler, runner, plan, _ = rig
    scheduler.prepare("reference"); scheduler.submit("reference", site_review=site_for(plan))
    assert scheduler.status("reference")["missing_block_ids"] == list(range(51))
    runner.queue = f"7100000_0|{arrays.job_name(plan, 'reference')}|RUNNING\n"
    assert scheduler.status("reference")["status"] == "active"
    runner.queue = ""; runner.accounting = completed_accounting(plan)
    result = scheduler.status("reference")
    assert result["status"] == "scheduler_completed" and not result["accepted_scientific_records_checked"]
    runner.accounting = completed_accounting(plan, failed=14)
    assert scheduler.status("reference")["failed_block_ids"] == [14]
    runner.accounting += runner.accounting.splitlines()[0] + "\n"
    with pytest.raises(ValueError, match="Duplicate"):
        scheduler.status("reference")
    runner.accounting = completed_accounting(plan).replace("7100000_0|", "7200000_0|", 1)
    with pytest.raises(ValueError, match="Foreign"):
        scheduler.status("reference")


def test_exact_allocation_once_only_and_receipt_race(rig, monkeypatch):
    scheduler, runner, plan, authority = rig
    scheduler.prepare("reference")
    # Map only the plan's fictional Linux output root to this test's local tree.
    real_path = arrays.Path
    monkeypatch.setattr(arrays, "Path", lambda value: scheduler.root.parent if str(value) == "/state/results" else real_path(value))
    monkeypatch.setattr(arrays.sys, "platform", "linux")
    monkeypatch.setattr(arrays.getpass, "getuser", lambda: "fxa08040")
    env = {"SLURM_JOB_ID": "7100001", "SLURM_ARRAY_JOB_ID": "7100000", "SLURM_ARRAY_TASK_ID": "0",
           "SLURM_JOB_NAME": arrays.job_name(plan, "reference"), "SLURM_JOB_USER": "fxa08040", "SLURM_JOB_ACCOUNT": "default",
           "SLURM_JOB_PARTITION": "c23ms", "SLURM_CPUS_PER_TASK": "1", "SLURM_NTASKS": "1", "SLURM_JOB_NUM_NODES": "1",
           "SLURM_MEM_PER_NODE": "8192", "SLURM_RESTART_COUNT": "0"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    claims = []
    def early_worker():
        assert not (scheduler.root / "reference" / "receipt.json").exists()
        claims.append(arrays.verify_array_allocation(plan, "reference", 0, authority, "1" * 64, "2" * 64))
    runner.before_submit = early_worker
    scheduler.submit("reference", site_review=site_for(plan))
    claim = claims[0]
    assert claim["block"]["block_id"] == 0
    with pytest.raises(FileExistsError):
        arrays.verify_array_allocation(plan, "reference", 0, authority, "1" * 64, "2" * 64)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    with pytest.raises(PermissionError, match="allocation"):
        arrays.verify_array_allocation(plan, "reference", 1, authority, "1" * 64, "2" * 64)


def test_site_review_cli_records_actual_evidence_hash_without_dispatch(tmp_path, capsys):
    plan = plan_for(); plan_path = tmp_path / "plan.json"; publish(plan_path, plan)
    evidence = tmp_path / "raw-live-check.txt"; publish(evidence, b"synthetic current site transcript\n")
    review_path = tmp_path / "site-review.json"
    arrays.main(["site-review", "--plan", str(plan_path), "--plan-sha256", digest(plan_path),
                 "--phase", "reference", "--site-review", str(review_path), "--site-evidence", str(evidence),
                 "--partition-up", "--allocation-valid", "--quota-ok", "--memory-time-ok",
                 "--other-running-jobs", "0", "--other-pending-jobs", "0", "--site-max-running-jobs", "80",
                 "--site-max-submitted-jobs", "100", "--site-max-array-size", "1001"])
    review = read_json(review_path)
    assert review["evidence"]["sha256"] == digest(evidence)
    assert review["partition"] == "c23ms" and review["account"] == "default"
    assert review["max_submitted_jobs"] == 100


def test_live_runner_never_dispatches_without_authority():
    plan = plan_for()
    runner = arrays.LiveRunner(plan, authority_for(plan, False), "1" * 64, execute_authorized=False)
    with pytest.raises(PermissionError):
        runner(["sbatch", "unreviewed.sh"], env=arrays.command_environment(plan))


def test_morris_script_and_command_are_byte_identical_to_7045c64():
    """Hashes generated with the unmodified code of commit 7045c64 for this fixed plan."""
    import hashlib, json
    plan = plan_for()
    expected = {"reference": ("70a30f68ebc8f785eb76a909e390e9a0bfa9009b48da2e4fa898d9528ffff5b3",
                              "90deb78a74a7daeea78ad7dc92541305c6d38e262c7e7820b20668a33c1de01f"),
                "candidate": ("e6944eb62ace3d9f34125da80490f635e4b1deb2e0aaf770ce0102e6b8006d45",
                              "2edaac5fc7f950ef88d92d631edaf9208d544cf108d98e8bff948af6d54adfbc")}
    for phase, hashes in expected.items():
        script = arrays.batch_script(plan, phase, plan_path="/state/plan.json", plan_file_sha256="1" * 64,
                                     declaration_path="/state/authority.json", declaration_file_sha256="2" * 64)
        command = arrays.submission_command(plan, phase, script_path="/state/results/scheduler/" + phase + ".sh")
        assert (hashlib.sha256(script if isinstance(script, bytes) else script.encode()).hexdigest(),
                hashlib.sha256(json.dumps(command).encode()).hexdigest()) == hashes


def forgetful(runner, plan, *, user_queue="", user_error="", stderr=arrays.FORGOTTEN_JOB + "\n", returncode=1):
    """squeue --jobs fails like Slurm does for an old job; the full user queue still answers."""
    def call(arguments, *, env):
        runner.commands.append((arguments, env))
        if arguments[0] == "squeue" and any(a.startswith("--jobs=") for a in arguments):
            return {"returncode": returncode, "stdout": "", "stderr": stderr}
        if arguments[0] == "squeue":
            assert "--user=fxa08040" in arguments
            return {"returncode": 1 if user_error else 0, "stdout": user_queue, "stderr": user_error}
        return {"returncode": 0, "stdout": runner.accounting, "stderr": ""}
    return call


def test_forgotten_finished_job_needs_absence_and_complete_accounting(rig):
    scheduler, runner, plan, _ = rig
    scheduler.prepare("reference"); scheduler.submit("reference", site_review=site_for(plan))
    other = "7200000_1|another_job|RUNNING\n"
    runner.accounting = completed_accounting(plan); scheduler.runner = forgetful(runner, plan, user_queue=other)
    assert scheduler.status("reference")["status"] == "scheduler_completed"
    runner.accounting = completed_accounting(plan, failed=3)
    assert scheduler.status("reference")["failed_block_ids"] == [3]
    runner.accounting = "\n".join(completed_accounting(plan).splitlines()[:-2]) + "\n"
    incomplete = scheduler.status("reference")
    assert incomplete["status"] != "scheduler_completed" and incomplete["missing_block_ids"] == [50]
    runner.accounting = completed_accounting(plan)
    scheduler.runner = forgetful(runner, plan, user_queue=other + f"7100000_4|{arrays.job_name(plan, 'reference')}|RUNNING\n")
    assert scheduler.status("reference") == {"status": "active", "blocked": True}


@pytest.mark.parametrize("options", [
    {"stderr": "slurm_load_jobs error: Unable to contact slurm controller\n"},
    {"stderr": arrays.FORGOTTEN_JOB + "\nanother problem\n"}, {"stderr": ""}, {"returncode": 2},
    {"user_error": "slurm_load_jobs error: Socket timed out\n"}, {"user_queue": "unreadable output\n"}])
def test_every_other_squeue_error_blocks(rig, options):
    scheduler, runner, plan, _ = rig
    scheduler.prepare("reference"); scheduler.submit("reference", site_review=site_for(plan))
    runner.accounting = completed_accounting(plan); scheduler.runner = forgetful(runner, plan, **options)
    assert scheduler.status("reference") == {"status": "query_failed", "blocked": True}


def test_case_campaign_arrays_accept_only_the_declared_counts():
    from thesis_AHS.execution import block_campaigns as table
    for campaign_id, options in table.CASE_CAMPAIGNS.items():
        for campaign in options:
            plan = plan_for(); plan.update(schema=table.CASE_SCHEMA, campaign_id=campaign_id, counts=campaign.counts)
            plan["limits"].update(max_fits=campaign.fits, max_jobs=campaign.jobs)
            plan["phase_blocks"] = {phase: [{"block_id": i, "path": f"/state/shards/{phase}_{i:06d}.json", "sha256": "f" * 64,
                                             "task_count": min(100, total - i * 100)} for i in range(count)]
                                    for phase, (total, count) in campaign.phases.items()}
            plan = reseal(plan)
            assert arrays.validate_plan(plan) is plan
            for phase, (_, count) in campaign.phases.items():
                command = arrays.submission_command(plan, phase, script_path="/state/results/scheduler/run.sh")
                assert f"--array=0-{count - 1}%8" in command
                assert {"--cpus-per-task=1", "--mem=8192M", "--time=01:00:00", "--partition=c23ms", "--account=default", "--no-requeue"} <= set(command)
                script = arrays.batch_script(plan, phase, plan_path="/state/plan.json", plan_file_sha256="1" * 64,
                                             declaration_path="/state/authority.json", declaration_file_sha256="2" * 64)
                assert "--phase " + phase in script and '--block-id "$SLURM_ARRAY_TASK_ID"' in script
            changed = deepcopy(plan); changed["counts"]["candidate"] -= 48
            if campaign_id != table.HELDOUT_ID or campaign.candidate == 144:
                with pytest.raises(ValueError, match="Unknown block campaign"):
                    arrays.validate_plan(reseal(changed))
            else:
                with pytest.raises(ValueError):
                    arrays.validate_plan(reseal(changed))
    assert [c.phases for v in table.CASE_CAMPAIGNS.values() for c in v] == [
        {"reference": (48, 1), "candidate": (3072, 31)}, {"reference": (336, 4), "candidate": (240, 3)},
        {"reference": (336, 4), "candidate": (192, 2)}, {"reference": (336, 4), "candidate": (144, 2)},
        {"reference": (2507, 26), "candidate": (3584, 36)}, {"reference": (2524, 26), "candidate": (3584, 36)}]
