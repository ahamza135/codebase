"""Two bounded, non-retry Morris arrays; all preparation is fit/submission free.

The immutable plan owns exact task partitions. A separate authority file records
the later user approval; preparing scripts never grants production authority.
Only explicit ``submit --execute-authorized`` invokes Slurm on Linux. An intent
is published before dispatch and is never replaced, including after uncertainty.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import socket
import sys

from hpc.native_slurm import ACTIVE, TERMINAL, THREAD_ENV
from thesis_AHS.execution.block_campaigns import MORRIS, MORRIS_SCHEMA, campaign_for
from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.storage import read_json, utc_now

PLAN_SCHEMA = MORRIS_SCHEMA
AUTHORITY_SCHEMA = "task10b_full_morris_authority_v1"
SCHEDULER_PATH = "/usr/local_host/bin:/opt/slurm/current/bin:/usr/bin:/bin"
PHASE_COUNTS = MORRIS.phases  # Full Morris; other campaigns: thesis_AHS.execution.block_campaigns
# Slurm's exact answer to squeue --jobs=<id> once it has forgotten a finished job.
FORGOTTEN_JOB = "slurm_load_jobs error: Invalid job id specified"


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Exact SHA256 identity required")
    return value


def _linux_path(value):
    if (not isinstance(value, str) or not value.startswith("/")
            or any(c in value for c in "\r\n\x00") or ".." in PurePosixPath(value).parts):
        raise ValueError("Exact absolute Linux path required")
    return value


def validate_plan(plan, *, linux_paths=False):
    """Check array ceilings/partition metadata without resolving or fitting tasks."""
    check_seal(plan); campaign = campaign_for(plan)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", plan.get("campaign_id", "")):
        raise ValueError("Exact campaign identity required")
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", plan.get("scheduler_user", "")):
        raise ValueError("Exact scheduler owner login required")
    binding = plan["binding"]
    for key in ("source_manifest_sha256", "environment_sha256", "dependency_lock_sha256", "installed_runtime_sha256", "cache_namespace"):
        _sha(binding[key])
    if not re.fullmatch(r"[a-f0-9]{40}", binding.get("source_commit", "")):
        raise ValueError("Reviewed successor source commit required")
    resources, limits = plan["resources"], plan["limits"]
    if resources.get("partition") != "c23ms" or resources.get("account") != "default":
        raise ValueError("Only reviewed c23ms/default resources are permitted")
    for key, ceiling in (("cpus_per_task", 1), ("memory_mib", 8192), ("walltime_seconds", 3600)):
        if type(resources.get(key)) is not int or not 1 <= resources[key] <= ceiling:
            raise ValueError("Resource ceiling exceeded: " + key)
    for key, ceiling in (("max_tasks_per_block", 100), ("max_running_jobs", 8)):
        if type(limits.get(key)) is not int or not 1 <= limits[key] <= ceiling:
            raise ValueError("Array ceiling exceeded: " + key)
    if limits.get("max_fits") != campaign.fits or limits.get("max_jobs") != campaign.jobs or limits["max_tasks_per_block"] != 100:
        raise ValueError("Full reviewed fit/job counts and 100 evaluations per block required")
    paths = plan["paths"]
    for key in ("source_root", "python", "output_root", "declaration", "logs", "cache_root"):
        value = paths.get(key)
        if not isinstance(value, str) or not value or any(c in value for c in "\r\n\x00"):
            raise ValueError("Missing exact plan path: " + key)
        if linux_paths:
            _linux_path(value)
    if binding["cache_namespace"] not in paths["cache_root"]:
        raise ValueError("Source/environment-bound cache namespace required")
    all_paths = []
    if set(plan["phase_blocks"]) != set(PHASE_COUNTS):
        raise ValueError("Separate reference and candidate partitions required")
    for phase, (task_count, job_count) in campaign.phases.items():
        blocks = plan["phase_blocks"][phase]
        if len(blocks) != job_count or sum(b["task_count"] for b in blocks) != task_count:
            raise ValueError("Full phase count/array size mismatch: " + phase)
        for index, block in enumerate(blocks):
            if type(block.get("block_id")) is not int or block["block_id"] != index:
                raise ValueError("Array blocks must be contiguous and zero based")
            if type(block.get("task_count")) is not int or not 1 <= block["task_count"] <= 100:
                raise ValueError("Nonempty bounded block required")
            if block["task_count"] != min(100, task_count - index * 100):
                raise ValueError("Deterministic contiguous full-size blocks required")
            _sha(block["sha256"])
            if linux_paths:
                _linux_path(block["path"])
            all_paths.append(block["path"])
    if len(set(all_paths)) != len(all_paths):
        raise ValueError("Cross-role shard path collision")
    return plan


def validate_authority(authority, plan, plan_file_sha256, *, require_authorized=False):
    """Shared worker/scheduler gate; an authority record never replaces the plan."""
    validate_plan(plan); check_seal(authority); _sha(plan_file_sha256)
    if (authority.get("schema") != AUTHORITY_SCHEMA
            or authority.get("plan_identity_sha256") != plan["identity_sha256"]
            or authority.get("plan_file_sha256") != plan_file_sha256):
        raise ValueError("Authority/immutable plan identity mismatch")
    flags = authority.get("authorization", {})
    if set(flags) != {"fits", "scheduler", "production"} or any(type(v) is not bool for v in flags.values()):
        raise ValueError("Three explicit authority booleans required")
    text = authority.get("approval_text")
    if not isinstance(text, str) or "\x00" in text:
        raise ValueError("Verbatim user approval text required")
    if any(flags.values()) and not text.strip():
        raise PermissionError("Production authority requires actual user approval text")
    if require_authorized and not all(flags.values()):
        raise PermissionError("Explicit full production/fit/scheduler authority is absent")
    if require_authorized and plan.get("preparation_mode") != "runtime_bound":
        raise PermissionError("Validation-only plans cannot execute; actual Linux runtime binding required")
    return authority


def command_environment(plan):
    """Exact process environment, including the reviewed CLAIX scheduler PATH."""
    validate_plan(plan)
    paths = plan["paths"]; cache = paths["cache_root"]
    return {"PATH": SCHEDULER_PATH, "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TZ": "UTC",
            "PYTHONPATH": paths["source_root"], "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg", "QT_QPA_PLATFORM": "offscreen", "PYVISTA_OFF_SCREEN": "true", "PYTHONUNBUFFERED": "1",
            "HOME": cache + "/home", "TMPDIR": cache + "/tmp", "TEMP": cache + "/tmp", "TMP": cache + "/tmp",
            "MPLCONFIGDIR": cache + "/matplotlib", "XDG_CACHE_HOME": cache + "/xdg", "PIP_CACHE_DIR": cache + "/pip", **THREAD_ENV}


def _phase(plan, phase):
    validate_plan(plan)
    if phase not in PHASE_COUNTS:
        raise ValueError("Exact reference or candidate phase required")
    return plan["phase_blocks"][phase]


def job_name(plan, phase):
    _phase(plan, phase)
    return "n10bm-" + plan["campaign_id"] + "-" + phase


def batch_script(plan, phase, *, plan_path, plan_file_sha256, declaration_path, declaration_file_sha256):
    """Render the actual env-i worker invocation; no shell-supplied task selection."""
    blocks = _phase(plan, phase); validate_plan(plan, linux_paths=True)
    for value in (plan_path, declaration_path):
        _linux_path(value)
    for value in (plan_file_sha256, declaration_file_sha256):
        _sha(value)
    if declaration_path != plan["paths"]["declaration"]:
        raise ValueError("Exact plan-bound declaration path required")
    command = [plan["paths"]["python"], "-B", "-m", "thesis_AHS.execution.native_morris_blocks", "run",
               "--plan", plan_path, "--plan-sha256", plan_file_sha256,
               "--declaration", declaration_path, "--declaration-sha256", declaration_file_sha256,
               "--phase", phase, "--execute-authorized"]
    controls = command_environment(plan)
    environment = shlex.join(["/usr/bin/env", "-i", *[k + "=" + v for k, v in controls.items()]])
    evidence_names = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NAME",
                      "SLURM_JOB_USER", "SLURM_JOB_ACCOUNT", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK",
                      "SLURM_NTASKS", "SLURM_JOB_NUM_NODES", "SLURM_MEM_PER_NODE", "SLURM_RESTART_COUNT")
    evidence = "".join(' ' + key + '="${' + key + ':-}"' for key in evidence_names)
    checks = ('[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]\n'
              '[[ ${SLURM_ARRAY_JOB_ID:-} =~ ^[0-9]+$ ]]\n'
              '[[ ${SLURM_ARRAY_TASK_ID:-} =~ ^(0|[1-9][0-9]*)$ ]]\n'
              f'(( SLURM_ARRAY_TASK_ID < {len(blocks)} ))\n'
              '[[ ${SLURM_JOB_NAME:-} == ' + shlex.quote(job_name(plan, phase)) + ' ]]\n')
    return ("#!/bin/bash\nset -euo pipefail\n" + checks
            + "export PATH=" + shlex.quote(SCHEDULER_PATH) + "\n"
            + "cd -- " + shlex.quote(plan["paths"]["source_root"]) + "\n"
            + "exec " + environment + evidence + " " + shlex.join(command)
            + ' --block-id "$SLURM_ARRAY_TASK_ID"\n')


def submission_command(plan, phase, *, script_path):
    blocks = _phase(plan, phase); validate_plan(plan, linux_paths=True); _linux_path(script_path)
    r = plan["resources"]; paths = plan["paths"]; name = job_name(plan, phase)
    seconds = r["walltime_seconds"]
    return ["sbatch", "--parsable", "--export=NONE", "--nodes=1", "--ntasks=1", "--cpus-per-task=1",
            "--mem=" + str(r["memory_mib"]) + "M", "--time=" + f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}",
            "--partition=" + r["partition"], "--account=" + r["account"], "--job-name=" + name,
            f"--array=0-{len(blocks) - 1}%{plan['limits']['max_running_jobs']}", "--chdir=" + paths["source_root"],
            "--output=" + paths["logs"] + "/" + name + "-%A_%a.out",
            "--error=" + paths["logs"] + "/" + name + "-%A_%a.err", "--open-mode=append", "--no-requeue", script_path]


def validate_site_review(review, plan, phase, *, now=None):
    """Require fresh operator-recorded live limits/quota; this performs no query."""
    check_seal(review); _phase(plan, phase)
    if (review.get("schema") != "task10b_morris_live_site_review_v1"
            or review.get("plan_identity_sha256") != plan["identity_sha256"] or review.get("phase") != phase
            or review.get("scheduler_user") != plan["scheduler_user"]
            or review.get("partition") != plan["resources"]["partition"] or review.get("account") != plan["resources"]["account"]):
        raise ValueError("Live site review is bound to this exact plan/phase/account")
    evidence = review.get("evidence", {})
    if not isinstance(evidence.get("path"), str) or not evidence["path"]:
        raise ValueError("Recorded raw live resource/quota/job evidence required")
    _sha(evidence.get("sha256"))
    try:
        checked = datetime.fromisoformat(review["checked_at"].replace("Z", "+00:00"))
        current = now or datetime.now(timezone.utc)
        age = (current - checked).total_seconds()
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Fresh timestamped live review required") from error
    if not 0 <= age <= 3600:
        raise ValueError("Live site/resource/quota review is stale or future dated")
    for key in ("partition_up", "allocation_valid", "quota_ok", "memory_time_ok"):
        if review.get(key) is not True:
            raise PermissionError("Live prerequisite is not verified: " + key)
    for key in ("other_running_jobs", "other_pending_jobs", "max_running_jobs", "max_submitted_jobs", "max_array_size"):
        if type(review.get(key)) is not int or review[key] < 0:
            raise ValueError("Exact live job/array limits and current counts required")
    if (review["other_running_jobs"] + plan["limits"]["max_running_jobs"] > review["max_running_jobs"]
            or review["other_running_jobs"] + review["other_pending_jobs"] + len(plan["phase_blocks"][phase]) > review["max_submitted_jobs"]
            or len(plan["phase_blocks"][phase]) > review["max_array_size"]):
        raise PermissionError("Full phase exceeds reviewed remaining live job/array limits")
    return review


class LiveRunner:
    """No subprocess except after an explicit authority check on each call."""
    def __init__(self, plan, authority, plan_sha256, *, execute_authorized=False):
        self.plan, self.authority = deepcopy(plan), deepcopy(authority)
        self.plan_sha256, self.enabled = plan_sha256, execute_authorized

    def ensure_authorized(self):
        validate_plan(self.plan, linux_paths=True)
        validate_authority(self.authority, self.plan, self.plan_sha256, require_authorized=True)
        if not self.enabled or os.name == "nt":
            raise PermissionError("Explicit authorized Linux execution required")

    def __call__(self, arguments, *, env):
        self.ensure_authorized()
        if arguments[0] not in {"sbatch", "squeue", "sacct"} or env != command_environment(self.plan):
            raise PermissionError("Only exact reviewed scheduler commands/environment are allowed")
        result = subprocess.run(arguments, env=env, text=True, capture_output=True, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


class MorrisArraySlurm:
    """One immutable dispatch per phase; no automatic retry/recovery API."""
    def __init__(self, plan, authority, *, plan_path, plan_file_sha256, declaration_path,
                 declaration_file_sha256, runner=None, state_root=None, barrier_reader=None):
        validate_plan(plan); validate_authority(authority, plan, plan_file_sha256)
        _sha(declaration_file_sha256)
        self.plan, self.authority = deepcopy(plan), deepcopy(authority)
        self.plan_path, self.plan_sha256 = str(plan_path), plan_file_sha256
        self.declaration_path, self.declaration_sha256 = str(declaration_path), declaration_file_sha256
        self.root = Path(state_root or Path(plan["paths"]["output_root"]) / "scheduler")
        self.runner, self.barrier_reader = runner, barrier_reader

    def _barrier(self):
        if self.barrier_reader is not None:
            return self.barrier_reader(self.plan)
        from thesis_AHS.execution.native_morris_blocks import read_reference_barrier
        return read_reference_barrier(self.plan)

    def script(self, phase):
        return batch_script(self.plan, phase, plan_path=self.plan_path, plan_file_sha256=self.plan_sha256,
                            declaration_path=self.declaration_path, declaration_file_sha256=self.declaration_sha256)

    def prepare(self, phase):
        """Publish immutable reviewed bytes; no fit authority or scheduler query."""
        _phase(self.plan, phase)
        path = self.root / (phase + ".sh"); payload = self.script(phase).encode("utf-8")
        try:
            publish(path, payload)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError("Existing phase script differs from exact reviewed invocation")
        return {"phase": phase, "array_tasks": len(self.plan["phase_blocks"][phase]),
                "script": str(path), "script_sha256": digest(path), "submission_enabled": False}

    def _call(self, arguments):
        if self.runner is None:
            raise PermissionError("No scheduler runner: preparation only")
        result = self.runner(arguments, env=command_environment(self.plan))
        if (not isinstance(result, dict) or set(result) != {"returncode", "stdout", "stderr"}
                or type(result["returncode"]) is not int or any(not isinstance(result[k], str) for k in ("stdout", "stderr"))):
            raise ValueError("Malformed scheduler command result")
        return result

    def submit(self, phase, *, site_review):
        """No-clobber intent precedes dispatch; ambiguous/failed receipt blocks rerun."""
        _phase(self.plan, phase)
        validate_authority(self.authority, self.plan, self.plan_sha256, require_authorized=True)
        validate_site_review(site_review, self.plan, phase)
        if phase == "candidate" and self.status("reference")["status"] != "scheduler_completed":
            raise PermissionError("Reference array must be scheduler complete before the candidate phase")
        barrier = self._barrier() if phase == "candidate" else None
        if isinstance(self.runner, LiveRunner):
            self.runner.ensure_authorized()
            from thesis_AHS.execution.native_morris_blocks import verify_plan_runtime
            verify_plan_runtime(self.plan)
            if digest(site_review["evidence"]["path"]) != site_review["evidence"]["sha256"]:
                raise ValueError("Recorded live site/quota/job evidence bytes changed")
            if digest(self.plan_path) != self.plan_sha256 or read_json(self.plan_path) != self.plan:
                raise ValueError("Immutable plan bytes changed")
            if digest(self.declaration_path) != self.declaration_sha256 or read_json(self.declaration_path) != self.authority:
                raise ValueError("Immutable authority bytes changed")
        if self.runner is None:
            raise PermissionError("No scheduler runner: preparation only")
        script = self.root / (phase + ".sh")
        if not script.exists() or script.read_bytes() != self.script(phase).encode("utf-8"):
            raise ValueError("Published phase script must match reviewed worker command")
        script_path = str(PurePosixPath(self.plan["paths"]["output_root"]) / "scheduler" / (phase + ".sh"))
        command = submission_command(self.plan, phase, script_path=script_path)
        # All concurrent submitters claim the same exact path. Even a failed or
        # uncertain sbatch can never free this one-shot phase dispatch slot.
        record = sealed({"schema": "task10b_morris_array_intent_v1", "phase": phase,
                         "plan_identity_sha256": self.plan["identity_sha256"], "plan_file_sha256": self.plan_sha256,
                         "authority_file_sha256": self.declaration_sha256, "script_sha256": digest(script),
                         "site_review": site_review, "reference_barrier_sha256": barrier["identity_sha256"] if barrier else None,
                         "job_name": job_name(self.plan, phase), "command": command, "created_at": utc_now()})
        directory = self.root / phase
        publish(directory / "intent.json", record)
        try:
            response = self._call(command)
            publish(directory / "submission_response.json", response)
        except Exception as error:
            publish(directory / "submission_uncertain.json", {"type": type(error).__name__, "message": str(error)})
            raise RuntimeError("Array submission uncertain; inspect exact accounting, never resubmit") from error
        match = re.fullmatch(r"([0-9]+)(?:;([A-Za-z0-9_.-]+))?\s*", response["stdout"])
        if response["returncode"] or not match:
            raise ValueError("Failed/malformed array receipt; intent remains blocked, never resubmit")
        receipt = sealed({"intent_sha256": record["identity_sha256"], "phase": phase,
                          "job_id": match[1], "cluster": match[2], "job_name": record["job_name"]})
        early = directory / "worker_array_receipt.json"
        if early.exists():
            worker = read_json(early); check_seal(worker)
            if (worker["intent_sha256"] != record["identity_sha256"] or worker["job_id"] != receipt["job_id"]
                    or worker["job_name"] != receipt["job_name"]):
                raise ValueError("Worker-startup array identity differs from sbatch receipt")
        publish(directory / "receipt.json", receipt)
        return receipt

    def status(self, phase):
        """Query every exact array task/step; absent squeue alone proves nothing."""
        blocks = _phase(self.plan, phase)
        validate_authority(self.authority, self.plan, self.plan_sha256, require_authorized=True)
        directory = self.root / phase
        intent, receipt = read_json(directory / "intent.json"), read_json(directory / "receipt.json")
        check_seal(intent); check_seal(receipt)
        if (intent["plan_identity_sha256"] != self.plan["identity_sha256"]
                or receipt["intent_sha256"] != intent["identity_sha256"]
                or receipt["job_name"] != job_name(self.plan, phase)):
            raise ValueError("Foreign scheduler intent/receipt")
        job = receipt["job_id"]
        if not re.fullmatch(r"[0-9]+", job):
            raise ValueError("Exact scheduler array job ID required")
        q = self._call(["squeue", "--array", "--noheader", "--format=%i|%128j|%T", "--jobs=" + job, "--user=" + self.plan["scheduler_user"]])
        forgotten = (q["returncode"] == 1 and not q["stdout"].strip() and q["stderr"].strip() == FORGOTTEN_JOB)
        user_queue = self._call(["squeue", "--array", "--noheader", "--format=%i|%128j|%T",
                                 "--user=" + self.plan["scheduler_user"]]) if forgotten else None
        # JobID preserves array_jobid_taskid. JobIDRaw can expose a different
        # underlying numeric allocation ID and cannot bind the block index.
        a = self._call(["sacct", "--noheader", "--parsable2", "--format=JobID%64,JobName%128,State%32,ExitCode%32", "--duplicates",
                        "--starttime=" + intent["created_at"][:19], "--jobs=" + job, "--user=" + self.plan["scheduler_user"]])
        evidence = sealed({"intent_sha256": intent["identity_sha256"], "squeue": q, "sacct": a,
                           **({"squeue_user": user_queue} if forgotten else {})})
        path = directory / "polls" / (evidence["identity_sha256"] + ".json")
        try:
            publish(path, evidence)
        except FileExistsError:
            if read_json(path) != evidence:
                raise ValueError("Scheduler evidence collision")
        # Only the exact forgotten-job answer is replaced by the complete user queue,
        # where this job must be absent. Accounting below must still prove completion.
        if forgotten:
            lines = [line.strip() for line in user_queue["stdout"].splitlines() if line.strip()]
            if (user_queue["returncode"] or user_queue["stderr"].strip()
                    or any(not re.fullmatch(r"[0-9]+[^|]*\|[^|]*\|[^|]+", line) for line in lines)):
                return {"status": "query_failed", "blocked": True}
            if any(re.match(job + r"(?![0-9])", line) for line in lines):
                return {"status": "active", "blocked": True}
        if (q["returncode"] and not forgotten) or a["returncode"]:
            return {"status": "query_failed", "blocked": True}
        queue = [] if forgotten else _array_rows(q["stdout"], job, len(blocks), job_name(self.plan, phase))
        if queue:
            return {"status": "active", "blocked": True}
        rows = _array_rows(a["stdout"], job, len(blocks), job_name(self.plan, phase), accounting=True)
        if any(r["state"] in ACTIVE for r in rows):
            return {"status": "active", "blocked": True}
        tasks = {r["index"]: r for r in rows if r["index"] is not None and r["step"] is None}
        missing = [i for i in range(len(blocks)) if i not in tasks]
        if missing:
            return {"status": "accounting_delayed_or_unknown", "blocked": True, "missing_block_ids": missing}
        missing_batch = [i for i in range(len(blocks)) if not any(r["index"] == i and r["step"] == "batch" for r in rows)]
        if missing_batch:
            return {"status": "batch_accounting_delayed", "blocked": True, "missing_block_ids": missing_batch}
        failed = sorted({r["index"] for r in rows if r["index"] is not None and (r["state"] != "COMPLETED" or r["exit_code"] != "0:0")})
        parent_failed = any(r["index"] is None and (r["state"] != "COMPLETED" or r["exit_code"] != "0:0") for r in rows)
        return {"status": "terminal_failure" if failed or parent_failed else "scheduler_completed",
                "blocked": bool(failed or parent_failed), "failed_block_ids": failed,
                "scheduler_only": True, "accepted_scientific_records_checked": False,
                "job_id": job, "array_tasks": len(blocks), "evidence_sha256": evidence["identity_sha256"]}


def _array_rows(text, job, count, name, *, accounting=False):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [v.strip() for v in line.rstrip("|").split("|")]
        if len(fields) != (4 if accounting else 3):
            raise ValueError("Malformed array accounting transcript")
        match = re.fullmatch(re.escape(job) + r"(?:_([0-9]+))?(?:\.(batch|extern))?", fields[0])
        if not match or (match[2] is not None and match[1] is None):
            raise ValueError("Foreign or ambiguous array job/step identity")
        index = int(match[1]) if match[1] is not None else None
        step = match[2]
        if index is not None and not 0 <= index < count:
            raise ValueError("Out-of-range scheduler block identity")
        if fields[1] != (step or name):
            raise ValueError("Scheduler job name differs from bound phase")
        state = fields[2].split()[0].rstrip("+")
        if state not in ACTIVE | TERMINAL:
            raise ValueError("Unknown scheduler state")
        if accounting and not re.fullmatch(r"[0-9]+:[0-9]+", fields[3]):
            raise ValueError("Invalid scheduler exit code")
        rows.append({"job_id": fields[0], "index": index, "step": step, "state": state,
                     **({"exit_code": fields[3]} if accounting else {})})
    if len({r["job_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate scheduler task/step rows")
    return rows


def verify_array_allocation(plan, phase, block_id, declaration, plan_file_sha256, declaration_file_sha256):
    """Verify/claim one exact array block before native imports or task attempts.

    No Slurm commands run here. The exact dispatch intent binds resources and
    walltime; Slurm's exported allocation evidence also checks owner, account,
    partition, one node/task/core and requested memory. A worker can start before
    sbatch's receipt is written: its separate immutable array receipt must later
    agree, and the per-block start marker still makes reentry impossible.
    """
    blocks = _phase(plan, phase)
    validate_authority(declaration, plan, plan_file_sha256, require_authorized=True)
    _sha(declaration_file_sha256)
    if sys.platform != "linux" or getpass.getuser() != plan["scheduler_user"]:
        raise PermissionError("Reviewed Linux allocation and exact scheduler owner required")
    if type(block_id) is not int or not 0 <= block_id < len(blocks):
        raise ValueError("Exact bounded block ID required")
    allocation = {key: os.environ.get(key, "") for key in (
        "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NAME",
        "SLURM_JOB_USER", "SLURM_JOB_ACCOUNT", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK",
        "SLURM_NTASKS", "SLURM_JOB_NUM_NODES", "SLURM_MEM_PER_NODE", "SLURM_RESTART_COUNT")}
    for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID"):
        if not re.fullmatch(r"[0-9]+", allocation[key]):
            raise PermissionError("Exact numeric Slurm job/array IDs required")
    expected = {"SLURM_ARRAY_TASK_ID": str(block_id), "SLURM_JOB_NAME": job_name(plan, phase),
                "SLURM_JOB_USER": plan["scheduler_user"], "SLURM_JOB_ACCOUNT": plan["resources"]["account"],
                "SLURM_JOB_PARTITION": plan["resources"]["partition"], "SLURM_CPUS_PER_TASK": "1",
                "SLURM_NTASKS": "1", "SLURM_JOB_NUM_NODES": "1", "SLURM_MEM_PER_NODE": str(plan["resources"]["memory_mib"])}
    if any(allocation[key] != value for key, value in expected.items()) or allocation["SLURM_RESTART_COUNT"] not in {"", "0"}:
        raise PermissionError("Array allocation/owner/resources mismatch or forbidden restart")
    directory = Path(plan["paths"]["output_root"]) / "scheduler" / phase
    intent = read_json(directory / "intent.json"); check_seal(intent)
    if (intent.get("schema") != "task10b_morris_array_intent_v1" or intent.get("phase") != phase
            or intent.get("plan_identity_sha256") != plan["identity_sha256"]
            or intent.get("plan_file_sha256") != plan_file_sha256
            or intent.get("authority_file_sha256") != declaration_file_sha256
            or intent.get("job_name") != allocation["SLURM_JOB_NAME"]):
        raise ValueError("Array worker/declaration/dispatch intent mismatch")
    script = directory.parent / (phase + ".sh")
    script_path = str(PurePosixPath(plan["paths"]["output_root"]) / "scheduler" / (phase + ".sh"))
    if digest(script) != intent["script_sha256"] or intent.get("command") != submission_command(plan, phase, script_path=script_path):
        raise ValueError("Array batch script changed after immutable dispatch")
    if phase == "candidate":
        from thesis_AHS.execution.native_morris_blocks import read_reference_barrier
        if read_reference_barrier(plan)["identity_sha256"] != intent["reference_barrier_sha256"]:
            raise ValueError("Candidate dispatch reference barrier changed")
    receipt_path = directory / "receipt.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path); check_seal(receipt)
        if (receipt["intent_sha256"] != intent["identity_sha256"] or receipt["job_name"] != allocation["SLURM_JOB_NAME"]
                or receipt["job_id"] != allocation["SLURM_ARRAY_JOB_ID"]):
            raise ValueError("Array allocation differs from immutable sbatch receipt")
    shared = sealed({"intent_sha256": intent["identity_sha256"], "job_name": allocation["SLURM_JOB_NAME"],
                     "job_id": allocation["SLURM_ARRAY_JOB_ID"]})
    try:
        publish(directory / "worker_array_receipt.json", shared)
    except FileExistsError:
        if read_json(directory / "worker_array_receipt.json") != shared:
            raise ValueError("Conflicting array workers/receipt")
    claim = sealed({"schema": "task10b_morris_array_block_start_v1", "intent_sha256": intent["identity_sha256"],
                    "block": blocks[block_id], "allocation": allocation,
                    "pid": os.getpid(), "hostname": socket.gethostname(), "created_at": utc_now()})
    publish(directory / "workers" / f"block_{block_id:06d}" / "started.json", claim)
    return claim


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "submit", "status", "authority", "site-review"))
    parser.add_argument("--plan", required=True); parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--declaration"); parser.add_argument("--declaration-sha256")
    parser.add_argument("--phase", choices=tuple(PHASE_COUNTS)); parser.add_argument("--site-review")
    parser.add_argument("--approval-text-file"); parser.add_argument("--enable-production", action="store_true")
    parser.add_argument("--site-evidence")
    for key in ("partition-up", "allocation-valid", "quota-ok", "memory-time-ok"):
        parser.add_argument("--" + key, action="store_true")
    for key in ("other-running-jobs", "other-pending-jobs", "site-max-running-jobs", "site-max-submitted-jobs", "site-max-array-size"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--execute-authorized", action="store_true"); parser.add_argument("--report")
    args = parser.parse_args(argv)
    if digest(args.plan) != args.plan_sha256:
        raise ValueError("Immutable plan file hash mismatch")
    plan = read_json(args.plan); validate_plan(plan)
    if args.action == "site-review":
        if not args.phase or not args.site_review or not args.site_evidence:
            raise ValueError("Exact phase, site review destination and raw measured evidence file required")
        result = sealed({"schema": "task10b_morris_live_site_review_v1", "plan_identity_sha256": plan["identity_sha256"],
                         "phase": args.phase, "scheduler_user": plan["scheduler_user"],
                         "partition": plan["resources"]["partition"], "account": plan["resources"]["account"],
                         "checked_at": utc_now(), "evidence": {"path": str(Path(args.site_evidence).resolve()), "sha256": digest(args.site_evidence)},
                         **{key: getattr(args, key) for key in ("partition_up", "allocation_valid", "quota_ok", "memory_time_ok", "other_running_jobs", "other_pending_jobs")},
                         "max_running_jobs": args.site_max_running_jobs,
                         "max_submitted_jobs": args.site_max_submitted_jobs, "max_array_size": args.site_max_array_size})
        validate_site_review(result, plan, args.phase)
        publish(args.site_review, result)
    elif args.action == "authority":
        if not args.declaration:
            raise ValueError("Exact authority destination required")
        text = Path(args.approval_text_file).read_text(encoding="utf-8") if args.approval_text_file else ""
        result = sealed({"schema": AUTHORITY_SCHEMA, "plan_identity_sha256": plan["identity_sha256"],
                         "plan_file_sha256": args.plan_sha256, "approval_text": text,
                         "authorization": {k: args.enable_production for k in ("fits", "scheduler", "production")}})
        validate_authority(result, plan, args.plan_sha256)
        publish(args.declaration, result)
    else:
        if not args.phase or not args.declaration or digest(args.declaration) != args.declaration_sha256:
            raise ValueError("Exact phase and immutable authority file hash required")
        authority = read_json(args.declaration)
        runner = (LiveRunner(plan, authority, args.plan_sha256, execute_authorized=args.execute_authorized)
                  if args.action in {"submit", "status"} else None)
        scheduler = MorrisArraySlurm(plan, authority, plan_path=args.plan, plan_file_sha256=args.plan_sha256,
                                    declaration_path=args.declaration, declaration_file_sha256=args.declaration_sha256, runner=runner)
        if args.action == "prepare":
            result = scheduler.prepare(args.phase)
        elif args.action == "submit":
            if not args.site_review:
                raise ValueError("Fresh exact live resource/quota review file required")
            result = scheduler.submit(args.phase, site_review=read_json(args.site_review))
        else:
            result = scheduler.status(args.phase)
    if args.report:
        publish(args.report, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
