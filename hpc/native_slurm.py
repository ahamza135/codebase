"""Bounded native Slurm chunks with append-only intent and accounting evidence.

One batch job executes a chunk sequentially. There is deliberately no retry or
cancel API: uncertain allocations and failed jobs require separate human review.
No command runs unless a runner is supplied; the subprocess runner additionally
requires an immutable authorised declaration and an explicit execution flag.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import socket
import subprocess
import uuid

from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import read_json, utc_now

CHUNK_SCHEMA = "task10b_native_chunk_v1"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING", "STAGE_OUT"}
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")}


def _absolute(value):
    if not isinstance(value, str) or not value.startswith("/") or "\n" in value or "\r" in value or "\x00" in value or ".." in PurePosixPath(value).parts:
        raise ValueError("An exact absolute Linux path is required")
    return value


def _resource_check(declaration):
    check_seal(declaration)
    if declaration.get("schema") != "task10b_native_launch_v1" or declaration.get("scope") not in {"native_pilot", "native_morris_pilot", "native_production"}:
        raise ValueError("Unknown native launch declaration")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", declaration.get("campaign_id", "")):
        raise ValueError("Invalid campaign ID")
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", declaration.get("scheduler_user", "")):
        raise ValueError("Exact scheduler owner login required")
    resources = declaration["resources"]; limits = declaration["limits"]
    for key in ("partition", "account"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", resources.get(key, "")):
            raise ValueError("Explicit reviewed partition and account required")
    for key, ceiling in (("cpus_per_task", 1), ("memory_mib", 65536), ("walltime_seconds", 86400)):
        if type(resources.get(key)) is not int or not 1 <= resources[key] <= ceiling:
            raise ValueError("Resource ceiling exceeded: " + key)
    for key in ("max_jobs", "max_fits", "max_tasks_per_chunk"):
        if type(limits.get(key)) is not int or limits[key] < 1:
            raise ValueError("Positive exact resource/fit limits required")
    if limits.get("max_running_jobs") != 1 or limits["max_tasks_per_chunk"] > 20:
        raise ValueError("Only one sequential bounded chunk may be active")
    if declaration["scope"] == "native_pilot" and (limits["max_fits"] > 14 or limits["max_jobs"] > 14):
        raise ValueError("Pilot budget is at most 14 fits/jobs")
    if declaration["scope"] == "native_morris_pilot" and (limits["max_fits"] > 512 or limits["max_jobs"] > 512):
        raise ValueError("Real Morris pilot exceeds 256 candidates plus at most 256 references")
    if limits["max_fits"] < len(declaration["tasks"]):
        raise ValueError("Declared tasks exceed the fit budget")
    for key in ("source_root", "python", "output_root", "declaration", "chunk_root", "logs", "cache_root"):
        _absolute(declaration["paths"][key])
    for key in ("source_manifest_sha256", "environment_sha256"):
        if not re.fullmatch(r"[a-f0-9]{64}", declaration.get(key, "")):
            raise ValueError("Missing exact source/environment identity")
    hashes = declaration["catalog_sha256"]
    if not isinstance(hashes, list) or not hashes or any(not re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
        raise ValueError("Exact catalog identities required")
    tasks = declaration["tasks"]
    if len({content_hash(t) for t in tasks}) != len(tasks):
        raise ValueError("Duplicate declared task")
    for task in tasks:
        if type(task.get("catalog_index")) is not int or not 0 <= task["catalog_index"] < len(hashes) or task.get("kind") not in {"reference", "candidate"}:
            raise ValueError("Invalid declared catalog task")


def validate_chunk(chunk, declaration):
    """Check immutable selection and budgets; this grants no execution authority."""
    _resource_check(declaration); check_seal(chunk)
    keys = ("campaign_id", "catalog_sha256", "source_manifest_sha256", "environment_sha256")
    if chunk.get("schema") != CHUNK_SCHEMA or any(chunk.get(k) != declaration[k] for k in keys) or chunk.get("declaration_sha256") != declaration["identity_sha256"]:
        raise ValueError("Chunk/declaration identity mismatch")
    if type(chunk.get("chunk_index")) is not int or chunk["chunk_index"] < 1 or chunk["phase"] not in {"reference", "candidate"}:
        raise ValueError("Invalid chunk identity/phase")
    tasks = chunk["tasks"]
    if not tasks or len(tasks) > declaration["limits"]["max_tasks_per_chunk"] or len({content_hash(t) for t in tasks}) != len(tasks):
        raise ValueError("Empty, repeated, or over-budget chunk")
    if any(t not in declaration["tasks"] or t["kind"] != chunk["phase"] for t in tasks):
        raise ValueError("Undeclared/mixed-phase chunk task")
    return chunk


def command_environment(declaration):
    """Small process-local environment; never inherit Python/module/LD overrides."""
    paths = declaration["paths"]
    return {"PATH": "/usr/local_host/bin:/opt/slurm/current/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TZ": "UTC",
            "PYTHONPATH": paths["source_root"], "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg", "QT_QPA_PLATFORM": "offscreen", "PYVISTA_OFF_SCREEN": "true", "PYTHONUNBUFFERED": "1",
            "HOME": paths["cache_root"] + "/home", "TMPDIR": paths["cache_root"] + "/tmp",
            "TEMP": paths["cache_root"] + "/tmp", "TMP": paths["cache_root"] + "/tmp",
            "MPLCONFIGDIR": paths["cache_root"] + "/matplotlib", "XDG_CACHE_HOME": paths["cache_root"] + "/xdg",
            "PIP_CACHE_DIR": paths["cache_root"] + "/pip", **THREAD_ENV}


def batch_script(declaration, chunk, *, declaration_file_sha256, chunk_file_sha256):
    validate_chunk(chunk, declaration)
    p = declaration["paths"]
    chunk_path = str(PurePosixPath(p["chunk_root"]) / f"chunk_{chunk['chunk_index']:06d}.json")
    arguments = [p["python"], "-B", "-m", "thesis_AHS.execution.native_campaign_worker",
                 "--declaration", p["declaration"], "--declaration-sha256", declaration_file_sha256,
                 "--chunk", chunk_path, "--chunk-sha256", chunk_file_sha256, "--execute-authorized"]
    if any(not re.fullmatch(r"[a-f0-9]{64}", v) for v in (declaration_file_sha256, chunk_file_sha256)):
        raise ValueError("Exact raw launch/chunk file hashes required")
    exports = "\n".join("export " + k + "=" + shlex.quote(v) for k, v in command_environment(declaration).items())
    # env -i applies to the actual worker. No scheduler state/credentials or user
    # site customisation is inherited. Slurm IDs are passed solely as evidence.
    env_args = ["env", "-i", *[k + "=" + v for k, v in command_environment(declaration).items()]]
    checks = "[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]\n[[ ${SLURM_JOB_NAME:-} =~ ^n10b-[A-Za-z0-9_-]+-[a-f0-9]{16}$ ]]\n"
    command = shlex.join(env_args) + ' SLURM_JOB_ID="$SLURM_JOB_ID" SLURM_JOB_NAME="$SLURM_JOB_NAME" ' + shlex.join(arguments)
    return "#!/bin/bash\nset -euo pipefail\n" + checks + exports + "\ncd -- " + shlex.quote(p["source_root"]) + "\nexec " + command + "\n"


def submission_command(declaration, chunk, *, job_name, script_path):
    validate_chunk(chunk, declaration); _absolute(script_path)
    if not re.fullmatch(r"n10b-[A-Za-z0-9_-]+-[a-f0-9]{16}", job_name):
        raise ValueError("Unique bounded job name required")
    r = declaration["resources"]; p = declaration["paths"]
    return ["sbatch", "--parsable", "--export=NONE", "--nodes=1", "--ntasks=1", "--cpus-per-task=1",
            "--mem=" + str(r["memory_mib"]) + "M", "--time=" + f"{r['walltime_seconds'] // 3600:02d}:{r['walltime_seconds'] % 3600 // 60:02d}:{r['walltime_seconds'] % 60:02d}",
            "--partition=" + r["partition"], "--account=" + r["account"], "--job-name=" + job_name,
            "--chdir=" + p["source_root"], "--output=" + p["logs"] + "/" + job_name + "-%j.out",
            "--error=" + p["logs"] + "/" + job_name + "-%j.err", "--open-mode=append", "--no-requeue", script_path]


def prepare_artifacts(declaration, chunk):
    """Publish an inspectable immutable batch script/chunk; never allocate work."""
    validate_chunk(chunk, declaration)
    declaration_path = Path(declaration["paths"]["declaration"])
    if read_json(declaration_path) != declaration:
        raise ValueError("Published declaration differs")
    base = Path(declaration["paths"]["chunk_root"]) / f"chunk_{chunk['chunk_index']:06d}"
    chunk_path = base.with_suffix(".json"); script_path = base.with_suffix(".sh")
    try:
        publish(chunk_path, chunk)
    except FileExistsError:
        if read_json(chunk_path) != chunk:
            raise ValueError("Existing chunk path has another selection")
    script = batch_script(declaration, chunk, declaration_file_sha256=digest(declaration_path), chunk_file_sha256=digest(chunk_path)).encode("utf-8")
    try:
        publish(script_path, script)
    except FileExistsError:
        if script_path.read_bytes() != script:
            raise ValueError("Existing batch script differs")
    return {"chunk_path": str(chunk_path), "chunk_file_sha256": digest(chunk_path), "script_path": str(script_path), "script_file_sha256": digest(script_path), "submission_enabled": False}


class LiveRunner:
    """No subprocess at construction. Explicit authority is checked on each call."""
    def __init__(self, declaration, *, execute_authorized=False):
        _resource_check(declaration)
        self.declaration = deepcopy(declaration); self.enabled = execute_authorized

    def ensure_authorized(self):
        d = self.declaration; _resource_check(d)
        a = d.get("authorization", {})
        if not self.enabled or a.get("scheduler") is not True or a.get("fits") is not True or (d["scope"] == "native_production" and a.get("production") is not True):
            raise PermissionError("Live scheduler authority is absent; dry-run only")
        if os.name == "nt":
            raise PermissionError("Reviewed Linux Slurm commands only")

    def __call__(self, arguments, *, env):
        self.ensure_authorized()
        if arguments[0] not in {"sbatch", "squeue", "sacct"}:
            raise PermissionError("Reviewed Linux Slurm commands only")
        result = subprocess.run(arguments, env=env, text=True, capture_output=True, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def _rows(text, accounting=False):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.rstrip("|").split("|")
        if len(parts) != (4 if accounting else 3):
            raise ValueError("Malformed machine-readable Slurm transcript")
        job, name, state = (p.strip() for p in parts[:3])
        if not re.fullmatch(r"[0-9]+(?:\.(?:batch|extern))?", job):
            raise ValueError("Unexpected array/step/job identity")
        state = state.split()[0].rstrip("+")
        if state not in TERMINAL | ACTIVE:
            raise ValueError("Unknown Slurm state: " + state)
        if accounting and not re.fullmatch(r"[0-9]+:[0-9]+", parts[3].strip()):
            raise ValueError("Missing/invalid Slurm exit code")
        rows.append({"job_id": job, "name": name, "state": state, **({"exit_code": parts[3].strip()} if accounting else {})})
    if len({r["job_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate Slurm job/step record")
    return sorted(rows, key=lambda row: row["job_id"])


class NativeSlurm:
    def __init__(self, controllers, declaration, *, runner=None, state_root=None):
        _resource_check(declaration)
        self.declaration = deepcopy(declaration)
        self.controllers = list(controllers)
        if len(self.controllers) != len(declaration["catalog_sha256"]):
            raise ValueError("Controller/catalog count mismatch")
        for index, controller in enumerate(self.controllers):
            if controller.catalog.identity != declaration["catalog_sha256"][index] or controller.catalog.source != declaration["source_manifest_sha256"]:
                raise ValueError("Controller/catalog/source identity mismatch")
        for task in declaration["tasks"]:
            c = self.controllers[task["catalog_index"]]
            expected = c.reference_item(task["reference_key"]) if task["kind"] == "reference" else c.candidate_item(task["experiment_id"], task["run_id"])
            if task != {"catalog_index": task["catalog_index"], **expected}:
                raise ValueError("Declared task differs from verified catalog item")
        if isinstance(runner, LiveRunner) and runner.declaration != declaration:
            raise ValueError("Live runner belongs to another launch declaration")
        if isinstance(runner, LiveRunner) and state_root is not None:
            raise ValueError("Live scheduler state cannot redirect from declaration")
        self.root = Path(state_root or declaration["paths"]["output_root"]) / "scheduler"
        self.runner = runner
        self.binding = {"schema": "task10b_scheduler_ledger_v1", "declaration_sha256": declaration["identity_sha256"]}
        if (self.root / "binding.json").exists():
            self._check_root()

    def _check_root(self):
        if read_json(self.root / "binding.json") != self.binding:
            raise ValueError("Scheduler root belongs to another launch declaration")

    def _initialize(self):
        try:
            publish(self.root / "binding.json", self.binding)
        except FileExistsError:
            pass
        self._check_root()

    @contextmanager
    def _ownership(self):
        self._initialize()
        guard = self.root / "controller.lock"
        try:
            guard.mkdir()
        except FileExistsError as error:
            raise PermissionError("Controller ownership unresolved; never evicted by age/PID/remote guesses") from error
        claim = {**self.binding, "token": uuid.uuid4().hex, "pid": os.getpid(), "hostname": socket.gethostname(), "created_at": utc_now()}
        publish(guard / "claim.json", claim)
        publish(self.root / "owners" / (claim["token"] + ".claim.json"), claim)
        try:
            yield
        finally:
            # A partial/corrupt/replaced lock remains blocked for review.
            if read_json(guard / "claim.json") != claim:
                raise ValueError("Controller ownership changed")
            publish(self.root / "owners" / (claim["token"] + ".release.json"), {"claim_sha256": content_hash(claim), "released_at": utc_now()})
            (guard / "claim.json").unlink()
            guard.rmdir()

    def _receipts(self, path, intent):
        receipt = read_json(path / "receipt.json") if (path / "receipt.json").exists() else None
        worker = read_json(path / "worker_receipt.json") if (path / "worker_receipt.json").exists() else None
        for record in (receipt, worker):
            if record:
                check_seal(record)
                if (record.get("intent_sha256") != intent["identity_sha256"] or record.get("job_name") != intent["job_name"]
                        or not re.fullmatch(r"[0-9]+", record.get("job_id", ""))):
                    raise ValueError("Foreign scheduler/worker receipt")
        if worker and (worker.get("chunk_sha256") != intent["chunk"]["identity_sha256"] or (receipt and receipt["job_id"] != worker["job_id"])):
            raise ValueError("Conflicting worker scheduler receipt")
        return receipt, worker

    def _intents(self):
        values = []
        for path in sorted((self.root / "intents").glob("[0-9][0-9][0-9][0-9][0-9][0-9]")):
            intent = read_json(path / "intent.json"); check_seal(intent)
            if intent["declaration_sha256"] != self.declaration["identity_sha256"]:
                raise ValueError("Foreign scheduler intent")
            validate_chunk(intent["chunk"], self.declaration)
            if intent["chunk"]["chunk_index"] != len(values) + 1 or path.name != f"{len(values) + 1:06d}":
                raise ValueError("Missing or inconsistent chunk sequence")
            self._receipts(path, intent)
            for task in intent["chunk"]["tasks"]:
                if read_json(self.root / "allocations" / (content_hash(task) + ".json")) != {"intent_sha256": intent["identity_sha256"], "task": task}:
                    raise ValueError("Task allocation/intent identity mismatch")
            values.append((path, intent))
        return values

    def _task_terminal(self, task):
        controller = self.controllers[task["catalog_index"]]
        if task["kind"] == "reference":
            return controller.reference_state(task["reference_key"])[0] in {"finite_complete", "finite_incomplete", "nongeological_failure"}
        record = controller.ledger.read(controller.candidate_item(task["experiment_id"], task["run_id"]), controller.candidate_validator(task["experiment_id"], task["run_id"]))
        return record is not None

    def plan(self):
        """Read-only plan: no allocation, source update, fit, or subprocess."""
        if (self.root / "binding.json").exists():
            self._check_root()
        for c in self.controllers:
            c.catalog.verify_source()
        intents = self._intents(); blocked = []
        for path, intent in intents:
            if any((path / "poll_errors").glob("*.json")):
                blocked.append("invalid_scheduler_evidence:" + intent["intent_id"])
            if not (path / "terminal.json").exists():
                blocked.append("active_or_uncertain_intent:" + intent["intent_id"])
            else:
                terminal = read_json(path / "terminal.json"); check_seal(terminal)
                if terminal["intent_sha256"] != intent["identity_sha256"] or terminal["state"] != "COMPLETED" or not terminal["successful"]:
                    blocked.append("failed_or_ambiguous_intent:" + intent["intent_id"])
                elif not all(self._task_terminal(t) for t in intent["chunk"]["tasks"]):
                    blocked.append("scheduler_complete_worker_evidence_missing:" + intent["intent_id"])
        tasks = self.declaration["tasks"]
        refs = [t for t in tasks if t["kind"] == "reference"]
        barrier = all(self._task_terminal(t) for t in refs)
        phase = "candidate" if barrier else "reference"
        allocated = {content_hash(t) for _, i in intents for t in i["chunk"]["tasks"]}
        ready = []
        for t in tasks:
            if t["kind"] != phase or content_hash(t) in allocated or self._task_terminal(t):
                continue
            c = self.controllers[t["catalog_index"]]
            item = {k: v for k, v in t.items() if k != "catalog_index"}
            if c.ledger.phase(item) != "unstarted":
                blocked.append("task_attempt_requires_review:" + content_hash(t))
            ready.append(t)
        limits = self.declaration["limits"]
        if len(intents) >= limits["max_jobs"] and ready:
            blocked.append("job_budget_exhausted")
        if len(allocated) + min(len(ready), limits["max_tasks_per_chunk"]) > limits["max_fits"]:
            blocked.append("fit_budget_exhausted")
        chunk = None
        if ready and not blocked:
            chunk = sealed({"schema": CHUNK_SCHEMA, "declaration_sha256": self.declaration["identity_sha256"],
                **{k: deepcopy(self.declaration[k]) for k in ("campaign_id", "catalog_sha256", "source_manifest_sha256", "environment_sha256")},
                "chunk_index": len(intents) + 1, "phase": phase, "tasks": deepcopy(ready[:limits["max_tasks_per_chunk"]])})
        return {"schema": "task10b_scheduler_plan_v1", "declaration_sha256": self.declaration["identity_sha256"], "reference_barrier_complete": barrier,
                "phase": phase, "allocated_fits": len(allocated), "submitted_intents": len(intents), "blocked": blocked, "chunk": chunk, "submission_enabled": False}

    def _call(self, arguments):
        if self.runner is None:
            raise PermissionError("No scheduler runner; dry-run only")
        result = self.runner(arguments, env=command_environment(self.declaration))
        if not isinstance(result, dict) or set(result) != {"returncode", "stdout", "stderr"} or type(result["returncode"]) is not int or any(not isinstance(result[k], str) for k in ("stdout", "stderr")):
            raise ValueError("Malformed scheduler command result")
        return result

    def submit(self, chunk, *, script_path):
        validate_chunk(chunk, self.declaration)
        expected_script = str(PurePosixPath(self.declaration["paths"]["chunk_root"]) / f"chunk_{chunk['chunk_index']:06d}.sh")
        if script_path != expected_script:
            raise ValueError("Script must use the exact immutable chunk path")
        if isinstance(self.runner, LiveRunner):
            self.runner.ensure_authorized()
            from thesis_AHS.execution.native_campaign_worker import verify_launch_identity
            verify_launch_identity(self.declaration)
            declaration_path = Path(self.declaration["paths"]["declaration"])
            chunk_path = Path(self.declaration["paths"]["chunk_root"]) / f"chunk_{chunk['chunk_index']:06d}.json"
            if read_json(declaration_path) != self.declaration or read_json(chunk_path) != chunk:
                raise ValueError("Published launch/chunk file differs")
            expected_bytes = batch_script(self.declaration, chunk, declaration_file_sha256=digest(declaration_path), chunk_file_sha256=digest(chunk_path)).encode("utf-8")
            if Path(script_path).read_bytes() != expected_bytes:
                raise ValueError("Batch script differs from reviewed exact worker command")
        if self.runner is None:
            raise PermissionError("No scheduler runner; dry-run only")
        with self._ownership():
            expected = self.plan()
            if expected["blocked"] or expected["chunk"] != chunk:
                raise ValueError("Stale, duplicate, or blocked chunk selection")
            index = chunk["chunk_index"]; token = uuid.uuid4().hex
            name = "n10b-" + self.declaration["campaign_id"] + "-" + token[:16]
            command = submission_command(self.declaration, chunk, job_name=name, script_path=script_path)
            intent = sealed({"schema": "task10b_scheduler_intent_v1", "intent_id": token, "declaration_sha256": self.declaration["identity_sha256"],
                             "job_name": name, "chunk": chunk, "command": command, "script_sha256": digest(script_path) if isinstance(self.runner, LiveRunner) else None, "created_at": utc_now()})
            path = self.root / "intents" / f"{index:06d}"
            publish(path / "intent.json", intent)  # Durable BEFORE any scheduler call.
            for task in chunk["tasks"]:
                publish(self.root / "allocations" / (content_hash(task) + ".json"), {"intent_sha256": intent["identity_sha256"], "task": task})
            try:
                result = self._call(command)
                publish(path / "submission_response.json", result)
            except Exception as error:
                publish(path / "submission_uncertain.json", {"type": type(error).__name__, "message": str(error), "created_at": utc_now()})
                raise RuntimeError("Submission uncertain; exact-name accounting required, never resubmit") from error
            match = re.fullmatch(r"([0-9]+)(?:;([A-Za-z0-9_.-]+))?\s*", result["stdout"])
            if result["returncode"] != 0 or not match:
                raise ValueError("Lost/malformed/failed submission receipt; intent remains blocked")
            receipt = sealed({"intent_sha256": intent["identity_sha256"], "job_name": name, "job_id": match[1], "cluster": match[2], "origin": "sbatch_parsable"})
            publish(path / "receipt.json", receipt)
            return {"intent": intent, "receipt": receipt}

    def poll(self, chunk_index):
        """Exact identity reconciliation. Absent squeue is never completion proof."""
        if self.runner is None:
            raise PermissionError("No scheduler runner; dry-run only")
        if isinstance(self.runner, LiveRunner):
            self.runner.ensure_authorized()
        if type(chunk_index) is not int or chunk_index < 1:
            raise ValueError("Exact positive chunk index required")
        with self._ownership():
            path = self.root / "intents" / f"{chunk_index:06d}"
            intent = read_json(path / "intent.json"); check_seal(intent); validate_chunk(intent["chunk"], self.declaration)
            name = intent["job_name"]
            receipt, worker_receipt = self._receipts(path, intent)
            expected_job = receipt["job_id"] if receipt else worker_receipt["job_id"] if worker_receipt else None
            query = ["squeue", "--noheader", "--format=%i|%128j|%T", "--name=" + name, "--user=" + self.declaration["scheduler_user"]]
            accounting = ["sacct", "--noheader", "--parsable2", "--format=JobIDRaw%64,JobName%128,State%32,ExitCode%32", "--duplicates",
                          "--starttime=" + intent["created_at"][:19], "--user=" + self.declaration["scheduler_user"]]
            accounting += ["--jobs=" + expected_job] if expected_job else ["--name=" + name]
            q = self._call(query); a = self._call(accounting)
            evidence = sealed({"intent_sha256": intent["identity_sha256"], "squeue_command": query, "squeue": q, "sacct_command": accounting, "sacct": a})
            try:
                publish(path / "polls" / (evidence["identity_sha256"] + ".json"), evidence)
            except FileExistsError:
                if read_json(path / "polls" / (evidence["identity_sha256"] + ".json")) != evidence:
                    raise ValueError("Poll evidence collision")
            if q["returncode"] or a["returncode"]:
                return {"status": "query_failed", "blocked": True}
            try:
                queue = _rows(q["stdout"]); rows = _rows(a["stdout"], accounting=True)
                roots = [r for r in rows if "." not in r["job_id"]]
                if any(r["name"] != name or "." in r["job_id"] for r in queue) or any(r["name"] != name for r in roots):
                    raise ValueError("Slurm exact job name mismatch")
                parents = {r["job_id"] for r in queue + roots}
                if len(parents) > 1:
                    raise ValueError("Multiple jobs match immutable intent")
                parent = next(iter(parents), expected_job)
                if expected_job and parent != expected_job:
                    raise ValueError("Slurm parent/receipt mismatch")
                if any(r["job_id"] not in {str(parent), str(parent) + ".batch", str(parent) + ".extern"} or ("." in r["job_id"] and r["name"] != r["job_id"].split(".")[1]) for r in rows):
                    raise ValueError("Foreign Slurm step identity")
                if not receipt and parent and parents:
                    receipt = sealed({"intent_sha256": intent["identity_sha256"], "job_name": name, "job_id": parent, "cluster": None, "origin": "exact_unique_name_reconciliation"})
                    publish(path / "receipt.json", receipt)
                if not roots:
                    return {"status": "active" if queue else "accounting_delayed_or_unknown", "blocked": True, "job_id": parent}
                root = roots[0]
                if (path / "terminal.json").exists() and (queue or any(r["state"] in ACTIVE for r in rows)):
                    raise ValueError("Accepted terminal scheduler evidence contradicted")
                if queue or any(r["state"] in ACTIVE for r in rows):
                    return {"status": "active", "blocked": True, "job_id": parent}
                if root["state"] == "COMPLETED" and not any(r["job_id"] == str(parent) + ".batch" for r in rows):
                    return {"status": "batch_accounting_delayed", "blocked": True, "job_id": parent}
                success = root["state"] == "COMPLETED" and all(r["state"] == "COMPLETED" and r["exit_code"] == "0:0" for r in rows)
                terminal = sealed({"intent_sha256": intent["identity_sha256"], "job_id": parent, "job_name": name,
                                   "state": root["state"], "successful": success, "accounting": rows})
                if (path / "terminal.json").exists():
                    if read_json(path / "terminal.json") != terminal:
                        raise ValueError("Accepted terminal scheduler evidence changed")
                else:
                    publish(path / "terminal.json", terminal)
                return {"status": "completed" if success else "terminal_failure", "blocked": not success, **terminal}
            except ValueError as error:
                error_record = {"message": str(error), "poll_sha256": evidence["identity_sha256"]}
                try:
                    publish(path / "poll_errors" / (evidence["identity_sha256"] + ".json"), error_record)
                except FileExistsError:
                    if read_json(path / "poll_errors" / (evidence["identity_sha256"] + ".json")) != error_record:
                        raise ValueError("Different reconciliation error for same evidence")
                raise



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "submit", "status"))
    parser.add_argument("--declaration", required=True); parser.add_argument("--declaration-sha256", required=True)
    parser.add_argument("--chunk"); parser.add_argument("--chunk-sha256"); parser.add_argument("--script"); parser.add_argument("--chunk-index", type=int)
    parser.add_argument("--execute-authorized", action="store_true"); parser.add_argument("--report")
    args = parser.parse_args(argv)
    if digest(args.declaration) != args.declaration_sha256:
        raise ValueError("Launch file hash mismatch")
    declaration = read_json(args.declaration)
    from thesis_AHS.execution.native_campaign_worker import controllers_for_declaration, validate_declaration
    validate_declaration(declaration)
    runner = LiveRunner(declaration, execute_authorized=args.execute_authorized) if args.action in {"submit", "status"} else None
    scheduler = NativeSlurm(controllers_for_declaration(declaration), declaration, runner=runner)
    if args.action in {"plan", "prepare"}:
        result = scheduler.plan()
        if args.action == "prepare" and result["chunk"]:
            result["artifacts"] = prepare_artifacts(declaration, result["chunk"])
    elif args.action == "submit":
        if not args.chunk or not args.script or digest(args.chunk) != args.chunk_sha256:
            raise ValueError("Exact chunk/script paths and file hash required")
        result = scheduler.submit(read_json(args.chunk), script_path=args.script)
    else:
        result = scheduler.poll(args.chunk_index)
    if args.report:
        publish(args.report, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()