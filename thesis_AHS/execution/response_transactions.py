"""Append-only ownership generations and atomic commit markers on one filesystem.

No age-based eviction. A marker references a complete private attempt directory.
Atomic mkdir and same-filesystem exclusive hard-link publication are assumptions
that must be tested on the actual CLAIX shared filesystem before certification.
"""

import ctypes
import hashlib
import os
from pathlib import Path
import socket
import tempfile
import uuid

from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import json_bytes, read_json, utc_now


def publish(path, value):
    """Publish complete bytes without replacement, even between competing writers."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = value if isinstance(value, bytes) else json_bytes(value)
    # Keep a process-death orphan as evidence. Ordinary completed publication
    # removes only its own temporary link, never another owner's file.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".publish-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    try:
        os.link(temporary, path)  # Atomic no-clobber publication; unlike os.replace.
    finally:
        temporary.unlink()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def owner_terminated(claim):
    """Fail closed on remote hosts, reused/live PIDs, or unverifiable ownership."""
    if claim["hostname"] != socket.gethostname():
        raise ValueError("Owner termination requires verification on recorded host")
    pid = claim["pid"]
    if type(pid) is not int or pid < 1:
        raise ValueError("Invalid owner PID")
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            if ctypes.get_last_error() == 87:
                return {"verified": True, "mechanism": "Windows OpenProcess: PID absent", "pid": pid}
            raise ValueError("Owner status unavailable")
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259:
                raise ValueError("Owner active or uncertain")
            return {"verified": True, "mechanism": "Windows GetExitCodeProcess", "pid": pid, "exit_code": code.value}
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return {"verified": True, "mechanism": "local process absence", "pid": pid}
    except PermissionError as error:
        raise ValueError("Owner status unavailable") from error
    raise ValueError("Owner active or uncertain")


class Ledger:
    def __init__(self, root, catalog_sha256, source_sha256):
        self.root = Path(root)
        self.binding = {"schema": "native_response_ledger_v1_development", "catalog_sha256": catalog_sha256,
                        "source_manifest_sha256": source_sha256, "production_authorized": False}
        if (self.root / "binding.json").exists():
            self.check_root()

    def check_root(self):
        if read_json(self.root / "binding.json") != self.binding:
            raise ValueError("Output root belongs to different catalog/source")

    def initialize(self):
        try:
            publish(self.root / "binding.json", self.binding)
        except FileExistsError:
            pass
        self.check_root()

    def item(self, binding):
        return self.root / "items" / content_hash(binding)

    def expected(self, binding):
        return {**self.binding, "item": binding, "item_sha256": content_hash(binding)}

    def attempts(self, binding):
        return sorted((self.item(binding) / "attempts").glob("[0-9][0-9][0-9][0-9]"))

    def claim(self, binding):
        self.initialize()
        base = self.item(binding)
        if (base / "accepted.json").exists():
            raise FileExistsError("Accepted evaluation is immutable")
        attempts = self.attempts(binding)
        if attempts:
            last = attempts[-1]
            recovery = read_json(last / "recovery.json") if (last / "recovery.json").exists() else None
            if (not recovery or recovery.get("action") != "retry_infrastructure"
                    or recovery.get("binding") != self.expected(binding)):
                raise FileExistsError("Active/uncertain/terminal owner requires reviewed recovery")
            check_seal(recovery)
        number = len(attempts) + 1
        path = base / "attempts" / f"{number:04d}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()  # One winner across actual processes, including Windows spawn.
        claim = {**self.expected(binding), "attempt_id": uuid.uuid4().hex, "generation": number,
                 "created_at": utc_now(), "pid": os.getpid(), "hostname": socket.gethostname()}
        publish(path / "claim.json", claim)
        publish(path / "start.json", {"claim_sha256": content_hash(claim), "started_at": utc_now()})
        (path / "stage").mkdir()
        return path, claim

    def prepare(self, path, claim, validator):
        stage = path / "stage"
        validator(stage)
        files = {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        marker = sealed({**self.expected(claim["item"]), "attempt_id": claim["attempt_id"],
            "generation": claim["generation"], "claim_sha256": content_hash(claim),
            "files_sha256": files, "prepared_at": utc_now()})
        publish(path / "prepared.json", marker)
        return marker

    def commit(self, path, marker, validator):
        claim = read_json(path / "claim.json")
        self._validate_marker(marker, claim["item"], path, validator)
        publish(self.item(claim["item"]) / "accepted.json", marker)
        return marker

    def finish(self, path, marker):
        publish(path / "completion.json", {"commit_sha256": content_hash(marker), "completed_at": utc_now()})

    def _validate_marker(self, marker, binding, path, validator):
        self.check_root(); check_seal(marker)
        claim = read_json(path / "claim.json")
        if (any(marker.get(k) != v for k, v in self.expected(binding).items())
                or marker["attempt_id"] != claim["attempt_id"]
                or marker["claim_sha256"] != content_hash(claim)
                or any(claim.get(k) != v for k, v in self.expected(binding).items())
                or marker["generation"] != claim["generation"]):
            raise ValueError("Commit/claim/catalog/source/task mismatch")
        files = marker["files_sha256"]
        actual = {p.relative_to(path / "stage").as_posix(): digest(p)
                  for p in sorted((path / "stage").rglob("*")) if p.is_file()}
        if not files or files != actual:
            raise ValueError("Partial or altered bundle/sidecar")
        return validator(path / "stage")

    def read(self, binding, validator):
        marker_path = self.item(binding) / "accepted.json"
        if not marker_path.exists():
            return None
        marker = read_json(marker_path)
        generation = marker.get("generation")
        if type(generation) is not int or generation < 1:
            raise ValueError("Invalid commit generation")
        path = self.item(binding) / "attempts" / f"{generation:04d}"
        return self._validate_marker(marker, binding, path, validator)

    def phase(self, binding):
        if (self.item(binding) / "accepted.json").exists():
            return "accepted"
        attempts = self.attempts(binding)
        if not attempts:
            return "unstarted"
        path = attempts[-1]
        if not (path / "claim.json").exists():
            return "uncertain"
        try:
            claim = read_json(path / "claim.json")
            if any(claim.get(k) != v for k, v in self.expected(binding).items()):
                return "corrupt"
            if (path / "recovery.json").exists():
                recovery = read_json(path / "recovery.json"); check_seal(recovery)
                return "unstarted_reviewed" if recovery["action"] == "retry_infrastructure" else "uncertain"
            try:
                owner_terminated(claim)
            except ValueError:
                return "active_or_unverified"
            return "uncertain"
        except (ValueError, KeyError, OSError, TypeError):
            return "corrupt"

    def recover(self, binding, attempt_id, *, reviewer, reason, action, validator):
        """Explicit reviewed action for the SAME item/history; never unlock by age.

        Local owner verification only. Remote/Slurm recovery is deliberately not
        enabled until CLAIX owner/accounting semantics have been certified.
        """
        self.check_root()
        if not reviewer or not reason or action not in ("retry_infrastructure", "publish_staged", "acknowledge_commit"):
            raise ValueError("Named review/reason and known recovery action required")
        attempts = self.attempts(binding)
        if not attempts:
            raise ValueError("No attempt history")
        path = attempts[-1]; claim = read_json(path / "claim.json")
        if claim["attempt_id"] != attempt_id or any(claim.get(k) != v for k, v in self.expected(binding).items()):
            raise ValueError("Recovery attempt/catalog/source/task mismatch")
        proof = owner_terminated(claim)
        if (path / "recovery.json").exists():
            # Resume the same reviewed publication after recovery-process death.
            # This cannot authorize a different action, attempt, source or owner.
            review = read_json(path / "recovery.json"); check_seal(review)
            if (review["binding"] != self.expected(binding) or review["attempt_id"] != attempt_id
                    or review["action"] != action or review["reviewer"] != reviewer or review["reason"] != reason):
                raise ValueError("Recovery differs from immutable reviewed action")
            if action == "publish_staged":
                marker = read_json(path / "prepared.json")
                self._validate_marker(marker, binding, path, validator)
                accepted_path = self.item(binding) / "accepted.json"
                if not accepted_path.exists():
                    try:
                        self.commit(path, marker, validator)
                    except FileExistsError:
                        if read_json(accepted_path) != marker:
                            raise ValueError("Concurrent publication differs")
                self.read(binding, validator)
            elif action == "acknowledge_commit":
                self.read(binding, validator)
            return review
        accepted = (self.item(binding) / "accepted.json").exists()
        if accepted:
            if action != "acknowledge_commit":
                raise ValueError("Accepted evaluation cannot be retried/replaced")
            self.read(binding, validator)
        elif action == "acknowledge_commit":
            raise ValueError("Missing commit")
        elif action == "publish_staged":
            marker = read_json(path / "prepared.json")
            self._validate_marker(marker, binding, path, validator)
        elif (path / "prepared.json").exists() or (path / "completion.json").exists():
            raise ValueError("Prepared/completed evidence requires publication review, never refit")
        history = {p.relative_to(path).as_posix(): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}
        review = sealed({"binding": self.expected(binding), "attempt_id": attempt_id, "action": action,
                         "reviewer": reviewer, "reason": reason, "termination_proof": proof,
                         "history_sha256": history, "reviewed_at": utc_now()})
        publish(path / "recovery.json", review)
        if action == "publish_staged":
            self.commit(path, marker, validator)
        return review
