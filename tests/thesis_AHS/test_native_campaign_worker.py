"""No-fit launch, budget, identity and thread safeguards."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest

from thesis_AHS.execution import native_campaign_worker as worker
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.response_contract import content_hash


@pytest.fixture
def declaration(tmp_path):
    paths = {k: str(tmp_path/k) for k in ("source_root", "python", "manifest", "specification", "output_root",
        "declaration", "chunk_root", "logs", "dependency_lock", "installed_runtime", "pilot_inputs")}
    paths["catalog"] = [str(tmp_path/f"catalog_{i}.json") for i in range(3)]
    tasks = []
    for kind in ("reference", "candidate"):
        for i in range(7):
            item = ({"kind": kind, "reference_key": str(i)*64, "reference_binding_sha256": "a"*64} if kind == "reference"
                    else {"kind": kind, "experiment_id": f"experiment_{i}", "run_id": 1, "task_sha256": "b"*64})
            tasks.append({"catalog_index": min(i//3, 2), **item})
    body = {"schema": worker.SCHEMA, "scope": "native_pilot", "campaign_id": "task10b_test_only",
        "catalog_sha256": [str(i)*64 for i in range(3)], "source_manifest_sha256": "a"*64,
        "environment_sha256": "b"*64, "dependency_lock_sha256": "c"*64, "installed_runtime_sha256": "d"*64,
        "source_commit": "e"*40, "pilot_input_binding_sha256": "f"*64, "pilot_inputs_file_sha256": "0"*64,
        "scheduler_user": "fxa08040", "paths": paths, "tasks": tasks,
        "resources": {"partition": "devel", "account": "c23ms", "cpus_per_task": 1, "memory_mib": 4096, "walltime_seconds": 600},
        "limits": {"max_jobs": 14, "max_fits": 14, "max_tasks_per_chunk": 2, "max_running_jobs": 1},
        "retry_policy": "none", "reference_policy": "all_declared_references_terminal_first",
        "authorization": {"fits": False, "scheduler": False, "production": False}}
    body["cache_namespace"] = content_hash({k: body[k] for k in ("source_manifest_sha256", "environment_sha256", "dependency_lock_sha256", "installed_runtime_sha256")})
    body["paths"]["cache_root"] = str(tmp_path/body["cache_namespace"])
    return sealed(body)


def test_valid_declaration_defaults_deny_fits(declaration):
    assert worker.validate_declaration(declaration) == declaration
    with pytest.raises(PermissionError, match="explicit"):
        worker.validate_declaration(declaration, require_authorized=True)


@pytest.mark.parametrize("mutation", ["seal", "extra_fit", "retry", "resources", "account", "path", "catalog", "task", "jobs", "cache", "inputs", "scope"])
def test_declared_scope_resource_identity_refusals(declaration, mutation):
    d = deepcopy(declaration)
    if mutation == "seal":
        d["tasks"].pop()
    else:
        if mutation == "extra_fit": d["limits"]["max_fits"] = 15
        if mutation == "retry": d["retry_policy"] = "retry_once"
        if mutation == "resources": d["resources"]["memory_mib"] = 65537
        if mutation == "account": d["resources"]["account"] = "$(command)"
        if mutation == "path": d["paths"]["manifest"] = "relative.json"
        if mutation == "catalog": d["catalog_sha256"][0] = "unknown"
        if mutation == "task": d["tasks"][0]["hidden_override"] = True
        if mutation == "jobs": d["limits"]["max_jobs"] = 15
        if mutation == "cache": d["paths"]["cache_root"] = str(Path(d["paths"]["output_root"])/"old_cache")
        if mutation == "inputs": d["pilot_inputs_file_sha256"] = ""
        if mutation == "scope": d["scope"] = "native_unbounded"
        d = sealed(d)
    with pytest.raises((ValueError, PermissionError)):
        worker.validate_declaration(d)


def test_exact_exclusive_budget_accounts_interruption(declaration, tmp_path):
    budget = worker.FitBudget(tmp_path, declaration)
    slots = [budget.begin(t, "mock_no_constructor") for t in declaration["tasks"]]
    assert len(slots) == 14
    assert all((slot/"entered.json").exists() for slot in slots)
    with pytest.raises(FileExistsError):
        worker.FitBudget(tmp_path, declaration).begin(declaration["tasks"][0], "mock_no_constructor")
    with pytest.raises(PermissionError):
        budget.begin({"not": "declared"}, "mock_no_constructor")
    assert len(list(budget.root.glob("fit_*"))) == 14


def test_partial_budget_slot_never_reenters(declaration, tmp_path):
    budget = worker.FitBudget(tmp_path, declaration)
    slot = budget.root/"fit_000001"; slot.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        budget.begin(declaration["tasks"][0], "mock_no_constructor")


def test_torch_interop_set_once_and_both_verified(monkeypatch):
    calls = []
    torch = SimpleNamespace(set_num_threads=lambda n: calls.append(("intra", n)),
        set_num_interop_threads=lambda n: calls.append(("inter", n)), get_num_threads=lambda: 1,
        get_num_interop_threads=lambda: 1)
    monkeypatch.setattr(worker, "_TORCH_CONFIGURED", False)
    worker.configure_process(torch); worker.configure_process(torch)
    assert calls == [("intra", 1), ("inter", 1)]
    assert all(__import__("os").environ[k] == "1" for k in worker.THREAD_ENV)


def test_torch_failed_interop_refuses_before_native_work(monkeypatch):
    monkeypatch.setattr(worker, "_TORCH_CONFIGURED", False)
    torch = SimpleNamespace(set_num_threads=lambda n: None, set_num_interop_threads=lambda n: None,
                           get_num_threads=lambda: 1, get_num_interop_threads=lambda: 96)
    with pytest.raises(RuntimeError, match="thread controls"):
        worker.configure_process(torch)


def test_legacy_and_preview_remain_nonexecutable(declaration):
    from thesis_AHS.execution.paired_response_controller import Controller
    from thesis_AHS.candidate_design import proposed_specification
    from thesis_AHS.native_response_catalog import Catalog
    with pytest.raises(PermissionError):
        worker.make_execution_catalog({}, proposed_specification())
    with pytest.raises(PermissionError, match="previews cannot execute"):
        worker._execution_catalog(sealed({"schema": "native_response_catalog_v1_provisional_preview"}), {}, {}, lambda *a: None)
    with pytest.raises(PermissionError, match="Production blocked"):
        Catalog({}, {}, {})


def test_production_requires_distinct_explicit_authority(declaration):
    d = deepcopy(declaration); d["scope"] = "native_production"; d["authorization"]["fits"] = True
    d = sealed(d)
    with pytest.raises(PermissionError): worker.validate_declaration(d, require_authorized=True)


def test_dry_chunk_cannot_load_native_controller(declaration, monkeypatch):
    from hpc import native_slurm
    chunk = {"tasks": declaration["tasks"][:1]}
    monkeypatch.setattr(native_slurm, "validate_chunk", lambda chunk, decl: None)
    monkeypatch.setattr(worker, "controllers_for_declaration", lambda *a, **k: (_ for _ in ()).throw(AssertionError("native load")))
    result = worker.execute_chunk(declaration, chunk)
    assert result["fits"] == 0 and result["submitted"] is False

@pytest.mark.parametrize("mutation", [None, "wrong_job", "missing_allocation", "wrong_name"])
def test_worker_requires_durable_exact_scheduler_allocation(declaration, tmp_path, monkeypatch, mutation):
    import getpass
    from hpc import native_slurm
    from thesis_AHS.execution.response_transactions import publish
    token = "a"*32; name = "n10b-"+declaration["campaign_id"]+"-"+token[:16]
    chunk = sealed({"chunk_index": 1, "tasks": declaration["tasks"][:1]})
    root = Path(declaration["paths"]["output_root"])/"scheduler"; intent_path=root/"intents"/"000001"
    publish(root/"binding.json", {"schema": "task10b_scheduler_ledger_v1", "declaration_sha256": declaration["identity_sha256"]})
    intent = sealed({"schema": "task10b_scheduler_intent_v1", "intent_id": token, "declaration_sha256": declaration["identity_sha256"],
        "chunk": chunk, "job_name": name, "command": ["not_executed"]})
    publish(intent_path/"intent.json", intent)
    task = chunk["tasks"][0]
    if mutation != "missing_allocation":
        publish(root/"allocations"/(content_hash(task)+".json"), {"intent_sha256": intent["identity_sha256"], "task": task})
    if mutation == "wrong_job":
        publish(intent_path/"receipt.json", sealed({"intent_sha256": intent["identity_sha256"], "job_name": name, "job_id": "999"}))
    monkeypatch.setattr(worker.sys, "platform", "linux")
    monkeypatch.setattr(getpass, "getuser", lambda: declaration["scheduler_user"])
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_NAME", name if mutation != "wrong_name" else name+"wrong")
    monkeypatch.setattr(native_slurm, "validate_chunk", lambda *a: None)
    monkeypatch.setattr(native_slurm, "submission_command", lambda *a, **k: ["not_executed"])
    if mutation is None:
        receipt = worker.verify_scheduler_allocation(declaration, chunk)
        assert receipt["job_id"] == "123"
        assert (intent_path/"worker_receipt.json").exists()
        with pytest.raises(FileExistsError): worker.verify_scheduler_allocation(declaration, chunk)
    else:
        with pytest.raises((ValueError, FileNotFoundError)):
            worker.verify_scheduler_allocation(declaration, chunk)
        assert not (intent_path/"worker_receipt.json").exists()


def test_native_scope_uses_same_actual_checker_across_candidates(declaration, monkeypatch):
    from thesis_AHS.execution.paired_response_controller import Controller
    from thesis_AHS.execution import run_response_case
    cls = worker._native_controller_class(); c = cls.__new__(cls)
    c.index = 0; c.declaration = declaration; calls = []
    c.candidate_item = lambda exp, run: {k: v for k, v in declaration["tasks"][7].items() if k != "catalog_index"}
    c.verifier = lambda *a: calls.append("source-bound-check")
    c.peers = [SimpleNamespace(reference_state=lambda key: ("finite_complete", {}))]*3
    original = run_response_case.check_manifest
    def no_fit_parent(self, exp, run):
        assert run_response_case.check_manifest is c.verifier
        run_response_case.check_manifest({}, {}); run_response_case.check_manifest({}, {})
        return "no_fit_no_fields"
    monkeypatch.setattr(Controller, "run_candidate", no_fit_parent)
    assert c.run_candidate("experiment_0", 1) == "no_fit_no_fields"
    assert c.run_candidate("experiment_0", 1) == "no_fit_no_fields"
    assert len(calls) == 4 and run_response_case.check_manifest is original
    c.peers = [SimpleNamespace(reference_state=lambda key: ("corrupt", None))]*3
    with pytest.raises(ValueError, match="barrier"): c.run_candidate("experiment_0", 1)


def test_real_bound_verifier_hashes_environment_once_per_worker(declaration, tmp_path, monkeypatch):
    import sys
    from thesis_AHS import scientific_provenance as provenance
    from thesis_AHS.execution.response_transactions import digest, publish
    from thesis_AHS.response_contract import definitions
    root = Path(worker.__file__).resolve().parents[2]
    source = "thesis_AHS/execution/native_campaign_worker.py"
    lock = tmp_path/"lock"; lock.write_bytes(b"reviewed lock")
    native = tmp_path/"native"; native.write_bytes(b"actual installed file test evidence")
    runtime_path = tmp_path/"runtime.json"
    env = {"synthetic_test_only": True}; seen = []
    monkeypatch.setattr(provenance, "environment", lambda: (seen.append("environment") or env))
    monkeypatch.setattr(provenance, "source_paths", lambda r: [source])
    monkeypatch.setattr(provenance, "_git", lambda r, *args: "e"*40 if args[0] == "rev-parse" else "")
    spec = {"test": "no science"}
    manifest = {"configuration_sha256": content_hash(spec), "definition_sha256": content_hash(definitions()),
        "environment": env, "head": "e"*40, "dirty": False, "files_sha256": {source: digest(root/source)}}
    manifest["manifest_sha256"] = content_hash(manifest)
    publish(runtime_path, {"schema": "task10b_installed_runtime_binding_v1", "actual_environment_sha256": content_hash(env),
        "native_files_sha256": {str(native): digest(native)}, "retained_runtime_files_sha256": {str(lock): digest(lock)}})
    d = deepcopy(declaration); d.update(source_manifest_sha256=manifest["manifest_sha256"], environment_sha256=content_hash(env),
        dependency_lock_sha256=digest(lock), installed_runtime_sha256=digest(runtime_path))
    d["paths"].update(source_root=str(root), python=sys.executable, dependency_lock=str(lock), installed_runtime=str(runtime_path))
    checker = worker.BoundManifestVerifier(d)
    checker(manifest, spec); checker(manifest, spec); checker(manifest, spec)
    assert seen == ["environment"]
    monkeypatch.setattr(provenance, "sha", lambda path: "0"*64)
    with pytest.raises(ValueError, match="source bytes changed"): checker(manifest, spec)
