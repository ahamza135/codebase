"""Task9 native plans and MOCK-ONLY intent exercise; no live scheduler backend."""

import argparse
from pathlib import Path
import re
import sys
import uuid

from hpc.claix_campaign import queue_rows, TERMINAL
from thesis_AHS.execution.paired_response_controller import Controller
from thesis_AHS.execution.response_transactions import publish
from thesis_AHS.native_response_catalog import check_seal, sealed, load_catalog
from thesis_AHS.response_contract import content_hash
from thesis_AHS.scientific_provenance import production_gate
from thesis_AHS.storage import read_json, utc_now

SCHEMA = "native_response_chunk_v1_development"


def chunk_plan(controller, *, catalog_path, manifest_path, specification_path, python_path,
               chunk_size=4, max_running=2, queue_text=""):
    if type(chunk_size) is not int or not 1 <= chunk_size <= 20 or type(max_running) is not int or not 1 <= max_running <= chunk_size:
        raise ValueError("Bounded development chunk required")
    controller.catalog.verify_source()
    queue = queue_rows(queue_text)  # Existing strict expanded-task parser.
    plan = controller.plan()
    selected = ([{"kind": "reference", "reference_key": k} for k in plan["references"]]
                if not plan["reference_barrier_complete"] else
                [{"kind": "candidate", **t} for t in plan["candidates"]])
    headroom = max(0, 100 - 10 - len(queue))  # Provisional legacy budget, not current CLAIX entitlement.
    blocked = []
    intents = controller.ledger.root / "scheduler_mock"
    if any(not p.with_name(p.name.replace(".intent.json", ".receipt.json")).exists() for p in intents.glob("*.intent.json")):
        blocked.append("uncertain_submission_intent")
    if any(r["name"].startswith("native9-") for r in queue):
        blocked.append("active_chunk")
    selected = [] if blocked else selected[:min(chunk_size, headroom)]
    return sealed({"schema": SCHEMA, "development_only": True, "production_authorized": False,
        "catalog_sha256": controller.catalog.identity, "source_manifest_sha256": controller.catalog.source,
        "worker": "hpc.native_response_campaign task", "catalog_path": str(Path(catalog_path).resolve()),
        "manifest_path": str(Path(manifest_path).resolve()), "specification_path": str(Path(specification_path).resolve()),
        "output_root": str(controller.ledger.root.resolve()), "python_path": str(python_path),
        "selected": selected, "max_running": min(max_running, len(selected)), "blocked": blocked,
        "queue_task_count": len(queue), "resources": {"cpus_per_task": 1,
            "memory_mib": None, "walltime": None, "partition": None,
            "status": "Task10 measured pilot and site-policy review required"},
        "submission_enabled": False, "sbatch_called": False})


def dispatch(controller, plan, task_id, *, synthetic=False):
    check_seal(plan)
    controller.catalog.verify_source()
    if (plan.get("schema") != SCHEMA or plan.get("production_authorized") is not False
            or plan.get("development_only") is not True or plan.get("submission_enabled") is not False
            or plan["catalog_sha256"] != controller.catalog.identity
            or plan["source_manifest_sha256"] != controller.catalog.source
            or Path(plan["output_root"]).resolve() != controller.ledger.root.resolve()):
        raise ValueError("Foreign chunk/source/output binding")
    if not synthetic:
        production_gate()
    if type(task_id) is not int or not 1 <= task_id <= len(plan["selected"]):
        raise ValueError("Unknown local array task")
    task = plan["selected"][task_id - 1]
    if task["kind"] == "reference":
        return controller.run_reference(task["reference_key"])
    if task["kind"] == "candidate":
        return controller.run_candidate(task["experiment_id"], task["run_id"])
    raise ValueError("Unknown task kind")


def submit(*args, **kwargs):
    # No boolean, manifest, mocked queue, or resource override grants permission.
    production_gate()


class MockBackend:
    """Inert fake responses only; deliberately no subprocess/network capability."""
    def __init__(self, response="71;mock", *, lost=False):
        self.response = response; self.lost = lost; self.calls = 0

    def accept(self):
        self.calls += 1
        if self.lost:
            raise RuntimeError("synthetic lost scheduler response")
        return self.response


def mock_submit(controller, plan, backend):
    if type(backend) is not MockBackend:
        raise PermissionError("Only the inert built-in MockBackend is allowed")
    check_seal(plan); controller.catalog.verify_source()
    if (plan["schema"] != SCHEMA or plan["catalog_sha256"] != controller.catalog.identity
            or plan["source_manifest_sha256"] != controller.catalog.source
            or plan["submission_enabled"] is not False or plan["production_authorized"] is not False
            or not plan["selected"]):
        raise ValueError("Wrong/empty development plan")
    controller.ledger.initialize()
    directory = controller.ledger.root / "scheduler_mock"
    # Immutable allocation file per declared item prevents duplicate dispatch,
    # including a lost receipt and cancellation before the worker starts.
    token = uuid.uuid4().hex; name = "native9-" + token
    for task in plan["selected"]:
        if (directory / "allocated" / (content_hash(task) + ".json")).exists():
            raise FileExistsError("Existing allocation requires reviewed attempt accounting")
    # One controller intent lock, never automatically removed. Recovery of this
    # mock path is terminal accounting only; no new allocation follows a receipt.
    publish(directory / "controller.claim.json", {"token": token, "catalog_sha256": controller.catalog.identity})
    intent = {"job_name": name, "created_at": utc_now(), "plan": plan, "mock_only": True}
    publish(directory / (token + ".intent.json"), intent)  # Before fake acceptance, as in legacy controller.
    for task in plan["selected"]:
        publish(directory / "allocated" / (content_hash(task) + ".json"), {"intent": token, "task": task})
    try:
        output = backend.accept()
    except Exception as error:
        raise RuntimeError("Uncertain mock submission; reconcile unique intent before retry") from error
    job = output.split(";")[0]
    if not re.fullmatch(r"[0-9]+", job):
        raise ValueError("Ambiguous mock response; intent remains blocked")
    receipt = {"status": "accepted", "mock_only": True, "job_name": name,
        "created_at": utc_now(), "catalog_sha256": controller.catalog.identity,
        "run_mapping": [{**task, "slurm_job_id": f"{job}_{i}"} for i, task in enumerate(plan["selected"], 1)]}
    publish(directory / (token + ".receipt.json"), receipt)
    return receipt


def reconcile_mock(controller, token, *, queue_text, accounting):
    if not re.fullmatch(r"[a-f0-9]{32}", token):
        raise ValueError("Invalid intent")
    directory = controller.ledger.root / "scheduler_mock"
    intent = read_json(directory / (token + ".intent.json"))
    plan = intent["plan"]; check_seal(plan); controller.catalog.verify_source()
    if plan["catalog_sha256"] != controller.catalog.identity or plan["source_manifest_sha256"] != controller.catalog.source:
        raise ValueError("Foreign intent")
    if any(r["name"] == intent["job_name"] for r in queue_rows(queue_text)):
        raise ValueError("Matching allocation still active")
    rows = queue_rows(accounting)
    if any(r["name"] != intent["job_name"] or r["state"].split()[0].rstrip("+") not in TERMINAL for r in rows):
        raise ValueError("Terminal exact-name accounting required")
    parents = {r["job_id"].split("_")[0] for r in rows}
    if len(parents) != 1:
        raise ValueError("Unknown/ambiguous parent")
    parent = next(iter(parents))
    if {r["job_id"] for r in rows} != {f"{parent}_{i}" for i in range(1, len(plan["selected"]) + 1)}:
        raise ValueError("Incomplete exact task mapping")
    receipt = {"status": "reconciled", "mock_only": True, "created_at": utc_now(), "accounting": rows,
               "catalog_sha256": controller.catalog.identity, "job_name": intent["job_name"],
               "run_mapping": [{**task, "slurm_job_id": f"{parent}_{i}"} for i, task in enumerate(plan["selected"], 1)]}
    publish(directory / (token + ".receipt.json"), receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "status", "merge", "task", "submit"])
    parser.add_argument("--catalog", required=True); parser.add_argument("--manifest", required=True)
    parser.add_argument("--specification", required=True); parser.add_argument("--output-root", required=True)
    parser.add_argument("--chunk"); parser.add_argument("--chunk-sha256"); parser.add_argument("--task-id", type=int)
    parser.add_argument("--synthetic", action="store_true"); parser.add_argument("--report")
    args = parser.parse_args(argv)
    if args.action == "submit":
        production_gate()
    catalog = load_catalog(args.catalog, args.manifest, args.specification)
    evaluator = None
    if args.synthetic:
        from thesis_AHS.execution.response_synthetic import synthetic_evaluator
        evaluator = synthetic_evaluator
    controller = Controller(catalog, args.output_root, synthetic_evaluator=evaluator)
    if args.action == "plan":
        value = chunk_plan(controller, catalog_path=args.catalog, manifest_path=args.manifest,
                           specification_path=args.specification, python_path=sys.executable)
    elif args.action == "status":
        value = controller.status()
    elif args.action == "merge":
        value = controller.merge()
    else:
        from thesis_AHS.execution.response_transactions import digest
        if not args.chunk or digest(args.chunk) != args.chunk_sha256:
            raise ValueError("Explicit chunk file/hash required")
        value = dispatch(controller, read_json(args.chunk), args.task_id, synthetic=args.synthetic)
    if args.report:
        publish(args.report, value)
    else:
        import json
        print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
