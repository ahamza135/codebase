"""Shared helpers for the tuning/held-out tests. Everything here is SYNTHETIC: no native fit."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from thesis_AHS.execution import native_case_blocks as cases
from thesis_AHS.execution import native_morris_blocks as blocks
from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.response_contract import VERSION, classify_field, content_hash
from thesis_AHS.storage import PROJECT_ROOT

NATIVE = ("scipy.interpolate.RBFInterpolator.__init__", "pykrige.ok3d.OrdinaryKriging3D.__init__",
          "pykrige.uk3d.UniversalKriging3D.__init__", "thesis_AHS.execution.run_response_case.evaluate_native",
          "thesis_AHS.execution.native_campaign_worker.retain_native_evaluation")


@contextmanager
def no_native_fits():
    with ExitStack() as stack:
        guards = [stack.enter_context(patch(t, side_effect=AssertionError("No native fits"))) for t in NATIVE]
        yield guards
        assert all(g.call_count == 0 for g in guards)


def validation_binding(folder):
    """Explicitly synthetic environment evidence; such a plan can never execute or be submitted."""
    from thesis_AHS.candidate_design import proposed_specification
    from thesis_AHS.scientific_provenance import build_manifest
    folder = Path(folder); folder.mkdir(parents=True)
    manifest = build_manifest(proposed_specification(), environment_record={"validation_only": True})
    publish(folder / "Manifest.json", manifest); publish(folder / "lock.txt", b"synthetic validation-only lock\n")
    publish(folder / "Runtime.json", {"validation_only": True})
    inputs = {"source_manifest_sha256": manifest["manifest_sha256"], "environment_sha256": content_hash(manifest["environment"]),
              "dependency_lock_sha256": digest(folder / "lock.txt"), "installed_runtime_sha256": digest(folder / "Runtime.json")}
    namespace = content_hash(inputs)
    publish(folder / "Cache.json", {"identity": namespace, "inputs": inputs, "path": str(folder / "cache" / namespace)})
    return tuple(folder / n for n in ("Manifest.json", "Runtime.json", "lock.txt", "Cache.json"))


def prepare(campaign_id, binding, output, selection=None):
    return cases.prepare_case_plan(campaign_id, *binding, output, source_root=PROJECT_ROOT, python_path=sys.executable,
                                   selection_path=selection, validation_only=True)


def synthetic_selection(path, kept=(), setting_id=7):
    """Hand-made decision for tests; its mode forbids a runnable held-out plan."""
    design = cases.load_design(); conditions = {}
    for condition in cases.TUNED_CONDITIONS:
        listed = dict(design["tuning_settings"][condition][setting_id - 1]); listed.pop("setting_id")
        conditions[condition] = ({"decision": "keep_reference", "setting_id": None, "settings": None} if condition in kept
                                 else {"decision": "tuned", "setting_id": setting_id, "settings": listed})
    value = sealed({"schema": cases.SELECTION_SCHEMA, "design_sha256": content_hash(design), "synthetic": True,
                    "tuning_preparation_mode": "validation_only", "all_fits_have_native_records": False, "conditions": conditions})
    publish(path, value)
    return value


def varied_synthetic_evaluator(state, settings):
    """Small synthetic field whose errors follow a hash of the inputs; not a geological result."""
    rng = np.random.default_rng(int(content_hash([settings, state["metadata"]["data_identity"]["observations_sha256"]])[:12], 16))
    x, y, z = np.arange(4.), np.arange(5.), np.arange(9.) * 10
    shift = rng.normal(0, 12, (4, 5, 1))
    field = np.broadcast_to((z + shift - 10.) / 20. + .5, (4, 5, 9)).copy()
    return classify_field(field, (x, y, z), (np.full((4, 5), 25.), np.full((4, 5), 45.)), version=VERSION)


def run_phase(plan, phase, evaluator, block_ids=None, tasks=None):
    """Existing block controller and ledger with a synthetic evaluator."""
    for descriptor in plan["phase_blocks"][phase]:
        if block_ids is not None and descriptor["block_id"] not in block_ids:
            continue
        shard = blocks.load_shard(plan, phase, descriptor["block_id"])
        controller = blocks.native_block_controller(plan, shard, {"identity_sha256": "a" * 64}, lambda *args: None)
        controller.evaluator = evaluator
        for task in shard["tasks"][:tasks]:
            controller.run_task(task)
