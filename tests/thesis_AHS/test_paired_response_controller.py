"""Task9 no-fit catalog/transactions/analysis; real spawned local processes."""

from contextlib import ExitStack
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pytest

from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.execution import run_response_case as worker
from thesis_AHS.execution.paired_response_controller import Controller
from thesis_AHS.execution.response_synthetic import synthetic_evaluator
from thesis_AHS.execution.response_transactions import publish, Ledger
from thesis_AHS.morris_campaign_v2 import problem_for
from thesis_AHS.native_response_catalog import Catalog, make_development_catalog, approved_configurations, sealed
from thesis_AHS.response_contract import VERSION, content_hash, definitions, error_result, classify_field
from thesis_AHS.storage import read_json
from hpc import native_response_campaign as scheduler

GUARD_TARGETS = ["scipy.interpolate.RBFInterpolator", "pykrige.ok3d.OrdinaryKriging3D",
                 "pykrige.uk3d.UniversalKriging3D",
                 "core.structural_modeling_components.interpolator_functions.radial_basis_function.RBFInterpolator",
                 "core.structural_modeling_components.interpolator_functions.ordinary_kriging.OrdinaryKriging3D",
                 "core.structural_modeling_components.interpolator_functions.universal_kriging.UniversalKriging3D"]


def fake_manifest():
    m = {"response_version": VERSION, "production_authorized": False, "scientific_ready_for_production": False,
         "definition_sha256": content_hash(definitions()), "environment": {"synthetic_test": True}}
    m["manifest_sha256"] = content_hash(m)
    return m


def fixture_inputs(reps=(0,)):
    configs = list(approved_configurations().values())
    inputs = []
    for rep in reps:
        config = next(c for c in configs if c["interpolation"]["method"] == "rbf" and c["replication"]["replicate_id"] == rep)
        factors = config["factors"]; bounds = problem_for(factors)["bounds"]; k = len(factors)
        coordinates = []
        for start, direction in ((.2, 1), (.8, -1)):
            u = np.full(k, start); coordinates.append(u.copy())
            for i in range(k):
                u[i] += direction * .6; coordinates.append(u.copy())
        values = [{f["name"]: float(bounds[i][0] + u[i] * (bounds[i][1] - bounds[i][0]))
                   for i, f in enumerate(factors)} for u in coordinates]
        inputs.append((config["experiment_id"], values))
    return inputs


@pytest.fixture(scope="module")
def raw_catalog():
    return make_development_catalog(fixture_inputs(), fake_manifest(), proposed_specification())


@pytest.fixture
def catalog(raw_catalog, monkeypatch):
    monkeypatch.setattr(worker, "check_manifest", lambda *a, **k: fake_manifest()["manifest_sha256"])
    return Catalog(raw_catalog, fake_manifest(), proposed_specification(), manifest_checker=lambda *a: None)


@pytest.fixture
def controller(catalog, tmp_path):
    return Controller(catalog, tmp_path / "state", synthetic_evaluator=synthetic_evaluator)


def test_catalog_actual_interfaces_reference_sharing_and_full_design(catalog):
    assert catalog.counts()["candidate_evaluations"] == 28
    assert 1 < len(catalog.references) < 28
    assert max(map(len, catalog.dependents.values())) >= 3
    assert len(catalog.experiments) == 1
    assert all(t["schema"] == "native_response_task_v1" for t in catalog._tasks.values())
    # Repeated vertices across the two trajectories are legitimate observations.
    raw = make_development_catalog([(fixture_inputs()[0][0], fixture_inputs()[0][1][:14] * 2)],
                                   fake_manifest(), proposed_specification())
    repeated = Catalog(raw, fake_manifest(), proposed_specification(), manifest_checker=lambda *a: None)
    assert len(repeated.identities()) == 28


@pytest.mark.parametrize("mutation", ["schema", "old_namespace", "hash", "source", "row_order", "duplicate_id",
    "missing_row", "trajectory", "observations", "physical", "normalized", "candidate", "reference",
    "condition", "variogram", "replicate", "definition", "production", "flags", "config", "parameter_order"])
def test_malformed_catalogs_refused(raw_catalog, mutation):
    c = deepcopy(raw_catalog); e = c["experiments"][0]; rows = e["rows"]; t = rows[0]["task"]
    if mutation == "schema": c["schema"] = "expanded_morris_campaign_v2"
    if mutation == "old_namespace": t["reference_binding"]["namespace"] = "historical"
    if mutation == "source": c["source_manifest_sha256"] = "b" * 64
    if mutation == "row_order": rows[0], rows[1] = rows[1], rows[0]
    if mutation == "duplicate_id": rows[1]["task"]["run_id"] = 1
    if mutation == "missing_row": rows.pop()
    if mutation == "trajectory": rows[0]["trajectory_index"] = 2
    if mutation == "observations": rows[0]["observations"]["z_observed"][0] += 1
    if mutation == "physical": rows[0]["ordered_physical_values"].reverse()
    if mutation == "normalized": t["normalized_design_values"][0] += .2
    if mutation == "candidate": t["candidate_settings"]["physical_values"]["smoothing"] *= 2
    if mutation == "reference": t["reference_binding"]["requested_reference"]["physical_values"]["smoothing"] *= 2
    if mutation == "condition": e["condition_id"] = "ok_gaussian"
    if mutation == "variogram": e["variogram"] = "gaussian"
    if mutation == "replicate": e["replicate_id"] = 2
    if mutation == "definition": t["reference_binding"]["definition_sha256"] = "b" * 64
    if mutation == "production": c["production_authorized"] = True
    if mutation == "flags": c["development_only"] = False
    if mutation == "config": e["configuration"]["grid"]["resolution"][0] = 51
    if mutation == "parameter_order": t["design_problem"]["names"].reverse()
    if mutation != "hash": c = sealed(c)
    else: c["identity_sha256"] = "b" * 64
    with pytest.raises((ValueError, PermissionError)):
        Catalog(c, fake_manifest(), proposed_specification(), manifest_checker=lambda *a: None)


def test_experiment_order_duplicate_and_manifest_checks(raw_catalog):
    c = make_development_catalog(fixture_inputs((0, 1)), fake_manifest(), proposed_specification())
    for entries in (c["experiments"][::-1], c["experiments"] * 2):
        bad = sealed({**c, "experiments": entries})
        with pytest.raises(ValueError): Catalog(bad, fake_manifest(), proposed_specification(), manifest_checker=lambda *a: None)
    def reject(*a): raise ValueError("source changed")
    with pytest.raises(ValueError, match="source changed"):
        Catalog(raw_catalog, fake_manifest(), proposed_specification(), manifest_checker=reject)


def test_read_only_plan_and_status_do_not_create_output(controller):
    assert not controller.ledger.root.exists()
    assert controller.plan()["references"] and not controller.plan()["candidates"]
    progress = controller.status()
    assert progress["completed_candidate_evaluations"] == 0
    assert not controller.ledger.root.exists()


def test_synthetic_end_to_end_resume_deterministic_merge_and_independent_replicates(catalog, tmp_path):
    raw = make_development_catalog(fixture_inputs((0, 1)), fake_manifest(), proposed_specification())
    c = Catalog(raw, fake_manifest(), proposed_specification(), manifest_checker=lambda *a: None)
    calls = []
    def evaluate(s, settings): calls.append(1); return synthetic_evaluator(s, settings)
    controller = Controller(c, tmp_path / "e2e", synthetic_evaluator=evaluate)
    progress = controller.resume_synthetic()
    assert progress["completed_candidate_evaluations"] == 56
    assert len(calls) == 56 + len(c.references)
    controller.resume_synthetic(); assert len(calls) == 56 + len(c.references)
    merged = controller.merge(["within_tolerance_mean_percent", "strict_reconstruction_indicator", "relative_rmse"])
    assert len(merged["rows"]) == 56 and len(merged["analyses"]) == 2
    assert all(e["eligible"] for a in merged["analyses"] for e in a["eligibility"][:2])
    assert all(a["eligibility"][0]["constant"] for a in merged["analyses"])
    assert all(a["eligibility"][2]["valid_rows"] == 0 for a in merged["analyses"])
    records = [r["record"] for r in merged["rows"]]
    assert controller.merge(result_inputs=records[::-1])["rows"] == controller.merge(result_inputs=records)["rows"]
    with pytest.raises(ValueError, match="Duplicate"): controller.merge(result_inputs=records + records[:1])
    assert all(s["eligible_replicates"] == [0, 1] for s in merged["replicate_summaries"][:2])
    assert all(s["missing_analyses"] == [2] for s in merged["replicate_summaries"])


def test_terminal_reference_failure_never_retried_absolute_evidence_retained(controller):
    calls = []
    def evaluate(s, settings):
        calls.append(settings)
        if settings == s["reference"]: return error_result("solver_error", "synthetic failure"), None
        return synthetic_evaluator(s, settings)
    controller.evaluator = evaluate
    progress = controller.resume_synthetic()
    assert progress["completed_reference_evaluations"] == len(controller.catalog.references)
    assert progress["reference_status_counts"] == {"nongeological_failure": len(controller.catalog.references)}
    total = len(calls); controller.resume_synthetic(); assert len(calls) == total
    merged = controller.merge(["within_tolerance_mean_percent", "difference_within_tolerance_mean_percent"])
    assert merged["analyses"][0]["eligibility"][0]["eligible"]
    assert not merged["analyses"][0]["eligibility"][1]["eligible"]
    assert merged["analyses"][0]["eligibility"][1]["null_reasons"] == {"reference_solver_error": 28}
    assert all(r["record"]["pair"]["candidate"]["field_status"] == "finite_valid_field" for r in merged["rows"])


def incomplete_evaluator(state, settings):
    x = np.arange(2.); y = np.arange(3.); z = np.arange(5.) * 10
    f = np.broadcast_to(z / 10., (2, 3, 5)).copy()
    if settings["physical_values"].get("smoothing", 0) < 1000:
        f[0, 0, :] = .5
    return classify_field(f, (x, y, z), (np.full((2, 3), 10.), np.full((2, 3), 20.)), version=VERSION)


def test_incomplete_fields_are_terminal_and_binary_coverage_eligible(controller):
    controller.evaluator = incomplete_evaluator
    controller.resume_synthetic()
    progress = controller.status()
    assert progress["candidate_status_counts"]["finite_incomplete"] > 0
    assert progress["completed_candidate_evaluations"] == 28
    merged = controller.merge(["strict_reconstruction_indicator", "within_tolerance_mean_percent", "mean_rmse"])
    e = merged["analyses"][0]["eligibility"]
    assert e[0]["eligible"] and not e[0]["constant"] and e[1]["eligible"]
    assert not e[2]["eligible"] and e[2]["required_rows"] == 28 and e[2]["rows_removed"] == 0
    assert len(controller.plan()["candidates"]) == 0


@pytest.mark.parametrize("reference_issue", ["missing", "corrupt", "sidecar"])
def test_unavailable_reference_never_fits_and_only_blocks_pairs(controller, reference_issue):
    identity = controller.catalog.identities()[0]; task = controller.catalog.task(*identity); key = task["reference_key"]
    if reference_issue != "missing":
        controller.run_reference(key)
        item = controller.reference_item(key); marker = read_json(controller.ledger.item(item) / "accepted.json")
        path = controller.ledger.item(item) / "attempts" / f"{marker['generation']:04d}" / "stage"
        target = next(path.rglob("*.npz")) if reference_issue == "sidecar" else next((path / "cache").rglob("*.json"))
        target.write_bytes(b"corrupt retained evidence")
    with pytest.raises(ValueError, match="barrier"): controller.run_candidate(*identity)
    seen = []
    def evaluate(s, settings): seen.append(settings); return synthetic_evaluator(s, settings)
    controller.evaluator = evaluate
    r = controller.run_candidate(*identity, allow_unavailable_reference=True)
    assert len(seen) == 1 and r["responses"]["within_tolerance_mean_percent"] == 100
    assert r["responses"]["difference_within_tolerance_mean_percent"] is None
    assert r["reference_runtime_seconds_this_attempt"] == 0
    assert not list(controller.ledger.item(controller.candidate_item(*identity)).rglob("unused_cache"))


def test_later_reference_corruption_keeps_candidate_absolute_and_all_rows(controller):
    controller.resume_synthetic(); key = next(iter(controller.catalog.references))
    marker = controller.ledger.item(controller.reference_item(key)) / "accepted.json"
    marker.write_text("{corrupt")
    merged = controller.merge(["within_tolerance_mean_percent", "difference_within_tolerance_mean_percent"])
    assert len(merged["rows"]) == 28
    assert merged["analyses"][0]["eligibility"][0]["eligible"]
    assert not merged["analyses"][0]["eligibility"][1]["eligible"]
    assert all(r["record"] is not None for r in merged["rows"])


def test_missing_uncertain_and_corrupt_candidate_rows_visible(controller):
    identity = controller.catalog.identities()[0]
    item = controller.candidate_item(*identity)
    path, claim = controller.ledger.claim(item)
    merged = controller.merge(["within_tolerance_mean_percent"])
    assert len(merged["rows"]) == 28 and merged["analyses"][0]["eligibility"][0]["valid_rows"] == 0
    assert merged["rows"][0]["analysis_row"]["response_reasons"]["within_tolerance_mean_percent"].startswith("candidate_infrastructure_")
    with pytest.raises(FileExistsError): controller.ledger.claim(item)
    with pytest.raises(ValueError, match="active"): controller.ledger.recover(item, claim["attempt_id"], reviewer="test", reason="test", action="retry_infrastructure", validator=lambda p: None)


def test_candidate_sidecar_corruption_and_output_root_binding(controller, catalog):
    identity = controller.catalog.identities()[0]; key = controller.catalog.task(*identity)["reference_key"]
    controller.run_reference(key); controller.run_candidate(*identity)
    path = next(controller.ledger.item(controller.candidate_item(*identity)).rglob("*.npz")); path.write_bytes(b"bad")
    merged = controller.merge(["within_tolerance_mean_percent"])
    assert merged["rows"][0]["infrastructure_error"].startswith("corrupt_candidate")
    assert merged["analyses"][0]["eligibility"][0]["valid_rows"] == 0
    with pytest.raises(ValueError): Ledger(controller.ledger.root, "foreign", catalog.source)


def spawn_job(raw, root, kind, experiment_id, run_id, key, fault_stage, queue, barrier=None):
    # pytest hooks are not inherited by Windows spawn: install constructor guards
    # in EVERY real child before importing native adapters or evaluating anything.
    with ExitStack() as stack:
        def forbidden_fit(*a, **k):
            publish(Path(root) / f"fit_violation_{os.getpid()}.json", {"attempted": True})
            raise AssertionError("Task9 zero-fit child guard")
        guards = [stack.enter_context(patch(t, side_effect=forbidden_fit)) for t in GUARD_TARGETS]
        stack.enter_context(patch.object(worker, "check_manifest", lambda *a, **k: None))
        c = Catalog(raw, fake_manifest(), proposed_specification(), manifest_checker=lambda *a: None)
        def evaluate(s, settings): time.sleep(.15); return synthetic_evaluator(s, settings)
        controller = Controller(c, root, synthetic_evaluator=evaluate)
        if barrier is not None: barrier.wait(30)
        def fault(stage):
            if stage == fault_stage:
                os._exit(73)
        try:
            if kind == "reference": controller.run_reference(key, fault=fault)
            elif kind == "candidate": controller.run_candidate(experiment_id, run_id, fault=fault)
            elif kind == "orphan":
                item = controller.reference_item(key); path, claim = controller.ledger.claim(item)
                publish(path / "stage" / "orphan.columns.npz", b"synthetic orphan")
                os._exit(74)
            elif kind == "partial":
                item = controller.reference_item(key); path, claim = controller.ledger.claim(item)
                (path / "stage" / "partial.json").write_bytes(b'{"partial":')
                os._exit(75)
            queue.put(("accepted", sum(g.call_count for g in guards)))
        except FileExistsError:
            queue.put(("blocked", sum(g.call_count for g in guards)))


@pytest.mark.parametrize("kind", ["reference", "candidate"])
def test_actual_multiprocess_contention_single_owner(raw_catalog, controller, kind):
    ctx = mp.get_context("spawn"); queue = ctx.Queue(); barrier = ctx.Barrier(4)
    exp, run = controller.catalog.identities()[0]; key = controller.catalog.task(exp, run)["reference_key"]
    if kind == "candidate": controller.run_reference(key)
    processes = [ctx.Process(target=spawn_job, args=(raw_catalog, str(controller.ledger.root), kind, exp, run, key, None, queue, barrier)) for _ in range(4)]
    for p in processes: p.start()
    for p in processes: p.join(60)
    assert all(not p.is_alive() and p.exitcode == 0 for p in processes)
    results = [queue.get(timeout=5) for _ in processes]
    assert all(calls == 0 for _, calls in results)
    # A contender arriving after commit may reuse, but must never claim/evaluate.
    item = controller.reference_item(key) if kind == "reference" else controller.candidate_item(exp, run)
    assert len(controller.ledger.attempts(item)) == 1
    assert (controller.ledger.item(item) / "accepted.json").exists()
    assert any(state == "accepted" for state, _ in results)
    assert not list(controller.ledger.root.glob("fit_violation_*.json"))


@pytest.mark.parametrize("stage", ["after_claim", "after_sidecar", "before_commit", "after_commit", "orphan", "partial"])
def test_process_death_atomic_recovery_preserves_evidence(raw_catalog, controller, stage):
    ctx = mp.get_context("spawn"); queue = ctx.Queue()
    exp, run = controller.catalog.identities()[0]; key = controller.catalog.task(exp, run)["reference_key"]
    kind = stage if stage in ("orphan", "partial") else "reference"
    process = ctx.Process(target=spawn_job, args=(raw_catalog, str(controller.ledger.root), kind, exp, run, key, stage, queue))
    process.start(); process.join(60)
    assert not process.is_alive() and process.exitcode in (73, 74, 75)
    item = controller.reference_item(key); paths = controller.ledger.attempts(item); path = paths[0]
    claim = read_json(path / "claim.json"); before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    validator = controller.reference_validator(key)
    result = controller.ledger.read(item, validator)
    assert (result is not None) == (stage == "after_commit")
    action = "acknowledge_commit" if stage == "after_commit" else "publish_staged" if stage == "before_commit" else "retry_infrastructure"
    if stage in ("before_commit", "after_commit"):
        with pytest.raises(ValueError): controller.ledger.recover(item, claim["attempt_id"], reviewer="test", reason="test", action="retry_infrastructure", validator=validator)
    with pytest.raises(ValueError, match="mismatch"):
        controller.ledger.recover(item, "wrong-attempt", reviewer="test", reason="test", action=action, validator=validator)
    review = controller.ledger.recover(item, claim["attempt_id"], reviewer="synthetic-test-reviewer", reason="injected process death", action=action, validator=validator)
    assert review["termination_proof"]["verified"]
    assert not list(controller.ledger.root.glob("fit_violation_*.json"))
    # Retrying the identical reviewed recovery is idempotent and never refits.
    assert controller.ledger.recover(item, claim["attempt_id"], reviewer="synthetic-test-reviewer", reason="injected process death", action=action, validator=validator) == review
    assert all(p.read_bytes() == payload for p, payload in before.items())
    controller.run_reference(key)
    assert len(controller.ledger.attempts(item)) == (1 if stage in ("before_commit", "after_commit") else 2)
    assert controller.ledger.read(item, validator)["result"]["field_status"] == "finite_valid_field"


def plan_for(controller):
    return scheduler.chunk_plan(controller, catalog_path="catalog.json", manifest_path="manifest.json",
                                specification_path="spec.json", python_path="python>=3.12.4", chunk_size=2)


def test_scheduler_disabled_bounded_plan_and_exact_dispatch(controller):
    plan = plan_for(controller)
    assert len(plan["selected"]) == 2 and plan["resources"]["memory_mib"] is None
    assert plan["source_manifest_sha256"] == controller.catalog.source
    assert not plan["submission_enabled"] and not plan["sbatch_called"]
    scheduler.dispatch(controller, plan, 1, synthetic=True)
    with pytest.raises(ValueError): scheduler.dispatch(controller, plan, 3, synthetic=True)
    with pytest.raises(PermissionError): scheduler.dispatch(controller, plan, 1)
    with pytest.raises(PermissionError): scheduler.submit(controller, plan, execute=True, production_authorized=True)
    with pytest.raises(ValueError): scheduler.chunk_plan(controller, catalog_path="c", manifest_path="m", specification_path="s", python_path="p", chunk_size=100)
    with pytest.raises(ValueError): scheduler.chunk_plan(controller, catalog_path="c", manifest_path="m", specification_path="s", python_path="p", queue_text="71_[1-9]|RUNNING|x")
    changed = sealed({**plan, "source_manifest_sha256": "bad"})
    with pytest.raises(ValueError): scheduler.dispatch(controller, changed, 1, synthetic=True)


@pytest.mark.parametrize("response", ["lost", "ambiguous", "accepted"])
def test_mock_intents_lost_status_cancellation_and_duplicate_prevention(controller, response):
    plan = plan_for(controller)
    backend = scheduler.MockBackend(response="71;mock" if response != "ambiguous" else "unknown", lost=response == "lost")
    if response == "accepted": scheduler.mock_submit(controller, plan, backend)
    else:
        with pytest.raises((RuntimeError, ValueError)): scheduler.mock_submit(controller, plan, backend)
    assert backend.calls == 1
    with pytest.raises(FileExistsError): scheduler.mock_submit(controller, plan, backend)
    intent = next(p for p in (controller.ledger.root / "scheduler_mock").glob("*.intent.json") if p.name != "controller.intent.json")
    token = intent.name.split(".")[0]; name = read_json(intent)["job_name"]
    if response != "accepted":
        assert plan_for(controller)["blocked"] == ["uncertain_submission_intent"]
        with pytest.raises(ValueError): scheduler.reconcile_mock(controller, token, queue_text="", accounting="")
        with pytest.raises(ValueError): scheduler.reconcile_mock(controller, token, queue_text=f"71_1|RUNNING|{name}", accounting="")
        with pytest.raises(ValueError): scheduler.reconcile_mock(controller, token, queue_text="", accounting=f"71_1|FAILED|{name}")
        receipt = scheduler.reconcile_mock(controller, token, queue_text="", accounting=f"71_1|CANCELLED|{name}\n71_2|COMPLETED|{name}")
        assert receipt["run_mapping"][1]["slurm_job_id"] == "71_2"
    # Cancellation/lost worker does not make an allocated row automatically runnable.
    with pytest.raises(FileExistsError): scheduler.mock_submit(controller, plan, backend)


def test_shell_template_controls_and_production_exit():
    shell = Path("hpc/native_response_chunk_v1.sh").read_text()
    assert "exit 2" in shell and "3,12,4" in shell
    assert "NUMBA_NUM_THREADS=1" in shell and "MPLBACKEND=Agg" in shell
    assert "sbatch " not in shell and "srun " not in shell and "ssh " not in shell


def test_execution_dependency_closure_and_old_source_guard():
    from thesis_AHS.scientific_provenance import source_paths
    paths = source_paths()
    assert "hpc/native_response_campaign.py" in paths and "hpc/native_response_chunk_v1.sh" in paths
    assert "thesis_AHS/execution/response_transactions.py" in paths
    assert not any("Reports" in p or "manifest" in p.lower() for p in paths)


def test_production_size_and_unknown_flags_refused_before_binding(raw_catalog):
    inputs = fixture_inputs()
    with pytest.raises(ValueError): make_development_catalog(inputs * 4, fake_manifest(), proposed_specification())
    with pytest.raises(ValueError): make_development_catalog([(inputs[0][0], inputs[0][1] * 20)], fake_manifest(), proposed_specification())
    raw = sealed({**deepcopy(raw_catalog), "execution_authorized": True})
    with pytest.raises(ValueError): Catalog(raw, fake_manifest(), proposed_specification(), manifest_checker=lambda *a: None)


@pytest.mark.parametrize("stage", ["before_commit", "after_commit"])
def test_candidate_process_death_reuses_staged_or_committed_record(raw_catalog, controller, stage):
    ctx = mp.get_context("spawn"); queue = ctx.Queue()
    exp, run = controller.catalog.identities()[0]; key = controller.catalog.task(exp, run)["reference_key"]
    controller.run_reference(key)
    process = ctx.Process(target=spawn_job, args=(raw_catalog, str(controller.ledger.root), "candidate", exp, run, key, stage, queue))
    process.start(); process.join(60)
    assert not process.is_alive() and process.exitcode == 73
    item = controller.candidate_item(exp, run); path = controller.ledger.attempts(item)[0]
    claim = read_json(path / "claim.json"); validator = controller.candidate_validator(exp, run)
    action = "publish_staged" if stage == "before_commit" else "acknowledge_commit"
    controller.ledger.recover(item, claim["attempt_id"], reviewer="test", reason="injected candidate death", action=action, validator=validator)
    def no_evaluation(*a): pytest.fail("recovery must reuse, never refit")
    controller.evaluator = no_evaluation
    result = controller.run_candidate(exp, run)
    assert result["responses"]["within_tolerance_mean_percent"] == 100
    assert len(controller.ledger.attempts(item)) == 1
    assert not list(controller.ledger.root.glob("fit_violation_*.json"))


def test_remote_live_and_partial_owners_cannot_be_recovered(controller):
    key = next(iter(controller.catalog.references)); item = controller.reference_item(key)
    path, claim = controller.ledger.claim(item)
    from thesis_AHS.execution.response_transactions import owner_terminated
    with pytest.raises(ValueError, match="recorded host"): owner_terminated({**claim, "hostname": "unverifiable remote host"})
    # Never infer recovery from timestamps or incomplete claim metadata.
    claim_path = path / "claim.json"; claim_path.write_text('{"partial":')
    assert controller.ledger.phase(item) == "corrupt"
    with pytest.raises(ValueError): controller.ledger.recover(item, claim["attempt_id"], reviewer="test", reason="test", action="retry_infrastructure", validator=controller.reference_validator(key))


def test_prepared_recovery_itself_can_resume_after_review(controller, raw_catalog):
    ctx = mp.get_context("spawn"); queue = ctx.Queue()
    exp, run = controller.catalog.identities()[0]; key = controller.catalog.task(exp, run)["reference_key"]
    process = ctx.Process(target=spawn_job, args=(raw_catalog, str(controller.ledger.root), "reference", exp, run, key, "before_commit", queue))
    process.start(); process.join(60); assert process.exitcode == 73
    item = controller.reference_item(key); path = controller.ledger.attempts(item)[0]
    claim = read_json(path / "claim.json"); validator = controller.reference_validator(key)
    with patch.object(controller.ledger, "commit", side_effect=RuntimeError("recovery interruption")):
        with pytest.raises(RuntimeError): controller.ledger.recover(item, claim["attempt_id"], reviewer="test", reason="test", action="publish_staged", validator=validator)
    assert (path / "recovery.json").exists() and controller.ledger.read(item, validator) is None
    with pytest.raises(ValueError): controller.ledger.recover(item, claim["attempt_id"], reviewer="different", reason="test", action="publish_staged", validator=validator)
    controller.ledger.recover(item, claim["attempt_id"], reviewer="test", reason="test", action="publish_staged", validator=validator)
    assert controller.ledger.read(item, validator) is not None
