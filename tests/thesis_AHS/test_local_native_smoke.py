"""No-fit safety checks for the fixed local native smoke path."""

from copy import deepcopy
from pathlib import Path
import pytest

from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.execution.local_native_smoke import (
    MAX_FITS, NAMESPACE, FitBudget, LocalNativeSmokeController, supplied_inputs,
    make_plan, validate_plan,
)
from thesis_AHS.execution.response_transactions import publish
from thesis_AHS.native_response_catalog import Catalog, make_development_catalog, sealed
from thesis_AHS.response_contract import VERSION, content_hash, definitions
from thesis_AHS.execution.paired_response_controller import Controller


@pytest.fixture(scope="module")
def diagnostic():
    manifest = {"response_version": VERSION, "production_authorized": False,
        "scientific_ready_for_production": False, "definition_sha256": content_hash(definitions()),
        "environment": {"synthetic_test_only": True}}
    manifest["manifest_sha256"] = content_hash(manifest)
    spec = proposed_specification()
    catalogs = [Catalog(make_development_catalog(v, manifest, spec), manifest, spec,
                        manifest_checker=lambda *a: None) for v in supplied_inputs()]
    return catalogs, make_plan(catalogs)


@pytest.fixture
def controller(diagnostic, tmp_path):
    catalogs, plan = diagnostic
    root = tmp_path / NAMESPACE
    publish(root / "Smoke_Plan.json", plan)
    from thesis_AHS.execution.response_transactions import digest
    publish(root / "Declaration.json", {"plan_sha256": digest(root / "Smoke_Plan.json")})
    return LocalNativeSmokeController(catalogs, 0, root, plan)


def test_exact_seven_pairs_full_unchanged_catalog_validation(diagnostic):
    catalogs, plan = diagnostic
    validate_plan(plan, catalogs)
    assert len(plan["pairs"]) == 7
    assert sum(c.counts()["candidate_evaluations"] for c in catalogs) == 256
    for p in plan["pairs"]:
        t = p["row"]["task"]
        assert t["normalized_design_values"][0] == .8
        assert t["resolved_metadata"]["counts"]["n_locations"] == 42
        assert t["reference_binding"]["grid"]["resolution"] == [50, 50, 50]
        if p["condition_id"] != "rbf_tps_degree1":
            assert any(p["row"]["effective_candidate"]["metadata"]["rotations"].values())


@pytest.mark.parametrize("mutation", ["budget", "pairs", "source", "production", "run", "coordinates"])
def test_plan_mutation_refused(diagnostic, mutation):
    catalogs, original = diagnostic
    plan = deepcopy(original)
    if mutation == "budget": plan["maximum_backend_fits"] = 15
    if mutation == "pairs": plan["pairs"].pop()
    if mutation == "source": plan["source_manifest_sha256"] = "0" * 64
    if mutation == "production": plan["production_authorized"] = True
    if mutation == "run": plan["pairs"][0]["run_id"] = 2
    if mutation == "coordinates": plan["pairs"][0]["row"]["ordered_design_values"][0] = 0.
    with pytest.raises(ValueError): validate_plan(sealed(plan), catalogs)


def test_persisted_budget_counts_aborted_and_refuses_retry(diagnostic, tmp_path):
    _, plan = diagnostic
    budget = FitBudget(tmp_path, plan)
    for identity in budget.allowed:
        slot = budget.begin(identity, "no_backend_called")
        assert (slot / "entered.json").is_file()
    assert len(list(budget.root.glob("fit_*"))) == MAX_FITS
    with pytest.raises(PermissionError, match="ceiling"): budget.begin(budget.allowed[0], "rbf")
    with pytest.raises(PermissionError, match="Undeclared"): budget.begin((99, "x", "candidate"), "rbf")


def test_aborted_fit_slot_cannot_be_reentered(diagnostic, tmp_path):
    _, plan = diagnostic
    first = FitBudget(tmp_path, plan)
    first.begin(first.allowed[0], "no_backend_called")
    second = FitBudget(tmp_path, plan)
    with pytest.raises(FileExistsError): second.begin(second.allowed[0], "no_backend_called")
    assert len(list(second.root.glob("fit_*"))) == 1


def test_reference_first_no_unavailable_override(controller):
    exp = controller.plan_record["pairs"][0]["experiment_id"]
    with pytest.raises(ValueError, match="reference-first"): controller.run_candidate(exp, 1)
    with pytest.raises(PermissionError): controller.run_candidate(exp, 1, allow_unavailable_reference=True)
    assert not controller.ledger.root.exists()


def test_only_predeclared_dispatch_no_synthetic_resume(controller):
    exp = controller.plan_record["pairs"][0]["experiment_id"]
    with pytest.raises(PermissionError): controller.run_candidate(exp, 2)
    with pytest.raises(PermissionError): controller.run_reference("undeclared")
    with pytest.raises(PermissionError): controller.resume_synthetic()
    with pytest.raises(ValueError, match="missing work"): controller.resume_accepted()
    assert not controller.ledger.root.exists()


def test_scheduler_environment_refused_before_source_or_fit(controller, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    with pytest.raises(PermissionError, match="LOCAL"): controller._allowed()


def test_changed_declaration_refused(controller):
    p = controller.root / "Smoke_Plan.json"
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="declaration changed"): controller._allowed()


def test_native_controller_does_not_enable_base_or_submit(controller):
    from hpc.native_response_campaign import submit, dispatch
    base = Controller(controller.catalog, controller.root / "base")
    with pytest.raises(PermissionError, match="Production blocked"): base.run_reference(next(iter(base.catalog.references)))
    with pytest.raises(PermissionError, match="Production blocked"): submit(controller, {}, execute=True, production_authorized=True)


def test_actual_source_check_cannot_be_replaced_by_catalog_checker(controller):
    # The fixture checker accepts its synthetic manifest, but native dispatch
    # must compare the manifest directly with actual source/environment bytes.
    with pytest.raises(ValueError, match="identity changed"):
        controller._allowed()
