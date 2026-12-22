"""Focused synthetic/no-fit full-merge acceptance, with constructor guards."""

from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
import csv
import importlib
import shlex
import sys
from unittest.mock import patch

import numpy as np
import pytest

from thesis_AHS.execution import merge_native_morris_blocks as reporting
from thesis_AHS.execution import run_response_case as worker
from thesis_AHS.execution.paired_response_controller import Controller
from thesis_AHS.execution.response_synthetic import synthetic_evaluator
from thesis_AHS.native_response_catalog import Catalog, approved_configurations, make_development_catalog, check_seal, sealed
from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.morris_campaign_v2 import problem_for
from thesis_AHS.response_analysis import experiment_binding
from thesis_AHS.response_contract import VERSION, content_hash, definitions, error_result
from thesis_AHS.response_reporting import PRIMARY_ABSOLUTE, PRIMARY_PAIRED, PRIMARY_RESPONSES
from thesis_AHS.storage import json_bytes, read_json


@pytest.fixture(autouse=True)
def zero_native_fits():
    targets = ["scipy.interpolate.RBFInterpolator", "pykrige.ok3d.OrdinaryKriging3D",
               "pykrige.uk3d.UniversalKriging3D",
               "core.structural_modeling_components.interpolator_functions.radial_basis_function.RBFInterpolator",
               "core.structural_modeling_components.interpolator_functions.ordinary_kriging.OrdinaryKriging3D",
               "core.structural_modeling_components.interpolator_functions.universal_kriging.UniversalKriging3D",
               "thesis_AHS.execution.run_response_case.evaluate_native"]
    with ExitStack() as stack:
        guards = [stack.enter_context(patch(t, side_effect=AssertionError("zero native fits required"))) for t in targets]
        yield guards
        assert all(g.call_count == 0 for g in guards)


def miniature(rep=0):
    problem = {"num_vars": 2, "names": ["x", "y"], "bounds": [[0., 1.], [0., 1.]]}
    design = [[0., 0.], [.6, 0.], [.6, .6], [1., 1.], [.4, 1.], [.4, .4]]
    binding = experiment_binding(problem, design, experiment_id="test"+str(rep), method="rbf", condition_id="tps",
        variogram=None, replicate_id=rep, source_manifest_sha256="a"*64)
    rows = []
    for i, values in enumerate(design, 1):
        responses = dict(zip(PRIMARY_RESPONSES, (100*values[0], 50+50*values[1], 0., 0.)))
        responses.update(strict_reconstruction_indicator=0., crossing_completeness_mean_fraction=.8,
                         mean_rmse=None, mean_mae=None)
        reasons = {name: None for name in responses}
        reasons.update(mean_rmse="incomplete_geological_extraction", mean_mae="incomplete_geological_extraction")
        analysis_row = {"run_id": i, "experiment_binding_sha256": content_hash(binding), "design_values": values,
                        "field_status": "finite_valid_field", "responses": responses, "response_reasons": reasons}
        rows.append({"experiment_id": binding["experiment_id"], "run_id": i, "analysis_row": analysis_row})
    entry = {k: binding[k] for k in ("experiment_id", "method", "condition_id", "variogram", "replicate_id")}
    entry.update(rows=[{"task": {"run_id": i}} for i in range(1, 7)],
        analysis_settings={"levels": 6, "optimal_trajectories": 2,
                           "analysis": {"seed": 123, "num_resamples": 1000, "conf_level": .95, "scaled": False}})
    return {"entry": entry, "problem": problem, "design": design, "binding": binding}, rows


def test_primary_full_vectors_zero_and_strict_errors_descriptive():
    experiment, rows = miniature()
    analyses, summaries, stability = reporting.analyze_merged_rows([experiment], rows)
    assert all(e["eligible"] for e in analyses[0]["eligibility"])
    assert set(r["response"] for r in analyses[0]["rankings"]) == set(PRIMARY_RESPONSES)
    assert len(analyses[0]["rows"]) == len(rows) == 6
    assert summaries[0]["outcomes"]["finite_incomplete"] == 6
    assert summaries[0]["responses"]["mean_rmse"]["defined_rows"] == 0
    assert summaries[0]["responses"][PRIMARY_ABSOLUTE[0]]["minimum"] == 0.
    assert all(r["relative_mu_star"] in (0., 1.) for r in analyses[0]["rankings"])
    assert next(r for r in analyses[0]["rankings"] if r["response"] == PRIMARY_ABSOLUTE[0] and r["parameter"] == "x")["mu"] == pytest.approx(100.)
    assert all(s["missing_analyses"] == [1, 2] for s in stability)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "foreign_design", "foreign_binding"])
def test_missing_duplicate_reordered_and_foreign_complete_design_refused(mutation):
    experiment, rows = miniature()
    if mutation == "missing": rows.pop()
    if mutation == "duplicate": rows[-1] = deepcopy(rows[0])
    if mutation == "reordered": rows[0], rows[1] = rows[1], rows[0]
    if mutation == "foreign_design": rows[0]["analysis_row"]["design_values"] = [.6, .6]
    if mutation == "foreign_binding": rows[0]["analysis_row"]["experiment_binding_sha256"] = "b"*64
    with pytest.raises(ValueError):
        reporting.analyze_merged_rows([experiment], rows)


def test_nulls_block_only_affected_response_and_replicates_remain_separate():
    one, a = miniature(0); two, b = miniature(1); three, c = miniature(2)
    b[0]["analysis_row"]["responses"][PRIMARY_PAIRED[0]] = None
    b[0]["analysis_row"]["response_reasons"][PRIMARY_PAIRED[0]] = "reference_solver_error"
    analyses, summaries, stability = reporting.analyze_merged_rows([one, two, three], a+b+c)
    entry = next(e for e in analyses[1]["eligibility"] if e["response"] == PRIMARY_PAIRED[0])
    assert not entry["eligible"] and entry["valid_rows"] == 5 and entry["rows_removed"] == 0
    assert entry["null_reasons"] == {"reference_solver_error": 1}
    assert all(e["eligible"] for e in analyses[0]["eligibility"]+analyses[2]["eligibility"])
    group = next(s for s in stability if s["response"] == PRIMARY_PAIRED[0])
    assert group["eligible_replicates"] == [0, 2] and group["valid_analysis_coverage"] == 2/3
    assert len(analyses) == len(summaries) == 3


def test_native_observation_and_source_metadata_must_match_actual_linux_task():
    binding = {"data": {"observations_sha256": "a"*64}}
    evidence = {"execution": {"observations_sha256": "a"*64, "source_manifest_sha256": "b"*64}}
    reporting._verify_native_binding(evidence, binding, "b"*64)
    for key in ("observations_sha256", "source_manifest_sha256"):
        altered = deepcopy(evidence); altered["execution"][key] = "c"*64
        with pytest.raises(ValueError, match="Within-Linux"):
            reporting._verify_native_binding(altered, binding, "b"*64)


@pytest.mark.parametrize("runtime_valid", [True, False])
def test_cli_checks_bound_runtime_once_before_reading_any_results(monkeypatch, tmp_path, runtime_valid):
    calls = []; plan = {"test": "immutable runtime binding"}
    def verify(value):
        assert value is plan; calls.append("runtime")
        if not runtime_valid: raise ValueError("runtime binding differs")
    monkeypatch.setitem(sys.modules, "thesis_AHS.execution.native_morris_blocks", SimpleNamespace(
        load_plan=lambda path, expected_sha256: plan, verify_plan_runtime=verify))
    monkeypatch.setattr(reporting, "build_report", lambda value: calls.append("read") or ({}, [], [], {}))
    monkeypatch.setattr(reporting, "write_report", lambda *a, **k: {"fits": 0})
    arguments = ["--plan", str(tmp_path/"Plan.json"), "--plan-sha256", "a"*64,
                 "--output", str(tmp_path/"report")]
    if runtime_valid:
        reporting.main(arguments); assert calls == ["runtime", "read"]
    else:
        with pytest.raises(ValueError, match="runtime binding differs"):
            reporting.main(arguments)
        assert calls == ["runtime"]


@pytest.mark.parametrize("phase,block_id", [("reference", 50), ("candidate", 76)])
def test_actual_rendered_array_invocation_is_accepted_by_worker_parser(monkeypatch, phase, block_id):
    from hpc import native_morris_array as arrays
    blocks = importlib.import_module("thesis_AHS.execution.native_morris_blocks")
    plan = sealed({"schema": arrays.PLAN_SCHEMA, "campaign_id": "synthetic_cli", "scheduler_user": "fxa08040",
        "preparation_mode": "runtime_bound",
        "binding": {"source_commit": "a"*40, "source_manifest_sha256": "a"*64, "environment_sha256": "b"*64,
                    "dependency_lock_sha256": "c"*64, "installed_runtime_sha256": "d"*64, "cache_namespace": "e"*64},
        "paths": {"source_root": "/synthetic/source", "python": "/synthetic/venv/bin/python",
                  "output_root": "/synthetic/results", "declaration": "/synthetic/Authority.json",
                  "logs": "/synthetic/logs", "cache_root": "/synthetic/cache/"+"e"*64},
        "resources": {"partition": "c23ms", "account": "default", "cpus_per_task": 1,
                      "memory_mib": 8192, "walltime_seconds": 3600},
        "limits": {"max_tasks_per_block": 100, "max_running_jobs": 8, "max_fits": 12720, "max_jobs": 128},
        "phase_blocks": {kind: [{"block_id": i, "path": f"/synthetic/{kind}_{i:03d}.json", "sha256": "f"*64,
                                "task_count": min(100, total-i*100)} for i in range(count)]
                         for kind, (total, count) in arrays.PHASE_COUNTS.items()}})
    script = arrays.batch_script(plan, phase, plan_path="/synthetic/Plan.json", plan_file_sha256="1"*64,
        declaration_path="/synthetic/Authority.json", declaration_file_sha256="2"*64)
    tokens = shlex.split(script.splitlines()[-1])
    arguments = tokens[tokens.index("thesis_AHS.execution.native_morris_blocks")+1:]
    assert arguments[-2:] == ["--block-id", "$SLURM_ARRAY_TASK_ID"]
    arguments[-1] = str(block_id); calls = []
    monkeypatch.setattr(blocks, "run_block", lambda *a: calls.append(a) or {"synthetic_parser_only": True})
    blocks.main(arguments)
    assert calls == [("/synthetic/Plan.json", "1"*64, "/synthetic/Authority.json", "2"*64, phase, block_id)]


@pytest.fixture
def synthetic_campaign(tmp_path, monkeypatch):
    manifest = {"response_version": VERSION, "production_authorized": False, "scientific_ready_for_production": False,
                "definition_sha256": content_hash(definitions()), "environment": {"synthetic_test": True}}
    manifest["manifest_sha256"] = content_hash(manifest)
    config = next(c for c in approved_configurations().values()
                  if c["interpolation"]["method"] == "rbf" and c["replication"]["replicate_id"] == 0)
    problem = problem_for(config["factors"]); k = problem["num_vars"]; coordinates = []
    for start, direction in ((.2, 1), (.8, -1)):
        values = np.full(k, start); coordinates.append(values.copy())
        for i in range(k):
            values[i] += direction*.6; coordinates.append(values.copy())
    supplied = [{name: float(problem["bounds"][i][0]+u[i]*np.ptp(problem["bounds"][i]))
                 for i, name in enumerate(problem["names"])} for u in coordinates]
    raw = make_development_catalog([(config["experiment_id"], supplied)], manifest, proposed_specification())
    catalog = Catalog(raw, manifest, proposed_specification(), manifest_checker=lambda *a: None)
    monkeypatch.setattr(worker, "check_manifest", lambda *a, **k: manifest["manifest_sha256"])
    root = tmp_path/"results"
    controller = Controller(catalog, root/"transactions", synthetic_evaluator=synthetic_evaluator)
    # The adapter is deliberately stubbed at the immutable catalogue read seam;
    # all accepted markers, bundles, sidecars and worker records remain real.
    module = SimpleNamespace(read_catalog=lambda plan: catalog,
                             controller_for_catalog=lambda plan, value: controller)
    monkeypatch.setitem(sys.modules, "thesis_AHS.execution.native_morris_blocks", module)
    return {"identity_sha256": "a"*64, "paths": {"output_root": str(root)}}, catalog, controller


def test_actual_accepted_bundles_read_once_and_exclusive_machine_report(synthetic_campaign, tmp_path, monkeypatch):
    plan, catalog, controller = synthetic_campaign
    controller.resume_synthetic()
    block = controller.ledger.root.parent/"blocks"/"candidate_000"; block.mkdir(parents=True)
    (block/"started.json").write_bytes(json_bytes({"phase": "candidate", "block_id": 0, "startup_wall_seconds": .25}))
    (block/"completed.json").write_bytes(json_bytes({"phase": "candidate", "block_id": 0, "wall_seconds": .75}))
    calls = []; original = controller.reference_state
    monkeypatch.setattr(controller, "reference_state", lambda key: calls.append(key) or original(key))
    report, rows, refs, missing = reporting.build_report(plan)
    assert len(calls) == len(set(calls)) == len(catalog.references)
    assert len(rows) == 28 and len(refs) == len(catalog.references)
    assert report["accepted_margins"] == 28+len(refs)
    assert report["worker_startup"][0]["record"]["startup_wall_seconds"] == .25
    assert report["block_execution"][0]["record"]["wall_seconds"] == .75
    assert all(e["eligible"] for e in report["analyses"][0]["eligibility"])
    assert not missing["missing_or_corrupt"] and not report["requires_targeted_review"]
    assert report["representatives"][0]["run_id"] == 1
    check_seal(report); check_seal(missing)
    output = tmp_path/"report"
    assert reporting.write_report(output, report, rows, refs, missing)["fits"] == 0
    with (output/"runs.csv").open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    assert [int(r["run_id"]) for r in saved] == list(range(1, 29))
    assert read_json(output/"Full_Morris_Report.json")["rows_removed"] == 0
    assert (output/"morris_rankings.csv").is_file() and (output/"completeness.csv").is_file()
    with pytest.raises(FileExistsError): reporting.write_report(output, report, rows, refs, missing)


def test_terminal_reference_failure_preserves_absolute_candidate_and_never_reruns(synthetic_campaign):
    plan, catalog, controller = synthetic_campaign
    calls = []
    def evaluate(state, settings):
        calls.append(settings)
        return (error_result("solver_error", "synthetic failure"), None) if settings == state["reference"] else synthetic_evaluator(state, settings)
    controller.evaluator = evaluate; controller.resume_synthetic(); before = len(calls)
    report, rows, refs, missing = reporting.build_report(plan)
    assert len(calls) == before
    assert all(r[PRIMARY_ABSOLUTE[0]] == 100. for r in rows)
    assert all(r[PRIMARY_PAIRED[0]] is None and r[PRIMARY_PAIRED[0]+"_reason"] == "reference_solver_error" for r in rows)
    assert len(missing["terminal_nongeological_failures"]) == len(refs)
    assert [e["eligible"] for e in report["analyses"][0]["eligibility"]] == [True, True, False, False]


@pytest.mark.parametrize("issue", ["missing_candidate", "corrupt_candidate", "corrupt_reference"])
def test_missing_or_corrupt_never_drops_rows_and_ref_corruption_only_nulls_pairs(synthetic_campaign, issue):
    plan, catalog, controller = synthetic_campaign
    identities = catalog.identities(); first = identities[0]
    if issue == "missing_candidate":
        for key in catalog.references: controller.run_reference(key)
        for identity in identities[1:]: controller.run_candidate(*identity)
    else:
        controller.resume_synthetic()
        item = controller.candidate_item(*first) if issue == "corrupt_candidate" else controller.reference_item(catalog.task(*first)["reference_key"])
        (controller.ledger.item(item)/"accepted.json").write_text("{corrupt", encoding="utf-8")
    report, rows, refs, missing = reporting.build_report(plan)
    assert len(rows) == 28 and [r["run_id"] for r in rows] == list(range(1, 29))
    assert report["requires_targeted_review"] and len(missing["missing_or_corrupt"]) == 1
    eligibility = report["analyses"][0]["eligibility"]
    if issue == "corrupt_reference":
        assert all(r[PRIMARY_ABSOLUTE[0]] == 100. for r in rows)
        assert eligibility[0]["eligible"] and not eligibility[2]["eligible"]
    else:
        assert rows[0][PRIMARY_ABSOLUTE[0]] is None and eligibility[0]["valid_rows"] == 27
    assert not missing["retry_authorized"]
