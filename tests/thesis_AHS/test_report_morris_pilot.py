"""Morris pilot reporting from mocked accepted metadata/rows; no fields or fits."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib

import pytest

from thesis_AHS.execution import report_morris_pilot as reporting
from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.response_reporting import PRIMARY_ABSOLUTE, PRIMARY_PAIRED, DIAGNOSTICS, STRICT_DESCRIPTIVE
from thesis_AHS.storage import json_bytes, read_json

NAMES = PRIMARY_ABSOLUTE+PRIMARY_PAIRED+DIAGNOSTICS+STRICT_DESCRIPTIVE


def row(status="finite_valid_field", complete=True, coverage=90.):
    responses = dict(zip(NAMES, [coverage, 98., 0., 0., 1. if complete else .8,
                                int(complete), 2. if complete else None, 1. if complete else None]))
    reasons = {name:("incomplete_geological_extraction" if name in STRICT_DESCRIPTIVE and not complete else None)
               for name in NAMES}
    if status != "finite_valid_field":
        responses = dict.fromkeys(NAMES)
        reasons = dict.fromkeys(NAMES, "candidate_infrastructure_unstarted" if status == "missing_data" else status)
    return {"field_status": status, "responses": responses, "response_reasons": reasons}


@pytest.fixture
def evidence(tmp_path):
    root = tmp_path/"results"; root.mkdir()
    stages = {}
    def stage(item):
        key = item.get("reference_key") or item["experiment_id"]+str(item["run_id"])
        base = root/"items"/key
        path = base/"attempts"/"0001"/"stage"; path.mkdir(parents=True)
        data = json_bytes({"total_native_evaluation_seconds": 2., "evaluation_cpu_seconds": 1.,
            "constructor_seconds": .1, "prediction_seconds": .3, "peak_process_rss_bytes": 100,
            "memory_scope": "process lifetime high-water"})
        (path/"native_execution.json").write_bytes(data)
        (base/"accepted.json").write_bytes(json_bytes(sealed({"generation": 1,
            "files_sha256": {"native_execution.json": hashlib.sha256(data).hexdigest()}})))
        stages[key] = base
        return item
    results = [row(), row(complete=False, coverage=0.), row("missing_data"), row("solver_error")]
    rows = []
    for i, result in enumerate(results):
        experiment = "a" if i < 3 else "b"; run = i+1 if i < 3 else 1; key = "r0" if i < 3 else "r1"
        record = None if i == 2 else {"pair": {"candidate": {**result, "status_detail": None}}}
        rows.append({"experiment_id": experiment, "run_id": run, "catalog_row": {"task": {"reference_key": key}},
            "record": record, "analysis_row": {"run_id": run, **result}, "infrastructure_error": None})
    refs = {"r0": ("finite_incomplete", {**row(complete=False, coverage=0.), "status_detail": None}),
            "r1": ("nongeological_failure", {**row("solver_error"), "status_detail": "solver failed"})}
    class Ledger:
        def item(self, item):
            key = item.get("reference_key") or item["experiment_id"]+str(item["run_id"])
            return stages[key]
    class Controller:
        def __init__(self):
            self.ledger = Ledger(); self.calls = []
            self.catalog = SimpleNamespace(experiments=[{"entry": {"experiment_id": e, "condition_id": e,
                "method": "rbf" if e == "a" else "ordinary_kriging", "replicate_id": 0}} for e in ("a", "b")])
        def merge(self, responses):
            self.calls.append(responses)
            return {"rows": deepcopy(rows), "analyses": [{"rankings": []}]}
        def reference_state(self, key): return refs[key]
        def reference_item(self, key): return {"kind": "reference", "reference_key": key}
        def candidate_item(self, experiment_id, run_id): return {"kind": "candidate", "experiment_id": experiment_id, "run_id": run_id}
    controller = Controller()
    tasks = [stage(controller.reference_item(key)) for key in refs]
    for item in rows:
        task = controller.candidate_item(item["experiment_id"], item["run_id"]); tasks.append(task)
        if item["record"] is not None: stage(task)
    for i in range(5): (root/"fit_ledger"/f"fit_{i:06d}").mkdir(parents=True)
    process = root/"worker_processes"; process.mkdir()
    (process/"chunk.json").write_bytes(json_bytes({"startup_wall_seconds": 3., "startup_cpu_seconds": 2.,
                                                "startup_process_highwater_rss_bytes": 80}))
    tasks = [{"catalog_index": 0, **task} for task in tasks]
    declaration = {"identity_sha256": "a"*64, "source_manifest_sha256": "b"*64,
        "paths": {"output_root": str(root)}, "limits": {"max_fits": 6}, "tasks": tasks}
    return declaration, controller, rows, refs, stages


def test_merge_keeps_all_rows_no_rank_and_reports_missing_separately(evidence):
    declaration, controller, rows, refs, stages = evidence
    report, merges, missing = reporting._build_report(declaration, [controller])
    assert controller.calls == [[]]
    assert report["declared_candidates"] == len(merges[0]["rows"]) == 4
    assert report["unique_reference_margins"] == 2
    assert report["candidate_summary"]["outcomes"]["finite_complete"] == 1
    assert report["candidate_summary"]["outcomes"]["finite_incomplete"] == 1
    assert report["missing_candidate_count"] == 1 and report["missing_reference_count"] == 0
    assert report["terminal_nongeological_failures"] == 2
    assert missing["missing_candidates"][0]["experiment_id"] == "a"
    assert missing["missing_candidates"][0]["run_id"] == 3
    assert missing["missing_candidates"][0]["response_reasons"][PRIMARY_ABSOLUTE[0]] == "candidate_infrastructure_unstarted"
    assert not missing["retry_authorized"] and report["requires_targeted_review"]
    assert not report["ranking_performed"] and not report["production_ready"]
    check_seal(report); check_seal(missing)


def test_finite_incomplete_zero_coverage_remains_defined_strict_is_descriptive(evidence):
    declaration, controller, *_ = evidence
    report, *_ = reporting._build_report(declaration, [controller])
    condition = report["conditions"][0]
    coverage = condition["candidates"]["responses"][PRIMARY_ABSOLUTE[0]]
    assert coverage["defined_rows"] == 2 and coverage["minimum"] == 0
    assert condition["candidates"]["responses"]["mean_rmse"]["defined_rows"] == 1
    assert condition["candidates"]["responses"]["mean_rmse"]["missing_reason_counts"] == {
        "incomplete_geological_extraction": 1, "candidate_infrastructure_unstarted": 1}
    assert condition["paired_primary_both_defined"] == 2
    assert condition["references"]["responses"][PRIMARY_ABSOLUTE[0]]["defined_rows"] == 1


def test_actual_execution_startup_memory_and_disk_scopes(evidence):
    declaration, controller, *_ = evidence
    report, *_ = reporting._build_report(declaration, [controller])
    assert report["accepted_margins"] == report["fit_slots_consumed"] == 5
    assert report["execution_metrics"]["total_native_evaluation_seconds"]["sum"] == 10
    assert report["execution_metrics"]["evaluation_cpu_seconds"]["sum"] == 5
    assert report["execution_metrics"]["peak_process_rss_bytes"]["maximum"] == 100
    assert report["execution_metrics"]["peak_process_rss_bytes"]["sum"] is None
    assert report["worker_startup"][0]["record"]["startup_wall_seconds"] == 3
    actual = sum(p.stat().st_size for p in Path(declaration["paths"]["output_root"]).rglob("*") if p.is_file())
    assert report["results_disk_bytes_before_this_report"] == actual


def test_public_build_uses_native_false_loader(evidence, monkeypatch):
    declaration, controller, *_ = evidence
    from thesis_AHS.execution import native_campaign_worker
    calls = []
    monkeypatch.setattr(native_campaign_worker, "controllers_for_declaration", lambda d, native: calls.append((d,native)) or [controller])
    reporting.build_report(declaration)
    assert calls == [(declaration, False)]


def test_corrupt_native_execution_metrics_fail_closed(evidence):
    declaration, controller, rows, refs, stages = evidence
    stage = stages["r0"]/"attempts"/"0001"/"stage"
    (stage/"native_execution.json").write_text("{}")
    with pytest.raises(ValueError, match="metrics hash differs"):
        reporting._build_report(declaration, [controller])


def test_missing_or_duplicate_merged_ids_refused(evidence):
    declaration, controller, rows, refs, stages = evidence
    original = controller.merge
    controller.merge = lambda responses: {"rows": deepcopy(rows[:-1]), "analyses": [{"rankings": []}]}
    with pytest.raises(ValueError, match="every declared"): reporting._build_report(declaration, [controller])
    controller.merge = lambda responses: {"rows": deepcopy(rows+[rows[0]]), "analyses": [{"rankings": []}]}
    with pytest.raises(ValueError, match="every declared"): reporting._build_report(declaration, [controller])


def test_report_write_exclusive_preserves_full_merge(evidence, tmp_path):
    declaration, controller, *_ = evidence
    report, merges, missing = reporting._build_report(declaration, [controller])
    output = tmp_path/"report"
    result = reporting.write_report(output, report, merges, missing)
    assert result["fits"] == 0
    assert len(read_json(output/"Merged_0.json")["rows"]) == 4
    assert read_json(output/"Missing_Runs.json")["retry_authorized"] is False
    assert read_json(output/"Pilot_Report.json")["ranking_performed"] is False
    with pytest.raises(FileExistsError): reporting.write_report(output, report, merges, missing)


def test_reference_failure_keeps_absolute_candidate_responses(evidence):
    declaration, controller, rows, *_ = evidence
    finite = row(coverage=75.)
    for name in PRIMARY_PAIRED:
        finite["responses"][name] = None
        finite["response_reasons"][name] = "reference_solver_error"
    rows[-1]["analysis_row"] = {"run_id": 1, **finite}
    rows[-1]["record"]["pair"]["candidate"] = {**finite, "status_detail": None}
    report, *_ = reporting._build_report(declaration, [controller])
    condition = report["conditions"][1]
    assert condition["candidates"]["responses"][PRIMARY_ABSOLUTE[0]]["defined_rows"] == 1
    assert condition["candidates"]["responses"][PRIMARY_ABSOLUTE[0]]["mean"] == 75.
    assert condition["candidates"]["responses"][PRIMARY_PAIRED[0]]["defined_rows"] == 0
    assert condition["candidates"]["responses"][PRIMARY_PAIRED[0]]["missing_reason_counts"] == {"reference_solver_error": 1}
    assert condition["declared_candidates"] == 1 and condition["paired_primary_both_defined"] == 0
