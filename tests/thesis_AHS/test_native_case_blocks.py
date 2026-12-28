"""Tuning and held-out preparation, blocks, merge: no native fits, synthetic results only."""
from collections import Counter
from copy import deepcopy

import pytest

from case_block_support import (no_native_fits, prepare, synthetic_selection, validation_binding,
                                varied_synthetic_evaluator)
import hpc.native_morris_array as arrays
from thesis_AHS import morris_campaign_v2 as campaign
from thesis_AHS.execution import merge_native_case_blocks as merge
from thesis_AHS.execution import native_case_blocks as cases
from thesis_AHS.execution import native_morris_blocks as blocks
from thesis_AHS.execution import select_tuned_settings as selection
from thesis_AHS.execution.block_campaigns import HELDOUT_ID, TUNING_ID
from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import read_json


@pytest.fixture(autouse=True)
def guard():
    with no_native_fits() as guards:
        yield guards


@pytest.fixture(scope="session")
def binding(tmp_path_factory):
    with no_native_fits():
        return validation_binding(tmp_path_factory.mktemp("binding") / "synthetic")


@pytest.fixture(scope="session")
def tuning(binding, tmp_path_factory):
    with no_native_fits():
        result = prepare(TUNING_ID, binding, tmp_path_factory.mktemp("tuning") / "plan")
        return blocks.load_plan(result["plan"], result["plan_file_sha256"])


@pytest.fixture(scope="session")
def heldout(binding, tmp_path_factory):
    root = tmp_path_factory.mktemp("heldout")
    with no_native_fits():
        synthetic_selection(root / "Tuning_Selection.json")
        result = prepare(HELDOUT_ID, binding, root / "plan", root / "Tuning_Selection.json")
        return blocks.load_plan(result["plan"], result["plan_file_sha256"])


def exact_partition(plan, blocks_per_phase):
    catalog = blocks.read_catalog(plan); tasks = {}; slots = []
    for phase in ("reference", "candidate"):
        shards = [blocks.load_shard(plan, phase, d["block_id"]) for d in plan["phase_blocks"][phase]]
        assert len(shards) == blocks_per_phase[phase] and all(len(s["tasks"]) <= 100 for s in shards)
        tasks[phase] = [t for s in shards for t in s["tasks"]]; slots += [t["slot"] for t in tasks[phase]]
    everything = tasks["reference"] + tasks["candidate"]
    assert slots == list(range(1, len(everything) + 1))
    assert len({content_hash(t["item"]) for t in everything}) == len(everything)
    kinds = {i: r["row_kind"] for i, r in catalog._rows.items()}
    declared = [i for i, kind in kinds.items() if kind != "anchor"]
    assert [(t["item"]["experiment_id"], t["item"]["run_id"]) for t in tasks["candidate"]] == declared
    assert [t["item"]["reference_key"] for t in tasks["reference"]] == list(catalog.references)
    return catalog, kinds, declared


def check_rows(catalog, design_cases):
    """Section 4: distinct references, shared observations, anchor equal to reference."""
    observations = {}; ids = []
    for experiment in catalog.experiments:
        entry = experiment["entry"]; rows = entry["rows"]; ids.append(entry["replicate_id"])
        assert set(experiment) == {"entry"} and not {"trajectory_index", "step_index"} & set(rows[0])
        assert [r["task"]["run_id"] for r in rows] == list(range(1, len(rows) + 1))
        assert len({r["task"]["reference_key"] for r in rows}) == 1 and rows[0]["row_kind"] == "anchor"
        assert (rows[0]["effective_candidate"]["backend_parameters"]
                == rows[0]["task"]["reference_binding"]["effective_reference"]["backend_parameters"])
        observations.setdefault(entry["case_id"], set()).add(
            rows[0]["task"]["reference_binding"]["data"]["observations_sha256"])
    assert list(observations) == [c["case_id"] for c in design_cases] and all(len(v) == 1 for v in observations.values())
    assert list(dict.fromkeys(ids)) == [c["replicate_id"] for c in design_cases]


def test_frozen_design_identity_and_counts(tmp_path):
    design = cases.load_design()
    assert content_hash(design) == cases.DESIGN_SHA256
    assert (len(design["tuning_cases"]), len(design["heldout_cases"])) == (24, 48)
    assert {k: len(v) for k, v in design["tuning_settings"].items()} == {"rbf_tps_degree1": 64, "uk_exponential": 64}
    changed = deepcopy(design); changed["tuning_cases"][0]["replicate_id"] = 102
    publish(tmp_path / "changed.json", changed)
    with pytest.raises(ValueError, match="canonical hash"):
        cases.load_design(tmp_path / "changed.json")


def test_only_declared_replicates_are_accepted():
    config = deepcopy(cases.condition_templates()["ok_gaussian"])
    for value in (0, 1, 2, 101, 124, 201, 248):
        config["replication"]["replicate_id"] = value
        assert campaign.validate_experiment(config)["replication"]["replicate_id"] == value
    for value in (-1, 3, 100, 125, 200, 249, True, 101.0):
        config["replication"]["replicate_id"] = value
        with pytest.raises(ValueError, match="replicate"):
            campaign.validate_experiment(config)


def test_morris_campaign_still_declares_exactly_replicates_0_1_2():
    raw = read_json(campaign.FINAL_CONFIG)
    assert raw["replication"]["replicate_ids"] == [0, 1, 2] and len(campaign.experiments(raw)[1]) == 24
    for ids in ([0, 1, 101], [0, 1, 2, 101], [0, 1]):
        changed = deepcopy(raw); changed["replication"]["replicate_ids"] = ids
        with pytest.raises(ValueError):
            campaign.experiments(changed)


def test_configuration_changes_only_experiment_and_replicate():
    design = cases.load_design()
    for condition, template in cases.condition_templates().items():
        config = cases.case_configuration(template, design["heldout_cases"][0], condition)
        assert config["experiment_id"] == "heldout_201_" + condition
        config["experiment_id"] = template["experiment_id"]; config["replication"]["replicate_id"] = 0
        assert config == template


def test_tuning_partition_rows_and_references(tuning):
    catalog, kinds, declared = exact_partition(tuning, {"reference": 1, "candidate": 31})
    assert Counter(kinds.values()) == {"anchor": 48, "tuning": 3072} and len(catalog.references) == 48
    design = cases.load_design(); check_rows(catalog, design["tuning_cases"])
    for experiment in catalog.experiments:
        entry = experiment["entry"]; listed = design["tuning_settings"][entry["condition_id"]]
        assert [r["setting_id"] for r in entry["rows"]] == [None, *range(1, 65)]
        anchor = entry["rows"][0]["task"]["design_values"]
        for row, setting in zip(entry["rows"][1:], listed):
            assert row["task"]["design_values"] == {**anchor, **{k: v for k, v in setting.items() if k != "setting_id"}}
    assert tuning["limits"]["max_fits"] == 3120 and tuning["limits"]["max_jobs"] == 32


def test_heldout_partition_rows_and_defaults(heldout):
    catalog, kinds, declared = exact_partition(heldout, {"reference": 4, "candidate": 3})
    assert Counter(kinds.values()) == {"anchor": 336, "tuned": 96, "wbgeo_default": 144} and len(catalog.references) == 336
    check_rows(catalog, cases.load_design()["heldout_cases"])
    order = [int(e.split("_")[1]) for e, _ in declared]
    assert order == sorted(order) and set(Counter(order).values()) == {5}
    neighbors = Counter(); window = upper = 0
    for row in catalog._rows.values():
        values = dict(row["ordered_physical_values"])
        if row["row_kind"] == "wbgeo_default":
            settings = row["task"]["candidate_settings"]; context = settings["context"]
            assert row["effective_candidate"]["backend_parameters"] == settings["physical_values"] == values
            assert context["n_points"] == row["task"]["resolved_metadata"]["counts"]["n_total_observations"]
            if settings["method"] == "rbf":
                assert (values["kernel"], values["smoothing"], values["neighbors"]) == ("thin_plate_spline", .05, None)
            elif settings["method"] == "ordinary_kriging":
                assert (values["variogram_model"], values["nugget"]) == ("gaussian", 0.)
                neighbors[values["neighbors"]] += 1
                window += values["neighbors"] is not None and values["neighbors"] < context["n_points"]
            else:
                assert values["variogram_model"] == "gaussian"
                upper += values["range"] == .9 * max(context["data_scale"])
    assert neighbors == {30: 47, None: 1} and window == 38 and upper == 48
    assert heldout["tuning_selection"]["file_sha256"] == digest(heldout["tuning_selection"]["path"])


@pytest.mark.parametrize("kept,count", [((), 240), (("uk_exponential",), 192), (cases.TUNED_CONDITIONS, 144)])
def test_kept_reference_removes_exactly_48_candidates(kept, count, tmp_path):
    chosen = synthetic_selection(tmp_path / "selection.json", kept)
    tuned = cases.check_selection(chosen, cases.load_design(), runtime_bound=False)
    rows = [kind for *_, declared in cases.declared_rows(HELDOUT_ID, cases.load_design(), tuned) for kind, *_ in declared]
    assert len(rows) - rows.count("anchor") == count and rows.count("anchor") == 336


def test_selection_binding_is_strict(tmp_path):
    design = cases.load_design(); chosen = synthetic_selection(tmp_path / "selection.json")
    with pytest.raises(PermissionError, match="synthetic"):
        cases.check_selection(chosen, design, runtime_bound=True)
    changed = deepcopy(chosen); changed["conditions"]["rbf_tps_degree1"]["settings"]["log2_a_z"] += .1
    with pytest.raises(ValueError, match="frozen design"):
        cases.check_selection(sealed(changed), design, runtime_bound=False)
    with pytest.raises(ValueError):
        cases.check_selection(changed, design, runtime_bound=False)


def test_plan_refuses_other_counts_designs_and_execution(heldout):
    assert blocks.validate_plan(heldout) is heldout and arrays.validate_plan(heldout) is heldout
    with pytest.raises(PermissionError, match="Validation-only"):
        blocks.verify_plan_runtime(heldout)
    for change in (lambda p: p["counts"].update(candidate=239), lambda p: p.update(design_sha256="0" * 64),
                   lambda p: p["tuned_settings"]["uk_exponential"].update(decision="keep_reference"),
                   lambda p: p.update(tuning_selection=None), lambda p: p.update(campaign_id="other"),
                   lambda p: p.update(schema=blocks.SCHEMA), lambda p: p["limits"].update(max_fits=12720)):
        plan = deepcopy(heldout); change(plan)
        with pytest.raises(ValueError):
            blocks.validate_plan(sealed(plan))


def small_synthetic_run(plan, tmp_path, monkeypatch, keys, candidates):
    """SYNTHETIC: selected references, a barrier over them, and their candidates."""
    plan = deepcopy(plan); plan["paths"]["output_root"] = str(tmp_path / "SYNTHETIC_output"); accepted = {}
    evaluator = varied_synthetic_evaluator
    for phase, wanted in (("reference", keys), ("candidate", candidates)):
        for descriptor in plan["phase_blocks"][phase]:
            shard = blocks.load_shard(plan, phase, descriptor["block_id"])
            tasks = [t for t in shard["tasks"] if (t["item"]["reference_key"] if phase == "reference"
                     else (t["item"]["experiment_id"], t["item"]["run_id"])) in wanted]
            if not tasks:
                continue
            controller = blocks.native_block_controller(plan, shard, {"identity_sha256": "a" * 64}, lambda *args: None)
            controller.evaluator = evaluator
            for task in tasks:
                controller.run_task(task)
                if phase == "reference":
                    marker = controller.ledger.item(task["item"]) / "accepted.json"
                    accepted[task["item"]["reference_key"]] = {"item": task["item"], "accepted_sha256": digest(marker)}
            with pytest.raises(FileExistsError):
                controller.run_task(tasks[0])
        monkeypatch.setattr(blocks, "read_reference_barrier", lambda p: {"references": accepted})
    return plan


def test_synthetic_tuning_end_to_end_keeps_every_row(tuning, tmp_path, monkeypatch):
    catalog = blocks.read_catalog(tuning); keys = list(catalog.references)[:2]
    wanted = [i for i, r in catalog._rows.items() if r["row_kind"] == "tuning" and r["task"]["reference_key"] in keys][::16]
    plan = small_synthetic_run(tuning, tmp_path, monkeypatch, keys, wanted)
    report = merge.build_report(plan); rows = report["rows"]
    assert Counter(r["kind"] for r in rows) == {"reference": 48, "tuning": 3072}
    assert len(report["missing_or_corrupt"]) == 3120 - 2 - len(wanted) and report["all_fits_have_native_records"] is False
    done = [r for r in rows if r["kind"] == "tuning" and r["outcome"] != "unstarted"]
    assert [(r["experiment_id"], r["run_id"]) for r in done] == wanted
    reference = {r["reference_key"]: r for r in rows if r["kind"] == "reference"}
    for row in done:
        assert row["difference_within_tolerance_mean_percent"] == pytest.approx(
            row["within_tolerance_mean_percent"] - reference[row["reference_key"]]["within_tolerance_mean_percent"])
    untouched = next(r for r in rows if r["outcome"] == "unstarted")
    assert untouched["within_tolerance_mean_percent"] is None and "infrastructure" in untouched["within_tolerance_mean_percent_reason"]
    result = merge.write_report(tmp_path / "SYNTHETIC_report", report)
    assert result["rows"] == 3120 and "NOT A COMPLETE NATIVE RESULT" in (tmp_path / "SYNTHETIC_report/summary.txt").read_text()
    assert len((tmp_path / "SYNTHETIC_report/runs.csv").read_text().splitlines()) == 3121
    with pytest.raises(FileExistsError):
        merge.write_report(tmp_path / "SYNTHETIC_report", report)
    with pytest.raises(selection.SelectionReviewRequired, match="missing or damaged"):
        selection.select_settings(report)
    # Complete the table by hand (SYNTHETIC) to pass it through selection and into the held-out preparation.
    for row in report["rows"]:
        better = row["condition_id"] == "rbf_tps_degree1" and row["setting_id"] == 9
        row.update(outcome="finite_complete", field_status="finite_valid_field", strict_reconstruction_indicator=1,
                   within_tolerance_mean_percent=60. if better else 50., finite_field_lithology_match_percent=90.)
    report["missing_or_corrupt"] = []; report = sealed(report)
    chosen = selection.select_settings(report); publish(tmp_path / "SYNTHETIC_selection.json", chosen)
    tuned = cases.check_selection(chosen, cases.load_design(), runtime_bound=False)
    assert tuned["rbf_tps_degree1"]["setting_id"] == 9 and tuned["uk_exponential"]["decision"] == "keep_reference"
    with pytest.raises(PermissionError):
        cases.check_selection(chosen, cases.load_design(), runtime_bound=True)


def test_synthetic_heldout_end_to_end(heldout, tmp_path, monkeypatch):
    catalog = blocks.read_catalog(heldout)
    first = [e["entry"] for e in catalog.experiments[:7]]
    keys = [e["rows"][0]["task"]["reference_key"] for e in first]
    wanted = [(e["experiment_id"], r["task"]["run_id"]) for e in first for r in e["rows"][1:]]
    assert len(wanted) == 5 and any(len(e["rows"]) == 1 for e in first)  # References without any candidate.
    plan = small_synthetic_run(heldout, tmp_path, monkeypatch, keys, wanted)
    report = merge.build_report(plan)
    assert Counter(r["kind"] for r in report["rows"]) == {"reference": 336, "tuned": 96, "wbgeo_default": 144}
    assert len(report["missing_or_corrupt"]) == 576 - 12
    lonely = next(r for r in report["rows"] if r["experiment_id"] == "heldout_201_ok_spherical")
    assert lonely["kind"] == "reference" and lonely["outcome"].startswith("finite_")
    assert all(c["status"] == "incomplete" and c["improvement"] is None
               and c["responses"]["within_tolerance_mean_percent"]["undefined_cases"] == 47
               for c in report["heldout_analysis"]["contrasts"])
    merge.write_report(tmp_path / "SYNTHETIC_report", report)
    assert {p.name for p in (tmp_path / "SYNTHETIC_report").iterdir()} == {
        "Case_Report.json", "runs.csv", "Missing_Runs.json", "summary.txt", "contrasts.csv", "reference_settings.csv"}
    # A damaged accepted record is listed and nulled, never dropped.
    controller = blocks.controller_for_catalog(plan, blocks.read_catalog(plan))
    marker = controller.ledger.item(controller.candidate_item(*wanted[0])) / "accepted.json"
    result = next(marker.parent.glob("attempts/*/stage/result.json")); result.write_bytes(result.read_bytes() + b" ")
    damaged = merge.build_report(plan)
    entry, = [m for m in damaged["missing_or_corrupt"] if (m["experiment_id"], m["run_id"]) == wanted[0]]
    row, = [r for r in damaged["rows"] if (r["experiment_id"], r["run_id"]) == wanted[0]]
    assert entry["status"] == "corrupt" and row["within_tolerance_mean_percent"] is None and len(damaged["rows"]) == 576
    # With a damaged reference the candidate keeps its own values, but has no paired difference.
    key = blocks.read_catalog(plan).task(*wanted[1])["reference_key"]
    stage = next((controller.ledger.item(controller.reference_item(key)) / "attempts").glob("*/stage/execution.json"))
    stage.write_bytes(stage.read_bytes() + b" ")
    damaged = merge.build_report(plan)
    row, = [r for r in damaged["rows"] if (r["experiment_id"], r["run_id"]) == wanted[1]]
    assert row["within_tolerance_mean_percent"] is not None and row["difference_within_tolerance_mean_percent"] is None
    assert row["difference_within_tolerance_mean_percent_reason"] == "matched_reference_unavailable"
    assert any(m["kind"] == "reference" and m["reference_key"] == key for m in damaged["missing_or_corrupt"])
