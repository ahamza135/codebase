"""Reduced Sobol preparation, blocks and merge: no native fits, synthetic results only."""
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from case_block_support import no_native_fits, prepare, validation_binding, varied_synthetic_evaluator
import hpc.native_morris_array as arrays
from test_native_case_blocks import exact_partition, small_synthetic_run
from thesis_AHS import native_sobol_analysis as analysis
from thesis_AHS.execution import merge_native_case_blocks as merge
from thesis_AHS.execution import native_morris_blocks as blocks
from thesis_AHS.execution import native_sobol_blocks as sobol
from thesis_AHS.execution.block_campaigns import SOBOL_A_ID, SOBOL_B_ID
from thesis_AHS.execution.response_transactions import publish
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.sobol_design import validate_sobol_blocks


@pytest.fixture(autouse=True)
def guard():
    with no_native_fits() as guards:
        yield guards


@pytest.fixture(scope="session", params=[SOBOL_A_ID, SOBOL_B_ID], ids=["a", "b"])
def plan(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    with no_native_fits():
        result = prepare(request.param, validation_binding(root / "synthetic"), root / "plan")
        return blocks.load_plan(result["plan"], result["plan_file_sha256"])


def test_frozen_design_hybrids_and_halves(tmp_path):
    design = sobol.load_design()
    assert content_hash(design) == sobol.DESIGN_SHA256
    for condition, entry in design["conditions"].items():
        points = list(sobol.declared_points(design, condition)); p = sobol.problem(design, condition)
        assert points == [x for half in "ab" for x in sobol.declared_points(design, condition, half)]
        assert [(b, label) for b, label, _ in points] == [
            (b, label) for b in range(1, 513) for label in ("A", "AB_1", "AB_2", "AB_3", "AB_4", "AB_5", "B")]
        samples = np.array([list(v.values()) for *_, v in points])
        validate_sobol_blocks(p, samples, 512, False)
        validate_sobol_blocks(p, samples[:256 * 7], 256, False)
        assert samples[::7].tolist() == entry["A"] and samples[6::7].tolist() == entry["B"]
        assert set(entry["factors"]).isdisjoint(entry["fixed_design_values"])
    changed = deepcopy(design); changed["conditions"]["uk_exponential"]["A"][0][0] += 1e-9
    publish(tmp_path / "changed.json", changed)
    with pytest.raises(ValueError, match="canonical hash"):
        sobol.load_design(tmp_path / "changed.json")


def test_plan_partition_rows_and_references(plan):
    half = sobol.HALVES[plan["campaign_id"]]; design = sobol.load_design()
    catalog, kinds, _ = exact_partition(plan, {"reference": 26, "candidate": 36})
    assert set(kinds.values()) == {"sobol"} and len(kinds) == 3584
    keys = {}
    for experiment, (condition, declared) in zip(catalog.experiments, design["conditions"].items(), strict=True):
        entry = experiment["entry"]; points = list(sobol.declared_points(design, condition, half))
        assert entry["experiment_id"] == f"sobol_{half}_{condition}" and entry["replicate_id"] == 0
        assert [(r["task"]["run_id"], r["case_id"], r["setting_id"]) for r in entry["rows"]] == [
            (i, f"base_{b:04d}", label) for i, (b, label, _) in enumerate(points, 1)]
        for row, (base, _, values) in zip(entry["rows"], points):
            assert row["task"]["design_values"] == {**declared["fixed_design_values"], **values}
            keys.setdefault(row["task"]["reference_key"], set()).add((condition, base))
    assert all(len(v) == 1 for v in keys.values())  # Shared only inside one base point.
    assert Counter(condition for (condition, _), in keys.values()) == {
        "rbf_tps_degree1": {"a": 1227, "b": 1244}[half], "uk_exponential": 1280}
    assert plan["limits"]["max_fits"] == {"a": 6091, "b": 6108}[half] and plan["limits"]["max_jobs"] == 62


def test_plan_refuses_other_design_selection_or_half(plan):
    assert arrays.validate_plan(plan) is plan
    with pytest.raises(PermissionError, match="Validation-only"):
        blocks.verify_plan_runtime(plan)
    other = {SOBOL_A_ID: SOBOL_B_ID, SOBOL_B_ID: SOBOL_A_ID}[plan["campaign_id"]]
    for change in ({"design_sha256": "0" * 64}, {"tuned_settings": {}}, {"campaign_id": other}, {"campaign_id": "native_tuning_v1"}):
        with pytest.raises(ValueError):
            blocks.validate_plan(sealed({**plan, **change}))


@pytest.mark.parametrize("plan", [SOBOL_A_ID], ids=["a"], indirect=True)
def test_synthetic_end_to_end_keeps_every_row(plan, tmp_path, monkeypatch):
    catalog = blocks.read_catalog(plan); wanted = []; keys = []
    for experiment in catalog.experiments:  # First two base points of each condition.
        rows = experiment["entry"]["rows"][:14]; wanted += [(r["task"]["experiment_id"], r["task"]["run_id"]) for r in rows]
        keys += dict.fromkeys(r["task"]["reference_key"] for r in rows)
    ran = small_synthetic_run(plan, tmp_path, monkeypatch, keys, wanted)
    report = merge.build_report(ran)
    assert Counter(r["kind"] for r in report["rows"]) == {"reference": 2507, "sobol": 3584}
    assert len(report["missing_or_corrupt"]) == 6091 - len(keys) - 28 and report["all_fits_have_native_records"] is False
    done = [r for r in report["rows"] if r["kind"] == "sobol" and r["outcome"] != "unstarted"]
    assert [(r["experiment_id"], r["run_id"]) for r in done] == wanted
    reference = {r["reference_key"]: r for r in report["rows"] if r["kind"] == "reference"}
    assert len(reference) == 2507 and all(r["setting_id"] is None and r["run_id"] is None for r in reference.values())
    for key, row in reference.items():  # A reference row shows the settings it was fitted with, not those of a candidate.
        fitted = catalog.references[key]["requested_reference"]["physical_values"]
        assert {k: v for k, v in row.items() if k.startswith(("physical_", "design_"))} == {"physical_" + k: v for k, v in fitted.items()}
    for row in done:
        assert row["difference_within_tolerance_mean_percent"] == pytest.approx(
            row["within_tolerance_mean_percent"] - reference[row["reference_key"]]["within_tolerance_mean_percent"])
    merge.write_report(tmp_path / "SYNTHETIC_report", report)
    result, rows = analysis.build_analysis([report])
    final = result["conditions"]["uk_exponential"]["primary"]["within_tolerance_mean_percent"]
    assert final["status"] == "not_eligible" and "1778 of 1792 rows" in final["reason"]
    assert not result["complete_native_result"]
    analysis.write_analysis(tmp_path / "SYNTHETIC_analysis", result, rows)
