"""No-fit selection of intact original Morris trajectories; sampler forbidden."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from thesis_AHS.execution.prepare_morris_pilot import (
    read_existing_preview, select_verified_preview, execution_catalog_inputs,
)
from thesis_AHS.native_response_catalog import check_seal
from thesis_AHS.response_contract import content_hash

PREVIEW = Path(r"D:\Thesis\WBGeo_Integration_Reports\Task10B_Final_Development_20261215\Provisional_Catalogue_Preview")


@pytest.fixture(scope="module")
def verified():
    if not PREVIEW.exists(): pytest.skip("Existing reviewed preview is not present")
    with patch("thesis_AHS.morris_campaign.generate_morris", side_effect=AssertionError("No sampling")), \
         patch("thesis_AHS.morris_campaign_v2.resolve_state", side_effect=AssertionError("No model reconstruction")), \
         patch("thesis_AHS.execution.run_response_case.evaluate_native", side_effect=AssertionError("No fits")):
        return read_existing_preview(PREVIEW)


def test_original_two_trajectories_and_actual_counts(verified):
    selected = select_verified_preview(verified)
    check_seal(selected)
    assert selected["trajectory_indices"] == [0, 1]
    assert selected["counts"]["candidate_evaluations"] == 256
    assert selected["counts"]["candidates_by_method"] == {
        "rbf": 28, "ordinary_kriging": 114, "universal_kriging": 114}
    assert len(selected["references"]) == selected["counts"]["unique_reference_evaluations"]
    assert selected["counts"]["declared_task_fit_cap"] == 256+len(selected["references"])
    assert selected["counts"]["cross_role_identical_physical_fit_keys"] == 0
    assert selected["counts"]["candidate_duplicate_physical_fit_count"] == 0
    assert selected["counts"]["all_role_unique_physical_fit_keys"] == selected["counts"]["declared_task_fit_cap"]
    assert selected["scientific_fits_performed"] == 0 and not selected["execution_authorized"]
    for e in selected["experiments"]:
        source = next(s for s in verified["experiments"] if s["experiment_id"] == e["experiment_id"])
        n = len(e["rows"])
        assert e["rows"] == source["rows"][:n]
        assert e["trajectory_factor_orders"] == source["trajectory_factor_orders"][:2]
        assert e["source_design_sha256"] == source["design_sha256"]


def test_actual_reference_union_and_preserved_source_bindings(verified):
    selected = select_verified_preview(verified)
    source = {r["reference_key"]: r for r in verified["references"]}
    keys = {r["reference_key"] for e in selected["experiments"] for r in e["rows"]}
    assert {r["reference_key"] for r in selected["references"]} == keys
    assert sum(c["unique_reference_count"] for c in selected["conditions"]) == len(keys)
    for ref in selected["references"]:
        assert ref["binding"] == source[ref["reference_key"]]["binding"]
        assert content_hash(ref["binding"]) == ref["reference_key"]
    assert sum(len(ref["dependents"]) for ref in selected["references"]) == 256
    for condition in selected["conditions"]:
        assert condition["candidate_run_ids"] == list(range(1, condition["candidate_count"]+1))


def test_explicit_worker_inputs_keep_design_factor_order(verified):
    selected = select_verified_preview(verified)
    inputs = execution_catalog_inputs(selected)
    assert len(inputs) == 7
    for (name, rows), experiment in zip(inputs, selected["experiments"]):
        assert name == experiment["experiment_id"]
        assert list(rows[0]) == experiment["problem"]["names"]
        assert [list(row.values()) for row in rows] == [r["ordered_design_values"] for r in experiment["rows"]]
    damaged = deepcopy(selected); damaged["experiments"][0]["rows"].pop()
    with pytest.raises(ValueError, match="Altered identity"): execution_catalog_inputs(damaged)


def test_one_trajectory_option_is_nested_original_subset(verified):
    one = select_verified_preview(verified, trajectories=(0,))
    two = select_verified_preview(verified)
    assert one["counts"]["candidate_evaluations"] == 128
    assert one["counts"]["candidates_by_method"] == {
        "rbf": 14, "ordinary_kriging": 57, "universal_kriging": 57}
    assert one["counts"]["declared_task_fit_cap"] == 128+len(one["references"])
    for e, full in zip(one["experiments"], two["experiments"]):
        assert e["rows"] == full["rows"][:len(e["rows"])]


@pytest.mark.parametrize("trajectories,replicate", [((1, 0), 0), ((1,), 0), ((0, 1, 2), 0), ((0, 1), 1)])
def test_unreviewed_outcome_or_replicate_selection_refused(verified, trajectories, replicate):
    with pytest.raises(ValueError, match="predeclared"):
        select_verified_preview(verified, trajectories=trajectories, replicate_id=replicate)
