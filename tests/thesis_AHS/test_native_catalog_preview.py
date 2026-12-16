"""Task10B no-fit real SALib catalogue and exact retention contracts."""

from contextlib import ExitStack
from copy import deepcopy
import hashlib

import numpy as np
import pytest
from unittest.mock import patch

from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.native_response_catalog import (
    Catalog, PREVIEW_SCHEMA, make_provisional_preview, sealed, check_seal,
)
from thesis_AHS.execution import preview_native_catalog as cli
from thesis_AHS.response_contract import VERSION, content_hash, definitions
from thesis_AHS.storage import json_bytes, read_json

GUARDS = ("scipy.interpolate.RBFInterpolator", "pykrige.ok3d.OrdinaryKriging3D",
    "pykrige.uk3d.UniversalKriging3D",
    "core.structural_modeling_components.interpolator_functions.radial_basis_function.RBFInterpolator",
    "core.structural_modeling_components.interpolator_functions.ordinary_kriging.OrdinaryKriging3D",
    "core.structural_modeling_components.interpolator_functions.universal_kriging.UniversalKriging3D")


def binding():
    return sealed({"schema": "native_response_preview_binding_v1", "response_version": VERSION,
        "execution_authorized": False, "production_authorized": False,
        "scientific_ready_for_production": False, "environment": {"no_fit_test": True},
        "definition_sha256": content_hash(definitions())}, "manifest_sha256")


@pytest.fixture(scope="module")
def preview():
    with ExitStack() as stack:
        guards = [stack.enter_context(patch(t, side_effect=AssertionError("No native fits"))) for t in GUARDS]
        result = make_provisional_preview(binding(), proposed_specification(),
                                          provisional_id="task10b_preview_test")
        assert all(g.call_count == 0 for g in guards)
        return result


def test_actual_salib_counts_and_no_execution_authority(preview):
    assert preview["schema"] == PREVIEW_SCHEMA
    assert preview["counts"]["candidate_evaluations"] == 7680
    assert preview["counts"]["experiments"] == 21
    assert preview["counts"]["candidates_by_method"] == {
        "rbf": 840, "ordinary_kriging": 3420, "universal_kriging": 3420}
    assert not preview["execution_authorized"] and not preview["production_authorized"]
    assert not preview["production_freeze_generated"] and not preview["analysis_performed"]
    assert preview["scientific_fits_performed"] == 0
    check_seal(preview)


def test_full_design_order_and_unchanged_scientific_settings(preview):
    for experiment in preview["experiments"]:
        config = experiment["configuration"]; k = experiment["problem"]["num_vars"]
        assert k == (13 if experiment["method"] == "rbf" else 18)
        assert config["sensitivity"] == proposed_specification()["scientific_specification"]["sensitivity"]
        assert len(experiment["rows"]) == 20 * (k + 1)
        assert config["grid"]["resolution"] == [50, 50, 50]
        assert config["evaluation"]["interface_tolerance"] == 10
        names = experiment["problem"]["names"]
        assert len(experiment["trajectory_factor_orders"]) == 20
        assert all(sorted(order) == sorted(names) for order in experiment["trajectory_factor_orders"])
        for index, row in enumerate(experiment["rows"]):
            assert (row["run_id"], row["row_index"], row["trajectory_index"], row["step_index"]) == (
                index + 1, index, index // (k + 1), index % (k + 1))
            assert row["retain_compact_diagnostics"] and row["execution_status"] == "not_executed_preview"


def test_reference_deduplication_keys_and_exact_retention_union(preview):
    refs = {r["reference_key"]: r for r in preview["references"]}
    retained = set(); n = 0
    for experiment in preview["experiments"]:
        for row in experiment["rows"]:
            ref = refs[row["reference_key"]]
            assert row["reference_key"] == content_hash(ref["binding"])
            assert [experiment["experiment_id"], row["run_id"]] in ref["dependents"]
            assert row["retain_full_field_proposed"] == (row["trajectory_index"] == 0)
            if row["retain_full_field_proposed"]:
                n += 1; retained.add(row["reference_key"])
    assert n == preview["retention"]["candidate_count"] == 384
    assert retained == set(preview["retention"]["reference_keys"])
    assert {key for key, r in refs.items() if r["retain_full_field_proposed"]} == retained
    assert len(refs) == preview["counts"]["unique_reference_evaluations"]
    assert sum(len(r["dependents"]) for r in refs.values()) == 7680
    assert preview["retention"]["combined_full_field_count"] == n + len(retained)


def test_same_generated_design_per_method_and_separate_replicates(preview):
    for method in preview["counts"]["candidates_by_method"]:
        entries = [e for e in preview["experiments"] if e["method"] == method]
        assert len({e["design_sha256"] for e in entries}) == 1
    rbf = [e for e in preview["experiments"] if e["method"] == "rbf"]
    assert {e["replicate_id"] for e in rbf} == {0, 1, 2}
    assert len({e["rows"][0]["observations_sha256"] for e in rbf}) == 3


def test_existing_executable_catalog_refuses_preview_even_with_injected_checker(preview):
    with pytest.raises(PermissionError, match="Production blocked"):
        Catalog(preview, binding(), proposed_specification(), manifest_checker=lambda *a: None)


@pytest.mark.parametrize("value", ["", "production", "task10b_preview_../escape"])
def test_distinct_preview_identity_required(value):
    with pytest.raises(ValueError, match="provisional preview ID"):
        make_provisional_preview(binding(), proposed_specification(), provisional_id=value)


@pytest.mark.parametrize("field,value", [("schema", "native_scientific_provenance_v1_draft"),
    ("execution_authorized", True), ("production_authorized", True),
    ("scientific_ready_for_production", True), ("response_version", "historical")])
def test_execution_manifest_and_auth_overrides_refused(field, value):
    source = binding(); source[field] = value; source = sealed(source, "manifest_sha256")
    with pytest.raises(ValueError):
        make_provisional_preview(source, proposed_specification(), provisional_id="task10b_preview_refuse")


def test_preview_source_tampering_refused():
    source = binding(); source["environment"]["no_fit_test"] = False
    with pytest.raises(ValueError, match="Altered identity"):
        make_provisional_preview(source, proposed_specification(), provisional_id="task10b_preview_refuse")


def test_storage_accounts_every_candidate_and_deduplicated_reference(preview, monkeypatch):
    groups = {(method, margin): [{"compact_bytes": 100, "full_field_bytes": 1000}]
              for method in preview["counts"]["candidates_by_method"] for margin in ("candidate", "reference")}
    monkeypatch.setattr(cli, "accepted_storage_evidence", lambda path: (groups, []))
    result = cli.storage_projection(preview, "unused")
    declared = 7680 + preview["counts"]["unique_reference_evaluations"]
    retained = preview["retention"]["combined_full_field_count"]
    assert result["totals"]["observed_mean_size_projection_bytes"] == declared * 100 + retained * 1000
    assert sum(r["compact_records_to_retain"] for r in result["by_method_and_margin"]) == declared
    assert not result["production_policy_adopted"]


def test_export_exclusive_and_hashes(preview, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "storage_projection", lambda *a: {"no_fit_fixture": True})
    output = tmp_path / "preview"
    manifest = cli.write_preview(output, preview, task10a="unused")
    check_seal(manifest)
    assert not manifest["execution_authorized"]
    for name, metadata in manifest["files"].items():
        data = (output / name).read_bytes()
        assert len(data) == metadata["bytes"] and hashlib.sha256(data).hexdigest() == metadata["sha256"]
    assert len((output / "Candidates.jsonl").read_text().splitlines()) == 7680
    assert read_json(output / "Summary.json")["complete_preview_identity_sha256"] == preview["identity_sha256"]
    with pytest.raises(FileExistsError): cli.write_preview(output, preview, task10a="unused")


def test_archival_preview_binding_is_separate_from_runtime_certification(tmp_path):
    archive = {"schema": "native_committed_development_provenance_v1",
        "head": "0b428dcce1ade9cde46b24fdb6af771ef695df29", "production_authorized": False,
        "definition_sha256": content_hash(definitions()), "environment": {"historical": True},
        "files_sha256": {p: cli.digest(cli.ROOT / p) for p in cli.SCIENCE}}
    path = tmp_path / "archive.json"; path.write_bytes(json_bytes(sealed(archive, "manifest_sha256")))
    result = cli.preview_binding(path)
    check_seal(result, "manifest_sha256")
    assert result["schema"] == "native_response_preview_binding_v1"
    assert result["environment"]["actual_Linux_environment_not_bound"]
    archive["files_sha256"][cli.SCIENCE[0]] = "a" * 64
    path.write_bytes(json_bytes(sealed(archive, "manifest_sha256")))
    with pytest.raises(ValueError, match="scientific source changed"): cli.preview_binding(path)
