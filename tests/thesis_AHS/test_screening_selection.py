"""Reporting/decision tests: no geological production experiments or new estimators."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thesis_AHS.configuration import load_configuration, validate_configuration
from thesis_AHS.parameter_registry import scalar_problem
from thesis_AHS.screening_selection import (
    CONDITIONAL_NOTICE, build_selection, content_hash, generate_reduced_design,
    read_screening_source, reduced_sobol_configuration, screening_evidence, screening_source,
    selection_markdown, source_from_experiment, write_reduced_design, write_selection,
)
from thesis_AHS.sobol_design import generate_sobol_samples, validate_sobol_blocks
from thesis_AHS.storage import json_bytes
from validation.validate_screening_selection import (
    MORRIS_SETTINGS, SOBOL_SETTINGS, analytical_source, example_decisions, run_validation,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def additive():
    return analytical_source()


@pytest.fixture(scope="module")
def reviewed(additive):
    provisional = build_selection([additive])
    return build_selection([additive], example_decisions(provisional))


def test_evidence_complete_metadata_and_all_four_responses(additive):
    table = screening_evidence([additive])
    assert len(table) == 12
    assert set(table.response) == {"interface_match", "lithology_match", "mean_rmse", "mean_mae"}
    assert table.primary_response.sum() == 3
    required = {"experiment_id", "method", "geometry_condition", "realization", "factor", "scientific_category", "factor_type", "lower_bound", "upper_bound", "transformation", "units", "mu", "mu_star", "sigma", "mu_star_conf", "rank", "relative_mu_star", "validity_notes", "identifiability_notes", "method_applicability", "scientific_relevance_note"}
    assert required <= set(table)
    subset = table.loc[table.response == "interface_match"].set_index("factor")
    np.testing.assert_allclose(subset.loc[["coverage", "arrangement_beta", "a_z"], "mu_star"], [1., 10., 0.], atol=1e-12, rtol=0)
    assert subset.loc["arrangement_beta", "relative_mu_star"] == 1.
    assert subset.loc["arrangement_beta", "rank"] == 1
    assert json.loads(subset.loc["a_z", "method_applicability"]) == ["rbf"]


def test_no_automatic_exclusion_even_for_exact_null(additive):
    report = build_selection([additive])
    assert {r["final_status"] for r in report["factors"]} == {"REVIEW"}
    null = next(r for r in report["factors"] if r["factor"] == "a_z")
    assert null["summary"]["exact_zero_statistics_all_rows"]
    assert not report["ready_for_reduced_sobol"]
    assert null["summary"]["number_of_responses_influential"] is None


def test_interaction_small_signed_mu_and_sigma_are_preserved():
    source = analytical_source("interaction")
    report = build_selection([source]); table = screening_evidence([source])
    row = table.loc[(table.response == "interface_match") & (table.factor == "coverage")].iloc[0]
    assert row.mu_star > abs(row.mu)
    assert row.sigma > 0
    assert row.sigma_over_mu_star > 0
    assert {r["final_status"] for r in report["factors"]} == {"REVIEW"}


def test_response_disagreement_does_not_average_raw_effects():
    source = analytical_source("response_disagreement")
    report = build_selection([source]); table = screening_evidence([source])
    for row in report["factors"]:
        assert row["summary"]["response_disagreement"]
        assert row["summary"]["best_rank"] == 1
        assert row["final_status"] == "REVIEW"
        assert "mean_mu_star" not in row["summary"]
    assert table.groupby("response").relative_mu_star.max().eq(1).all()


def test_realization_uncertainty_is_separate_and_sign_variation_visible():
    sources = [analytical_source("unstable_realizations", i) for i in range(3)]
    report = build_selection(sources)
    coverage = next(r for r in report["factors"] if r["factor"] == "coverage")
    for r in coverage["summary"]["realization_evidence"]:
        assert r["realizations"] == 3 and r["rank_min"] == 1 and r["rank_max"] == 2
        assert r["sign_variation"] and r["mu_star_sample_std"] > 0
        assert r["stability"] == "observed rank/sign instability"
    assert "does not capture realization uncertainty" in report["confidence_note"]


def test_geometry_conditions_are_not_confused_with_replicates(additive):
    another = deepcopy(additive)
    another["model_configuration"]["experiment_id"] = "other_geometry"
    another["model_configuration"]["fixed"]["fold_axis_azimuth"] = 45.
    report = build_selection([additive, another])
    for row in report["factors"]:
        assert len(row["summary"]["realization_evidence"]) == 8
        assert all(s["realizations"] == 1 for s in row["summary"]["realization_evidence"])


def test_conditions_fixed_settings_and_replication_are_not_factors(additive):
    report = build_selection([additive])
    assert {r["factor"] for r in report["factors"]} == {"coverage", "arrangement_beta", "a_z"}
    entry = report["not_screened"][0]
    assert entry["final_status"] == "NOT SCREENED / CONDITION"
    assert entry["experimental_conditions"]["method_condition"]["conditions"]["degree"] is None
    assert entry["experimental_conditions"]["realization"]["replicate_id"] == 0
    assert "log10_smoothing" in entry["fixed_parameters"]


def test_auditable_override_and_explicit_null_exclusion(additive, reviewed):
    assert reviewed["approved"] and reviewed["ready_for_reduced_sobol"]
    assert all(row["overridden"] for row in reviewed["factors"])
    excluded = next(r for r in reviewed["factors"] if r["factor"] == "a_z")
    assert excluded["fixed_value"] == 1.
    assert excluded["provisional_status"] == "REVIEW" and excluded["final_status"] == "EXCLUDE"
    assert "does not establish a geological null factor" in excluded["reason"]
    assert reviewed["decision_manifest_sha256"] == content_hash(reviewed["decision_manifest"])


@pytest.mark.parametrize("mutation", ["reason", "reviewer", "stale", "source_hash", "missing_factor", "unknown_factor", "missing_fixed", "outside_fixed", "extra_fixed", "invalid_status"])
def test_invalid_or_unbound_decisions_are_refused(additive, mutation):
    provisional = build_selection([additive]); manifest = example_decisions(provisional)
    if mutation == "reason": manifest["decisions"]["coverage"]["reason"] = " "
    elif mutation == "reviewer": manifest["approved_by"] = ""
    elif mutation == "stale": manifest["evidence_sha256"] = "wrong"
    elif mutation == "source_hash": manifest["sources_sha256"] = "wrong"
    elif mutation == "missing_factor": del manifest["decisions"]["coverage"]
    elif mutation == "unknown_factor": manifest["decisions"]["degree"] = {"final_status": "RETAIN", "reason": "condition"}
    elif mutation == "missing_fixed": del manifest["decisions"]["a_z"]["fixed_value"]
    elif mutation == "outside_fixed": manifest["decisions"]["a_z"]["fixed_value"] = 3.
    elif mutation == "extra_fixed": manifest["decisions"]["coverage"]["fixed_value"] = .5
    else: manifest["decisions"]["coverage"]["final_status"] = "AUTO_EXCLUDE"
    with pytest.raises(ValueError): build_selection([additive], manifest)


def test_review_can_be_final_but_cannot_generate_reduced_design(additive):
    manifest = example_decisions(build_selection([additive]))
    manifest["decisions"]["coverage"]["final_status"] = "REVIEW"
    report = build_selection([additive], manifest)
    assert report["approved"] and not report["ready_for_reduced_sobol"]
    with pytest.raises(ValueError, match="REVIEW"):
        reduced_sobol_configuration(additive, report, experiment_id="reduced", settings=SOBOL_SETTINGS)


@pytest.mark.parametrize("mutation", ["missing_row", "duplicate", "negative_sigma", "nonfinite", "bad_rank", "bad_mu", "sobol", "unmatched_bounds", "unmatched_method", "different_design_seed", "duplicate_source"])
def test_invalid_or_unmatched_evidence_is_not_silently_pooled(additive, mutation):
    other = deepcopy(additive)
    if mutation == "missing_row": other["rankings"].pop()
    elif mutation == "duplicate": other["rankings"].append(other["rankings"][0])
    elif mutation == "negative_sigma": other["rankings"][0]["morris_sigma"] = -1.
    elif mutation == "nonfinite": other["rankings"][0]["mu_star"] = float("nan")
    elif mutation == "bad_rank": other["rankings"][0]["rank"] = 99
    elif mutation == "bad_mu": other["rankings"][0]["mu"] = 100.
    elif mutation == "sobol": other["sensitivity"] = deepcopy(SOBOL_SETTINGS)
    else:
        other["model_configuration"]["experiment_id"] = "second"
        other["model_configuration"]["replication"]["replicate_id"] = 1
        if mutation == "unmatched_bounds": other["model_configuration"]["factors"][0]["bounds"] = [.5, 1.]
        elif mutation == "unmatched_method": other["model_configuration"]["interpolation"]["conditions"]["degree"] = 2
        elif mutation == "different_design_seed": other["sensitivity"]["design_seed"] = 124
        else: other = deepcopy(additive)
    with pytest.raises(ValueError): screening_evidence([other] if mutation not in {"unmatched_bounds", "unmatched_method", "different_design_seed", "duplicate_source"} else [additive, other])


def test_notes_are_reported_and_bound_to_evidence_hash(additive):
    s = deepcopy(additive)
    s["factor_notes"]["a_z"].update(identifiability_notes="Example concern.", validity_notes="Example numerical issue.")
    before = build_selection([additive]); after = build_selection([s])
    assert before["evidence_sha256"] != after["evidence_sha256"]
    assert "Example concern." in screening_evidence([s]).identifiability_notes.tolist()


def test_tied_ranks_and_all_zero_normalization(additive):
    source = deepcopy(additive)
    for r in source["rankings"]:
        for k in ("mu", "mu_star", "morris_sigma", "mu_star_conf"): r[k] = 0.
    table = screening_evidence([source])
    assert table["rank"].eq(1).all() and table.relative_mu_star.eq(0).all()
    assert table.sigma_over_mu_star.isna().all()


def test_numeric_csv_strings_rank_numerically_not_lexicographically(additive):
    rows = deepcopy(additive["rankings"])
    for r in rows:
        for k in ("mu", "mu_star", "morris_sigma", "mu_star_conf"):
            r[k] = str(r[k])
    source = screening_source(additive["model_configuration"], rows, sensitivity=MORRIS_SETTINGS, responses=additive["responses"])
    table = screening_evidence([source])
    assert table.loc[table.factor == "arrangement_beta", "rank"].eq(1).all()
    np.testing.assert_array_equal(table.mu_star, screening_evidence([additive]).mu_star)


def test_reduced_v2_bounds_fixed_conditions_and_fresh_design(additive, reviewed):
    original = deepcopy(additive)
    config = reduced_sobol_configuration(additive, reviewed, experiment_id="new_analytical", settings=SOBOL_SETTINGS)
    model = config["model_configuration"]
    assert model["factors"] == additive["model_configuration"]["factors"][:2]
    assert model["interpolation"] == additive["model_configuration"]["interpolation"]
    assert model["fixed"]["a_z"] == 1.
    assert config["conditional_interpretation"] == CONDITIONAL_NOTICE
    rows, resolved = generate_reduced_design(config)
    X = np.array([[r[n] for n in config["problem"]["names"]] for r in rows])
    assert len(rows) == 96
    np.testing.assert_array_equal(X, generate_sobol_samples(config["problem"], SOBOL_SETTINGS))
    validate_sobol_blocks(config["problem"], X, 16, True)
    assert all(r["physical_values"]["a_z"] == 1. for r in resolved)
    assert additive == original
    assert config["lineage"]["selection_sha256"] == content_hash(reviewed)
    assert not config["production_prepared"] and not config["schema_v2_execution_enabled"]


def test_integer_mapping_preserves_design_rows_and_exclusion_requires_integer(additive):
    source = deepcopy(additive)
    source["model_configuration"]["factors"][0] = {"name": "n_locations", "bounds": [12, 13]}
    source["model_configuration"]["fixed"].pop("n_locations")
    source["model_configuration"]["fixed"]["coverage"] = 1.
    for row in source["rankings"]:
        if row["parameter"] == "coverage": row["parameter"] = "n_locations"
    provisional = build_selection([source]); reviewed = build_selection([source], example_decisions(provisional))
    config = reduced_sobol_configuration(source, reviewed, experiment_id="integer_example", settings=SOBOL_SETTINGS)
    assert config["problem"]["bounds"][0] == [0., 1.]
    rows, resolved = generate_reduced_design(config)
    assert len(rows) == 96 and {r["physical_values"]["n_locations"] for r in resolved} == {12, 13}
    manifest = example_decisions(provisional)
    manifest["decisions"]["n_locations"] = {"final_status": "EXCLUDE", "fixed_value": 12.5, "reason": "Invalid fractional count."}
    with pytest.raises(ValueError): build_selection([source], manifest)


@pytest.mark.parametrize("mutation", ["same_id", "unapproved", "parent", "edited_decision", "edited_parent_hash"])
def test_reduced_generation_requires_approved_intact_lineage(additive, reviewed, mutation):
    report = deepcopy(reviewed); source = deepcopy(additive); new_id = "new_id"
    if mutation == "same_id": new_id = additive["model_configuration"]["experiment_id"]
    elif mutation == "unapproved": report["approved"] = False
    elif mutation == "parent": source["provenance"]["note"] = "modified"
    elif mutation == "edited_decision": report["factors"][0]["final_status"] = "EXCLUDE"
    else: report["parents"][0]["model_configuration_sha256"] = "bad"
    with pytest.raises(ValueError): reduced_sobol_configuration(source, report, experiment_id=new_id, settings=SOBOL_SETTINGS)


@pytest.mark.parametrize("scenario", ["gentle_fold", "tight_fold"])
def test_schema_v1_historical_rankings_read_only_and_reduced_config(scenario):
    config = load_configuration(ROOT/"configs"/f"morris_{scenario}.json")
    path = ROOT/"tests/thesis_AHS/fixtures"/f"morris_{scenario}_rankings.csv"
    source = screening_source(config, pd.read_csv(path), provenance={"origin": "historical_fixture_read_only"})
    report = build_selection([source])
    decisions = dict(evidence_sha256=report["evidence_sha256"], sources_sha256=report["sources_sha256"], approved_by="Unit test only",
        reason="Configuration mechanics, no production recommendation.", decisions={r["factor"]:{"final_status":"RETAIN", "reason":"Test retention."} for r in report["factors"]})
    decisions["decisions"]["sampling_sigma"] = {"final_status":"EXCLUDE", "fixed_value":.2, "reason":"Test fixed excluded value."}
    reviewed = build_selection([source], decisions)
    reduced = reduced_sobol_configuration(source, reviewed, experiment_id=f"test_reduced_{scenario}", settings=SOBOL_SETTINGS)
    assert validate_configuration(reduced["model_configuration"]) == reduced["model_configuration"]
    assert reduced["model_configuration"]["scenario"] == scenario
    assert reduced["problem"]["names"] == ["log10_smoothing", "delta"]
    assert next(p for p in reduced["model_configuration"]["parameters"] if p["name"]=="sampling_sigma")["value"] == .2
    rows, resolved = generate_reduced_design(reduced)
    assert len(rows) == 96 and all(r["physical_values"]["sampling"]["sampling_sigma"] == .2 for r in resolved)


def test_reports_exclusive_writes_sources_round_trip_and_provenance(tmp_path, additive, reviewed):
    output = tmp_path/"new"
    write_selection([additive], output, example_decisions(build_selection([additive])))
    table = pd.read_csv(output/"analysis/screening_evidence.csv")
    assert len(table) == 12
    text = (output/"analysis/sobol_selection.md").read_text()
    assert CONDITIONAL_NOTICE in text and "bootstrap confidence half-width" in text
    assert "NOT SCREENED / CONDITION" in text and "Override" in text
    with pytest.raises(FileExistsError): write_selection([additive], output)
    path = tmp_path/"source.json"; path.write_bytes(json_bytes(additive))
    assert read_screening_source(path) == additive
    config = reduced_sobol_configuration(additive, reviewed, experiment_id="new_preview", settings=SOBOL_SETTINGS)
    write_reduced_design(config, reviewed, tmp_path/"preview")
    assert json.loads((tmp_path/"preview/manifest.json").read_text())["geological_evaluations"] == 0
    bad = deepcopy(reviewed); bad["confidence_note"] = "edited"
    with pytest.raises(ValueError, match="hash"): write_reduced_design(config, bad, tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


@pytest.mark.parametrize("mutation", ["bounds", "condition", "fixed_value", "replicate"])
def test_preview_writer_refuses_changes_to_approved_parent_mapping(tmp_path, additive, reviewed, mutation):
    config = reduced_sobol_configuration(additive, reviewed, experiment_id="new_preview", settings=SOBOL_SETTINGS)
    if mutation == "bounds":
        config["model_configuration"]["factors"][0]["bounds"][0] = .5
        config["problem"]["bounds"][0][0] = .5
    elif mutation == "condition": config["model_configuration"]["interpolation"]["conditions"]["degree"] = 1
    elif mutation == "fixed_value": config["model_configuration"]["fixed"]["a_z"] = 2.
    else: config["model_configuration"]["replication"]["replicate_id"] = 1
    with pytest.raises(ValueError, match="approved parent"):
        write_reduced_design(config, reviewed, tmp_path/"must_not_exist")
    assert not (tmp_path/"must_not_exist").exists()


@pytest.mark.parametrize("phase,directory", [("A", "sampling_redesign_phase_a_v1"), ("B", "configurable_fold_phase_b_v1")])
def test_phase_a_b_saved_sampling_and_observations_replay(phase, directory):
    from thesis_AHS.geometry import sample_configurable_geometry
    from thesis_AHS.sampling_design import generate_sampling_design
    from thesis_AHS.sampling_observations import generate_observations
    from thesis_AHS.scenarios import resolve_scenario
    cases = ROOT/"results/scientific_validation"/directory/"cases"
    if not cases.is_dir(): pytest.skip("Optional Phase A/B validation artifacts are not available in this checkout.")
    count = 0
    for path in cases.glob("*.json"):
        if path.stem.endswith("_resolved"): continue
        config = load_configuration(path)
        if phase == "A":
            design = generate_sampling_design(config)
            observations = generate_observations(design, resolve_scenario(config["conditions"]["scenario"]).interfaces)
        else:
            _, design, observations = sample_configurable_geometry(config)
        sites = pd.read_csv(path.with_name(path.stem+"_sites.csv"), float_precision="round_trip")
        saved = pd.read_csv(path.with_name(path.stem+"_observations.csv"), float_precision="round_trip")
        np.testing.assert_array_equal(design.xy, sites[["x", "y"]].to_numpy())
        for name in ("z_true", "z_error", "z_observed"):
            np.testing.assert_array_equal(getattr(observations, name), saved[name].to_numpy())
        count += 1
    assert count == (18 if phase == "A" else 12)


def test_phase_c_saved_default_backend_replay():
    from validation.validate_interpolation_capabilities import backend_field
    path = ROOT/"results/scientific_validation/interpolation_phase_c_v1/legacy_rbf_reference.npz"
    if not path.is_file(): pytest.skip("Optional Phase C reference array is not available in this checkout.")
    np.testing.assert_array_equal(backend_field("rbf", {"smoothing":.02}), np.load(path)["field"])


def test_cli_generates_reports_and_refuses_historical_output_directory(tmp_path, additive):
    from thesis_AHS.execution.select_sobol_parameters import main
    source = tmp_path/"source.json"; source.write_bytes(json_bytes(additive))
    decisions = tmp_path/"decisions.json"; decisions.write_bytes(json_bytes(example_decisions(build_selection([additive]))))
    settings = tmp_path/"settings.json"; settings.write_bytes(json_bytes(SOBOL_SETTINGS))
    assert main(["--source", str(source), "--output", str(tmp_path/"reports"), "--decisions", str(decisions),
                 "--reduced-parent", additive["model_configuration"]["experiment_id"], "--reduced-id", "new",
                 "--sobol-settings", str(settings)]) == 0
    assert (tmp_path/"reports/reduced_sobol/design.csv").is_file()
    with pytest.raises(SystemExit): main(["--source", str(source), "--output", str(tmp_path/"reports")])


def test_small_synthetic_validation_creates_no_production_runs(tmp_path):
    summary = run_validation(tmp_path/"validation", historical=False)
    assert summary["geological_model_evaluations"] == summary["production_experiments_prepared"] == 0
    assert len(summary["analytical_cases"]) == 4 and summary["reduced_design"]["expected_rows"] == 96
    assert not list((tmp_path/"validation").rglob("run_*.json"))
