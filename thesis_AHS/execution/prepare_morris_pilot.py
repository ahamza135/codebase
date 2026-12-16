"""Select an intact Morris pilot from the verified existing preview; never sample."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.morris_campaign import validate_design
from thesis_AHS.native_response_catalog import approved_configurations, check_seal, sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import atomic_write, json_bytes, read_json

SCHEMA = "task10b_morris_pilot_selection_v1"
ROOT = Path(__file__).resolve().parents[2]
# Reporting metadata may change; these numerical/design/resolver definitions may not.
SCIENCE = ("thesis_AHS/morris_campaign.py", "thesis_AHS/morris_campaign_v2.py",
    "thesis_AHS/response_contract.py", "thesis_AHS/response_pairing.py",
    "thesis_AHS/realizations_v2.py", "thesis_AHS/sampling_design.py",
    "thesis_AHS/sampling_observations.py", "thesis_AHS/configuration_v2.py",
    "thesis_AHS/parameter_registry.py", "thesis_AHS/interpolation_v2.py",
    "configs/morris_expanded_schema_v2_v2_final.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_existing_preview(path):
    """Verify existing artifacts/source inputs, not regenerate their design."""
    path = Path(path)
    manifest = read_json(path / "Manifest.json"); check_seal(manifest)
    expected_files = {"Candidates.jsonl", "References.jsonl", "Experiments.json", "Retention.json",
                      "Storage_Estimate.json", "Summary.json"}
    if set(manifest["files"]) != expected_files or manifest.get("execution_authorized") is not False:
        raise ValueError("Unexpected preview inventory or execution authority")
    for name, metadata in manifest["files"].items():
        file = path / name
        if file.stat().st_size != metadata["bytes"] or digest(file) != metadata["sha256"]:
            raise ValueError("Existing preview artifact changed: " + name)
    summary = read_json(path / "Summary.json"); check_seal(summary)
    source = summary["preview_source_binding"]; check_seal(source, "manifest_sha256")
    if any(digest(ROOT / name) != source["files_sha256"][name] for name in SCIENCE):
        raise ValueError("Source-relevant scientific input changed; existing preview cannot be reused")
    spec = proposed_specification()
    # The Jan update adds reporting metadata. The complete old scientific model,
    # native semantics and historical config must still match its original hash.
    old_spec = {k: v for k, v in spec.items() if k != "response_reporting"}
    if content_hash(old_spec) != summary["specification_sha256"]:
        raise ValueError("Scientific specification changed beyond reporting metadata")
    candidates = [json.loads(line) for line in (path / "Candidates.jsonl").read_text().splitlines()]
    references = [json.loads(line) for line in (path / "References.jsonl").read_text().splitlines()]
    experiments = read_json(path / "Experiments.json")
    grouped = {}
    for row in candidates:
        grouped.setdefault(row["experiment_id"], []).append(row)
    approved = approved_configurations()
    if [e["experiment_id"] for e in experiments] != list(approved):
        raise ValueError("Existing experiment ordering/configuration differs")
    for entry in experiments:
        entry["rows"] = grouped.get(entry["experiment_id"], [])
        if entry["configuration"] != approved[entry["experiment_id"]]:
            raise ValueError("Existing model configuration differs")
        design = np.asarray([r["ordered_design_values"] for r in entry["rows"]])
        certificate = validate_design(design, entry["problem"], entry["configuration"]["sensitivity"])
        if certificate != entry["certificate"] or content_hash(design.tolist()) != entry["design_sha256"]:
            raise ValueError("Existing full design order/certificate differs")
    body = {k: v for k, v in summary.items() if k not in (
        "identity_sha256", "complete_preview_identity_sha256", "retention_counts")}
    body.update(experiments=experiments, references=references, retention=read_json(path / "Retention.json"))
    if content_hash(body) != summary["complete_preview_identity_sha256"] or content_hash(body) != manifest["complete_preview_identity_sha256"]:
        raise ValueError("Complete canonical preview identity differs")
    refs = {r["reference_key"]: r for r in references}
    if (len(candidates) != 7680 or len(experiments) != 21 or len(refs) != 5040
            or any(content_hash(r["binding"]) != key for key, r in refs.items())
            or {r["reference_key"] for r in candidates} != set(refs)):
        raise ValueError("Actual full design/reference count or bindings differ")
    return {"directory": str(path.resolve()), "artifact_manifest_identity_sha256": manifest["identity_sha256"],
            "summary": summary, "experiments": experiments, "references": references,
            "current_scientific_specification_sha256": content_hash(spec["scientific_specification"]),
            "current_response_reporting": deepcopy(spec.get("response_reporting"))}


def _fit_key(binding, effective_sha256):
    return content_hash({"data": binding["data"], "grid": binding["grid"],
                         "evaluation": binding["evaluation"], "effective_interpolation_sha256": effective_sha256})


def select_verified_preview(verified, *, trajectories=(0, 1), replicate_id=0):
    """Keep the predeclared first one/two trajectories without optimizing again."""
    if tuple(trajectories) not in ((0,), (0, 1)) or replicate_id != 0:
        raise ValueError("Only original trajectory 0 or trajectories 0,1 in replicate 0 are predeclared")
    reference_source = {r["reference_key"]: r for r in verified["references"]}
    entries = []; selected_refs = {}; method_counts = Counter(); by_condition = []
    candidate_fits = {}; reference_fits = {}
    for original in verified["experiments"]:
        if original["replicate_id"] != replicate_id:
            continue
        entry = deepcopy(original)
        entry["source_design_sha256"] = entry["design_sha256"]
        entry["rows"] = [r for r in entry["rows"] if r["trajectory_index"] in trajectories]
        k = entry["problem"]["num_vars"]; count = len(trajectories)*(k+1)
        if len(entry["rows"]) != count or [r["run_id"] for r in entry["rows"]] != list(range(1, count+1)):
            raise ValueError("Selected full trajectory row/run order differs")
        settings = {**entry["configuration"]["sensitivity"], "optimal_trajectories": len(trajectories)}
        design = np.asarray([r["ordered_design_values"] for r in entry["rows"]])
        validate_design(design, entry["problem"], settings)
        entry["selected_design_sha256"] = content_hash(design.tolist())
        entry["selected_trajectory_indices"] = list(trajectories)
        entry["trajectory_factor_orders"] = [entry["trajectory_factor_orders"][i] for i in trajectories]
        reference_keys = []
        for row in entry["rows"]:
            key = row["reference_key"]
            ref = reference_source[key]
            if key not in selected_refs:
                selected_refs[key] = {**deepcopy(ref), "dependents": []}
            selected_refs[key]["dependents"].append([row["experiment_id"], row["run_id"]])
            if key not in reference_keys:
                reference_keys.append(key)
            fit = _fit_key(ref["binding"], row["effective_candidate_sha256"])
            candidate_fits.setdefault(fit, []).append([row["experiment_id"], row["run_id"]])
            reference_fits[_fit_key(ref["binding"], content_hash(ref["binding"]["effective_reference"]))] = key
        method_counts[entry["method"]] += count
        by_condition.append({"condition_id": entry["condition_id"], "experiment_id": entry["experiment_id"],
            "method": entry["method"], "candidate_count": count, "unique_reference_count": len(reference_keys),
            "candidate_run_ids": [r["run_id"] for r in entry["rows"]], "reference_keys": reference_keys})
        entries.append(entry)
    expected = 128 * len(trajectories)
    if len(entries) != 7 or sum(method_counts.values()) != expected:
        raise ValueError("Seven-condition complete-trajectory selection size differs")
    overlap = set(candidate_fits) & set(reference_fits)
    count = sum(method_counts.values()); refs = len(selected_refs)
    counts = {"experiments": 7, "candidate_evaluations": count, "candidates_by_method": dict(method_counts),
        "unique_reference_evaluations": refs,
        "references_by_method": dict(Counter(r["method"] for r in selected_refs.values())),
        "declared_task_fit_cap": count + refs,
        "unique_candidate_physical_fit_keys": len(candidate_fits),
        "candidate_duplicate_physical_fit_count": count-len(candidate_fits),
        "cross_role_identical_physical_fit_keys": len(overlap),
        "all_role_unique_physical_fit_keys": len(set(candidate_fits) | set(reference_fits))}
    return sealed({"schema": SCHEMA, "pilot_id": "task10b_morris_rep0_trajectories_"+"_".join(map(str, trajectories)),
        "execution_authorized": False, "production_authorized": False, "scientific_fits_performed": 0,
        "selection_rule": "original selected full-design trajectory indices; no sampling, reoptimization or outcome selection",
        "replicate_id": 0, "trajectory_indices": list(trajectories),
        "source_preview_directory": verified["directory"],
        "source_preview_artifact_manifest_identity_sha256": verified["artifact_manifest_identity_sha256"],
        "source_complete_preview_identity_sha256": verified["summary"]["complete_preview_identity_sha256"],
        "source_preview_binding": verified["summary"]["preview_source_binding"],
        "current_scientific_specification_sha256": verified["current_scientific_specification_sha256"],
        "current_response_reporting": verified["current_response_reporting"],
        "source_full_design_counts": verified["summary"]["counts"], "counts": counts,
        "conditions": by_condition, "experiments": entries, "references": list(selected_refs.values()),
        "cross_role_fit_matches": [{"reference_key": reference_fits[key], "candidate_identities": candidate_fits[key]}
                                   for key in sorted(overlap)],
        "retention": "all selected pilot margins retain fields and compact diagnostics; no production retention adoption",
        "interpretation": "diagnostic pilot; not final full-domain Morris rankings; no automatic promotion/recomputation"})


def select_existing_preview(path, *, trajectories=(0, 1), replicate_id=0):
    return select_verified_preview(read_existing_preview(path), trajectories=trajectories, replicate_id=replicate_id)


def execution_catalog_inputs(selection):
    """Explicit original physical design rows for the existing bounded Catalog API."""
    check_seal(selection)
    if selection.get("schema") != SCHEMA or selection.get("execution_authorized") is not False:
        raise ValueError("A sealed non-authorizing real-design selection is required")
    return [(e["experiment_id"], [dict(zip(e["problem"]["names"], r["ordered_design_values"]))
                                for r in e["rows"]]) for e in selection["experiments"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--one-trajectory-counts", type=Path)
    args = parser.parse_args(argv)
    verified = read_existing_preview(args.preview)
    selection = select_verified_preview(verified)
    atomic_write(args.output, json_bytes(selection))
    if args.one_trajectory_counts:
        one = select_verified_preview(verified, trajectories=(0,))
        atomic_write(args.one_trajectory_counts, json_bytes(sealed({k: one[k] for k in (
            "schema", "pilot_id", "trajectory_indices", "counts", "conditions", "source_complete_preview_identity_sha256",
            "execution_authorized", "production_authorized", "scientific_fits_performed")})))
    print(json.dumps({"selection": str(args.output.resolve()), "identity_sha256": selection["identity_sha256"],
                      "counts": selection["counts"], "fits_performed": 0}, indent=2))


if __name__ == "__main__":
    main()
