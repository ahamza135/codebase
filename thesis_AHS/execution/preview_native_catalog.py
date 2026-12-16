"""Non-executable proposed catalogue and retention preflight. Never calls a fit."""

import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json
from statistics import mean

from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.native_response_catalog import make_provisional_preview, sealed, check_seal
from thesis_AHS.response_contract import VERSION, content_hash
from thesis_AHS.storage import atomic_write, json_bytes, read_json

ROOT = Path(__file__).resolve().parents[2]
# These numerical/scientific definitions must still equal the reviewed checkpoint.
SCIENCE = ("thesis_AHS/candidate_design.py", "thesis_AHS/morris_campaign.py",
    "thesis_AHS/morris_campaign_v2.py", "thesis_AHS/response_contract.py",
    "thesis_AHS/response_pairing.py", "thesis_AHS/realizations_v2.py",
    "thesis_AHS/sampling_design.py", "thesis_AHS/sampling_observations.py",
    "thesis_AHS/configuration_v2.py", "thesis_AHS/parameter_registry.py",
    "thesis_AHS/interpolation_v2.py", "configs/native_response_v1_proposed.json",
    "configs/morris_expanded_schema_v2_v2_final.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preview_binding(provenance_path):
    """Use archival evidence explicitly, without claiming current certification."""
    archive = read_json(provenance_path)
    check_seal(archive, "manifest_sha256")
    if (archive.get("schema") != "native_committed_development_provenance_v1"
            or archive.get("head") != "0b428dcce1ade9cde46b24fdb6af771ef695df29"
            or archive.get("production_authorized") is not False):
        raise ValueError("Wrong committed archival evidence for provisional preview")
    files = {path: digest(ROOT / path) for path in SCIENCE}
    if any(archive["files_sha256"].get(path) != value for path, value in files.items()):
        raise ValueError("Reviewed scientific source changed; refuse provisional preview")
    files.update({path: digest(ROOT / path) for path in (
        "thesis_AHS/native_response_catalog.py", "thesis_AHS/execution/preview_native_catalog.py")})
    return sealed({"schema": "native_response_preview_binding_v1", "response_version": VERSION,
        "execution_authorized": False, "production_authorized": False,
        "scientific_ready_for_production": False,
        "evidence_basis": "archival Windows checkpoint plus current local preview source; no Linux/runtime certification",
        "archival_manifest_path": str(Path(provenance_path).resolve()),
        "archival_manifest_file_sha256": digest(provenance_path),
        "archival_manifest_sha256": archive["manifest_sha256"],
        "definition_sha256": archive["definition_sha256"], "files_sha256": files,
        "environment": {"archival_environment_sha256": content_hash(archive["environment"]),
                        "actual_Linux_environment_not_bound": True}}, "manifest_sha256")


def accepted_storage_evidence(task10a):
    """Hash the actual accepted bundles; never reconstruct historical fields."""
    task10a = Path(task10a)
    plan = read_json(task10a / "Smoke_Plan.json")
    groups = defaultdict(list); inventory = []
    root = task10a / "task10a_local_native_diagnostic"
    markers = sorted(root.glob("transactions_*/items/*/accepted.json"))
    if len(markers) != 14:
        raise ValueError("Exactly fourteen accepted Task10A margins are required for storage evidence")
    for path in markers:
        marker = read_json(path); check_seal(marker)
        item = marker["item"]
        pair = next(p for p in plan["pairs"] if marker["catalog_sha256"] == p["catalog_sha256"]
            and (item.get("experiment_id") == p["experiment_id"] if item["kind"] == "candidate"
                 else item.get("reference_key") == p["reference_key"]))
        method = pair["row"]["task"]["reference_binding"]["data"]["method"]
        attempt = path.parent / "attempts" / f'{marker["generation"]:04d}'
        stage = attempt / "stage"
        files = []; full = compact = 0
        for name, expected in marker["files_sha256"].items():
            source = (stage / name).resolve()
            if not source.is_relative_to(stage.resolve()) or digest(source) != expected:
                raise ValueError("Changed/path-escaping accepted Task10A evidence")
            size = source.stat().st_size
            files.append({"path": str(source), "sha256": expected, "bytes": size,
                          "kind": "full_field" if name == "full_field.npz" else "compact"})
            if name == "full_field.npz": full += size
            else: compact += size
        for source in [path, *sorted(attempt.glob("*.json"))]:
            size = source.stat().st_size; compact += size
            files.append({"path": str(source), "sha256": digest(source), "bytes": size,
                          "kind": "transaction_metadata"})
        if full <= 0:
            raise ValueError("Accepted Task10A full field is missing")
        entry = {"condition_id": pair["condition_id"], "method": method, "margin": item["kind"],
                 "accepted_marker": str(path), "compact_bytes": compact, "full_field_bytes": full,
                 "files": files}
        groups[method, item["kind"]].append(entry); inventory.append(entry)
    if len(groups) != 6:
        raise ValueError("All three methods and both margins must be present in accepted evidence")
    return groups, inventory


def storage_projection(preview, task10a):
    groups, inventory = accepted_storage_evidence(task10a)
    rows = []; totals = {"observed_min_size_projection_bytes": 0,
                         "observed_mean_size_projection_bytes": 0,
                         "observed_max_size_projection_bytes": 0}
    for (method, margin), samples in sorted(groups.items()):
        records = ([r for e in preview["experiments"] if e["method"] == method for r in e["rows"]]
                   if margin == "candidate" else [r for r in preview["references"] if r["method"] == method])
        count = len(records); full_count = sum(r["retain_full_field_proposed"] for r in records)
        compact = [s["compact_bytes"] for s in samples]; full = [s["full_field_bytes"] for s in samples]
        row = {"method": method, "margin": margin, "actual_evidence_samples": len(samples),
               "compact_records_to_retain": count, "full_fields_proposed": full_count,
               "observed_compact_bytes": {"min": min(compact), "mean": mean(compact), "max": max(compact)},
               "observed_full_field_bytes": {"min": min(full), "mean": mean(full), "max": max(full)}}
        for label, fn in (("min", min), ("mean", mean), ("max", max)):
            key = f"observed_{label}_size_projection_bytes"
            row[key] = count * fn(compact) + full_count * fn(full); totals[key] += row[key]
        rows.append(row)
    return {"schema": "native_response_storage_estimate_v1_provisional", "production_policy_adopted": False,
        "basis": "all fourteen actual accepted Task10A bundles; same compact files and transaction metadata per margin",
        "compact_policy": "Retain every declared candidate/reference diagnostic and missing-profile sidecar, including duplicate compact files in the observed protocol",
        "caveat": "Observed-size extrapolation only; the maximum is not a storage bound. New missing profiles, compression, provenance, failed attempts, logs, plots, exports and filesystem metadata can increase storage. No quota/retention authority or HPC runtime estimate.",
        "missing_profile_raw_scalar_upper_size_per_finite_margin_bytes": 50 * 50 * 50 * 8,
        "missing_profile_upper_size_note": "Uncompressed scalar values alone if all 2500 columns are missing; masks/axes/indices and record overhead are additional",
        "by_method_and_margin": rows, "totals": totals, "actual_evidence": inventory}


def write_preview(output, preview, *, task10a):
    """Write new review artifacts exclusively; they are not launch inputs."""
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    def write_json(name, value): atomic_write(output / name, json_bytes(value))
    experiments = [{k: v for k, v in e.items() if k != "rows"} for e in preview["experiments"]]
    candidates = [r for e in preview["experiments"] for r in e["rows"]]
    for name, records in (("Candidates.jsonl", candidates), ("References.jsonl", preview["references"])):
        atomic_write(output / name, ("\n".join(json.dumps(r, separators=(",", ":"), allow_nan=False)
                                               for r in records) + "\n").encode())
    write_json("Experiments.json", experiments)
    write_json("Retention.json", preview["retention"])
    write_json("Storage_Estimate.json", storage_projection(preview, task10a))
    summary = {k: v for k, v in preview.items() if k not in ("experiments", "references", "retention")}
    summary["retention_counts"] = {k: v for k, v in preview["retention"].items()
                                    if k not in ("candidate_identities", "reference_keys")}
    # The complete canonical preview identity remains separate from this summary.
    summary["complete_preview_identity_sha256"] = summary.pop("identity_sha256")
    write_json("Summary.json", sealed(summary))
    inventory = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(output.iterdir())}
    manifest = sealed({"schema": "native_response_preview_artifacts_v1", "preview_only": True,
        "provisional_id": preview["provisional_id"], "execution_authorized": False,
        "production_authorized": False, "scientific_fits_performed": 0,
        "complete_preview_identity_sha256": preview["identity_sha256"], "files": inventory})
    write_json("Manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--task10a", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provisional-id", required=True)
    args = parser.parse_args(argv)
    source = preview_binding(args.provenance)
    preview = make_provisional_preview(source, proposed_specification(), provisional_id=args.provisional_id)
    manifest = write_preview(args.output, preview, task10a=args.task10a)
    print(json.dumps({"output": str(args.output.resolve()), "counts": preview["counts"],
        "retained_candidates": preview["retention"]["candidate_count"],
        "retained_references": preview["retention"]["reference_count"],
        "preview_identity_sha256": preview["identity_sha256"],
        "artifact_manifest_sha256": manifest["identity_sha256"], "fits": 0,
        "execution_authorized": False}, indent=2))


if __name__ == "__main__":
    main()
