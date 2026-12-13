"""Versioned bounded comparisons and immutable native reference-cache bindings."""

from copy import deepcopy
from pathlib import Path
from io import BytesIO
import hashlib
import numpy as np

from thesis_AHS.paired_reference import relative_responses
from thesis_AHS.response_contract import (
    BOUNDED, ERROR_FLOOR, RELATIVE, VERSION, content_hash, validate_result,
)
from thesis_AHS.storage import atomic_write, json_bytes, read_json


CACHE_SCHEMA = "native_response_reference_v1"
NAMESPACE = "native_response_v1_provisional"


def reference_binding(state, manifest):
    """Use actual shared geometry/observation invariants, exclude candidate knobs."""
    from thesis_AHS.interpolation_v2 import native_backend_configuration
    from thesis_AHS.realizations_v2 import observation_identity
    from thesis_AHS.realizations_v2 import RealizedFold
    from thesis_AHS.parameter_registry import GEOMETRY_PARAMETERS
    if (manifest.get("response_version") != VERSION or manifest.get("production_authorized") is not False
            or manifest.get("scientific_ready_for_production") is not False
            or manifest.get("manifest_sha256") != content_hash({k:v for k,v in manifest.items() if k!="manifest_sha256"})):
        raise ValueError("Unverified native manifest binding")
    data = deepcopy(state["metadata"]["data_identity"])
    if data["observations_sha256"] != observation_identity(state["observations"]):
        raise ValueError("Observation hash differs before pairing")
    if (state["reference_identity"]["data"] != data
            or state["reference_identity"]["reference_interpolation"] != state["reference"]
            or state["reference_identity"]["grid"] != state["config"]["grid"]):
        raise ValueError("Reference/observation/geometry/grid identity mismatch")
    expected_geometry = RealizedFold(**{key:data["shared_inputs"][key] for key in GEOMETRY_PARAMETERS},
        **data["geometry_definition"]["settings"], domain=data["geometry_definition"]["domain"],
        fold_phase_fraction=data["realization"]["fold_phase_fraction"])
    if (state["geometry"].physical_values != expected_geometry.physical_values
            or state["config"]["geometry"] != data["geometry_definition"]
            or state["config"]["sampling"] != data["sampling_definition"]
            or state["config"]["replication"] != data["replication"]):
        raise ValueError("Realized geometry/sampling/replicate differs from immutable reference data")
    native = native_backend_configuration(state["reference"])
    if (state["config"]["evaluation"]["interface_tolerance"] != 10.
            or state["config"]["evaluation"]["reference_error_floor"] != ERROR_FLOOR):
        raise ValueError("Reference grid/tolerance/floor mismatch")
    return {"namespace": NAMESPACE, "response_version": VERSION,
            "source_manifest_sha256": manifest["manifest_sha256"],
            "definition_sha256": manifest["definition_sha256"],
            "environment_sha256": content_hash(manifest["environment"]),
            "data": data, "grid": deepcopy(state["config"]["grid"]),
            "evaluation": {"response_version": VERSION, "tolerance": 10., "reference_error_floor": ERROR_FLOOR},
            "requested_reference": deepcopy(state["reference"]), "effective_reference": native}


def reference_key(binding):
    if binding.get("namespace") != NAMESPACE or binding.get("response_version") != VERSION:
        raise ValueError("Foreign cache namespace/version")
    return content_hash(binding)


def cache_path(root, binding):
    return Path(root)/NAMESPACE/(reference_key(binding)+".json")


def cache_record(binding, result, evidence=None):
    validate_result(result)
    record = {"schema": CACHE_SCHEMA, "namespace": NAMESPACE, "key": reference_key(binding),
              "binding": deepcopy(binding), "result": deepcopy(result), "evidence": evidence}
    record["record_sha256"] = content_hash(record)
    return record


def check_cache(record, binding):
    if (record.get("schema") != CACHE_SCHEMA or record.get("namespace") != NAMESPACE
            or record.get("key") != reference_key(binding) or record.get("binding") != binding
            or record.get("record_sha256") != content_hash({k:v for k,v in record.items() if k!="record_sha256"})):
        raise ValueError("Foreign or mutated reference cache record")
    validate_result(record["result"])
    return deepcopy(record["result"])


def read_reference(root, binding):
    path = cache_path(root, binding)
    if not path.is_file():
        return None
    record = read_json(path)
    result = check_cache(record,binding)
    if record.get("evidence"):
        evidence = record["evidence"]
        if evidence["path"] != path.with_suffix(".columns.npz").name:
            raise ValueError("Foreign reference evidence path")
        payload = path.with_suffix(".columns.npz").read_bytes()
        if hashlib.sha256(payload).hexdigest() != evidence["sha256"]:
            raise ValueError("Reference evidence integrity mismatch")
    return result


def publish_reference(root, binding, result, evidence=None):
    """One exclusive immutable publication; no auto eviction or failed retry.

    Task9 must coordinate scheduled owners, attempts and approved recovery.
    """
    metadata = None
    if evidence is not None:
        buffer = BytesIO(); np.savez_compressed(buffer,**evidence); payload = buffer.getvalue()
        path = cache_path(root,binding).with_suffix(".columns.npz")
        metadata = {"path":path.name,"sha256":hashlib.sha256(payload).hexdigest(),
                    "bytes":len(payload),"contains_full_scalar_field":len(evidence.get("missing_profile_xy_indices", [])) == len(evidence["x"])*len(evidence["y"]),
                    "scalar_storage":"missing_column_profiles_only",
                    "missing_scalar_profile_columns":len(evidence.get("missing_profile_xy_indices", []))}
        atomic_write(path,payload)
    record = cache_record(binding, result,metadata)
    atomic_write(cache_path(root,binding), json_bytes(record))
    return record


def paired_responses(candidate, reference, *, candidate_binding, reference_binding_record):
    validate_result(candidate)
    if reference is not None:
        validate_result(reference)
    reference_key(candidate_binding)
    bound = candidate_binding == reference_binding_record
    if reference is not None and bound and candidate["field_status"] == reference["field_status"] == "finite_valid_field":
        bound = (candidate["grid_sha256"] == reference["grid_sha256"]
                 and candidate["truth_sha256"] == reference["truth_sha256"]
                 and candidate["tolerance_model_units"] == reference["tolerance_model_units"])
    cfinite = candidate["field_status"] == "finite_valid_field"
    rfinite = reference is not None and reference["field_status"] == "finite_valid_field"
    cstrict = cfinite and candidate["responses"]["strict_reconstruction_indicator"] == 1
    rstrict = rfinite and reference["responses"]["strict_reconstruction_indicator"] == 1
    c_label = "strict_complete" if cstrict else "geologically_incomplete" if cfinite else candidate["field_status"]
    r_label = ("strict_complete" if rstrict else "geologically_incomplete" if rfinite else
               reference["field_status"] if reference is not None else "missing_data")
    reason = ("binding_mismatch" if not bound else "candidate_"+candidate["field_status"] if not cfinite else
              "reference_"+r_label if not rfinite else None)
    values = {}; reasons = {}
    for key in BOUNDED:
        name = "difference_"+key
        values[name] = candidate["responses"][key]-reference["responses"][key] if reason is None else None
        reasons[name] = reason
    continuous_reason = reason or ("candidate_"+candidate["strict_metrics_reason"] if candidate["strict_metrics"] is None else
                                  "reference_"+reference["strict_metrics_reason"] if reference["strict_metrics"] is None else None)
    relative = relative_responses(candidate["strict_metrics"],reference["strict_metrics"],ERROR_FLOOR) if continuous_reason is None else None
    for name in RELATIVE:
        values[name] = relative[name] if relative is not None else None
        reasons[name] = continuous_reason or ("reference_error_at_or_below_1e-12" if values[name] is None else None)
    return {"schema": "native_response_pair_v1", "response_version": VERSION,
            "reference_key": reference_key(candidate_binding), "binding_verified": bound,
            "candidate_outcome": c_label, "reference_outcome": r_label,
            "strict_pair_outcome": f"candidate_{int(cstrict)}_reference_{int(rstrict)}",
            "candidate": deepcopy(candidate), "reference": deepcopy(reference),
            "responses": values, "response_reasons": reasons,
            "paired_available": reason is None, "paired_unavailable_reason": reason,
            "relative_response_diagnostics": relative["relative_response_diagnostics"] if relative else None,
            "production_authorized": False}


def failure_inventory(pairs):
    """Count reference failures by immutable identity, separately from candidates."""
    failed_refs = {}; candidate_failures = 0
    for pair in pairs:
        candidate_failures += pair["candidate"]["field_status"] != "finite_valid_field"
        if pair["reference"] is None or pair["reference"]["field_status"] != "finite_valid_field":
            failed_refs.setdefault(pair["reference_key"], pair["reference_outcome"])
    return {"candidate_nongeological_errors": candidate_failures, "unique_reference_nongeological_errors": len(failed_refs),
            "reference_failures": failed_refs, "affected_pair_count": sum(not p["paired_available"] for p in pairs)}
