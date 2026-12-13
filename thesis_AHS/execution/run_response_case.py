"""Opt-in provisional development worker; no production or Slurm dispatch.

Task9 must bind these tasks to a reviewed catalog and implement ownership and
recovery. This single-case interface does not reinterpret any archived freeze.
"""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
import time
import warnings

import numpy as np

from thesis_AHS.candidate_design import validate_specification
from thesis_AHS.response_contract import VERSION, classify_field, content_hash, error_result, validate_result
from thesis_AHS.response_pairing import (
    reference_binding, reference_key, read_reference, publish_reference, paired_responses,
)
from thesis_AHS.scientific_provenance import check_manifest, production_gate
from thesis_AHS.storage import atomic_write, json_bytes, sha256


def evaluate_native(state, settings):
    from thesis_AHS.interpolation_v2 import observation_frame, run_interpolation_v2
    reconstruction = run_interpolation_v2(settings, observation_frame(state["observations"]),
        grid_extent=state["config"]["grid"]["extent"],
        grid_resolution=tuple(state["config"]["grid"]["resolution"]))
    if reconstruction.scalar_values != {"rock1": 1., "rock2": 2.} or reconstruction.element_ids != {"rock1": 1, "rock2": 2}:
        return error_result("corrupt_output", "unsupported_structural_ordering_or_scalar_ids"), None
    grid = reconstruction.grid
    axes = [np.asarray(getattr(grid, "grid"+axis)) for axis in "xyz"]
    try:
        truth = state["geometry"].interfaces(*np.meshgrid(*axes[:2], indexing="ij"))
    except (ValueError, TypeError, ArithmeticError) as error:
        return error_result("missing_or_invalid_truth", str(error)), None
    return classify_field(reconstruction.scalar_field, axes, truth, version=VERSION,
                          model_lithology=reconstruction.lithology)


def task_binding(state, run_id, binding):
    if type(run_id) is not int or run_id < 1:
        raise ValueError("Positive declared run ID required")
    from thesis_AHS.morris_campaign_v2 import problem_for
    problem = problem_for(state["config"]["factors"])
    design = state["metadata"]["design_values"]
    normalized = [(design[name]-bounds[0])/(bounds[1]-bounds[0])
                  for name,bounds in zip(problem["names"],problem["bounds"])]
    return {"schema": "native_response_task_v1", "response_version": VERSION, "run_id": run_id,
            "experiment_id": state["config"]["experiment_id"],
            "reference_key": reference_key(binding), "reference_binding": deepcopy(binding),
            "design_values": deepcopy(state["metadata"]["design_values"]),
            "design_problem": problem, "normalized_design_values": normalized,
            "candidate_settings": deepcopy(state["candidate"]),
            "resolved_metadata": deepcopy(state["metadata"]), "production_authorized": False}


def run_development_case(state, task, manifest, specification, output, cache, *, version,
                         development=False, evaluator=None, reference_mode="standalone", supplied_reference=None):
    """Publish independent JSON plus optional compact masks, never full fields.

    Nongeological reference errors preserve candidate absolute evidence. Failed
    reference cache entries are retained and never automatically retried/replaced.
    This function is not a production campaign command or authorization path.
    """
    if not development:
        production_gate()
    if version != VERSION:
        raise ValueError("Explicit provisional response version required")
    output = Path(output)
    if output.exists() or output.with_suffix(".columns.npz").exists():
        raise FileExistsError("Existing result/evidence requires explicit Task9 recovery; no rerun")
    validate_specification(specification)
    check_manifest(manifest, specification)
    if (state["config"]["grid"] != specification["scientific_specification"]["grid"]
            or state["config"]["evaluation"]["interface_tolerance"] != 10.
            or state["config"]["evaluation"]["reference_error_floor"] != 1e-12):
        raise ValueError("Development state grid/tolerance/floor differs from proposed specification")
    binding = reference_binding(state,manifest)
    if task != task_binding(state,task.get("run_id"),binding):
        raise ValueError("Immutable task binding mismatch")
    # Enforce native capability rejection even with an injected no-fit evaluator.
    from thesis_AHS.interpolation_v2 import native_backend_configuration
    native_backend_configuration(state["candidate"])
    evaluator = evaluator or evaluate_native
    original = deepcopy(task)
    started = time.perf_counter(); warning_records = []

    def evaluate(settings):
        start = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result, evidence = evaluator(state,settings)
            warning_records.extend({"category":w.category.__name__,"message":str(w.message)} for w in caught)
            validate_result(result)
        except np.linalg.LinAlgError as error:
            result,evidence = error_result("solver_error",str(error)),None
        except Exception as error:
            result,evidence = error_result("execution_error",type(error).__name__+": "+str(error)),None
        if original != task_binding(state,task["run_id"],reference_binding(state,manifest)):
            raise ValueError("Evaluator mutated observations/settings/task inputs")
        return result,evidence,time.perf_counter()-start

    if reference_mode not in ("standalone", "controller_verified"):
        raise ValueError("Unknown reference dispatch mode")
    if reference_mode == "controller_verified":
        # Task9 owns/validates the committed reference bundle. This mode must
        # never fit a missing reference; explicit unavailable margins are valid.
        validate_result(supplied_reference)
        reference = deepcopy(supplied_reference)
        reference_cache_status = "controller_verified"
        reused = True
        reference_seconds = 0.
    else:
        reference_cache_status = "missing"
        try:
            reference = read_reference(cache,binding)
            reference_cache_status = "reused" if reference is not None else "missing"
        except (ValueError, OSError, KeyError, TypeError) as error:
            # Preserve corrupt evidence and still evaluate the absolute candidate.
            # Never overwrite the reference or substitute another reference.
            reference = error_result("corrupt_output", "reference_cache_integrity: "+str(error))
            reference_cache_status = "corrupt_preserved"
        reused = reference_cache_status == "reused"
        reference_seconds = 0.
        if reference is None:
            reference,reference_evidence,reference_seconds = evaluate(state["reference"])
            publish_reference(cache,binding,reference,reference_evidence)
            reference_cache_status = "newly_published"
    candidate,evidence,candidate_seconds = evaluate(state["candidate"])
    paired = paired_responses(candidate,reference,candidate_binding=binding,reference_binding_record=binding)
    check_manifest(manifest,specification)
    record = {"schema":"native_response_worker_v1", "response_version": VERSION,
        "development_only": True, "production_authorized": False, "scientific_ready_for_production": False,
        "task": deepcopy(task), "task_sha256": content_hash(task), "source_manifest_sha256": manifest["manifest_sha256"],
        "field_status": candidate["field_status"], "pair": paired,
        "responses": {**candidate["responses"],**paired["responses"]},
        "response_reasons": {**candidate["response_reasons"],**paired["response_reasons"]},
        "reference_reused": reused, "reference_cache_status": reference_cache_status,
        "candidate_runtime_seconds": candidate_seconds,
        "reference_runtime_seconds_this_attempt": reference_seconds,
        "runtime_seconds": time.perf_counter()-started, "warnings": warning_records, "evidence": None}
    if evidence is not None:
        buffer = BytesIO(); np.savez_compressed(buffer,**evidence); payload = buffer.getvalue()
        evidence_path = output.with_suffix(".columns.npz")
        atomic_write(evidence_path,payload)
        record["evidence"] = {"path":evidence_path.name,"sha256":sha256(payload),
                              "contains_full_scalar_field":len(evidence.get("missing_profile_xy_indices", [])) == len(evidence["x"])*len(evidence["y"]),
                              "scalar_storage":"missing_column_profiles_only","bytes":len(payload),
                              "missing_scalar_profile_columns":len(evidence.get("missing_profile_xy_indices", []))}
    record["record_sha256"] = content_hash(record)
    atomic_write(output,json_bytes(record))
    return record


def validate_worker_record(record, task, source_manifest_sha256):
    if (record.get("schema") != "native_response_worker_v1" or record.get("task") != task
            or record.get("task_sha256") != content_hash(task)
            or record.get("source_manifest_sha256") != source_manifest_sha256
            or record.get("production_authorized") is not False
            or record.get("record_sha256") != content_hash({k:v for k,v in record.items() if k!="record_sha256"})):
        raise ValueError("Worker record/task/source integrity mismatch")
    pair = record["pair"]
    expected = paired_responses(pair["candidate"], pair["reference"],
        candidate_binding=task["reference_binding"], reference_binding_record=task["reference_binding"])
    if (pair != expected or record["responses"] != {**pair["candidate"]["responses"],**pair["responses"]}
            or record["response_reasons"] != {**pair["candidate"]["response_reasons"],**pair["response_reasons"]}
            or record["field_status"] != pair["candidate"]["field_status"]
            or record["task"]["reference_binding"]["source_manifest_sha256"] != source_manifest_sha256):
        raise ValueError("Worker response/pair/source binding differs")
    if any(type(record[k]) not in (int,float) or not np.isfinite(record[k]) or record[k] < 0 for k in
           ("runtime_seconds", "candidate_runtime_seconds", "reference_runtime_seconds_this_attempt")):
        raise ValueError("Invalid execution timing")
    return deepcopy(record)
