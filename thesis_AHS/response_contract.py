"""Provisional Task 8 responses, explicitly separate from historical metrics.

No morphology rejection, invented depths, conditional errors, or model fits live
here. The caller must supply XYZ cell-centre axes in model length units.
"""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType, SimpleNamespace

import numpy as np

from thesis_AHS.interface_extraction import selected_crossings
from thesis_AHS.metrics import rmse, mae, quality_match_percent


VERSION = "native_response_v1_provisional"
RESULT_SCHEMA = "native_response_result_v1"
TOLERANCE = 10.0
ERROR_FLOOR = 1e-12
STATUSES = ("finite_valid_field", "solver_error", "execution_error", "corrupt_output",
            "nonfinite_output", "missing_data", "missing_or_invalid_truth")
BOUNDED = ("strict_reconstruction_indicator",
           "crossing_completeness_lower_fraction", "crossing_completeness_upper_fraction",
           "crossing_completeness_mean_fraction", "within_tolerance_lower_percent",
           "within_tolerance_upper_percent", "within_tolerance_mean_percent",
           "finite_field_lithology_match_percent")
STRICT = ("rmse_lower", "rmse_upper", "mae_lower", "mae_upper", "mean_rmse", "mean_mae",
          "quality_lower_percent", "quality_upper_percent", "quality_mean_percent")
RELATIVE = ("relative_rmse", "relative_mae", "log_relative_rmse", "log_relative_mae")


@dataclass(frozen=True)
class ResponseDefinition:
    units: str
    availability: str
    interpretation: str
    minimum: float | None = None
    maximum: float | None = None


def _registry():
    definitions = {}
    for name in BOUNDED:
        percent = name.endswith("percent")
        interpretation = ("All-voxel label equality; does not certify interface geometry"
                          if name.startswith("finite_field") else
                          "Extraction completeness; does not establish ordering or uniqueness"
                          if name == "strict_reconstruction_indicator" else
                          "Genuine selected crossings / all intended XY columns, equal horizon weights"
                          if "completeness" in name else
                          "100 * genuine selected crossings within inclusive tolerance / all intended columns")
        definitions[name] = ResponseDefinition("percent" if percent else "fraction",
            "finite_valid_field", interpretation, 0, 100 if percent else 1)
        definitions["difference_"+name] = ResponseDefinition(
            "percentage_points" if percent else "fraction_difference", "both_finite_valid_fields_bound",
            "Candidate minus matched reference; retain both margins and outcome", -100 if percent else -1,
            100 if percent else 1)
    for name in STRICT:
        definitions[name] = ResponseDefinition("percent" if "percent" in name else "model_Z_units",
            "candidate_strict_complete", "Existing strict whole-bundle response", 0,
            100 if "percent" in name else None)
    for name in RELATIVE:
        definitions[name] = ResponseDefinition("log_ratio" if name.startswith("log") else "ratio",
            "both_strict_complete" + ("_reference_above_1e-12" if not name.startswith("log") else ""),
            "Historical raw/log policy with exact 1e-12 model Z unit floor", None if name.startswith("log") else 0)
    return MappingProxyType(definitions)


REGISTRY = _registry()


def definitions():
    return {"response_version": VERSION, "result_schema": RESULT_SCHEMA,
            "approval_status": "proposed_pending_supervisor_approval", "production_authorized": False,
            "scientific_ready_for_production": False, "axis_order": "XYZ", "axis_units": "model_length_units",
            "tolerance": TOLERANCE, "reference_error_floor": ERROR_FLOOR,
            "targets": {"lower": 1., "upper": 2.}, "denominator": "nx * ny per horizon; equal-weight mean",
            "root_policy": "linear_crossing_v2; exact zeros, strict sign changes, nearest historical depth then lower Z",
            "missing_depth_policy": "NaN only in masked internal arrays; JSON responses null with reasons",
            "classifier": "one ordered native group: field<1 ->0; 1<=field<2 ->1; field>=2 ->2",
            "morphology": "multiple roots and selected lower>=upper are diagnostics only",
            "primary_response": "within_tolerance_mean_percent", "statuses": list(STATUSES),
            "responses": {name: vars(value) for name, value in REGISTRY.items()},
            "analysis": {"estimator": "existing unscaled SALib Morris", "replicate_ids": [0, 1, 2],
                         "policy": "analyze each declared condition/replicate independently; no surviving-row averages",
                         "constant": "zero effects; no meaningful rank", "mu_star_is_explained_variance": False}}


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def array_hash(array):
    """Canonical little-endian float64 identity, including shape and XYZ order."""
    a = np.asarray(array, dtype="<f8", order="C")
    return hashlib.sha256(json.dumps(list(a.shape)).encode()+a.tobytes()).hexdigest()


def _empty(status, detail=None):
    if status not in STATUSES or status == "finite_valid_field":
        raise ValueError("Explicit nongeological error status required")
    return {"schema": RESULT_SCHEMA, "response_version": VERSION, "definition_sha256": content_hash(definitions()),
            "production_authorized": False, "field_status": status, "status_detail": detail,
            "axis_order": "XYZ", "axis_units": "model_length_units", "tolerance_model_units": TOLERANCE,
            "responses": dict.fromkeys(BOUNDED+STRICT),
            "response_reasons": dict.fromkeys(BOUNDED+STRICT, status),
            "strict_metrics": None, "strict_metrics_reason": status, "horizons": None,
            "field_sha256": None, "grid_sha256": None, "truth_sha256": None, "diagnostics": None}


def error_result(status, detail=None):
    return _empty(status, detail)


def classify_field(field, axes, truth, *, version, tolerance=TOLERANCE, axis_order="XYZ",
                   axis_units="model_length_units", solver_status="success", model_lithology=None):
    """Return JSON-safe scalar results and compact, explicitly masked evidence.

    Truth must be the analytical lower/upper elevations on this exact XY grid.
    Only the reviewed native one-group 0/1/2 classifier is supported here.
    Full scalar fields are hashed, not embedded in worker results.
    """
    if version != VERSION or tolerance != TOLERANCE:
        raise ValueError("Explicit version and unchanged tolerance 10 required")
    if solver_status != "success":
        return _empty(solver_status), None
    if field is None:
        return _empty("missing_data"), None
    try:
        f = np.asarray(field, dtype=float)
        x, y, z = [np.asarray(axis, dtype=float) for axis in axes]
    except (TypeError, ValueError, OverflowError):
        return _empty("corrupt_output", "invalid_field_or_axes"), None
    if (axis_order != "XYZ" or axis_units != "model_length_units" or f.ndim != 3 or 0 in f.shape
            or any(a.ndim != 1 or len(a) != n or not np.isfinite(a).all()
                   or (len(a) > 1 and not np.all(np.diff(a) > 0))
                   for a, n in zip((x, y, z), f.shape)) or len(z) < 2):
        return _empty("corrupt_output", "shape_axis_or_unit_mismatch"), None
    if not np.isfinite(f).all():
        return _empty("nonfinite_output"), None
    try:
        if truth is None or len(truth) != 2:
            raise ValueError("two horizons required")
        t = [np.asarray(a, dtype=float) for a in truth]
        if any(a.shape != f.shape[:2] or not np.isfinite(a).all() for a in t) or np.any(t[0] >= t[1]):
            raise ValueError("finite ordered analytical horizons required")
    except (ValueError, TypeError, OverflowError):
        return _empty("missing_or_invalid_truth"), None
    lith = np.where(f >= 2., 2, np.where(f >= 1., 1, 0))
    if model_lithology is not None:
        try:
            supplied = np.asarray(model_lithology)
            if supplied.shape != f.shape or not np.isfinite(supplied).all() or not np.array_equal(supplied, lith):
                return _empty("corrupt_output", "native_classifier_mismatch"), None
        except (ValueError, TypeError):
            return _empty("corrupt_output", "invalid_lithology"), None
    true_lith = np.where(z[None, None, :] < t[0][..., None], 0,
                         np.where(z[None, None, :] < t[1][..., None], 1, 2))
    result = {"schema": RESULT_SCHEMA, "response_version": VERSION,
              "definition_sha256": content_hash(definitions()), "production_authorized": False,
              "field_status": "finite_valid_field", "status_detail": None,
              "axis_order": "XYZ", "axis_units": axis_units, "shape": list(f.shape),
              "tolerance_model_units": TOLERANCE, "responses": {}, "response_reasons": {},
              "field_sha256": array_hash(f), "grid_sha256": content_hash([array_hash(a) for a in (x,y,z)]),
              "truth_sha256": content_hash([array_hash(a) for a in t]), "horizons": {}}
    predictions = []; evidence = {"x": x, "y": y, "z": z}; checks = {}
    n = f.shape[0]*f.shape[1]
    for label, target, true in zip(("lower", "upper"), (1., 2.), t):
        predicted, check = selected_crossings(f, target, SimpleNamespace(gridz=z))
        valid = np.isfinite(predicted)
        with np.errstate(over="ignore", invalid="ignore"):
            within = valid & (np.abs(predicted-true) <= tolerance)
        count = int(valid.sum()); matched = int(within.sum())
        result["horizons"][label] = {"required_columns": n, "selected_crossing_count": count,
            "missing_crossing_count": n-count, "within_tolerance_count": matched,
            "multiple_root_columns": check["multiple_crossing_count"]}
        result["responses"]["crossing_completeness_"+label+"_fraction"] = count/n
        result["responses"]["within_tolerance_"+label+"_percent"] = 100.*(matched/n)
        evidence.update({"selected_"+label: predicted, "true_"+label: true,
                         label+"_valid": valid, label+"_within_tolerance": within})
        predictions.append(predicted); checks[label] = check
    strict = all(np.isfinite(p).all() for p in predictions)
    values = result["responses"]
    values["strict_reconstruction_indicator"] = int(strict)
    for prefix, suffix in (("crossing_completeness_", "_fraction"), ("within_tolerance_", "_percent")):
        values[prefix+"mean"+suffix] = (values[prefix+"lower"+suffix]+values[prefix+"upper"+suffix])/2
    values["finite_field_lithology_match_percent"] = float(100*np.mean(lith == true_lith))
    metrics = None
    if strict:
        metrics = {}
        with np.errstate(over="ignore", invalid="ignore"):
            for label, p, true in zip(("lower", "upper"), predictions, t):
                metrics["rmse_"+label] = float(rmse(true, p))
                metrics["mae_"+label] = float(mae(true, p))
                metrics["quality_"+label+"_percent"] = float(quality_match_percent(true, p, tolerance))
        metrics.update(mean_rmse=(metrics["rmse_lower"]+metrics["rmse_upper"])/2,
                       mean_mae=(metrics["mae_lower"]+metrics["mae_upper"])/2,
                       quality_mean_percent=(metrics["quality_lower_percent"]+metrics["quality_upper_percent"])/2)
        if not all(np.isfinite(v) for v in metrics.values()):
            metrics = None
    reason = None if metrics is not None else ("incomplete_geological_extraction" if not strict else "nonfinite_metric")
    values.update(metrics or dict.fromkeys(STRICT))
    result["response_reasons"] = {key: (reason if key in STRICT else None) for key in values}
    # Keep the existing whole bundle, including its legacy lithology name.
    result["strict_metrics"] = ({**metrics, "lithology_match_percent": values["finite_field_lithology_match_percent"]}
                                if metrics is not None else None)
    result["strict_metrics_reason"] = reason
    joint = np.isfinite(predictions[0]) & np.isfinite(predictions[1])
    result["diagnostics"] = {"extraction": checks, "joint_selected_columns": int(joint.sum()),
        "selected_lower_ge_upper_columns": int((joint & (predictions[0] >= predictions[1])).sum())}
    # Keep the actual sampled profiles for missing columns, once per XY column
    # even if both horizons are absent. Successful cases store no scalar profiles.
    missing_columns = ~(evidence["lower_valid"] & evidence["upper_valid"])
    indices = np.argwhere(missing_columns)
    evidence["missing_profile_xy_indices"] = indices
    evidence["missing_column_scalar_profiles"] = f[missing_columns].copy()
    return result, evidence


def validate_result(result):
    """Fail closed when reading response/cache records, including null semantics."""
    if (result.get("schema") != RESULT_SCHEMA or result.get("response_version") != VERSION
            or result.get("definition_sha256") != content_hash(definitions())
            or result.get("production_authorized") is not False
            or result.get("tolerance_model_units") != TOLERANCE
            or result.get("field_status") not in STATUSES):
        raise ValueError("Foreign response schema/definition/status")
    values = result.get("responses", {})
    if set(values) != set(BOUNDED+STRICT) or set(result.get("response_reasons", {})) != set(values):
        raise ValueError("Incomplete response schema")
    finite = result["field_status"] == "finite_valid_field"
    for key, value in values.items():
        spec = REGISTRY[key]; reason = result["response_reasons"][key]
        if value is None:
            if not reason or (finite and key in BOUNDED):
                raise ValueError("Unexplained missing response")
        elif (not finite or reason is not None or type(value) not in (int, float)
              or not np.isfinite(value) or (spec.minimum is not None and value < spec.minimum)
              or (spec.maximum is not None and value > spec.maximum)):
            raise ValueError("Invalid response value/status/reason")
    if finite:
        shape = result.get("shape", [])
        if (len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape) or shape[2] < 2
                or result.get("axis_order") != "XYZ" or result.get("axis_units") != "model_length_units"):
            raise ValueError("Invalid finite-field grid/units")
        for key in ("field_sha256", "grid_sha256", "truth_sha256"):
            digest = result.get(key, "")
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid field/grid/truth identity")
        n = shape[0]*shape[1]; horizons = result.get("horizons", {})
        if set(horizons) != {"lower", "upper"}:
            raise ValueError("Both horizon denominators required")
        for label in ("lower", "upper"):
            h = horizons[label]
            if (any(type(h.get(key)) is not int for key in ("required_columns", "selected_crossing_count",
                    "missing_crossing_count", "within_tolerance_count", "multiple_root_columns"))
                    or h["required_columns"] != n or not 0 <= h["within_tolerance_count"] <= h["selected_crossing_count"] <= n
                    or h["missing_crossing_count"] != n-h["selected_crossing_count"]
                    or not 0 <= h["multiple_root_columns"] <= h["selected_crossing_count"]
                    or values["crossing_completeness_"+label+"_fraction"] != h["selected_crossing_count"]/n
                    or values["within_tolerance_"+label+"_percent"] != 100.*(h["within_tolerance_count"]/n)):
                raise ValueError("Inconsistent horizon counts/denominators/responses")
        for prefix, suffix in (("crossing_completeness_", "_fraction"), ("within_tolerance_", "_percent")):
            if values[prefix+"mean"+suffix] != (values[prefix+"lower"+suffix]+values[prefix+"upper"+suffix])/2:
                raise ValueError("Horizon mean must have equal weights")
        complete = all(h["selected_crossing_count"] == n for h in horizons.values())
        if values["strict_reconstruction_indicator"] not in (0,1) or values["strict_reconstruction_indicator"] != int(complete):
            raise ValueError("Strict indicator differs from extraction completeness")
        metrics = result.get("strict_metrics")
        if metrics is not None:
            if (not complete or set(metrics) != set(STRICT) | {"lithology_match_percent"}
                    or any(metrics[key] != values[key] for key in STRICT)
                    or metrics["lithology_match_percent"] != values["finite_field_lithology_match_percent"]
                    or result.get("strict_metrics_reason") is not None):
                raise ValueError("Strict bundle differs from defined responses")
        elif (any(values[key] is not None for key in STRICT)
              or result.get("strict_metrics_reason") != ("nonfinite_metric" if complete else "incomplete_geological_extraction")):
            raise ValueError("Incomplete extraction cannot publish strict metrics")
    elif result.get("strict_metrics") is not None or result.get("horizons") is not None:
        raise ValueError("Nongeological error cannot publish geological metrics/counts")
    json.dumps(result, allow_nan=False)
    return deepcopy(result)
