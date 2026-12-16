"""Proposed specification only; no catalog, authorization, fit, or freeze."""

from copy import deepcopy
from pathlib import Path
import hashlib
import json

from thesis_AHS.response_contract import VERSION, definitions, content_hash
from thesis_AHS.response_reporting import reporting_policy


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = "configs/morris_expanded_schema_v2_v2_final.json"
SPEC_FORMAT = "native_response_design_v1_proposed"


def proposed_specification():
    raw = (ROOT/HISTORICAL).read_bytes()
    old = json.loads(raw)
    science = {k:deepcopy(old[k]) for k in ("sampling", "geometry", "common_factors", "method_factors",
        "integer_mapping", "replication", "sensitivity", "grid", "realization_policy", "range_calibration")}
    science["conditions"] = [deepcopy(c) for c in old["conditions"] if c["id"] != "rbf_tps_degree2"]
    if old["sensitivity"]["local_optimization"] is not True:
        raise ValueError("Historical local trajectory optimization setting changed")
    return {"format": SPEC_FORMAT, "approval_status": "proposed_pending_supervisor_approval",
            "production_authorized": False, "scientific_ready_for_production": False,
            "execution_authorized": False, "response_version": VERSION, "response_definition_sha256": content_hash(definitions()),
            "historical_configuration": HISTORICAL, "historical_configuration_sha256": hashlib.sha256(raw).hexdigest(),
            "scientific_specification": science,
            "native_policy": {"tps_primary_degree": 1, "reject_degree2": True, "full_sill": 1,
                              "requested_nugget_bounds": [.005,.20], "effective_nugget": "requested + 1e-6",
                              "uk_drift": ["regional_linear"], "reference_error_floor": 1e-12},
            "paired_reference_policy": "Existing matched observations/geometry and method-specific fixed reference settings; new versioned source-bound namespace",
            "replicate_policy": "Analyze each predeclared realization separately; descriptive agreement only",
            "candidate_arithmetic": {"rbf": 840, "ordinary_kriging": 3420, "universal_kriging": 3420,
                                     "total": 7680, "condition_replicate_experiments": 21},
            "references": "Calculate from actual approved catalog later; no reuse of historical 5760 count",
            "catalog_generated": False, "production_freeze_generated": False,
            "response_reporting": reporting_policy()}


def validate_specification(spec):
    if spec != proposed_specification():
        raise ValueError("Proposed specification/settings/approval changed; explicit scientific review required")
    return deepcopy(spec)
