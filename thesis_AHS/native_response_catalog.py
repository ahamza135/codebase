"""Development catalogs bind actual Task8 tasks; historical freezes are refused."""

from copy import deepcopy
import re

import numpy as np

from thesis_AHS.candidate_design import validate_specification
from thesis_AHS.execution.run_response_case import task_binding
from thesis_AHS.interpolation_v2 import native_backend_configuration
from thesis_AHS.morris_campaign import validate_design
from thesis_AHS.morris_campaign_v2 import experiments, FINAL_CONFIG, problem_for, resolve_state
from thesis_AHS.response_analysis import experiment_binding
from thesis_AHS.response_contract import VERSION, content_hash
from thesis_AHS.response_pairing import reference_binding
from thesis_AHS.scientific_provenance import check_manifest, production_gate
from thesis_AHS.storage import read_json

SCHEMA = "native_response_catalog_v1_development"


def sealed(record, key="identity_sha256"):
    record = deepcopy(record)
    record[key] = content_hash({k: v for k, v in record.items() if k != key})
    return record


def check_seal(record, key="identity_sha256"):
    if record.get(key) != content_hash({k: v for k, v in record.items() if k != key}):
        raise ValueError("Altered identity/hash")


def approved_configurations():
    # Resolve definitions only. This never generates Morris designs or fits.
    return {c["experiment_id"]: c for c in experiments(read_json(FINAL_CONFIG))[1]
            if c["interpolation"]["conditions"].get("degree") != 2}


def observation_payload(state):
    return {k: getattr(state["observations"], k).tolist() for k in
            ("site_ids", "interface", "xy", "z_true", "z_error", "z_observed", "complete_mask")}


def catalog_row(state, run_id, manifest):
    task = task_binding(state, run_id, reference_binding(state, manifest))
    k = task["design_problem"]["num_vars"]
    return {"row_index": run_id - 1, "trajectory_index": (run_id - 1) // (k + 1),
            "step_index": (run_id - 1) % (k + 1), "task": task,
            "ordered_design_values": [task["design_values"][n] for n in task["design_problem"]["names"]],
            "ordered_physical_values": [[n, v] for n, v in state["metadata"]["physical_values"].items()],
            "effective_candidate": native_backend_configuration(state["candidate"]),
            "observations": observation_payload(state)}


def make_development_catalog(experiment_inputs, manifest, specification):
    """Bind supplied SMALL fixture coordinates, never generate a campaign design.

    Inputs are (approved experiment ID, explicitly supplied physical design rows).
    The fixed guard bounds this provisional route to two trajectories/experiment.
    It cannot be used to bind the full proposed production campaign.
    """
    validate_specification(specification)
    experiment_inputs = list(experiment_inputs)
    if not 1 <= len(experiment_inputs) <= 3:
        raise ValueError("Only 1..3 explicitly supplied development experiments allowed")
    approved = approved_configurations()
    for experiment_id, values in experiment_inputs:
        if experiment_id not in approved or len(values) != 2 * (len(approved[experiment_id]["factors"]) + 1):
            raise ValueError("Only complete two-trajectory development fixtures allowed")
    result = {"schema": SCHEMA, "response_version": VERSION, "development_only": True,
              "production_authorized": False, "scientific_ready_for_production": False,
              "source_manifest_sha256": manifest["manifest_sha256"],
              "specification_sha256": content_hash(specification), "experiments": []}
    for experiment_id, values in experiment_inputs:
        config = approved[experiment_id]
        rows = [catalog_row(resolve_state(config, v), i, manifest) for i, v in enumerate(values, 1)]
        condition = next(c for c in specification["scientific_specification"]["conditions"]
                         if all(config["interpolation"][k] == c[k] for k in ("method", "conditions", "settings")))
        result["experiments"].append({"experiment_id": experiment_id, "condition_id": condition["id"],
            "method": condition["method"], "variogram": condition["conditions"].get("variogram_model"),
            "replicate_id": config["replication"]["replicate_id"], "configuration": config,
            "analysis_settings": {**deepcopy(config["sensitivity"]), "trajectories": 3, "optimal_trajectories": 2},
            "rows": rows})
    return sealed(result)


class Catalog:
    """Validated, detached catalog; recompute realized/task identities on loading."""

    def __init__(self, value, manifest, specification, *, manifest_checker=None):
        value = deepcopy(value)
        if (value.get("schema") != SCHEMA or value.get("development_only") is not True
                or value.get("production_authorized") is not False
                or value.get("scientific_ready_for_production") is not False):
            production_gate()
        if set(value) != {"schema", "response_version", "development_only", "production_authorized",
                          "scientific_ready_for_production", "source_manifest_sha256", "specification_sha256",
                          "experiments", "identity_sha256"}:
            raise ValueError("Unknown catalog fields or authorization override")
        check_seal(value)
        validate_specification(specification)
        self.manifest = deepcopy(manifest)
        self.specification = deepcopy(specification)
        self._checker = manifest_checker or check_manifest
        self.verify_source()
        if (value["source_manifest_sha256"] != manifest["manifest_sha256"]
                or value["specification_sha256"] != content_hash(specification)
                or value["response_version"] != VERSION):
            raise ValueError("Foreign source/specification/response catalog")
        approved = approved_configurations()
        entries = value["experiments"]
        if not 1 <= len(entries) <= 3:
            raise ValueError("Development fixtures require 1..3 experiments")
        ids = [e["experiment_id"] for e in entries]
        order = list(approved)
        if (len(set(ids)) != len(ids) or any(e not in approved for e in ids)
                or ids != sorted(ids, key=order.index)):
            raise ValueError("Duplicate, undeclared or reordered experiment")
        self._states = {}; self._tasks = {}; self.references = {}; self.dependents = {}
        self.experiments = []
        for entry in entries:
            config = approved[entry["experiment_id"]]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", entry["experiment_id"]) or entry["configuration"] != config:
                raise ValueError("Wrong condition/configuration")
            condition = next(c for c in specification["scientific_specification"]["conditions"]
                             if all(config["interpolation"][k] == c[k] for k in ("method", "conditions", "settings")))
            if (entry["condition_id"] != condition["id"] or entry["method"] != condition["method"]
                    or entry["variogram"] != condition["conditions"].get("variogram_model")
                    or entry["replicate_id"] != config["replication"]["replicate_id"]):
                raise ValueError("Wrong ordered condition/method/variogram/replicate")
            expected_settings = {**deepcopy(config["sensitivity"]), "trajectories": 3, "optimal_trajectories": 2}
            if entry["analysis_settings"] != expected_settings:
                raise ValueError("Development Morris fixture settings differ")
            k = len(config["factors"]); rows = entry["rows"]
            if len(rows) != 2 * (k + 1):
                raise ValueError("Full two-trajectory fixture required")
            normalized = []
            for i, row in enumerate(rows, 1):
                task = row["task"]
                if type(task.get("run_id")) is not int or task["run_id"] != i:
                    raise ValueError("Duplicate/reordered/missing run ID")
                state = resolve_state(config, task["design_values"])
                expected = catalog_row(state, i, manifest)
                if row != expected:
                    raise ValueError("Task/resolved observations/settings/row order binding mismatch")
                identity = (entry["experiment_id"], i)
                self._states[identity] = state; self._tasks[identity] = deepcopy(task)
                normalized.append(task["normalized_design_values"])
                key = task["reference_key"]; binding = task["reference_binding"]
                if key in self.references and self.references[key] != binding:
                    raise ValueError("Shared key binds different reference inputs")
                self.references[key] = deepcopy(binding)
                self.dependents.setdefault(key, []).append(identity)
            problem = {"num_vars": k, "names": problem_for(config["factors"])["names"], "bounds": [[0., 1.]] * k}
            x = np.asarray(normalized)
            validate_design(x, problem, expected_settings)
            bind = experiment_binding(problem, x, experiment_id=entry["experiment_id"],
                method=config["interpolation"]["method"], condition_id=entry["condition_id"],
                variogram=config["interpolation"]["conditions"].get("variogram_model"),
                replicate_id=config["replication"]["replicate_id"], source_manifest_sha256=manifest["manifest_sha256"])
            self.experiments.append({"entry": entry, "problem": problem, "design": x, "binding": bind})
        self.record = value
        self.identity = value["identity_sha256"]
        self.source = manifest["manifest_sha256"]

    def verify_source(self):
        self._checker(self.manifest, self.specification)

    def task(self, experiment_id, run_id):
        if type(run_id) is not int or (experiment_id, run_id) not in self._tasks:
            raise ValueError("Unknown declared run")
        return deepcopy(self._tasks[experiment_id, run_id])

    def state(self, experiment_id, run_id):
        self.task(experiment_id, run_id)
        return deepcopy(self._states[experiment_id, run_id])

    def identities(self):
        return list(self._tasks)

    def counts(self):
        return {"candidate_evaluations": len(self._tasks), "unique_reference_evaluations": len(self.references),
                "experiments": len(self.experiments), "attempts": "counted separately from ledger"}


def load_catalog(path, manifest_path, specification_path):
    return Catalog(read_json(path), read_json(manifest_path), read_json(specification_path))

# This preview is a separate, deliberately non-executable artifact. In particular
# Catalog above refuses its schema before considering any task or authorization.
PREVIEW_SCHEMA = "native_response_catalog_v1_provisional_no_fit_preview"


def make_provisional_preview(manifest, specification, *, provisional_id):
    """Resolve the real proposed catalogue without fitting or authorizing runs.

    Use the established SALib generator and state/task/reference contracts. Keep
    every trajectory vertex, including repeated physical states, in design order.
    Only reference fits are deduplicated by the complete existing binding.
    """
    from thesis_AHS.morris_campaign import generate_morris
    from thesis_AHS.response_pairing import reference_key

    validate_specification(specification)
    if not re.fullmatch(r"task10b_preview_[a-z0-9_]+", provisional_id):
        raise ValueError("An explicit distinct Task10B provisional preview ID is required")
    # A lightweight, sealed archival-evidence binding is permissible for preview;
    # it is never passed to check_manifest or represented as a runtime certificate.
    if (manifest.get("schema") != "native_response_preview_binding_v1"
            or manifest.get("execution_authorized") is not False
            or manifest.get("production_authorized") is not False
            or manifest.get("scientific_ready_for_production") is not False):
        raise ValueError("A sealed non-executable preview source binding is required")
    check_seal(manifest, "manifest_sha256")
    if manifest.get("response_version") != VERSION:
        raise ValueError("Preview response version differs")
    approved = approved_configurations()
    generated = {}; unit_cache = {}; references = {}; result = []
    method_counts = {}
    for experiment_id, config in approved.items():
        problem = problem_for(config["factors"])
        design_id = content_hash({"problem": problem, "settings": config["sensitivity"]})
        if design_id not in generated:
            generated[design_id] = generate_morris(problem, config["sensitivity"])
        design = generated[design_id]
        certificate = validate_design(design, problem, config["sensitivity"])
        condition = next(c for c in specification["scientific_specification"]["conditions"]
                         if all(config["interpolation"][k] == c[k]
                                for k in ("method", "conditions", "settings")))
        k = problem["num_vars"]; rows = []
        for index, values in enumerate(design):
            ordered = [float(v) for v in values]
            state = resolve_state(config, dict(zip(problem["names"], ordered)), unit_cache=unit_cache)
            binding = reference_binding(state, manifest)
            key = reference_key(binding)
            task = task_binding(state, index + 1, binding)
            retained = index // (k + 1) == 0
            row = {"experiment_id": experiment_id, "condition_id": condition["id"],
                   "method": condition["method"], "replicate_id": config["replication"]["replicate_id"],
                   "run_id": index + 1, "row_index": index, "trajectory_index": index // (k + 1),
                   "step_index": index % (k + 1), "ordered_design_values": ordered,
                   "ordered_physical_values": list(state["metadata"]["physical_values"].items()),
                   "task_sha256": content_hash(task), "reference_key": key,
                   "observations_sha256": state["metadata"]["data_identity"]["observations_sha256"],
                   "effective_candidate_sha256": content_hash(native_backend_configuration(state["candidate"])),
                   "retain_full_field_proposed": retained, "retain_compact_diagnostics": True,
                   "execution_status": "not_executed_preview"}
            rows.append(row)
            if key not in references:
                references[key] = {"reference_key": key, "method": condition["method"],
                                   "binding": binding, "dependents": [],
                                   "retain_full_field_proposed": False,
                                   "retain_compact_diagnostics": True,
                                   "execution_status": "not_executed_preview"}
            if references[key]["binding"] != binding:
                raise ValueError("Shared key binds different reference inputs")
            references[key]["dependents"].append([experiment_id, index + 1])
            references[key]["retain_full_field_proposed"] |= retained
        normalized = (design - np.asarray(problem["bounds"])[:, 0]) / np.ptp(np.asarray(problem["bounds"]), axis=1)
        moved = np.abs(np.diff(normalized.reshape(-1, k + 1, k), axis=1)) > 2e-12
        trajectory_order = [[problem["names"][int(np.flatnonzero(step)[0])]
                             for step in trajectory] for trajectory in moved]
        result.append({"experiment_id": experiment_id, "condition_id": condition["id"],
                       "method": condition["method"], "replicate_id": config["replication"]["replicate_id"],
                       "configuration": config, "problem": problem, "design_sha256": content_hash(design.tolist()),
                       "certificate": certificate, "trajectory_factor_orders": trajectory_order, "rows": rows})
        method_counts[condition["method"]] = method_counts.get(condition["method"], 0) + len(rows)
    counts = {"experiments": len(result), "candidate_evaluations": sum(method_counts.values()),
              "candidates_by_method": method_counts, "unique_reference_evaluations": len(references),
              "references_by_method": {method: sum(r["method"] == method for r in references.values())
                                       for method in method_counts}}
    expected = specification["candidate_arithmetic"]
    if (counts["experiments"] != expected["condition_replicate_experiments"]
            or counts["candidate_evaluations"] != expected["total"]
            or any(method_counts.get(m) != expected[m] for m in method_counts)):
        raise ValueError("Actual generated catalogue counts differ from the unchanged scientific proposal")
    retained_candidates = [[e["experiment_id"], r["run_id"]] for e in result for r in e["rows"]
                           if r["retain_full_field_proposed"]]
    retained_references = [key for key, r in references.items() if r["retain_full_field_proposed"]]
    if len(retained_candidates) != 384:
        raise ValueError("Predetermined trajectory-zero retention does not yield 384 candidates")
    return sealed({"schema": PREVIEW_SCHEMA, "provisional_id": provisional_id,
        "preview_only": True, "execution_authorized": False, "production_authorized": False,
        "scientific_ready_for_production": False, "production_freeze_generated": False,
        "response_version": VERSION, "preview_source_binding": manifest,
        "specification_sha256": content_hash(specification), "counts": counts,
        "retention": {"policy_status": "proposed_not_adopted", "trajectory_index": 0,
            "candidate_count": len(retained_candidates), "reference_count": len(retained_references),
            "combined_full_field_count": len(retained_candidates) + len(retained_references),
            "candidate_identities": retained_candidates, "reference_keys": retained_references,
            "compact_diagnostics": "every declared candidate and deduplicated reference; missing profiles when present"},
        "experiments": result, "references": list(references.values()),
        "scientific_fits_performed": 0, "analysis_performed": False})
