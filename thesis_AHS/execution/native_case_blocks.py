"""No-fit preparation of the tuning, held-out and reduced Sobol block campaigns.

Tuning and held-out: each case/condition is one experiment. Its first row is an ANCHOR at reference
settings: it lets the controller resolve the reference and is never scheduled
as a candidate. Rows are independent settings, not Morris trajectories, and no
Morris analysis accepts them. The Sobol rows come from native_sobol_blocks. Fits run later through the existing block runner.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import time

from thesis_AHS.execution.block_campaigns import (
    BLOCK_SIZE, CASE_CAMPAIGNS, CASE_SCHEMA, HELDOUT_ID, TUNING_ID, campaign_for,
)
from thesis_AHS.execution.native_sobol_blocks import (
    DESIGN_SHA256 as SOBOL_DESIGN_SHA256, HALVES, SOBOL, build_entries as build_sobol_entries, load_design as load_sobol_design,
)
from thesis_AHS.execution.response_transactions import digest, publish
from thesis_AHS.native_response_catalog import approved_configurations, check_seal, sealed
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import PROJECT_ROOT, read_json

DESIGN_PATH = PROJECT_ROOT / "configs/native_validation_design_v1.json"
# Hash of the parsed JSON, not of file bytes (line endings differ by platform).
DESIGN_SHA256 = "7793b53562871ac83768144f7017be779c0b687c189e2b9de66e1067f268fef5"
SELECTION_SCHEMA = "native_tuning_selection_v1"
TUNED_CONDITIONS = ("rbf_tps_degree1", "uk_exponential")
DEFAULT_CONDITIONS = ("rbf_tps_degree1", "ok_gaussian", "uk_gaussian")
ROLES = {TUNING_ID: "tuning", HELDOUT_ID: "heldout"}
ANCHOR, TUNING, TUNED, WBGEO_DEFAULT = "anchor", "tuning", "tuned", "wbgeo_default"


def load_design(path=DESIGN_PATH):
    """The frozen design; it is never regenerated or edited here."""
    design = read_json(path)
    if content_hash(design) != DESIGN_SHA256:
        raise ValueError("Frozen tuning/held-out design differs from its canonical hash")
    ids = {role: [c["replicate_id"] for c in design[role + "_cases"]] for role in ROLES.values()}
    if ids != {"tuning": list(range(101, 125)), "heldout": list(range(201, 249))}:
        raise ValueError("Declared case replicate IDs differ")
    if any([s["setting_id"] for s in design["tuning_settings"][c]] != list(range(1, 65)) for c in TUNED_CONDITIONS):
        raise ValueError("Exactly 64 settings per tuned condition required")
    return design


def condition_templates():
    """Condition ID -> existing FINAL_CONFIG experiment (replicate 0), in declared order."""
    from thesis_AHS.candidate_design import proposed_specification
    conditions = proposed_specification()["scientific_specification"]["conditions"]
    templates = {}
    for config in approved_configurations().values():
        if config["replication"]["replicate_id"] == 0:
            condition, = [c["id"] for c in conditions
                          if all(config["interpolation"][k] == c[k] for k in ("method", "conditions", "settings"))]
            templates[condition] = config
    if len(templates) != 7:
        raise ValueError("Seven approved conditions required")
    return templates


def case_configuration(template, case, condition_id):
    """Only the experiment ID and the replicate ID differ from the existing experiment."""
    config = deepcopy(template)
    config["experiment_id"] = f"{case['case_id']}_{condition_id}"
    config["replication"]["replicate_id"] = case["replicate_id"]
    return config


def design_values(config, case, settings=None):
    """Case controls plus reference interpolation coordinates, except listed settings."""
    if config["interpolation"]["method"] == "rbf":
        reference = {"log10_smoothing": 3., "log2_a_z": 0.}
    else:
        reference = {"range_spacing_ratio": config["range_calibration"]["reference_range_ratio"], "nugget_fraction": .05,
                     "log2_anisotropy_scaling_y": 0., "log2_anisotropy_scaling_z": 0.,
                     "anisotropy_angle_x": 0., "anisotropy_angle_y": 0., "anisotropy_angle_z": 0.}
    settings = settings or {}
    if not set(settings) <= set(reference):
        raise ValueError("Unknown tuned interpolation setting")
    return {**case["common_design_values"], **reference, **settings}


def resolve_case_state(config, values, row_kind, *, unit_cache=None):
    """Existing resolver; only a wbgeo_default row replaces the candidate settings."""
    from thesis_AHS.morris_campaign_v2 import resolve_state
    state = resolve_state(config, values, unit_cache=unit_cache)
    if row_kind == WBGEO_DEFAULT:
        import numpy as np
        from thesis_AHS.interpolation_v2 import wbgeo_default_candidate
        obs = state["observations"]
        candidate = wbgeo_default_candidate(config["interpolation"], np.column_stack((obs.xy, obs.z_observed)))
        state["candidate"] = candidate
        # The design coordinates of this row describe the case and its matched
        # reference; the values below are the ones that are fitted.
        state["metadata"]["physical_values"] = dict(candidate["physical_values"])
        state["metadata"]["candidate_kind"] = WBGEO_DEFAULT
    elif row_kind not in (ANCHOR, TUNING, TUNED, SOBOL):
        raise ValueError("Unknown case row kind")
    return state


def case_row(state, run_id, manifest, *, case_id, row_kind, setting_id):
    from thesis_AHS.execution.run_response_case import task_binding
    from thesis_AHS.interpolation_v2 import native_backend_configuration
    from thesis_AHS.response_pairing import reference_binding
    task = task_binding(state, run_id, reference_binding(state, manifest))
    effective = native_backend_configuration(state["candidate"])
    if (row_kind == ANCHOR and effective["backend_parameters"]
            != task["reference_binding"]["effective_reference"]["backend_parameters"]):
        raise ValueError("Anchor differs from the reference settings")
    return {"case_id": case_id, "row_kind": row_kind, "setting_id": setting_id, "task": task,
            "ordered_design_values": [task["design_values"][n] for n in task["design_problem"]["names"]],
            "ordered_physical_values": [[n, v] for n, v in state["metadata"]["physical_values"].items()],
            "effective_candidate": effective}


def check_selection(selection, design, *, runtime_bound):
    """Return condition -> decision from one sealed Tuning_Selection.json."""
    check_seal(selection)
    if (selection.get("schema") != SELECTION_SCHEMA or selection.get("design_sha256") != content_hash(design)
            or tuple(selection.get("conditions", {})) != TUNED_CONDITIONS):
        raise ValueError("Tuning selection for this frozen design required")
    if runtime_bound and (selection.get("tuning_preparation_mode") != "runtime_bound"
                          or selection.get("all_fits_have_native_records") is not True):
        raise PermissionError("A synthetic or validation-only selection cannot prepare a runnable held-out campaign")
    tuned = {}
    for condition, result in selection["conditions"].items():
        entry = {k: result[k] for k in ("decision", "setting_id", "settings")}
        if entry["decision"] == "tuned":
            listed = {s["setting_id"]: s for s in design["tuning_settings"][condition]}.get(entry["setting_id"])
            if listed is None or listed != {"setting_id": entry["setting_id"], **entry["settings"]}:
                raise ValueError("Selected setting is not in the frozen design: " + condition)
        elif entry != {"decision": "keep_reference", "setting_id": None, "settings": None}:
            raise ValueError("Unknown selection decision: " + condition)
        tuned[condition] = entry
    return tuned


def declared_rows(campaign_id, design, tuned=None):
    """(case, condition, [(kind, setting ID, settings), ...]) in case order; the anchor comes first."""
    conditions = TUNED_CONDITIONS if campaign_id == TUNING_ID else tuple(condition_templates())
    for case in design[ROLES[campaign_id] + "_cases"]:
        for condition in conditions:
            rows = [(ANCHOR, None, None)]
            if campaign_id == TUNING_ID:
                rows += [(TUNING, s["setting_id"], {k: v for k, v in s.items() if k != "setting_id"})
                         for s in design["tuning_settings"][condition]]
            else:
                entry = tuned.get(condition)
                if entry and entry["decision"] == "tuned":
                    rows.append((TUNED, entry["setting_id"], entry["settings"]))
                if condition in DEFAULT_CONDITIONS:
                    rows.append((WBGEO_DEFAULT, None, None))
            yield case, condition, rows


def build_entries(campaign_id, design, manifest, tuned=None):
    """Resolve every declared row once; no fit."""
    templates = condition_templates(); entries = []; references = {}; cache = {}; observations = {}
    for case, condition, rows in declared_rows(campaign_id, design, tuned):
        config = case_configuration(templates[condition], case, condition); resolved = []
        for run_id, (kind, setting_id, settings) in enumerate(rows, 1):
            state = resolve_case_state(config, design_values(config, case, settings), kind, unit_cache=cache)
            resolved.append(case_row(state, run_id, manifest, case_id=case["case_id"], row_kind=kind, setting_id=setting_id))
        anchor = resolved[0]["task"]; key = anchor["reference_key"]
        if key in references or any(r["task"]["reference_key"] != key
                                    or r["task"]["reference_binding"] != anchor["reference_binding"] for r in resolved):
            raise ValueError("Every case/condition needs its own single reference: " + config["experiment_id"])
        identity = [config["experiment_id"], 1]
        references[key] = {"reference_key": key, "binding": anchor["reference_binding"], "representative": identity,
                           "dependents": [[config["experiment_id"], r["task"]["run_id"]] for r in resolved]}
        observations.setdefault(case["case_id"], set()).add(anchor["reference_binding"]["data"]["observations_sha256"])
        entries.append({"entry": {"experiment_id": config["experiment_id"], "case_id": case["case_id"], "role": case["role"],
            "condition_id": condition, "method": config["interpolation"]["method"],
            "variogram": config["interpolation"]["conditions"].get("variogram_model"),
            "replicate_id": case["replicate_id"], "configuration": config, "rows": resolved}})
    if any(len(v) != 1 for v in observations.values()):
        raise ValueError("Conditions of one case must share identical observations")
    return entries, references


def declared_tasks(entries, references):
    """References first, then all candidates in case order; anchors never appear."""
    from thesis_AHS.execution.native_morris_blocks import candidate_item, reference_item
    items = [(reference_item(r), r["representative"]) for r in references.values()]
    items += [(candidate_item(r), [r["task"]["experiment_id"], r["task"]["run_id"]])
              for e in entries for r in e["entry"]["rows"] if r["row_kind"] != ANCHOR]
    tasks = [{"slot": i, "item": item, "identity": identity} for i, (item, identity) in enumerate(items, 1)]
    if len({content_hash(t["item"]) for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task or fit slot")
    return tasks


def prepare_case_plan(campaign_id, manifest_path, runtime_path, dependency_lock, cache_binding_path, output, *,
                      source_root, python_path, selection_path=None, validation_only=False):
    from thesis_AHS.candidate_design import proposed_specification
    from thesis_AHS.execution.native_campaign_worker import peak_rss_bytes
    from thesis_AHS.execution.native_morris_blocks import bind_runtime, publish_blocks, validate_plan
    started = time.perf_counter()
    if campaign_id not in CASE_CAMPAIGNS or (selection_path is not None) != (campaign_id == HELDOUT_ID):
        raise ValueError("Known campaign required; exactly the held-out campaign needs a tuning selection")
    sobol = campaign_id in HALVES; design = load_sobol_design() if sobol else load_design()
    design_sha256 = SOBOL_DESIGN_SHA256 if sobol else DESIGN_SHA256; spec = proposed_specification(); tuned = selection_binding = None
    if selection_path is not None:
        selection_sha256 = digest(selection_path); selection = read_json(selection_path)
        tuned = check_selection(selection, design, runtime_bound=not validation_only)
        selection_binding = {"path": str(Path(selection_path).resolve()), "file_sha256": selection_sha256,
                             "identity_sha256": selection["identity_sha256"]}
    manifest, binding, paths, mode, output = bind_runtime(manifest_path, runtime_path, dependency_lock, cache_binding_path,
        output, source_root=source_root, python_path=python_path, validation_only=validation_only, specification=spec)
    entries, references = (build_sobol_entries(campaign_id, design, manifest) if sobol
                           else build_entries(campaign_id, design, manifest, tuned))
    tasks = declared_tasks(entries, references)
    counts = {"experiments": len(entries), "candidate": len(tasks) - len(references), "reference": len(references)}
    campaign = campaign_for({"schema": CASE_SCHEMA, "campaign_id": campaign_id, "counts": counts})
    run_manifest = sealed({"schema": campaign.run_schema, "campaign_id": campaign_id,
        "source_manifest_sha256": binding["source_manifest_sha256"], "specification_sha256": content_hash(spec),
        "design_sha256": design_sha256, "tuned_settings": tuned, "experiments": entries, "references": list(references.values())})
    output.mkdir(parents=True, exist_ok=False); (output / "logs").mkdir()
    publish(paths["specification"], spec); publish(paths["run_manifest"], run_manifest)
    phase_blocks = publish_blocks(output, tasks, entries, references, run_manifest, binding, BLOCK_SIZE, campaign.block_schema)
    plan = sealed({"schema": CASE_SCHEMA, "campaign_id": campaign_id, "scheduler_user": "fxa08040",
        "preparation_mode": mode, "binding": binding, "paths": paths, "catalog_sha256": run_manifest["identity_sha256"],
        "run_manifest_sha256": digest(paths["run_manifest"]), "specification_sha256": content_hash(spec),
        "design_sha256": design_sha256, "tuned_settings": tuned, "tuning_selection": selection_binding,
        "reference_keys_sha256": content_hash(list(references)), "counts": counts, "phase_blocks": phase_blocks,
        "resources": {"account": "default", "partition": "c23ms", "cpus_per_task": 1, "memory_mib": 8192, "walltime_seconds": 3600},
        "limits": {"max_tasks_per_block": BLOCK_SIZE, "max_running_jobs": 8, "max_fits": campaign.fits, "max_jobs": campaign.jobs},
        "retention": "all_full_fields_and_compact_diagnostics", "retry_policy": "none",
        "reference_policy": "all_declared_references_terminal_first", "execution_authorized": False})
    validate_plan(plan); publish(output / "Plan.json", plan)
    report = {"plan": str(output / "Plan.json"), "plan_file_sha256": digest(output / "Plan.json"),
        "identity_sha256": plan["identity_sha256"], "campaign_id": campaign_id, "counts": counts,
        "array_tasks": {k: len(v) for k, v in phase_blocks.items()}, "wall_seconds": time.perf_counter() - started,
        "peak_process_rss_bytes": peak_rss_bytes(), "fits_performed": 0, "preparation_mode": mode}
    publish(output / "Preparation_Measurements.json", report)
    return report


def validate_case_plan(plan):
    """Case-specific part of native_morris_blocks.validate_plan."""
    campaign = campaign_for(plan); heldout = plan["campaign_id"] == HELDOUT_ID
    if plan.get("design_sha256") != (SOBOL_DESIGN_SHA256 if plan["campaign_id"] in HALVES else DESIGN_SHA256):
        raise ValueError("Plan is not bound to the frozen design")
    tuned, selection = plan.get("tuned_settings"), plan.get("tuning_selection")
    if not heldout:
        if tuned is not None or selection is not None:
            raise ValueError("Only the held-out campaign can depend on a selection")
        return plan
    if (not isinstance(selection, dict) or set(selection) != {"path", "file_sha256", "identity_sha256"}
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(selection[k])) for k in ("file_sha256", "identity_sha256"))):
        raise ValueError("The held-out campaign must bind its tuning selection")
    if (not isinstance(tuned, dict) or set(tuned) != set(TUNED_CONDITIONS)
            or any(e["decision"] not in ("tuned", "keep_reference") for e in tuned.values())
            or campaign.candidate != 48 * (len(DEFAULT_CONDITIONS) + sum(e["decision"] == "tuned" for e in tuned.values()))):
        raise ValueError("Held-out candidate count differs from the bound selection")
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", choices=tuple(CASE_CAMPAIGNS))
    for name in ("manifest", "runtime", "dependency-lock", "cache-binding", "output", "source-root"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--python", default=sys.executable); p.add_argument("--selection")
    a = p.parse_args(argv)
    print(json.dumps(prepare_case_plan(a.campaign, a.manifest, a.runtime, a.dependency_lock, a.cache_binding, a.output,
        source_root=a.source_root, python_path=a.python, selection_path=a.selection), indent=2))


if __name__ == "__main__":
    main()
