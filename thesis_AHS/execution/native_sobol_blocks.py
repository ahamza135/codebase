"""No-fit rows of the reduced Sobol study, read from its frozen design.

The design file declares factors, fixed values and the base matrices A and B;
nothing is sampled here. Two campaigns (halves of the base points) use the same
block preparation, runner, barrier and merge as the tuning campaign. Each row
is a candidate; matched references are shared only inside one base point.
"""
from thesis_AHS.execution.block_campaigns import SOBOL_A_ID, SOBOL_B_ID
from thesis_AHS.response_contract import content_hash
from thesis_AHS.storage import PROJECT_ROOT, read_json

DESIGN_PATH = PROJECT_ROOT / "configs/native_sobol_design_v1.json"
# Hash of the parsed JSON, not of file bytes (line endings differ by platform).
DESIGN_SHA256 = "d60e00d3cadf5182f0819533bf090156740fdb39981c3b39f8247c7f1caa8dd7"
HALVES = {SOBOL_A_ID: "a", SOBOL_B_ID: "b"}
SOBOL = "sobol"


def load_design(path=DESIGN_PATH):
    """The frozen design; it is never regenerated or edited here."""
    design = read_json(path)
    if content_hash(design) != DESIGN_SHA256:
        raise ValueError("Frozen Sobol design differs from its canonical hash")
    return design


def problem(design, condition):
    """SALib problem in design units; equally likely levels lie in [0, 1]."""
    entry = design["conditions"][condition]; names = entry["factors"]
    bounds = [d["uniform"] if isinstance(d, dict) else [0., 1.] for d in (entry["distributions"][n] for n in names)]
    return {"num_vars": len(names), "names": list(names), "bounds": [list(map(float, b)) for b in bounds]}


def positions(design, condition):
    return ("A", *(f"AB_{j}" for j in range(1, len(design["conditions"][condition]["factors"]) + 1)), "B")


def declared_points(design, condition, half=None):
    """(base point, position, factor values) in design order; AB_j is A with factor j copied from B."""
    entry = design["conditions"][condition]; labels = positions(design, condition)
    first, last = design["halves"][half] if half else (1, design["base_sample_size"])
    for base in range(first, last + 1):
        a, b = entry["A"][base - 1], entry["B"][base - 1]
        hybrids = [[*a[:j], b[j], *a[j + 1:]] for j in range(len(a))]
        for label, values in zip(labels, (a, *hybrids, b), strict=True):
            yield base, label, dict(zip(entry["factors"], values, strict=True))


def build_entries(campaign_id, design, manifest):
    """Resolve every declared row once; no fit."""
    from thesis_AHS.execution.native_case_blocks import case_configuration, case_row, condition_templates, resolve_case_state
    templates = condition_templates(); entries = []; references = {}; cache = {}; half = HALVES[campaign_id]
    for condition, declared in design["conditions"].items():
        config = case_configuration(templates[condition], {"case_id": "sobol_" + half, "replicate_id": design["replicate_id"]}, condition)
        rows = []; base_of = {}
        for run_id, (base, label, values) in enumerate(declared_points(design, condition, half), 1):
            state = resolve_case_state(config, {**declared["fixed_design_values"], **values}, SOBOL, unit_cache=cache)
            row = case_row(state, run_id, manifest, case_id=f"base_{base:04d}", row_kind=SOBOL, setting_id=label)
            key, binding = row["task"]["reference_key"], row["task"]["reference_binding"]
            identity = [config["experiment_id"], run_id]
            reference = references.setdefault(key, {"reference_key": key, "binding": binding, "representative": identity, "dependents": []})
            if reference["binding"] != binding or base_of.setdefault(key, base) != base:
                raise ValueError("A reference may be shared only inside one base point of one condition")
            reference["dependents"].append(identity); rows.append(row)
        entries.append({"entry": {"experiment_id": config["experiment_id"], "case_id": "sobol_" + half, "role": SOBOL,
            "condition_id": condition, "method": config["interpolation"]["method"],
            "variogram": config["interpolation"]["conditions"].get("variogram_model"),
            "replicate_id": design["replicate_id"], "configuration": config, "rows": rows}})
    return entries, references
