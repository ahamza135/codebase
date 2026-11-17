"""Schema-v2 sampling foundation, independent of the schema-v1 scientific worker.

Phase A definitions retain purpose='sampling_validation'. Phase B adds an
opt-in geometry_validation purpose. Neither is a production model experiment.
"""

from collections.abc import Mapping
from copy import deepcopy
import math

from thesis_AHS.parameter_registry import (
    GEOMETRY_PARAMETERS, REGISTRY, SAMPLING_PARAMETERS, resolve_scalar, scalar_problem,
)
from thesis_AHS.parameter_transforms import complete_location_count, finite_number


GENERATOR = "fixed_count_sequential_v1"


def exact_keys(value, keys, label):
    if not isinstance(value, Mapping) or set(value) != set(keys):
        raise ValueError(f"{label} requires exactly {sorted(keys)}.")


def validate_configuration_v2(configuration):
    if isinstance(configuration, Mapping) and configuration.get("purpose") == "expanded_morris_design":
        from thesis_AHS.morris_campaign import validate_experiment
        return validate_experiment(configuration)
    interpolation_mode = isinstance(configuration, Mapping) and configuration.get("purpose") == "interpolation_validation"
    geometry_mode = isinstance(configuration, Mapping) and configuration.get("purpose") in ("geometry_validation", "interpolation_validation")
    required = {
        "schema_version", "purpose", "experiment_id", "conditions", "sampling",
        "replication", "factors", "fixed",
    }
    if geometry_mode:
        required.add("geometry")
    if interpolation_mode:
        required.add("interpolation")
    exact_keys(configuration, required, "schema-v2 configuration")
    config = deepcopy(dict(configuration))
    if type(config["schema_version"]) is not int or config["schema_version"] != 2:
        raise ValueError("schema_version must be integer 2.")
    if not isinstance(config["purpose"], str) or config["purpose"] not in {"sampling_validation", "geometry_validation", "interpolation_validation"}:
        raise ValueError("Only sampling_validation, geometry_validation and interpolation_validation purposes are supported.")
    if not isinstance(config["experiment_id"], str) or not config["experiment_id"].strip():
        raise ValueError("experiment_id must be nonempty.")
    if geometry_mode:
        exact_keys(config["conditions"], set(), "conditions (geometry family is specified separately)")
    else:
        exact_keys(config["conditions"], {"scenario"}, "conditions")
        REGISTRY["scenario"].validate(config["conditions"]["scenario"])
        if config["conditions"]["scenario"] not in {"flat", "gentle_fold", "tight_fold"}:
            raise ValueError("Only existing analytical scenarios are supported in Phase A.")
    settings = config["sampling"]
    exact_keys(settings, {"generator", "domain", "candidate_count"}, "sampling")
    REGISTRY["generator"].validate(settings["generator"])
    if settings["generator"] != GENERATOR:
        raise ValueError("Unsupported sampling generator.")
    REGISTRY["candidate_count"].validate(settings["candidate_count"])
    domain = settings["domain"]
    if not isinstance(domain, (list, tuple)) or len(domain) != 4:
        raise ValueError("domain must be [xmin, xmax, ymin, ymax].")
    for value in domain:
        finite_number(value, "domain bound")
    for start, stop in (domain[:2], domain[2:]):
        if not start < stop or not math.isfinite(stop - start):
            raise ValueError("Domain widths must be positive and finite.")
    exact_keys(config["replication"], {"master_seed", "replicate_id"}, "replication")
    for name, value in config["replication"].items():
        REGISTRY[name].validate(value)
    if not isinstance(config["factors"], list):
        raise ValueError("factors must be an ordered list.")
    problem = scalar_problem(config["factors"])
    fixed = config["fixed"]
    if not isinstance(fixed, Mapping):
        raise ValueError("fixed must be an object.")
    names = set(problem["names"])
    expected_parameters = set(SAMPLING_PARAMETERS) | (set(GEOMETRY_PARAMETERS) if geometry_mode else set())
    if interpolation_mode:
        from thesis_AHS.interpolation_v2 import validate_factor_space
        expected_parameters |= set(validate_factor_space(config["interpolation"], config["factors"], fixed))
    if names & set(fixed) or names | set(fixed) != expected_parameters:
        raise ValueError("Each sampling/geometry input must occur exactly once, as a factor or fixed value.")
    for name, value in fixed.items():
        REGISTRY[name].validate(value)
    minima = dict(fixed)
    minima.update({f["name"]: f["bounds"][0] for f in config["factors"]})
    if complete_location_count(minima["n_locations"], minima["completeness"]) < 3:
        raise ValueError("At least three complete boreholes must constrain the lower interface throughout the factor space.")
    if geometry_mode:
        from thesis_AHS.geometry import validate_geometry_factor_space
        validate_geometry_factor_space(config["geometry"], config["factors"], config["fixed"])
        if list(config["geometry"]["domain"][:4]) != list(domain):
            raise ValueError("Geometry and sampling XY domains must match exactly.")
    return config


def resolve_sampling_configuration(configuration, design_values=None):
    """Retain design coordinates separately from physical integer/real values."""
    if isinstance(configuration, Mapping) and configuration.get("purpose") == "expanded_morris_design":
        from thesis_AHS.morris_campaign import resolved_case, validate_experiment
        config = validate_experiment(configuration)
        case, transformed = resolved_case(config, design_values)
        resolved = resolve_sampling_configuration(case)
        resolved["design_values"] = transformed["design_values"]
        resolved["input_values"] = transformed["input_values"]
        return resolved
    config = validate_configuration_v2(configuration)
    if design_values is not None and not isinstance(design_values, Mapping):
        raise ValueError("Design values must be an object keyed by scalar factor name.")
    values = {} if design_values is None else dict(design_values)
    if set(values) != {f["name"] for f in config["factors"]}:
        raise ValueError("Design values must match the ordered active scalar factors exactly.")
    physical = dict(config["fixed"])
    for factor in config["factors"]:
        physical[factor["name"]] = resolve_scalar(factor, values[factor["name"]])
    resolved = {
        "design_values": values, "physical_values": physical,
        "sampling": config["sampling"], "replication": config["replication"],
        "conditions": config["conditions"],
    }
    if "geometry" in config:
        from thesis_AHS.geometry import resolve_geometry_definition
        geometry = resolve_geometry_definition(config["geometry"], physical)
        resolved["geometry"] = {
            **config["geometry"], "input_values": geometry.input_values,
            "physical_values": geometry.physical_values,
            "units": {
                **{name: REGISTRY[name].units for name in GEOMETRY_PARAMETERS},
                "amplitude": "model Z units", "global_max_fold_slope": "Z / horizontal model unit",
                "axis_inclination_degrees": "degrees upward", "base_elevation": "model Z units",
                "origin": "horizontal model units",
            },
            "domain_validation": geometry.domain_diagnostics(),
        }
    if "interpolation" in config:
        from thesis_AHS.interpolation_v2 import resolve_definition
        resolved["interpolation"] = resolve_definition(config["interpolation"], physical)
    return resolved
