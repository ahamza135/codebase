"""Expanded-screening design coordinates, mapped to unchanged Phase A/B/C inputs.

The original schema-v2 registry and its continuous integer-quantile contract are
unchanged. Morris location counts instead have six declared ordinal states.
"""

from dataclasses import dataclass
import math
from types import MappingProxyType

from thesis_AHS.parameter_registry import Parameter, REGISTRY
from thesis_AHS.parameter_transforms import finite_number


COMMON = ("n_locations", "arrangement_beta", "coverage", "completeness", "noise_z_std",
          "wavelength", "fold_steepness", "fold_axis_azimuth", "tilt_x", "tilt_y", "stack_thickness")
RBF = ("log10_smoothing", "log2_a_z")
KRIGING = ("range", "nugget_fraction", "log2_anisotropy_scaling_y", "log2_anisotropy_scaling_z",
           "anisotropy_angle_x", "anisotropy_angle_y", "anisotropy_angle_z")
LOCATION_MAPPING = {"design_levels":[0., .2, .4, .6, .8, 1.], "physical_levels":[12,19,27,34,42,49],
                    "policy":"explicit_six_level_ordinal_lookup_v1", "lattice_atol":2e-12}


@dataclass(frozen=True)
class DesignParameter:
    definition: Parameter
    target: str
    transformation: str = "identity"


def _alias(name, target, transform, *, minimum=None, maximum=None):
    p = REGISTRY[target]
    return DesignParameter(Parameter(name,"continuous",p.role,"dimensionless" if name == "nugget_fraction" else "log2 of positive coordinate-scale ratio",
                                     minimum=minimum,maximum=maximum,methods=p.methods,transform=transform,
                                     interpretation=p.interpretation),target,transform)


PARAMETERS = MappingProxyType({
    **{name:DesignParameter(REGISTRY[name],name,REGISTRY[name].transform) for name in (*COMMON,"log10_smoothing","range",*KRIGING[4:])},
    "log2_a_z":_alias("log2_a_z","a_z","power2"),
    "log2_anisotropy_scaling_y":_alias("log2_anisotropy_scaling_y","anisotropy_scaling_y","power2"),
    "log2_anisotropy_scaling_z":_alias("log2_anisotropy_scaling_z","anisotropy_scaling_z","power2"),
    "nugget_fraction":_alias("nugget_fraction","nugget","fraction_times_fixed_sill",minimum=0,maximum=1),
})


def names_for_method(method):
    if method not in {"rbf","ordinary_kriging","universal_kriging"}: raise ValueError("Unsupported screening method.")
    return COMMON+(RBF if method == "rbf" else KRIGING)


def problem_for(factors):
    names=[]; bounds=[]
    for f in factors:
        if not isinstance(f,dict) or set(f) != {"name","bounds"} or f["name"] not in PARAMETERS:
            raise ValueError("Unsupported expanded-screening scalar factor.")
        name=f["name"]; p=PARAMETERS[name].definition; interval=f["bounds"]
        if not isinstance(interval,(list,tuple)) or len(interval) != 2: raise ValueError("Factor requires two bounds.")
        for value in interval: p.validate(value)
        if interval[0] >= interval[1]: raise ValueError("Factor bounds must increase.")
        names.append(name); bounds.append([0.,1.] if name == "n_locations" else list(interval))
    if len(set(names)) != len(names): raise ValueError("Duplicate scalar factors.")
    return {"num_vars":len(names),"names":names,"bounds":bounds}


def location_level(value, mapping):
    finite_number(value,"location design coordinate")
    indices=[i for i,u in enumerate(mapping["design_levels"]) if math.isclose(value,u,abs_tol=mapping["lattice_atol"],rel_tol=0)]
    if len(indices) != 1: raise ValueError("n_locations must be a declared Morris lattice coordinate; arbitrary rounding is forbidden.")
    i=indices[0]
    return i,mapping["physical_levels"][i]


def resolve_inputs(config, design_values):
    problem=problem_for(config["factors"])
    if not isinstance(design_values,dict) or set(design_values) != set(problem["names"]):
        raise ValueError("Design values must match the exact scalar factor set.")
    inputs={}; physical=dict(config["fixed"])
    for f,interval in zip(config["factors"],problem["bounds"]):
        name=f["name"]; value=design_values[name]; spec=PARAMETERS[name]
        finite_number(value,name)
        if not interval[0]-2e-12 <= value <= interval[1]+2e-12: raise ValueError(f"{name} outside design bounds.")
        if name == "n_locations": _,value=location_level(value,config["integer_mapping"]["n_locations"])
        else: spec.definition.validate(value)
        inputs[name]=value
        if spec.transformation == "power2": value=2.**value
        elif spec.transformation == "fraction_times_fixed_sill": value=value*config["fixed"]["sill"]
        # log10_smoothing remains the established Phase C input; its physical
        # smoothing is separately recorded by the existing interpolation resolver.
        physical[spec.target]=value
    return inputs,physical


def factor_metadata(name):
    p=PARAMETERS[name]; d=p.definition
    return dict(scientific_category=d.role,factor_type="integer/ordinal" if name == "n_locations" else d.kind,
                transformation=LOCATION_MAPPING["policy"] if name == "n_locations" else p.transformation,
                units=d.units,method_applicability=list(d.methods) or ["shared across methods"],
                scientific_relevance_note=d.interpretation or "Shared sampling/geometry control; review each response separately.")


def factor_table(config):
    problem=problem_for(config["factors"])
    rows=[]
    for order,(f,interval) in enumerate(zip(config["factors"],problem["bounds"]),1):
        name=f["name"]; spec=PARAMETERS[name]
        lo,hi=f["bounds"]
        if spec.transformation == "power2": lo,hi=2.**lo,2.**hi
        elif spec.transformation == "power10": lo,hi=10.**lo,10.**hi
        elif spec.transformation == "fraction_times_fixed_sill": lo,hi=lo*config["fixed"]["sill"],hi*config["fixed"]["sill"]
        rows.append(dict(order=order,factor=name,**factor_metadata(name),design_lower=interval[0],design_upper=interval[1],
                         physical_parameter="smoothing" if name == "log10_smoothing" else spec.target,
                         physical_lower=lo,physical_upper=hi,
                         physical_units=REGISTRY[spec.target].units if name != "log10_smoothing" else "WBGeo/SciPy smoothing",
                         location_levels=LOCATION_MAPPING["physical_levels"] if name == "n_locations" else None))
    return rows
