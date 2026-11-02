"""Typed schema-v2 registry; the legacy parameters.py contract is unchanged.

This module uses only the standard library. Condition and replication metadata
are deliberately ineligible for scalar sensitivity designs.
"""

from dataclasses import dataclass
from types import MappingProxyType

from thesis_AHS.parameter_transforms import finite_number, integer_quantile


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: str
    role: str
    units: str
    minimum: float | None = None
    maximum: float | None = None
    positive: bool = False
    maximum_inclusive: bool = True

    def validate(self, value):
        if self.kind == "condition":
            if not isinstance(value, str) or not value:
                raise ValueError(f"{self.name} must be a nonempty condition string.")
            return value
        if self.kind == "integer" and type(value) is not int:
            raise ValueError(f"{self.name} must be an integer, not a rounded float.")
        finite_number(value, self.name)
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"{self.name} is below {self.minimum}.")
        if self.maximum is not None and (value > self.maximum if self.maximum_inclusive else value >= self.maximum):
            raise ValueError(f"{self.name} is above {self.maximum}.")
        if self.positive and value <= 0:
            raise ValueError(f"{self.name} must be positive.")
        return value


REGISTRY = MappingProxyType({p.name: p for p in (
    Parameter("n_locations", "integer", "sampling", "locations", minimum=3),
    Parameter("arrangement_beta", "continuous", "sampling", "dimensionless"),
    Parameter("coverage", "continuous", "sampling", "domain area fraction", maximum=1, positive=True),
    Parameter("completeness", "continuous", "sampling", "location fraction", minimum=0, maximum=1),
    Parameter("noise_z_std", "continuous", "sampling", "model Z units", minimum=0),
    Parameter("wavelength", "continuous", "geometry", "horizontal model units", positive=True),
    Parameter("fold_steepness", "continuous", "geometry", "Z / horizontal model unit", minimum=0),
    Parameter("fold_axis_azimuth", "continuous", "geometry", "degrees clockwise from +Y", minimum=0, maximum=180, maximum_inclusive=False),
    Parameter("tilt_x", "continuous", "geometry", "Z / X model unit"),
    Parameter("tilt_y", "continuous", "geometry", "Z / Y model unit"),
    Parameter("stack_thickness", "continuous", "geometry", "vertical model units", positive=True),
    Parameter("scenario", "condition", "fixed", "category"),
    Parameter("generator", "condition", "fixed", "algorithm version"),
    Parameter("candidate_count", "integer", "fixed", "candidates per site", minimum=2),
    Parameter("master_seed", "integer", "replication", "seed", minimum=0),
    Parameter("replicate_id", "integer", "replication", "replicate", minimum=0),
)})
SAMPLING_PARAMETERS = tuple(name for name, p in REGISTRY.items() if p.role == "sampling")
GEOMETRY_PARAMETERS = tuple(name for name, p in REGISTRY.items() if p.role == "geometry")


def validate_factor(factor):
    if not isinstance(factor, dict) or set(factor) != {"name", "bounds"}:
        raise ValueError("Each scalar factor requires exactly name and bounds.")
    name = factor["name"]
    if not isinstance(name, str) or name not in REGISTRY or REGISTRY[name].role not in {"sampling", "geometry"}:
        raise ValueError(f"{name!r} is not an eligible scalar sampling/geometry factor.")
    bounds = factor["bounds"]
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"{name} bounds must contain two values.")
    for value in bounds:
        REGISTRY[name].validate(value)
    if bounds[0] >= bounds[1]:
        raise ValueError(f"{name} bounds must be strictly increasing.")


def scalar_problem(factors):
    """Ordered future SA problem; integer factors use latent U[0,1].

    No sampler is called, and no SALib groups are inferred from metadata.
    """
    for factor in factors:
        validate_factor(factor)
    names = [f["name"] for f in factors]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate scalar factors.")
    return {
        "num_vars": len(names), "names": names,
        "bounds": [[0.0, 1.0] if REGISTRY[f["name"]].kind == "integer"
                   else list(f["bounds"]) for f in factors],
    }


def resolve_scalar(factor, value):
    validate_factor(factor)
    definition = REGISTRY[factor["name"]]
    lo, hi = factor["bounds"]
    if definition.kind == "integer":
        return integer_quantile(value, lo, hi)
    definition.validate(value)
    if not lo <= value <= hi:
        raise ValueError(f"{definition.name} is outside its configured bounds.")
    return float(value)
