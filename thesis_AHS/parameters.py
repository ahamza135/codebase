"""Parameter meanings and mappings, independent of SALib and WBGeo execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class ParameterDefinition:
    name: str
    target: tuple[str, ...]
    description: str
    transform: str = "identity"
    parameter_type: str = "continuous"
    interpolation_methods: tuple[str, ...] = ()
    minimum: float | None = None
    minimum_inclusive: bool = True

    def validate_value(self, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{self.name} must be a finite number.")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{self.name} must be a finite number.")
        if self.minimum is not None:
            invalid = value < self.minimum if self.minimum_inclusive else value <= self.minimum
            if invalid:
                relation = ">=" if self.minimum_inclusive else ">"
                raise ValueError(f"{self.name} must be {relation} {self.minimum}.")
        self.to_physical(value)
        return value

    def to_physical(self, value: float) -> float:
        if self.transform == "identity":
            return value
        if self.transform != "power10":
            raise ValueError(f"Unknown transform for {self.name}: {self.transform}")
        try:
            physical_value = 10.0 ** value
        except OverflowError as error:
            raise ValueError(f"{self.name} overflows its power10 transform.") from error
        if not math.isfinite(physical_value) or physical_value <= 0:
            raise ValueError(f"{self.name} must transform to a finite positive value.")
        return physical_value


PARAMETERS = {
    "log10_smoothing": ParameterDefinition(
        name="log10_smoothing",
        target=("interpolation", "settings", "smoothing"),
        description="Base-10 logarithm of RBF smoothing; smoothing = 10 ** value.",
        transform="power10",
        interpolation_methods=("rbf",),
    ),
    "delta": ParameterDefinition(
        name="delta",
        target=("sampling", "delta"),
        description="Regular XY grid spacing; also controls observation count.",
        minimum=0.0,
        minimum_inclusive=False,
    ),
    "sampling_sigma": ParameterDefinition(
        name="sampling_sigma",
        target=("sampling", "sampling_sigma"),
        description="XY displacement standard deviation divided by delta; no Z noise.",
        minimum=0.0,
    ),
}


def validate_parameters(
    selections: Sequence[Mapping],
    *,
    interpolation_method: str = "rbf",
    registry: Mapping[str, ParameterDefinition] = PARAMETERS,
    require_active: bool = True,
) -> list[dict]:
    """Validate selections; scientific cases may explicitly allow all-fixed inputs."""
    if not isinstance(selections, (list, tuple)) or not selections:
        raise ValueError("parameters must be a nonempty ordered list.")
    validated = []
    names = set()
    targets = set()
    for selection in selections:
        if not isinstance(selection, Mapping):
            raise ValueError("Each parameter selection must be an object.")
        name = selection.get("name")
        if not isinstance(name, str) or name not in registry:
            raise ValueError(f"Unknown parameter: {name!r}")
        if name in names:
            raise ValueError(f"Duplicate parameter: {name}")
        names.add(name)
        definition = registry[name]
        if definition.target in targets:
            raise ValueError(f"Multiple parameters target {definition.target}.")
        targets.add(definition.target)
        if definition.interpolation_methods and interpolation_method not in definition.interpolation_methods:
            raise ValueError(f"{name} is not applicable to {interpolation_method}.")
        if type(selection.get("active")) is not bool:
            raise ValueError(f"{name}.active must be a boolean.")
        active = selection["active"]
        allowed = {"name", "active", "bounds" if active else "value"}
        if set(selection) != allowed:
            raise ValueError(f"{name} requires exactly {sorted(allowed)}.")
        if definition.parameter_type != "continuous":
            raise ValueError(f"{name}: only continuous parameters are supported in this phase.")
        if active:
            bounds = selection["bounds"]
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError(f"{name}.bounds must contain two numbers.")
            low, high = (definition.validate_value(value) for value in bounds)
            if low >= high:
                raise ValueError(f"{name}.bounds must be strictly increasing.")
            validated.append({"name": name, "active": True, "bounds": [low, high]})
        else:
            value = definition.validate_value(selection["value"])
            validated.append({"name": name, "active": False, "value": value})
    if require_active and not any(selection["active"] for selection in validated):
        raise ValueError("At least one continuous sensitivity parameter must be active.")
    return validated


def build_salib_problem(selections, *, interpolation_method="rbf", registry=PARAMETERS) -> dict:
    """Derive factor count, names and bounds without reordering the selections."""
    validated = validate_parameters(
        selections, interpolation_method=interpolation_method, registry=registry
    )
    active = [selection for selection in validated if selection["active"]]
    return {
        "num_vars": len(active),
        "names": [selection["name"] for selection in active],
        "bounds": [selection["bounds"] for selection in active],
    }


def resolve_parameters(selections, values, *, interpolation_method="rbf", registry=PARAMETERS) -> dict:
    """Route active and fixed values to physical settings without running a model."""
    validated = validate_parameters(
        selections, interpolation_method=interpolation_method, registry=registry, require_active=False
    )
    expected = {selection["name"] for selection in validated if selection["active"]}
    if not isinstance(values, Mapping) or set(values) != expected:
        raise ValueError(f"Active values must contain exactly {sorted(expected)}.")
    resolved = {}
    for selection in validated:
        name = selection["name"]
        definition = registry[name]
        value = definition.validate_value(values[name] if selection["active"] else selection["value"])
        if selection["active"] and not selection["bounds"][0] <= value <= selection["bounds"][1]:
            raise ValueError(f"{name} is outside its configured bounds.")
        destination = resolved
        for key in definition.target[:-1]:
            destination = destination.setdefault(key, {})
        destination[definition.target[-1]] = definition.to_physical(value)
    return resolved
