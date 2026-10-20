"""The established two-interface scenarios, independent of experiment scripts."""

from dataclasses import dataclass
from types import MappingProxyType

from thesis_AHS.ground_truth.ground_truth import sinfold_two_layer_interfaces


@dataclass(frozen=True)
class Scenario:
    name: str
    label: str
    z0: float
    thickness: float
    amplitude: float
    wavelength: float
    complexity: str

    def interfaces(self, x, y):
        # Phase 1 also represents the flat case with amplitude zero.
        return sinfold_two_layer_interfaces(
            x, y, z0=self.z0, thickness=self.thickness,
            amplitude=self.amplitude, wavelength=self.wavelength,
        )


SCENARIOS = MappingProxyType({
    "flat": Scenario(
        name="flat", label="Flat layercake", z0=400.0, thickness=200.0,
        amplitude=0.0, wavelength=1000.0, complexity="flat",
    ),
    "gentle_fold": Scenario(
        name="gentle_fold", label="Gentle fold", z0=400.0, thickness=200.0,
        amplitude=80.0, wavelength=1000.0, complexity="gentle folding",
    ),
    "tight_fold": Scenario(
        name="tight_fold", label="Tight fold", z0=400.0, thickness=200.0,
        amplitude=140.0, wavelength=600.0, complexity="tight folding",
    ),
})


def resolve_scenario(name: str) -> Scenario:
    try:
        return SCENARIOS[name]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Unknown geological scenario: {name!r}") from error
