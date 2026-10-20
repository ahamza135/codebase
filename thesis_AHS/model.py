"""One scientific geological model evaluation, without execution orchestration.

``evaluate_case`` accepts a CaseConfig or a configuration mapping containing the
scientific fields used by CaseConfig.from_configuration. Other configuration
sections are ignored. Active values are provided in design-space coordinates;
fixed values come from the parameter selections. The function performs no file
I/O and returns optional numerical artifacts for a separate plotting layer.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
import pandas as pd

from thesis_AHS.evaluation import CaseMetrics, evaluate_reconstruction
from thesis_AHS.interpolation import run_interpolation
from thesis_AHS.parameters import PARAMETERS, resolve_parameters, validate_parameters
from thesis_AHS.sampling import (
    sample_two_layer_surface_points_perturbed_grid, create_simple_orientations_df,
)
from thesis_AHS.scenarios import resolve_scenario


@dataclass(frozen=True)
class CaseConfig:
    scenario: str
    interpolation_method: str
    interpolation_settings: Mapping
    parameters: tuple[Mapping, ...]
    sampling_seed: int
    grid_extent: tuple[float, ...]
    grid_resolution: tuple[int, ...]
    interface_tolerance: float
    sampling_strategy: str = "perturbed_regular_grid"

    @classmethod
    def from_configuration(cls, configuration: Mapping) -> CaseConfig:
        """Select scientific inputs only, without depending on experiment settings."""
        try:
            return cls(
                scenario=configuration["scenario"],
                interpolation_method=configuration["interpolation"]["method"],
                interpolation_settings=deepcopy(configuration["interpolation"]["settings"]),
                parameters=tuple(deepcopy(configuration["parameters"])),
                sampling_seed=configuration["sampling"]["seed"],
                sampling_strategy=configuration["sampling"]["strategy"],
                grid_extent=tuple(configuration["grid"]["extent"]),
                grid_resolution=tuple(configuration["grid"]["resolution"]),
                interface_tolerance=configuration["evaluation"]["interface_tolerance"],
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"Missing or invalid scientific case configuration: {error}") from error

    def validate(self):
        resolve_scenario(self.scenario)
        if self.interpolation_method != "rbf":
            raise ValueError(f"Unsupported interpolation method: {self.interpolation_method!r}")
        if self.sampling_strategy != "perturbed_regular_grid":
            raise ValueError(f"Unsupported sampling strategy: {self.sampling_strategy!r}")
        if type(self.sampling_seed) is not int or self.sampling_seed < 0:
            raise ValueError("sampling_seed must be a nonnegative integer.")
        selections = validate_parameters(
            self.parameters, interpolation_method=self.interpolation_method, require_active=False,
        )
        if {item["name"] for item in selections} != set(PARAMETERS):
            raise ValueError("Declare all three scientific parameters as active or fixed.")
        if not isinstance(self.interpolation_settings, Mapping) or set(self.interpolation_settings) != {"kernel", "epsilon", "neighbors"}:
            raise ValueError("interpolation_settings must contain kernel, epsilon and neighbors.")
        if len(self.grid_extent) != 6 or any(
            isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            for value in self.grid_extent
        ):
            raise ValueError("grid_extent must contain six finite coordinates.")
        if any(self.grid_extent[index] >= self.grid_extent[index + 1] for index in (0, 2, 4)):
            raise ValueError("Grid minima must be less than their maxima.")
        if len(self.grid_resolution) != 3 or any(type(value) is not int or value <= 0 for value in self.grid_resolution):
            raise ValueError("grid_resolution must contain three positive integers.")
        if isinstance(self.interface_tolerance, bool) or not isinstance(self.interface_tolerance, Real) or not math.isfinite(self.interface_tolerance) or self.interface_tolerance < 0:
            raise ValueError("interface_tolerance must be a finite nonnegative number.")


@dataclass(frozen=True)
class CaseArtifacts:
    surfaces: Mapping[str, np.ndarray]
    surface_points: pd.DataFrame
    orientations: pd.DataFrame


@dataclass(frozen=True)
class CaseResult:
    scenario: str
    interpolation_method: str
    kernel: str
    design_parameters: Mapping[str, float]
    physical_parameters: Mapping[str, float]
    interpolation_settings: Mapping
    sampling_seed: int
    n_xy_points: int
    grid_extent: tuple[float, ...]
    grid_resolution: tuple[int, ...]
    interface_tolerance: float
    metrics: CaseMetrics
    artifacts: CaseArtifacts | None = None


def evaluate_case(case_config, parameter_values, include_artifacts=False) -> CaseResult:
    """Evaluate one case; the caller owns scheduling, persistence and visualization."""
    if not isinstance(case_config, CaseConfig):
        case_config = CaseConfig.from_configuration(case_config)
    case_config.validate()
    if type(include_artifacts) is not bool:
        raise ValueError("include_artifacts must be a boolean.")
    scenario = resolve_scenario(case_config.scenario)
    resolved = resolve_parameters(
        case_config.parameters, parameter_values,
        interpolation_method=case_config.interpolation_method,
    )
    design_parameters = {
        selection["name"]: float(parameter_values[selection["name"]] if selection["active"] else selection["value"])
        for selection in case_config.parameters
    }
    sampling = resolved["sampling"]
    settings = {**case_config.interpolation_settings, **resolved["interpolation"]["settings"]}
    surface_points = sample_two_layer_surface_points_perturbed_grid(
        delta=sampling["delta"], sampling_sigma=sampling["sampling_sigma"],
        x_min=case_config.grid_extent[0], x_max=case_config.grid_extent[1],
        y_min=case_config.grid_extent[2], y_max=case_config.grid_extent[3],
        interface_func=scenario.interfaces, seed=case_config.sampling_seed,
        lower_name="rock1", upper_name="rock2",
    )
    orientations = create_simple_orientations_df(
        lower_z=scenario.z0, upper_z=scenario.z0 + scenario.thickness,
        lower_name="rock1", upper_name="rock2",
    )
    reconstruction = run_interpolation(
        case_config.interpolation_method, settings, surface_points, orientations,
        grid_extent=case_config.grid_extent, grid_resolution=case_config.grid_resolution,
    )
    metrics, surfaces = evaluate_reconstruction(
        reconstruction, scenario.interfaces, case_config.interface_tolerance,
    )
    return CaseResult(
        scenario=scenario.name, interpolation_method=case_config.interpolation_method,
        kernel=settings["kernel"], design_parameters=design_parameters,
        physical_parameters={"smoothing": settings["smoothing"], **sampling},
        interpolation_settings=settings, sampling_seed=case_config.sampling_seed,
        n_xy_points=int(len(surface_points) / 2),
        grid_extent=case_config.grid_extent, grid_resolution=case_config.grid_resolution,
        interface_tolerance=case_config.interface_tolerance, metrics=metrics,
        artifacts=CaseArtifacts(surfaces, surface_points, orientations) if include_artifacts else None,
    )
