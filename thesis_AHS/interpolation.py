"""Interpolation adapters using the existing WBGeo implicit modelling path."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Reconstruction:
    """Numerical output contract shared by interpolation and evaluation."""

    grid: Any
    scalar_field: np.ndarray
    scalar_values: Mapping[str, float]
    element_ids: Mapping[str, int]
    lithology: np.ndarray


def _get_group(frame):
    for group in frame.structural_groups:
        if group.name == "Strat_Series1":
            return group
    raise ValueError("Group not found: Strat_Series1")


def run_interpolation(
    interpolation_method, settings, surface_points, orientations, *,
    grid_extent, grid_resolution,
) -> Reconstruction:
    """Dispatch by interpolation method, keeping the RBF kernel in settings."""
    if interpolation_method != "rbf":
        raise ValueError(f"Unsupported interpolation method: {interpolation_method!r}")
    return _run_rbf(
        settings, surface_points, orientations,
        grid_extent=grid_extent, grid_resolution=grid_resolution,
    )


def _run_rbf(settings, surface_points, orientations, *, grid_extent, grid_resolution):
    # Keep WBGeo imports within the adapter; configuration and scenario handling
    # do not need its optional interpolation backends.
    from core.object_components import InputData_StructuralElements
    from core.structural_modeling_components import general
    from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid

    grid = RegularGrid(extent=grid_extent, resolution=grid_resolution)
    data_elements = InputData_StructuralElements(
        name="single_case",
        mapping_object={"Strat_Series1": ("rock2", "rock1")},
        surface_points=surface_points,
        orientations=orientations,
    )
    frame = general.build_structural_frame(input_data_elements=data_elements, grid=grid)
    group = _get_group(frame)
    group.set_interpolation_method("Radial Basis Function")
    group.configure_interpolation_params(
        kernel=settings["kernel"], smoothing=settings["smoothing"],
        epsilon=settings["epsilon"], neighbors=settings["neighbors"],
    )
    result = general.compute_structural_model(frame, extract_meshes=False, verbose=False)
    frame = result.structural_frame
    group = _get_group(frame)
    if hasattr(frame, "get_LithBlock"):
        lithology = frame.get_LithBlock()
    else:
        lithology = getattr(frame, "lith_block", None)
    if lithology is None:
        raise ValueError("WBGeo did not return a lithology block.")
    return Reconstruction(
        grid=grid,
        scalar_field=group.get_scalar_field(),
        scalar_values={element.name: element.get_scalar_value() for element in group.structural_elements},
        element_ids={element.name: element.id for element in group.structural_elements},
        lithology=np.asarray(lithology),
    )
