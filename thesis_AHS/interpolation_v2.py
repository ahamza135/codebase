"""Method-aware schema-v2 capability definitions and a thin WBGeo adapter.

Configuration functions use only the standard library. No sensitivity design,
execution loop, storage, or alternative interpolation algorithm lives here.
"""

from collections.abc import Mapping
import math

from thesis_AHS.parameter_registry import REGISTRY


METHODS = {"rbf": "Radial Basis Function", "ordinary_kriging": "Ordinary Kriging",
           "universal_kriging": "Universal Kriging"}
VARIOGRAMS = {"gaussian", "spherical", "exponential"}


def _keys(value, required, label):
    if not isinstance(value, Mapping) or set(value) != set(required):
        raise ValueError(f"{label} requires exactly {sorted(required)}.")


def parameter_names(method):
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"Unsupported schema-v2 interpolation method: {method!r}.")
    return tuple(name for name, p in REGISTRY.items()
                 if p.role == "interpolation" and p.usage == "sa_factor" and method in p.methods)


def validate_definition(definition):
    _keys(definition, {"method", "conditions", "settings"}, "interpolation")
    method = definition["method"]
    names = parameter_names(method)
    conditions, settings = definition["conditions"], definition["settings"]
    if method == "rbf":
        _keys(conditions, {"kernel", "degree"}, "RBF conditions")
        if conditions["kernel"] != "thin_plate_spline":
            raise ValueError("Phase C schema-v2 RBF supports only thin_plate_spline.")
        REGISTRY["degree"].validate(conditions["degree"])
        _keys(settings, {"epsilon", "neighbors"}, "RBF fixed settings")
        if settings["epsilon"] is not None:
            raise ValueError("TPS epsilon must remain fixed to None.")
    else:
        required = {"variogram_model"} | ({"drift_terms"} if method == "universal_kriging" else set())
        _keys(conditions, required, "Kriging conditions")
        if not isinstance(conditions["variogram_model"], str) or conditions["variogram_model"] not in VARIOGRAMS:
            raise ValueError("Supported variograms are gaussian, spherical and exponential (sill/range/nugget form).")
        if method == "universal_kriging" and conditions["drift_terms"] not in ([], ["regional_linear"]):
            raise ValueError("UK drift_terms must be [] or ['regional_linear']; specified/functional drift needs additional inputs.")
        _keys(settings, {"neighbors"}, "Kriging fixed settings")
    if settings["neighbors"] is not None:
        raise ValueError("Phase C schema-v2 neighbors must remain fixed to None.")
    return names


def _smoothing(value):
    try:
        result = 10.**value
    except OverflowError as error:
        raise ValueError("Transformed smoothing overflowed.") from error
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Transformed smoothing must be finite and positive.")
    return result


def validate_factor_space(definition, factors, fixed):
    names = validate_definition(definition)
    method = definition["method"]
    for name in set(fixed) | {f["name"] for f in factors}:
        if name in REGISTRY and REGISTRY[name].role == "interpolation" and name not in names:
            raise ValueError(f"{name} is not an applicable scalar factor/fixed value for {method}; conditions belong in interpolation.conditions.")
    intervals = {name: (value, value) for name, value in fixed.items()}
    intervals.update({f["name"]: f["bounds"] for f in factors})
    if not set(names) <= set(intervals):
        raise ValueError(f"Declare active bounds or fixed values for interpolation inputs {names}.")
    for name in names:
        for value in intervals[name]:
            REGISTRY[name].validate(value)
    if method == "rbf":
        for value in intervals["log10_smoothing"]:
            _smoothing(value)
        from thesis_AHS.parameter_transforms import complete_location_count
        degree = definition["conditions"]["degree"]
        degree = 1 if degree is None else degree
        n = intervals["n_locations"][0]
        minimum_observations = n+complete_location_count(n, intervals["completeness"][0])
        if minimum_observations < math.comb(degree+3, 3):
            raise ValueError("Minimum observation count cannot support this RBF polynomial degree.")
    elif intervals["nugget"][1] > intervals["sill"][0]:
        raise ValueError("Every Kriging factor combination must satisfy 0 <= nugget <= full sill.")
    return names


def resolve_definition(definition, physical_values):
    names = validate_definition(definition)
    inputs = {name: physical_values[name] for name in names}
    for name, value in inputs.items():
        REGISTRY[name].validate(value)
    if definition["method"] == "rbf":
        settings = {**definition["conditions"], **definition["settings"],
                    "smoothing": _smoothing(inputs["log10_smoothing"]), "a_z": inputs["a_z"]}
    else:
        if inputs["nugget"] > inputs["sill"]:
            raise ValueError("nugget exceeds full sill.")
        settings = {**definition["conditions"], **definition["settings"], **inputs}
    return {"method": definition["method"], "conditions": dict(definition["conditions"]),
            "input_values": inputs, "physical_values": settings,
            "units": {name: REGISTRY[name].units for name in names},
            "production_bounds_approved": False}


def observation_frame(observations):
    import pandas as pd
    formation = [{"lower": "rock1", "upper": "rock2"}[str(label)] for label in observations.interface]
    return pd.DataFrame({"X": observations.xy[:, 0], "Y": observations.xy[:, 1],
                         "Z": observations.z_observed, "formation": formation})


def run_interpolation_v2(resolved, surface_points, *, grid_extent, grid_resolution):
    """Reuse WBGeo model assembly/backends and the established output contract.

    This capability adapter is not an experiment worker or execution command.
    Physical coordinates are passed unchanged; RBF metric transforms stay inside
    the WBGeo backend, including all padded query points generated by WBGeo.
    """
    import numpy as np
    from core.object_components import InputData_StructuralElements
    from core.structural_modeling_components import general
    from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid
    from thesis_AHS.interpolation import Reconstruction, _get_group
    from thesis_AHS.sampling import create_simple_orientations_df
    definition = {"method": resolved["method"], "conditions": resolved["conditions"],
                  "settings": {key: resolved["physical_values"][key] for key in
                               (("epsilon", "neighbors") if resolved["method"] == "rbf" else ("neighbors",))}}
    checked = resolve_definition(definition, resolved["input_values"])
    if checked["physical_values"] != resolved["physical_values"]:
        raise ValueError("Resolved interpolation settings do not match inputs/conditions.")
    if resolved["method"] == "rbf":
        from core.structural_modeling_components.interpolator_functions.radial_basis_function import (
            _metric_coordinates, _validate_polynomial_support,
        )
        settings = checked["physical_values"]
        coords = _metric_coordinates(surface_points[["X", "Y", "Z"]].to_numpy(), settings["a_z"])
        _validate_polynomial_support(coords, settings["degree"], settings["kernel"], settings["neighbors"])
    grid = RegularGrid(extent=grid_extent, resolution=grid_resolution)
    orientations = create_simple_orientations_df()
    for formation in ("rock1", "rock2"):
        point = surface_points.loc[surface_points["formation"] == formation].iloc[0]
        orientations.loc[orientations["formation"] == formation, ["X", "Y", "Z"]] = point[["X", "Y", "Z"]].to_numpy()
    data = InputData_StructuralElements(name="schema_v2_capability",
        mapping_object={"Strat_Series1": ("rock2", "rock1")}, surface_points=surface_points.copy(deep=True),
        orientations=orientations)
    frame = general.build_structural_frame(input_data_elements=data, grid=grid)
    group = _get_group(frame)
    group.set_interpolation_method(METHODS[resolved["method"]])
    group.configure_interpolation_params(**checked["physical_values"])
    result = general.compute_structural_model(frame, extract_meshes=False, verbose=False)
    frame = result.structural_frame
    group = _get_group(frame)
    lithology = frame.get_LithBlock() if hasattr(frame, "get_LithBlock") else frame.lith_block
    return Reconstruction(grid=grid, scalar_field=group.get_scalar_field(),
        scalar_values={element.name: element.get_scalar_value() for element in group.structural_elements},
        element_ids={element.name: element.id for element in group.structural_elements},
        lithology=np.asarray(lithology))
