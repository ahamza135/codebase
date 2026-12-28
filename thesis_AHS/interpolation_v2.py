"""Method-aware schema-v2 capability definitions and a thin WBGeo adapter.

Historical definitions remain readable; native execution is an explicit boundary.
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



class UnsupportedNativeInterpolation(ValueError):
    """An archived capability has no equivalent in the pinned native backend."""


WBGEO_DEFAULT = "wbgeo_default"
# WBGeo's own kriging default variogram is Gaussian; TPS is its default kernel.
WBGEO_DEFAULT_CONDITIONS = (("rbf", {"kernel": "thin_plate_spline", "degree": 1}),
                            ("ordinary_kriging", {"variogram_model": "gaussian"}),
                            ("universal_kriging", {"variogram_model": "gaussian", "drift_terms": ["regional_linear"]}))


def _wbgeo_default_values(method, context):
    """Values from WBGeo's own default functions; no number is copied here."""
    from core.structural_modeling_components.interpolator_functions import interpolator_parameters as native
    function = {"rbf": native.default_rbf_params, "ordinary_kriging": native.default_ok_params,
                "universal_kriging": native.default_uk_params}[method]
    return function(native.InterpolationContext(**context)).model_dump()


def _context_record(context):
    return {**context.model_dump(), "data_scale": list(context.data_scale)}


def wbgeo_default_candidate(definition, coordinates):
    """The explicit candidate kind for WBGeo's defaults on these observations.

    The context comes from the WBGeo group method itself. Study ranges do not
    apply to this kind; every other candidate keeps the existing limits.
    """
    from core.structural_modeling_components.structural_objects.structural_objects import StructuralGroup
    validate_definition(definition)
    method, conditions = definition["method"], dict(definition["conditions"])
    if (method, conditions) not in WBGEO_DEFAULT_CONDITIONS:
        raise ValueError("WBGeo defaults exist only for TPS degree 1, OK Gaussian and UK Gaussian.")
    group = StructuralGroup(name="wbgeo_default_context")
    group.update_interpolation_context(coordinates)
    context = _context_record(group.context)
    return {"candidate_kind": WBGEO_DEFAULT, "method": method, "conditions": conditions, "context": context,
            "physical_values": _wbgeo_default_values(method, context), "production_bounds_approved": False}


def _wbgeo_default_configuration(resolved):
    if (set(resolved) != {"candidate_kind", "method", "conditions", "context", "physical_values", "production_bounds_approved"}
            or resolved["candidate_kind"] != WBGEO_DEFAULT
            or (resolved["method"], resolved["conditions"]) not in WBGEO_DEFAULT_CONDITIONS):
        raise ValueError("Unknown candidate kind or WBGeo default condition.")
    if resolved["physical_values"] != _wbgeo_default_values(resolved["method"], resolved["context"]):
        raise ValueError("Stored values differ from WBGeo's own defaults for the stored context.")
    return {"backend_parameters": dict(resolved["physical_values"]),
            "metadata": {"execution_contract": "native_wbgeo_own_defaults_v1", "candidate_kind": WBGEO_DEFAULT,
                         "context": dict(resolved["context"]), "production_authorized": False}}


def native_backend_configuration(resolved):
    """Translate historical physical inputs without changing their archived meaning.

    This is execution validation, not a rewrite of the historical registry or
    campaign. Non-unit absolute sill and degree != 1 are rejected before
    model construction. Rotations use the native Kriging fields unchanged. No unknown fields reach Pydantic,
    whose default handling of extra constructor arguments could hide mistakes.
    Returned metadata must accompany any new standalone diagnostic result.
    Frozen campaign execution still requires its original provenance certificate.
    """
    if "candidate_kind" in resolved:
        return _wbgeo_default_configuration(resolved)
    method = resolved["method"]
    fixed_keys = ("epsilon", "neighbors") if method == "rbf" else ("neighbors",)
    definition = {"method": method, "conditions": resolved["conditions"],
                  "settings": {key: resolved["physical_values"][key] for key in fixed_keys}}
    checked = resolve_definition(definition, resolved["input_values"])
    if checked["physical_values"] != resolved["physical_values"]:
        raise ValueError("Resolved interpolation settings do not match inputs/conditions.")
    settings = checked["physical_values"]
    from core.structural_modeling_components.interpolator_functions.interpolator_parameters import (
        RBFParams, OKParams, UKParams, kriging_variogram_parameters,
    )
    metadata = {"execution_contract": "native_wbgeo_b4ab364_adapter_v1",
                "historical_definitions_preserved": True,
                "production_authorized": False}
    if method == "rbf":
        if settings["degree"] not in (None, 1):
            raise UnsupportedNativeInterpolation(
                "Native TPS supports degree 1 only; archived degree "
                f"{settings['degree']} requires the historical implementation. No degree substitution.")
        native = {key: settings[key] for key in ("kernel", "smoothing", "epsilon", "neighbors")}
        native["anisotropy_scaling_z"] = settings["a_z"]
        model = RBFParams(**native)
        metadata.update(requested_degree=settings["degree"], effective_degree=1,
                        physical_a_z=settings["a_z"],
                        anisotropy_scaling_z=model.anisotropy_scaling_z,
                        coordinate_transform="backend only: (x, y, a_z*z), applied once")
    else:
        if settings["sill"] != 1.0:
            raise UnsupportedNativeInterpolation(
                "Native Kriging fixes full sill at 1; non-unit historical absolute sill requires explicit scientific adaptation.")
        angles = {key: settings[key] for key in
                  ("anisotropy_angle_x", "anisotropy_angle_y", "anisotropy_angle_z")}
        if method == "universal_kriging" and settings["drift_terms"] != ["regional_linear"]:
            raise UnsupportedNativeInterpolation(
                "Native UK requires fixed regional_linear drift; historical drift_terms cannot be silently substituted.")
        native = {key: settings[key] for key in
                  ("variogram_model", "range", "nugget", "anisotropy_scaling_y", "anisotropy_scaling_z")}
        native.update(angles)  # Degrees, same PyKrige sign/order; no manual coordinate rotation.
        if method == "ordinary_kriging":
            native["neighbors"] = settings["neighbors"]
        model = (OKParams if method == "ordinary_kriging" else UKParams)(**native)
        # Read the native helper, including its jitter; never subtract or duplicate it.
        full_sill, physical_range, effective_nugget = kriging_variogram_parameters(model)
        metadata.update(full_sill=full_sill, requested_nugget_fraction=model.nugget,
                        effective_backend_nugget=effective_nugget,
                        native_variogram_parameters=[full_sill, physical_range, effective_nugget],
                        rotations=angles)
        if method == "universal_kriging":
            metadata["drift_terms"] = ["regional_linear"]
    return {"backend_parameters": native, "metadata": metadata}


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
    native = native_backend_configuration(resolved)
    settings = native["backend_parameters"]
    coordinates = surface_points[["X", "Y", "Z"]].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError("Finite physical observation coordinates required.")
    if set(surface_points["formation"]) != {"rock1", "rock2"}:
        raise ValueError("Both rock1/lower and rock2/upper observations are required.")
    if resolved["method"] == "rbf":
        from core.structural_modeling_components.interpolator_functions.radial_basis_function import rbf_input_problem
        # Only the support check uses this temporary metric copy. The observations
        # and queries passed into WBGeo remain physical; WBGeo scales them once.
        problem = rbf_input_problem(coordinates * np.array([1., 1., settings["anisotropy_scaling_z"]]),
                                    settings["kernel"], settings["neighbors"])
        if problem:
            raise ValueError("RBF polynomial support (count/rank deficient): " + problem)
    elif resolved["method"] == "universal_kriging":
        from core.structural_modeling_components.interpolator_functions.universal_kriging import uk_input_problem
        problem = uk_input_problem(coordinates)
        if problem:
            raise ValueError("UK regional-linear support: " + problem)
    if (len(grid_resolution) != 3 or
            any(type(n) is not int or n < 2 for n in grid_resolution)):
        raise ValueError("Thesis interpolation requires a regular XYZ grid with at least two cells per axis.")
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
    if resolved.get("candidate_kind") == WBGEO_DEFAULT:
        # Exact comparison with what the group derived itself; nothing is set.
        if (_context_record(group.context) != resolved["context"]
                or group.get_interpolation_params().model_dump() != settings):
            raise ValueError("WBGeo group defaults differ from the stored default candidate.")
    else:
        group.configure_interpolation_params(**settings)
    result = general.compute_structural_model(frame, extract_meshes=False, verbose=False)
    frame = result.structural_frame
    group = _get_group(frame)
    lithology = frame.get_LithBlock() if hasattr(frame, "get_LithBlock") else frame.lith_block
    return Reconstruction(grid=grid, scalar_field=group.get_scalar_field(),
        scalar_values={element.name: element.get_scalar_value() for element in group.structural_elements},
        element_ids={element.name: element.id for element in group.structural_elements},
        lithology=np.asarray(lithology))
