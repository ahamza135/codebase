"""Resolve and validate the new geometry without modifying historical scenarios."""

from collections.abc import Mapping
import math

from thesis_AHS.ground_truth.configurable_fold import (
    ConfigurableFold, FAMILY, MAX_PHASE_MAGNITUDE, validate_domain,
)
from thesis_AHS.parameter_registry import GEOMETRY_PARAMETERS
from thesis_AHS.parameter_transforms import finite_number


def _definition_settings(definition):
    if not isinstance(definition, Mapping) or set(definition) != {"family", "settings", "domain"}:
        raise ValueError("geometry requires exactly family, settings and domain.")
    if definition["family"] != FAMILY:
        raise ValueError("Only configurable_sinusoidal_fold is supported in Phase B.")
    settings = definition["settings"]
    if not isinstance(settings, Mapping) or set(settings) != {"base_elevation", "origin"}:
        raise ValueError("geometry.settings requires fixed base_elevation and origin.")
    finite_number(settings["base_elevation"], "base_elevation")
    origin = settings["origin"]
    if not isinstance(origin, (list, tuple)) or len(origin) != 2:
        raise ValueError("origin must contain fixed X and Y coordinates.")
    for value in origin:
        finite_number(value, "origin coordinate")
    validate_domain(definition["domain"])
    return settings


def resolve_geometry_definition(definition, physical_values):
    settings = _definition_settings(definition)
    return ConfigurableFold(
        **{name: physical_values[name] for name in GEOMETRY_PARAMETERS},
        **settings, domain=definition["domain"],
    )


def validate_geometry_factor_space(definition, factors, fixed):
    """Preflight a whole rectangular factor space, never filter design rows.

    Fixed geometry uses analytic full-domain extrema. Variable geometry uses
    a sufficient conservative envelope, which can reject a feasible box when
    validity cannot be certified. No corner-only parameter-space claim is made.
    """
    settings = _definition_settings(definition)
    active = {f["name"]: f["bounds"] for f in factors if f["name"] in GEOMETRY_PARAMETERS}
    if not active:
        resolve_geometry_definition(definition, fixed)
        return
    bounds = {name: active.get(name, (fixed.get(name), fixed.get(name))) for name in GEOMETRY_PARAMETERS}
    xmin, xmax, ymin, ymax, zmin, zmax = definition["domain"]
    dx = (xmin-settings["origin"][0], xmax-settings["origin"][0])
    dy = (ymin-settings["origin"][1], ymax-settings["origin"][1])
    max_phase = 2*math.pi*math.hypot(max(map(abs, dx)), max(map(abs, dy)))/bounds["wavelength"][0]
    amax = bounds["fold_steepness"][1] * (bounds["wavelength"][1]/(2*math.pi))
    x_plane = [t*x for t in bounds["tilt_x"] for x in dx]
    y_plane = [t*y for t in bounds["tilt_y"] for y in dy]
    low = settings["base_elevation"] + min(x_plane) + min(y_plane) - amax
    high = settings["base_elevation"] + max(x_plane) + max(y_plane) + amax + bounds["stack_thickness"][1]
    slope_bound = math.hypot(max(map(abs, bounds["tilt_x"])), max(map(abs, bounds["tilt_y"]))) + bounds["fold_steepness"][1]
    if (not all(math.isfinite(v) for v in (low, high, amax, max_phase, slope_bound))
            or max_phase > MAX_PHASE_MAGNITUDE or low < zmin or high > zmax
            or low+bounds["stack_thickness"][0] <= low or high-bounds["stack_thickness"][0] >= high):
        raise ValueError("Full geometry factor box cannot be certified inside the domain with positive resolved thickness; tighten bounds or revise fixed settings. No rows may be dropped.")


def resolve_geometry(configuration, design_values=None):
    from thesis_AHS.configuration_v2 import resolve_sampling_configuration
    resolved = resolve_sampling_configuration(configuration, design_values)
    if "geometry" not in configuration:
        raise ValueError("A configurable geometry definition is required.")
    return resolve_geometry_definition(configuration["geometry"], resolved["physical_values"])


def sample_configurable_geometry(configuration, design_values=None):
    """Validate geometry first, then reuse the unchanged Phase A sampling path."""
    from thesis_AHS.sampling_design import generate_sampling_design
    from thesis_AHS.sampling_observations import generate_observations
    geometry = resolve_geometry(configuration, design_values)
    design = generate_sampling_design(configuration, design_values)
    observations = generate_observations(design, geometry.interfaces)
    return geometry, design, observations
