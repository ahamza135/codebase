"""Explicit design-to-physical mappings for schema-v2 scalar inputs."""

import math
from decimal import Decimal, ROUND_FLOOR
from numbers import Real


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return value


def integer_quantile(u, lower, upper):
    """Uniform-discrete inverse CDF, including u=1 in the final bin.

    The latent u and the resulting integer must both be retained. Repeated
    physical rows are legitimate and must never be removed from an SA design.
    """
    if type(lower) is not int or type(upper) is not int or lower > upper:
        raise ValueError("Integer bounds must be ordered integers.")
    finite_number(u, "integer design coordinate")
    if not 0 <= u <= 1:
        raise ValueError("Integer design coordinate must be in [0, 1].")
    return min(upper, lower + math.floor(u * (upper - lower + 1)))


def complete_location_count(n_locations, completeness):
    """Floor(n*c) using recorded decimal values, avoiding .58*50 -> 28.

    This is a borehole acquisition rule, not the integer SA factor transform.
    """
    if type(n_locations) is not int or n_locations < 0:
        raise ValueError("n_locations must be a nonnegative integer.")
    finite_number(completeness, "completeness")
    if not 0 <= completeness <= 1:
        raise ValueError("completeness must be in [0, 1].")
    return int((Decimal(str(completeness)) * n_locations).to_integral_value(rounding=ROUND_FLOOR))
