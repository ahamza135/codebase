"""Typed sampling registry, including explicit discrete inverse-CDF mapping."""

import pytest

from thesis_AHS.parameter_registry import REGISTRY, resolve_scalar, scalar_problem
from thesis_AHS.parameter_transforms import complete_location_count, integer_quantile


def test_integer_bins_and_endpoints():
    assert [integer_quantile(u, 3, 6) for u in (0, .249, .25, .499, .5, .749, .75, 1)] == [3, 3, 4, 4, 5, 5, 6, 6]


def test_completeness_decimal_boundary():
    assert complete_location_count(50, .58) == 29
    assert complete_location_count(25, .5) == 12


@pytest.mark.parametrize("u", [-.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_integer_design_coordinates(u):
    with pytest.raises(ValueError):
        integer_quantile(u, 3, 20)


@pytest.mark.parametrize("bounds", [(3.0, 20), (True, 20), (20, 3)])
def test_invalid_integer_bounds(bounds):
    with pytest.raises(ValueError):
        integer_quantile(.2, *bounds)


def test_problem_preserves_order_and_integer_latent_space():
    factors = [{"name": "coverage", "bounds": [.25, 1]}, {"name": "n_locations", "bounds": [10, 50]}]
    assert scalar_problem(factors) == {"num_vars": 2, "names": ["coverage", "n_locations"], "bounds": [[.25, 1], [0, 1]]}
    assert resolve_scalar(factors[1], .5) == 30
    assert resolve_scalar(factors[0], .5) == .5
    # Equal physical values are retained as distinct evaluations, never deduped.
    assert [resolve_scalar(factors[1], u) for u in (.001, .002)] == [10, 10]


@pytest.mark.parametrize("name", ["master_seed", "replicate_id", "scenario", "generator", "candidate_count", "unknown"])
def test_metadata_is_not_a_sensitivity_factor(name):
    with pytest.raises(ValueError):
        scalar_problem([{"name": name, "bounds": [0, 1]}])


def test_duplicate_factors_and_bad_continuous_values_rejected():
    factor = {"name": "coverage", "bounds": [.25, 1]}
    with pytest.raises(ValueError):
        scalar_problem([factor, factor])
    with pytest.raises(ValueError):
        resolve_scalar(factor, .1)
    with pytest.raises(ValueError):
        REGISTRY["n_locations"].validate(20.0)
    assert REGISTRY["replicate_id"].role == "replication"
    assert REGISTRY["scenario"].kind == "condition"
