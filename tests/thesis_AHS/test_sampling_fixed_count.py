"""Exact count, nesting, stream independence, support and spacing behavior."""

from copy import deepcopy

import numpy as np
import pytest

from thesis_AHS.sampling_design import generate_sampling_design, random_stream
from thesis_AHS.sampling_diagnostics import sampling_diagnostics


def sampling_config(**overrides):
    """A test definition, not a proposed production parameter range."""
    config = {
        "schema_version": 2, "purpose": "sampling_validation", "experiment_id": "sampling_unit_test",
        "conditions": {"scenario": "gentle_fold"},
        "sampling": {"generator": "fixed_count_sequential_v1", "domain": [0, 1000, 0, 1000], "candidate_count": 64},
        "replication": {"master_seed": 0, "replicate_id": 0}, "factors": [],
        "fixed": {"n_locations": 25, "arrangement_beta": 0., "coverage": 1., "completeness": 1., "noise_z_std": 0.},
    }
    config["fixed"].update(overrides)
    return config


@pytest.mark.parametrize("n", [3, 10, 25, 80])
@pytest.mark.parametrize("beta", [-8., 0., 8.])
def test_exact_count_unique_deterministic_nested(n, beta):
    config = sampling_config(n_locations=n, arrangement_beta=beta)
    design = generate_sampling_design(config)
    assert design.xy.shape == (n, 2)
    assert len(np.unique(design.xy, axis=0)) == n
    np.testing.assert_array_equal(design.xy, generate_sampling_design(config).xy)
    extended = generate_sampling_design(sampling_config(n_locations=n+7, arrangement_beta=beta))
    np.testing.assert_array_equal(design.xy, extended.xy[:n])


def test_replicates_and_master_seeds_are_reproducible_and_distinct():
    config = sampling_config()
    reference = generate_sampling_design(config)
    for name in ("replicate_id", "master_seed"):
        changed = deepcopy(config)
        changed["replication"][name] = 1
        assert not np.array_equal(reference.xy, generate_sampling_design(changed).xy)
        np.testing.assert_array_equal(generate_sampling_design(changed).xy, generate_sampling_design(changed).xy)


def test_independent_controls_do_not_relocate_sites():
    reference = generate_sampling_design(sampling_config())
    for updates in ({"completeness": .4}, {"noise_z_std": 10.}):
        np.testing.assert_array_equal(reference.xy, generate_sampling_design(sampling_config(**updates)).xy)
    low = generate_sampling_design(sampling_config(coverage=.25))
    np.testing.assert_array_equal(reference.unit_xy, low.unit_xy)
    np.testing.assert_allclose(low.support_window, [250, 750, 250, 750], rtol=0, atol=0)
    assert np.all((low.xy >= 250) & (low.xy <= 750))
    assert len(low.xy) == len(reference.xy)
    assert sampling_diagnostics(low)["nominal_coverage"] == .25
    assert sampling_diagnostics(low)["realized_hull_coverage"] < .25


def test_non_square_translated_domain():
    config = sampling_config(coverage=.36)
    config["sampling"]["domain"] = [-500, 1500, 10, 510]
    design = generate_sampling_design(config)
    np.testing.assert_allclose(design.support_window, [-100, 1100, 110, 410])
    assert np.all((design.xy[:, 0] >= -100) & (design.xy[:, 0] <= 1100))
    assert np.all((design.xy[:, 1] >= 110) & (design.xy[:, 1] <= 410))


def test_arrangement_has_quantitative_ensemble_effect():
    # Trends are assessed over replicates; no claim of per-realization monotonicity.
    diagnostics = {}
    for beta in (-8., 0., 8.):
        rows = []
        for replicate in range(12):
            config = sampling_config(n_locations=40, arrangement_beta=beta)
            config["replication"]["replicate_id"] = replicate
            rows.append(sampling_diagnostics(generate_sampling_design(config), 21))
        diagnostics[beta] = {name: np.mean([r[name] for r in rows]) for name in ("nn_mean_normalized", "fill_distance_normalized_approx", "realized_hull_coverage")}
    assert diagnostics[-8.]["nn_mean_normalized"] < diagnostics[0.]["nn_mean_normalized"] < diagnostics[8.]["nn_mean_normalized"]
    assert diagnostics[-8.]["fill_distance_normalized_approx"] > diagnostics[0.]["fill_distance_normalized_approx"] > diagnostics[8.]["fill_distance_normalized_approx"]
    assert diagnostics[-8.]["realized_hull_coverage"] < diagnostics[0.]["realized_hull_coverage"] < diagnostics[8.]["realized_hull_coverage"]


def test_zero_beta_approximately_uniform_over_replicates():
    points = []
    for replicate in range(30):
        config = sampling_config(n_locations=40)
        config["replication"]["replicate_id"] = replicate
        points.extend(generate_sampling_design(config).unit_xy)
    points = np.asarray(points)
    np.testing.assert_allclose(points.mean(axis=0), [.5, .5], atol=.035, rtol=0)
    np.testing.assert_allclose(points.var(axis=0), [1/12, 1/12], atol=.012, rtol=0)


def test_stream_names_and_independent_replay():
    settings = {"master_seed": 0, "replicate_id": 2}
    streams = [random_stream(settings, name).random(20) for name in ("arrangement", "completeness", "vertical_noise")]
    for left in range(3):
        for right in range(left+1, 3):
            assert not np.array_equal(streams[left], streams[right])
    random_stream(settings, "arrangement").random(10000)
    np.testing.assert_array_equal(streams[1], random_stream(settings, "completeness").random(20))
    with pytest.raises(ValueError):
        random_stream(settings, "unsupported")


def test_diagnostics_require_valid_probe_grid():
    with pytest.raises(ValueError):
        sampling_diagnostics(generate_sampling_design(sampling_config()), 1)


def test_unrepresentable_support_window_fails_instead_of_losing_sites():
    config = sampling_config(coverage=1e-300)
    config["sampling"]["domain"] = [1e10, 1e10+1000, 1e10, 1e10+1000]
    with pytest.raises(ValueError, match="unique floating-point"):
        generate_sampling_design(config)
