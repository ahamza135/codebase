"""Truth-before-noise semantics and exact borehole/interface observation counts."""

from dataclasses import replace

import numpy as np
import pytest

from thesis_AHS.sampling_design import generate_sampling_design, random_stream
from thesis_AHS.sampling_observations import generate_observations
from thesis_AHS.scenarios import resolve_scenario
from test_sampling_fixed_count import sampling_config


@pytest.mark.parametrize("completeness, k", [(1., 25), (.8, 20), (.5, 12), (.12, 3)])
def test_counts_and_nested_completeness(completeness, k):
    design = generate_sampling_design(sampling_config(completeness=completeness))
    observations = generate_observations(design, resolve_scenario("gentle_fold").interfaces)
    assert observations.counts == {"n_locations": 25, "n_complete": k, "n_incomplete": 25-k, "n_upper_observations": 25, "n_lower_observations": k, "n_total_observations": 25+k}
    assert np.sum(observations.interface == "lower") == k
    assert np.sum(observations.interface == "upper") == 25
    full = generate_observations(generate_sampling_design(sampling_config()), resolve_scenario("gentle_fold").interfaces)
    assert np.all(full.complete_mask[observations.complete_mask])
    more = generate_observations(generate_sampling_design(sampling_config(completeness=min(1, completeness+.2))), resolve_scenario("gentle_fold").interfaces)
    assert np.all(more.complete_mask[observations.complete_mask])
    np.testing.assert_array_equal(observations.z_observed, observations.z_true)


def test_vertical_noise_is_added_after_truth_without_reprojection():
    design = generate_sampling_design(sampling_config(completeness=.6, noise_z_std=7.))
    scenario = resolve_scenario("tight_fold")
    observations = generate_observations(design, scenario.interfaces)
    lower, upper = scenario.interfaces(observations.xy[:, 0], observations.xy[:, 1])
    expected = np.where(observations.interface == "lower", lower, upper)
    np.testing.assert_array_equal(observations.z_true, expected)
    np.testing.assert_array_equal(observations.z_observed, expected+observations.z_error)
    assert np.any(observations.z_observed != expected)
    standard = random_stream(design.resolved["replication"], "vertical_noise").standard_normal((25, 2))
    columns = np.where(observations.interface == "lower", 0, 1)
    np.testing.assert_array_equal(observations.z_error, 7*standard[observations.site_ids, columns])


def test_completeness_does_not_change_noise_and_noise_does_not_change_completeness():
    scenario = resolve_scenario("gentle_fold")
    full = generate_observations(generate_sampling_design(sampling_config(noise_z_std=5.)), scenario.interfaces)
    partial = generate_observations(generate_sampling_design(sampling_config(noise_z_std=5., completeness=.4)), scenario.interfaces)
    np.testing.assert_array_equal(full.z_error[full.interface == "upper"], partial.z_error[partial.interface == "upper"])
    np.testing.assert_array_equal(full.z_error[:25][partial.complete_mask], partial.z_error[partial.interface == "lower"])
    no_noise = generate_observations(generate_sampling_design(sampling_config(completeness=.4)), scenario.interfaces)
    np.testing.assert_array_equal(partial.complete_mask, no_noise.complete_mask)
    np.testing.assert_array_equal(partial.z_true, no_noise.z_true)


def test_noise_stream_and_xy_sites_are_prefix_nested_in_n():
    observations = []
    for n in (20, 40):
        design = generate_sampling_design(sampling_config(n_locations=n, noise_z_std=3.))
        observations.append(generate_observations(design, resolve_scenario("flat").interfaces))
    np.testing.assert_array_equal(observations[0].z_error[:20], observations[1].z_error[:20])
    np.testing.assert_array_equal(observations[0].z_error[20:], observations[1].z_error[40:60])


def test_layout_changes_do_not_change_completeness_or_noise_realization():
    samples = []
    for beta in (-8., 0., 8.):
        config = sampling_config(arrangement_beta=beta, completeness=.4, noise_z_std=4.)
        samples.append(generate_observations(generate_sampling_design(config), resolve_scenario("flat").interfaces))
    for sample in samples[1:]:
        np.testing.assert_array_equal(samples[0].complete_mask, sample.complete_mask)
        np.testing.assert_array_equal(samples[0].z_error, sample.z_error)


def test_replicate_changes_all_three_random_streams():
    config = sampling_config(completeness=.4, noise_z_std=4.)
    first = generate_observations(generate_sampling_design(config), resolve_scenario("flat").interfaces)
    config["replication"]["replicate_id"] = 1
    second = generate_observations(generate_sampling_design(config), resolve_scenario("flat").interfaces)
    assert not np.array_equal(first.xy, second.xy)
    assert not np.array_equal(first.complete_mask, second.complete_mask)
    assert not np.array_equal(first.z_error, second.z_error)


def test_noise_ordering_violations_are_flagged_not_repaired():
    observations = generate_observations(generate_sampling_design(sampling_config(noise_z_std=10000.)), resolve_scenario("flat").interfaces)
    assert observations.observed_ordering_violations > 0
    assert np.all(observations.z_true[25:] > observations.z_true[:25])
    assert np.any(observations.z_observed[25:] <= observations.z_observed[:25])


@pytest.mark.parametrize("problem", ["collinear", "duplicate", "unordered_truth", "nonfinite_truth", "wrong_shape"])
def test_invalid_interface_constraints(problem):
    design = generate_sampling_design(sampling_config())
    function = resolve_scenario("gentle_fold").interfaces
    if problem == "collinear":
        xy = np.column_stack((np.linspace(0, 1, 25), np.zeros(25)))
        design = replace(design, xy=xy*1000, unit_xy=xy)
    elif problem == "duplicate":
        xy = design.xy.copy()
        xy[-1] = xy[0]
        design = replace(design, xy=xy)
    elif problem == "unordered_truth":
        function = lambda x, y: (x+1, x)
    elif problem == "nonfinite_truth":
        function = lambda x, y: (x*np.nan, x+200)
    else:
        function = lambda x, y: (1., 2.)
    with pytest.raises(ValueError):
        generate_observations(design, function)
