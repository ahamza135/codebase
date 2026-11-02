"""Two-interface borehole completeness and vertical measurement errors.

No interpolation or WBGeo execution occurs here. Truth is evaluated first and
retained separately from observations; noisy Z is never projected back to truth.
"""

from dataclasses import dataclass

import numpy as np

from thesis_AHS.sampling_design import random_stream
from thesis_AHS.parameter_transforms import complete_location_count


@dataclass(frozen=True)
class SamplingObservations:
    site_ids: np.ndarray
    interface: np.ndarray
    xy: np.ndarray
    z_true: np.ndarray
    z_error: np.ndarray
    z_observed: np.ndarray
    complete_mask: np.ndarray
    counts: dict
    observed_ordering_violations: int


def _require_interface_support(xy, label):
    if len(xy) < 3 or np.linalg.matrix_rank(np.column_stack((np.ones(len(xy)), xy))) < 3:
        raise ValueError(f"{label} requires at least three non-collinear XY observations.")


def generate_observations(design, interface_func):
    values = design.resolved["physical_values"]
    n = values["n_locations"]
    if design.xy.shape != (n, 2) or not np.all(np.isfinite(design.xy)) or len(np.unique(design.xy, axis=0)) != n:
        raise ValueError("Design must contain exactly n_locations unique finite XY sites.")
    k = complete_location_count(n, values["completeness"])
    if k < 3:
        raise ValueError("The lower interface requires at least three complete boreholes.")
    priorities = random_stream(design.resolved["replication"], "completeness").random(n)
    complete = np.zeros(n, dtype=bool)
    complete[np.argsort(priorities, kind="stable")[:k]] = True
    _require_interface_support(design.unit_xy, "Upper interface")
    _require_interface_support(design.unit_xy[complete], "Lower interface")
    lower, upper = (np.asarray(z, dtype=float) for z in interface_func(design.xy[:, 0], design.xy[:, 1]))
    if lower.shape != (n,) or upper.shape != (n,) or not np.all(np.isfinite([lower, upper])) or not np.all(upper > lower):
        raise ValueError("Analytical interfaces must be finite, length n, and strictly ordered.")
    # Always draw both errors at every site: changes in completeness cannot
    # change upper-interface errors or errors at shared lower-interface sites.
    errors = random_stream(design.resolved["replication"], "vertical_noise").standard_normal((n, 2)) * values["noise_z_std"]
    if not np.all(np.isfinite(errors)):
        raise ValueError("Vertical errors exceeded the finite numerical range.")
    ids = np.concatenate((np.flatnonzero(complete), np.arange(n)))
    labels = np.array(["lower"] * k + ["upper"] * n)
    truth = np.concatenate((lower[complete], upper))
    error = np.concatenate((errors[complete, 0], errors[:, 1]))
    observed = truth + error
    if not np.all(np.isfinite(observed)):
        raise ValueError("Observed Z exceeded the finite numerical range.")
    violations = int(np.sum((lower + errors[:, 0] >= upper + errors[:, 1])[complete]))
    return SamplingObservations(
        site_ids=ids, interface=labels, xy=design.xy[ids], z_true=truth,
        z_error=error, z_observed=observed, complete_mask=complete,
        counts={"n_locations": n, "n_complete": k, "n_incomplete": n-k,
                "n_upper_observations": n, "n_lower_observations": k,
                "n_total_observations": n+k},
        observed_ordering_violations=violations,
    )
