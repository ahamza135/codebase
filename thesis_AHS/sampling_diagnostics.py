"""Spacing and coverage diagnostics; no quality claims or acceptance thresholds."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree


def sampling_diagnostics(design, probe_resolution=51):
    if type(probe_resolution) is not int or probe_resolution < 2:
        raise ValueError("probe_resolution must be an integer >= 2.")
    xy = design.xy
    n = design.resolved["physical_values"]["n_locations"]
    if xy.shape != (n, 2) or not np.all(np.isfinite(xy)) or len(np.unique(xy, axis=0)) != n:
        raise ValueError("Diagnostics require exactly n_locations unique finite sites.")
    xmin, xmax, ymin, ymax = design.resolved["sampling"]["domain"]
    left, right, bottom, top = design.support_window
    unit_tree = cKDTree(design.unit_xy)
    nearest = unit_tree.query(design.unit_xy, k=2)[0][:, 1]
    world_nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
    axis = np.linspace(0, 1, probe_resolution)
    xx, yy = np.meshgrid(axis, axis)
    probes = np.column_stack((xx.ravel(), yy.ravel()))
    fill = float(np.max(unit_tree.query(probes)[0]))
    # Hull area is measured in normalized coordinates for numerical stability.
    try:
        hull_fraction_of_window = float(ConvexHull(design.unit_xy).volume)
    except QhullError:
        hull_fraction_of_window = 0.0
    nominal = design.resolved["physical_values"]["coverage"]
    return {
        "n_locations": n, "nominal_coverage": nominal,
        "realized_hull_coverage": hull_fraction_of_window * nominal,
        "realized_hull_fraction_of_window": hull_fraction_of_window,
        "nn_mean_normalized": float(np.mean(nearest)),
        "nn_min_normalized": float(np.min(nearest)),
        "nn_std_normalized": float(np.std(nearest, ddof=1)),
        "nn_mean_model_units": float(np.mean(world_nearest)),
        "nn_min_model_units": float(np.min(world_nearest)),
        "fill_distance_normalized_approx": fill,
        "fill_probe_resolution": probe_resolution,
        "support_xmin": left, "support_xmax": right,
        "support_ymin": bottom, "support_ymax": top,
        "domain_width": xmax-xmin, "domain_height": ymax-ymin,
    }
