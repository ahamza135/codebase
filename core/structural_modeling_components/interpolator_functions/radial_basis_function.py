"""
Radial Basis Function (RBF) interpolation for a single structural group.

This module provides a pure interpolator function that:
- derives strictly increasing scalar values per element (oldest=1 .. youngest=n),
- fits an RBF interpolator to surface points,
- evaluates the scalar field on a regular grid.

No mutation of the passed `group` is performed.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, TypeAlias
from itertools import combinations_with_replacement
from math import comb

import numpy as np
import numpy.typing as npt
import pandas as pd
import warnings
from scipy.interpolate import RBFInterpolator

# -----------------------------------------------------------------------------
# Type aliases (readability only)
# -----------------------------------------------------------------------------
FloatArray: TypeAlias = npt.NDArray[np.floating]
ScalarFieldAndValues: TypeAlias = Tuple[np.ndarray, Dict[str, float]]


def _metric_coordinates(points, a_z):
    if not np.isfinite(a_z) or a_z <= 0:
        raise ValueError("RBF a_z must be finite and positive.")
    if a_z == 1.0:
        return points  # Preserve the historical isotropic arithmetic exactly.
    transformed = np.array(points, dtype=float, copy=True)
    transformed[:, 2] *= a_z
    if not np.all(np.isfinite(transformed)):
        raise ValueError("RBF transformed coordinates are not finite.")
    return transformed


def _validate_polynomial_support(coords, degree, kernel, neighbors):
    if degree is not None and (isinstance(degree, (bool, np.bool_)) or not isinstance(degree, (int, np.integer)) or degree < -1):
        raise ValueError("RBF degree must be an integer >= -1 or None.")
    if kernel == "thin_plate_spline" and degree is not None and degree < 1:
        raise ValueError("thin_plate_spline requires polynomial degree >= 1.")
    minimum = {"thin_plate_spline": 1, "cubic": 1, "quintic": 2}.get(kernel, 0)
    effective = minimum if degree is None else degree
    if effective < 0:
        return
    n_terms = comb(effective+coords.shape[1], coords.shape[1])
    available = len(coords) if neighbors is None else min(neighbors, len(coords))
    if available < n_terms:
        raise ValueError(f"RBF degree {effective} needs at least {n_terms} observations per fit; available {available}.")
    # Match SciPy's centering/scaling for a meaningful polynomial rank check.
    lo, hi = np.min(coords, axis=0), np.max(coords, axis=0)
    scale = (hi-lo)/2
    scale[scale == 0] = 1
    normalized = (coords-(hi+lo)/2)/scale
    columns = [np.ones(len(coords))]
    for order in range(1, effective+1):
        for indices in combinations_with_replacement(range(coords.shape[1]), order):
            columns.append(np.prod(normalized[:, indices], axis=1))
    if np.linalg.matrix_rank(np.column_stack(columns)) < n_terms:
        raise ValueError(f"RBF degree {effective} polynomial matrix is rank deficient for these observation coordinates.")


def interpolate_group_radial_basis_function(
    *,
    group: Any,  # expected: StructuralGroup-like (group.name, group.structural_elements, group.get_interpolation_params())
    grid: Any,  # expected: RegularGrid-like (grid.resolution and either grid.grid_coordinates or grid.gridx/y/z)
    group_surface_points_df: pd.DataFrame,
    group_orientations_points_df: Optional[pd.DataFrame] = None,  # unused here
) -> ScalarFieldAndValues:
    """
    Radial Basis Function interpolation for a single structural group (pure).

    Parameters
    ----------
    group
        StructuralGroup-like object. Expected members:
        - `name: str`
        - `structural_elements: Sequence[... with .name]`
        - `get_interpolation_params() -> RBFParams-like` (kernel/smoothing/epsilon/neighbors)
    grid
        RegularGrid-like object providing:
        - `resolution: tuple[int, int, int]`
        - optionally `grid_coordinates: (N, 3) ndarray`
        - otherwise `grid.gridx`, `grid.gridy`, `grid.gridz` 1D coordinate arrays
    group_surface_points_df
        DataFrame of constraint points with columns ["X", "Y", "Z", "formation"].
    group_orientations_points_df
        Optional orientations DataFrame. Accepted for API consistency but not used.

    Returns
    -------
    scalar_field : np.ndarray
        Interpolated scalar field reshaped to `grid.resolution` and then transposed
        exactly as in the original implementation.
    scalar_values_by_element : dict[str, float]
        Mapping element_name -> scalar value. Values are strictly increasing from
        oldest=1 to youngest=n (group.structural_elements is assumed youngest->oldest,
        so reversed order is used here).

    Notes
    -----
    - Assigns strictly increasing scalar values: oldest = 1, youngest = n
    - Uses params from `group.get_interpolation_params()` (expected to be your RBFParams)
    - Does NOT mutate `group`
    """
    # Check if any surface points are provided
    if group_surface_points_df is None or group_surface_points_df.empty:
        raise ValueError(f"No surface points provided for group '{group.name}'")

    # Check if orientations are provided and warn that they will not be used
    if group_orientations_points_df is not None and not group_orientations_points_df.empty:
        warnings.warn(
            f"Orientations provided for group '{group.name}' will not be used in RBF interpolation",
            UserWarning,
        )

    # Check if there are at least two distinct elements in the group
    _phantom_name: Optional[str] = None
    if len(group.structural_elements) < 2:
        if len(group.structural_elements) == 1:
            _coords_tmp = group_surface_points_df[["X", "Y", "Z"]].to_numpy()
            _bbox_diag = float(np.linalg.norm(_coords_tmp.max(axis=0) - _coords_tmp.min(axis=0)))
            _shift = max(0.1 * _bbox_diag, 1.0)
            _phantom_name = "__phantom__"
            _phantom_df = group_surface_points_df.copy()
            _phantom_df = _phantom_df.assign(Z=_phantom_df["Z"] - _shift, formation=_phantom_name)
            group_surface_points_df = pd.concat(
                [group_surface_points_df, _phantom_df], ignore_index=True
            )
            warnings.warn(
                f"Group '{group.name}' has only one structural element. RBF interpolation "
                f"requires at least two. A phantom 'older' element has been synthesized by "
                f"shifting all points downward by {_shift:.4g} units (10%% of the point "
                f"cloud bounding-box diagonal). This approximation assumes sub-horizontal "
                f"layering and WILL produce incorrect results for steeply dipping or "
                f"overturned structures. Consider using FDI, PLI, UCK, or GeoINR instead.",
                UserWarning,
                stacklevel=2,
            )
        else:
            raise ValueError(
                f"Group '{group.name}' must contain at least two structural elements for RBF interpolation"
            )

    for col in ("X", "Y", "Z", "formation"):
        if col not in group_surface_points_df.columns:
            raise ValueError(f"Surface points for '{group.name}' missing column '{col}'")

    # 1) scalar values oldest->youngest = 1..n (groups list is youngest->oldest, so reverse)
    scalar_values_by_element: Dict[str, float] = {
        elem.name: float(i)
        for i, elem in enumerate(reversed(group.structural_elements), start=1)
    }
    if _phantom_name is not None:
        scalar_values_by_element[_phantom_name] = 0.0

    # 2) map formations -> scalar values
    vals: FloatArray = (
        group_surface_points_df["formation"]
        .map(scalar_values_by_element)
        .astype(float)
        .to_numpy()
    )
    if _phantom_name is not None:
        scalar_values_by_element.pop(_phantom_name)

    # 3) coordinates of control points
    coords: FloatArray = group_surface_points_df[["X", "Y", "Z"]].to_numpy()

    # 4) parameters (expected: your RBFParams-like object)
    params = group.get_interpolation_params()
    degree = getattr(params, "degree", None)
    a_z = getattr(params, "a_z", 1.0)
    coords = _metric_coordinates(coords, a_z)
    # Preserve the legacy unspecified/isotropic path, including SciPy's own
    # validation. New explicit settings receive the stronger preflight here.
    if degree is not None or a_z != 1.0:
        _validate_polynomial_support(coords, degree, params.kernel, params.neighbors)
    degree_kwargs = {} if degree is None else {"degree": degree}

    # 5) fit RBF
    rbfi = RBFInterpolator(
        coords,
        vals,
        kernel=params.kernel,
        smoothing=params.smoothing,
        epsilon=params.epsilon,
        neighbors=params.neighbors,  # None => all points
        **degree_kwargs,
    )

    # 6) evaluate on grid
    # Prefer a precomputed (N,3) array if your grid exposes it; otherwise build from axes.
    if hasattr(grid, "grid_coordinates") and grid.grid_coordinates is not None:
        grid_points: FloatArray = grid.grid_coordinates
    else:
        gx, gy, gz = np.meshgrid(grid.gridx, grid.gridy, grid.gridz, indexing="ij")
        grid_points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    scalar_flat: FloatArray = rbfi(_metric_coordinates(grid_points, a_z))
    scalar_field = scalar_flat.reshape(tuple(grid.resolution)).T  # (nx, ny, nz)

    return scalar_field, scalar_values_by_element
