"""Existing interface and lithology evaluation, separated from plotting."""

from dataclasses import dataclass

import numpy as np

from thesis_AHS.ground_truth.ground_truth import two_layer_lithology_block
from thesis_AHS.interpolation import Reconstruction
from thesis_AHS.metrics import rmse, mae, quality_match_percent, lithology_match_percent


@dataclass(frozen=True)
class CaseMetrics:
    rmse_lower: float
    mae_lower: float
    quality_lower_percent: float
    rmse_upper: float
    mae_upper: float
    quality_upper_percent: float
    quality_mean_percent: float
    lithology_match_percent: float
    mean_rmse: float
    mean_mae: float

    @property
    def interface_match(self) -> float:
        return self.quality_mean_percent

    @property
    def lithology_match(self) -> float:
        return self.lithology_match_percent


def extract_interface_z_from_scalar_field(scalar_field, target_scalar_value, grid):
    """Preserve the established nearest-scalar-value extraction at grid Z levels."""
    z_axis = np.asarray(grid.gridz)
    nx, ny, nz = scalar_field.shape
    predicted_z = np.zeros((nx, ny), dtype=float)
    for ix in range(nx):
        for iy in range(ny):
            profile = scalar_field[ix, iy, :]
            iz = np.argmin(np.abs(profile - target_scalar_value))
            predicted_z[ix, iy] = z_axis[iz]
    return predicted_z


def evaluate_reconstruction(reconstruction: Reconstruction, interface_func, tolerance):
    """Return the unchanged benchmark metrics and small surface arrays."""
    grid = reconstruction.grid
    X, Y = np.meshgrid(np.asarray(grid.gridx), np.asarray(grid.gridy), indexing="ij")
    true_lower, true_upper = interface_func(X, Y)
    pred_lower = extract_interface_z_from_scalar_field(
        reconstruction.scalar_field, reconstruction.scalar_values["rock1"], grid,
    )
    pred_upper = extract_interface_z_from_scalar_field(
        reconstruction.scalar_field, reconstruction.scalar_values["rock2"], grid,
    )
    rmse_lower = rmse(true_lower, pred_lower)
    mae_lower = mae(true_lower, pred_lower)
    quality_lower = quality_match_percent(true_lower, pred_lower, tolerance)
    rmse_upper = rmse(true_upper, pred_upper)
    mae_upper = mae(true_upper, pred_upper)
    quality_upper = quality_match_percent(true_upper, pred_upper, tolerance)
    true_lithology = two_layer_lithology_block(
        x_axis=np.asarray(grid.gridx), y_axis=np.asarray(grid.gridy),
        z_axis=np.asarray(grid.gridz), interface_func=interface_func,
        below_value=0, middle_value=reconstruction.element_ids["rock1"],
        above_value=reconstruction.element_ids["rock2"],
    )
    metrics = CaseMetrics(
        rmse_lower=float(rmse_lower), mae_lower=float(mae_lower),
        quality_lower_percent=float(quality_lower),
        rmse_upper=float(rmse_upper), mae_upper=float(mae_upper),
        quality_upper_percent=float(quality_upper),
        quality_mean_percent=float((quality_lower + quality_upper) / 2.0),
        lithology_match_percent=float(lithology_match_percent(true_lithology, reconstruction.lithology)),
        mean_rmse=float(np.mean([rmse_lower, rmse_upper])),
        mean_mae=float(np.mean([mae_lower, mae_upper])),
    )
    surfaces = {
        "X": X, "Y": Y, "true_lower": true_lower, "true_upper": true_upper,
        "pred_lower": pred_lower, "pred_upper": pred_upper,
    }
    return metrics, surfaces
