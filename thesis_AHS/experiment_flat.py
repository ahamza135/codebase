import numpy as np
from thesis_AHS.ground_truth import flat_layer
from thesis_AHS.sampling import sample_random, sample_uniform_grid
from thesis_AHS.interpolation_rbf import rbf_interpolate
from thesis_AHS.metrics import rmse, mae
from thesis_AHS.plotting import plot_surface, plot_error_map, plot_surface_3d

def run_flat_experiment():

    x_min, x_max = 0, 1000
    y_min, y_max = 0, 1000

    x_eval_flat, y_eval_flat, z_true_flat, X_eval, Y_eval, Z_true_eval = sample_uniform_grid(
        nx=100, ny=100,
        x_min=x_min, x_max=x_max,
        y_min=y_min, y_max=y_max,
        gt_func=lambda x, y: flat_layer(x, y, z0=100)
    )

    x_s, y_s, z_s = sample_random(
        n_points=100,
        x_min=x_min, x_max=x_max,
        y_min=y_min, y_max=y_max,
        gt_func=lambda x, y: flat_layer(x, y, z0=100),
        seed=42
    )

    z_pred_flat = rbf_interpolate(
        x_s, y_s, z_s,
        x_eval_flat, y_eval_flat,
        function="multiquadric",
        epsilon=1.0
    )

    z_pred = z_pred_flat.reshape(X_eval.shape)

    plot_surface(X_eval, Y_eval, Z_true_eval, "Ground Truth (Flat)")
    plot_surface(X_eval, Y_eval, z_pred, "Interpolated Surface (Flat)")
    plot_error_map(X_eval, Y_eval, z_pred - Z_true_eval, "Error Map (Flat)")

    plot_surface_3d(X_eval, Y_eval, Z_true_eval, "Ground Truth 3D (Flat)")
    plot_surface_3d(X_eval, Y_eval, z_pred, "Interpolated 3D (Flat)")

if __name__ == "__main__":
    run_flat_experiment()
