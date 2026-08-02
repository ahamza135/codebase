
from thesis_AHS.ground_truth.ground_truth import geological_fold
from thesis_AHS.sampling import sample_random, sample_uniform_grid
from thesis_AHS.ground_truth.interpolation_rbf import rbf_interpolate
from thesis_AHS.metrics import rmse, mae
from thesis_AHS.plotting import plot_surface, plot_error_map, plot_surface_3d

def run_fold_experiment():

    # Domain
    x_min, x_max = 0, 1000
    y_min, y_max = 0, 1000

    # Evaluation grid
    x_eval_flat, y_eval_flat, z_true_flat, X_eval, Y_eval, Z_true_eval = sample_uniform_grid(
        nx=100, ny=100,
        x_min=x_min, x_max=x_max,
        y_min=y_min, y_max=y_max,
        gt_func=lambda x, y: geological_fold(
            x, y,
            z0=100,
            amplitude=50,
            wavelength_x=200,
            wavelength_y=150
        )
    )

    # Sample points
    x_s, y_s, z_s = sample_random(
        n_points=150,
        x_min=x_min, x_max=x_max,
        y_min=y_min, y_max=y_max,
        gt_func=lambda x, y: geological_fold(
            x, y,
            z0=100,
            amplitude=50,
            wavelength_x=200,
            wavelength_y=150
        ),
        seed=42
    )

    # Interpolation
    z_pred_flat = rbf_interpolate(
        x_s, y_s, z_s,
        x_eval_flat, y_eval_flat,
        function="multiquadric",
        epsilon=1.0
    )

    z_pred = z_pred_flat.reshape(X_eval.shape)

    # Metrics
    print("RMSE:", rmse(Z_true_eval, z_pred))
    print("MAE:", mae(Z_true_eval, z_pred))

    # 2D Plots
    plot_surface(X_eval, Y_eval, Z_true_eval, "Ground Truth (Fold)")
    plot_surface(X_eval, Y_eval, z_pred, "Interpolated Surface (Fold)")
    plot_error_map(X_eval, Y_eval, z_pred - Z_true_eval, "Error Map (Fold)")

    # 3D Plots
    plot_surface_3d(X_eval, Y_eval, Z_true_eval, "Ground Truth 3D (Fold)")
    plot_surface_3d(X_eval, Y_eval, z_pred, "Interpolated 3D (Fold)")

if __name__ == "__main__":
    run_fold_experiment()
