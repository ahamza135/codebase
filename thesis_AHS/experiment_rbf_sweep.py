import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from thesis_AHS.ground_truth.ground_truth import flat_layer
from sampling import sample_uniform_grid, sample_random
from thesis_AHS.ground_truth.interpolation_rbf import rbf_interpolate
from metrics import rmse, mae


# ------------------------------------------------------------
# Local fold function
# Use this here so the sweep does not break if geological_fold
# is not defined in ground_truth.py yet.
# ------------------------------------------------------------
def geological_fold(
    x,
    y,
    z0=100.0,
    amplitude=50.0,
    wavelength_x=200.0,
    wavelength_y=150.0
):
    return (
        z0
        + amplitude * np.sin(2 * np.pi * x / wavelength_x)
        + 0.5 * amplitude * np.sin(2 * np.pi * y / wavelength_y)
    )


# ------------------------------------------------------------
# Extra sampling function: clustered sampling
# This simulates uneven / localized geological data.
# ------------------------------------------------------------
def sample_clustered(
    n_points,
    x_min,
    x_max,
    y_min,
    y_max,
    gt_func,
    seed=0,
    n_clusters=20,
    cluster_spread=80.0
):
    rng = np.random.default_rng(seed)

    centers_x = rng.uniform(x_min, x_max, n_clusters)
    centers_y = rng.uniform(y_min, y_max, n_clusters)

    points_per_cluster = n_points // n_clusters
    remainder = n_points % n_clusters

    xs = []
    ys = []

    for i in range(n_clusters):
        count = points_per_cluster
        if i < remainder:
            count += 1

        x_cluster = rng.normal(centers_x[i], cluster_spread, count)
        y_cluster = rng.normal(centers_y[i], cluster_spread, count)

        x_cluster = np.clip(x_cluster, x_min, x_max)
        y_cluster = np.clip(y_cluster, y_min, y_max)

        xs.append(x_cluster)
        ys.append(y_cluster)

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    z = gt_func(x, y)

    return x, y, z


# ------------------------------------------------------------
# Extra sampling function: borehole-style lines
# This makes vertical-ish sampling lines in map view.
# ------------------------------------------------------------
def sample_borehole_lines(
    n_points,
    x_min,
    x_max,
    y_min,
    y_max,
    gt_func,
    seed=0,
    n_lines=4,
    x_jitter=15.0
):
    rng = np.random.default_rng(seed)

    line_x_positions = np.linspace(x_min, x_max, n_lines + 2)[1:-1]

    points_per_line = n_points // n_lines
    remainder = n_points % n_lines

    xs = []
    ys = []

    for i, x_line in enumerate(line_x_positions):
        count = points_per_line
        if i < remainder:
            count += 1

        x_values = rng.normal(x_line, x_jitter, count)
        y_values = rng.uniform(y_min, y_max, count)

        x_values = np.clip(x_values, x_min, x_max)

        xs.append(x_values)
        ys.append(y_values)

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    z = gt_func(x, y)

    return x, y, z


# ------------------------------------------------------------
# One experiment run
# ------------------------------------------------------------
def run_single_rbf_experiment(
    scenario_name,
    gt_func,
    sampling_name,
    n_points,
    rbf_function,
    epsilon,
    smoothing,
    seed,
    x_min=0,
    x_max=1000,
    y_min=0,
    y_max=1000,
    nx=100,
    ny=100
):
    # Evaluation grid
    x_eval, y_eval, z_true_flat, X_eval, Y_eval, Z_true_eval = sample_uniform_grid(
        nx=nx,
        ny=ny,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        gt_func=gt_func
    )

    # Input sample points
    if sampling_name == "random":
        x_s, y_s, z_s = sample_random(
            n_points=n_points,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            gt_func=gt_func,
            seed=seed
        )

    elif sampling_name == "clustered":
        x_s, y_s, z_s = sample_clustered(
            n_points=n_points,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            gt_func=gt_func,
            seed=seed
        )

    elif sampling_name == "borehole_lines":
        x_s, y_s, z_s = sample_borehole_lines(
            n_points=n_points,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            gt_func=gt_func,
            seed=seed
        )

    else:
        raise ValueError(f"Unknown sampling type: {sampling_name}")

    # RBF interpolation
    z_pred_flat = rbf_interpolate(
        x_s,
        y_s,
        z_s,
        x_eval,
        y_eval,
        function=rbf_function,
        epsilon=epsilon,
        smoothing=smoothing
    )

    z_pred = z_pred_flat.reshape(X_eval.shape)

    # Metrics
    rmse_value = rmse(Z_true_eval, z_pred)
    mae_value = mae(Z_true_eval, z_pred)

    return {
        "scenario": scenario_name,
        "sampling": sampling_name,
        "n_points": n_points,
        "rbf_function": rbf_function,
        "epsilon": epsilon,
        "smoothing": smoothing,
        "seed": seed,
        "rmse": rmse_value,
        "mae": mae_value
    }


# ------------------------------------------------------------
# Main sweep
# ------------------------------------------------------------
def run_rbf_sweep():
    os.makedirs("results", exist_ok=True)

    scenarios = {
        "flat": lambda x, y: flat_layer(x, y, z0=100.0),
        "fold": lambda x, y: geological_fold(
            x,
            y,
            z0=100.0,
            amplitude=50.0,
            wavelength_x=200.0,
            wavelength_y=150.0
        )
    }

    sampling_types = [
        "random",
        "clustered",
        "borehole_lines"
    ]

    n_points_list = [
        20,
        50,
        100,
        150,
        300
    ]

    rbf_functions = [
        "multiquadric",
        "inverse",
        "linear",
        "thin_plate"
    ]

    epsilon_values = [
        0.1,
        1.0,
        10.0,
        50.0
    ]

    smoothing_values = [
        0.0,
        0.1,
        1.0,
        10.0
    ]

    seeds = [
        42
    ]

    results = []

    total_runs = (
        len(scenarios)
        * len(sampling_types)
        * len(n_points_list)
        * len(rbf_functions)
        * len(epsilon_values)
        * len(smoothing_values)
        * len(seeds)
    )

    run_counter = 0

    for (
        scenario_name,
        sampling_name,
        n_points,
        rbf_function,
        epsilon,
        smoothing,
        seed
    ) in itertools.product(
        scenarios.keys(),
        sampling_types,
        n_points_list,
        rbf_functions,
        epsilon_values,
        smoothing_values,
        seeds
    ):
        run_counter += 1

        print(
            f"[{run_counter}/{total_runs}] "
            f"scenario={scenario_name}, "
            f"sampling={sampling_name}, "
            f"n={n_points}, "
            f"function={rbf_function}, "
            f"epsilon={epsilon}, "
            f"smoothing={smoothing}"
        )

        try:
            result = run_single_rbf_experiment(
                scenario_name=scenario_name,
                gt_func=scenarios[scenario_name],
                sampling_name=sampling_name,
                n_points=n_points,
                rbf_function=rbf_function,
                epsilon=epsilon,
                smoothing=smoothing,
                seed=seed
            )

            result["status"] = "success"
            result["error_message"] = ""

        except Exception as error:
            result = {
                "scenario": scenario_name,
                "sampling": sampling_name,
                "n_points": n_points,
                "rbf_function": rbf_function,
                "epsilon": epsilon,
                "smoothing": smoothing,
                "seed": seed,
                "rmse": np.nan,
                "mae": np.nan,
                "status": "failed",
                "error_message": str(error)
            }

            print(f"FAILED: {error}")

        results.append(result)

    df = pd.DataFrame(results)

    output_csv = os.path.join("results", "rbf_sweep_results.csv")
    df.to_csv(output_csv, index=False)

    print("\nSweep finished.")
    print(f"Results saved to: {output_csv}")

    # Print best successful runs
    successful = df[df["status"] == "success"].copy()

    if len(successful) > 0:
        best_results = successful.sort_values("rmse").head(10)

        print("\nBest 10 runs by RMSE:")
        print(best_results[
            [
                "scenario",
                "sampling",
                "n_points",
                "rbf_function",
                "epsilon",
                "smoothing",
                "rmse",
                "mae"
            ]
        ])

        best_output_csv = os.path.join("results", "rbf_sweep_best_10.csv")
        best_results.to_csv(best_output_csv, index=False)
        print(f"Best results saved to: {best_output_csv}")

        make_summary_plot(successful)

    else:
        print("No successful runs. Python has chosen violence.")


# ------------------------------------------------------------
# Simple summary plot
# ------------------------------------------------------------
def make_summary_plot(df):
    os.makedirs("results/plots", exist_ok=True)

    # Best RMSE for each scenario and number of points
    grouped = (
        df.groupby(["scenario", "n_points"])["rmse"]
        .min()
        .reset_index()
    )

    for scenario in grouped["scenario"].unique():
        sub = grouped[grouped["scenario"] == scenario]

        plt.figure(figsize=(6, 5))
        plt.plot(sub["n_points"], sub["rmse"], marker="o")
        plt.xlabel("Number of sample points")
        plt.ylabel("Best RMSE")
        plt.title(f"Best RBF RMSE vs Sample Points ({scenario})")
        plt.grid(True)
        plt.tight_layout()

        output_path = os.path.join(
            "results",
            "plots",
            f"best_rmse_vs_points_{scenario}.png"
        )

        plt.savefig(output_path, dpi=300)
        plt.show()

        print(f"Plot saved to: {output_path}")


if __name__ == "__main__":
    run_rbf_sweep()