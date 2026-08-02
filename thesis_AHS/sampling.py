import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Old prototype sampling functions
# Kept so experiment_flat.py, experiment_fold.py, and old sweep files still run.
# ------------------------------------------------------------

def sample_uniform_grid(nx, ny, x_min, x_max, y_min, y_max, gt_func):
    """
    Create a regular 2D evaluation grid and evaluate a single-surface ground truth function.

    Used by old prototype experiments.
    """
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)

    X, Y = np.meshgrid(x, y)
    Z = gt_func(X, Y)

    return X.ravel(), Y.ravel(), Z.ravel(), X, Y, Z


def sample_random(n_points, x_min, x_max, y_min, y_max, gt_func, seed=0):
    """
    Randomly sample points from a single-surface ground truth function.

    Used by old prototype experiments.
    """
    rng = np.random.default_rng(seed)

    x = rng.uniform(x_min, x_max, n_points)
    y = rng.uniform(y_min, y_max, n_points)
    z = gt_func(x, y)

    return x, y, z


# ------------------------------------------------------------
# New WBGeo-compatible sampling functions
# These are for the corrected two-layer workflow.
# ------------------------------------------------------------

def sample_two_layer_surface_points(
    n_points,
    x_min,
    x_max,
    y_min,
    y_max,
    interface_func,
    seed=42,
    lower_name="rock1",
    upper_name="rock2"
):
    """
    Sample points from two geological interfaces and return a WBGeo-style surface_points_df.

    Output columns:
    X, Y, Z, formation
    """
    rng = np.random.default_rng(seed)

    x = rng.uniform(x_min, x_max, n_points)
    y = rng.uniform(y_min, y_max, n_points)

    lower_z, upper_z = interface_func(x, y)

    lower_df = pd.DataFrame({
        "X": x,
        "Y": y,
        "Z": lower_z,
        "formation": lower_name
    })

    upper_df = pd.DataFrame({
        "X": x,
        "Y": y,
        "Z": upper_z,
        "formation": upper_name
    })

    return pd.concat([lower_df, upper_df], ignore_index=True)


def create_simple_orientations_df(
    x=500.0,
    y=500.0,
    lower_z=400.0,
    upper_z=600.0,
    lower_name="rock1",
    upper_name="rock2"
):
    """
    Create a simple WBGeo-style orientation dataframe.

    For RBF these orientations are not used directly, but WBGeo input structure expects them.
    """
    return pd.DataFrame({
        "X": [x, x],
        "Y": [y, y],
        "Z": [upper_z, lower_z],
        "G_x": [0.0, 0.0],
        "G_y": [0.0, 0.0],
        "G_z": [1.0, 1.0],
        "formation": [upper_name, lower_name]
    })

def sample_two_layer_surface_points_by_method(
    sampling_method,
    x_min,
    x_max,
    y_min,
    y_max,
    interface_func,
    seed=42,
    lower_name="rock1",
    upper_name="rock2",
):
    """
    Create WBGeo-style surface points for two interfaces using different sampling methods.

        sampling_method:
        regular_sparse
        regular_dense
        irregular_sparse
        irregular_dense
        clustered_sparse
        one_side_sparse
    """
    rng = np.random.default_rng(seed)

    if sampling_method == "regular_sparse":
        n_axis = 5
        x = np.linspace(x_min, x_max, n_axis)
        y = np.linspace(y_min, y_max, n_axis)
        X, Y = np.meshgrid(x, y)
        x = X.ravel()
        y = Y.ravel()

    elif sampling_method == "regular_dense":
        n_axis = 15
        x = np.linspace(x_min, x_max, n_axis)
        y = np.linspace(y_min, y_max, n_axis)
        X, Y = np.meshgrid(x, y)
        x = X.ravel()
        y = Y.ravel()

    elif sampling_method == "irregular_sparse":
        n_points = 25
        x = rng.uniform(x_min, x_max, n_points)
        y = rng.uniform(y_min, y_max, n_points)

    elif sampling_method == "irregular_dense":
        n_points = 225
        x = rng.uniform(x_min, x_max, n_points)
        y = rng.uniform(y_min, y_max, n_points)

    elif sampling_method == "clustered_sparse":
        n_points = 40
        n_clusters = 2
        cluster_centers_x = rng.uniform(x_min + 150, x_max - 150, n_clusters)
        cluster_centers_y = rng.uniform(y_min + 150, y_max - 150, n_clusters)

        points_per_cluster = n_points // n_clusters
        x_list = []
        y_list = []

        for cx, cy in zip(cluster_centers_x, cluster_centers_y):
            x_cluster = rng.normal(cx, 80, points_per_cluster)
            y_cluster = rng.normal(cy, 80, points_per_cluster)
            x_list.append(x_cluster)
            y_list.append(y_cluster)

        x = np.clip(np.concatenate(x_list), x_min, x_max)
        y = np.clip(np.concatenate(y_list), y_min, y_max)

    elif sampling_method == "one_side_sparse":
        n_points = 35
        x = rng.uniform(x_min, x_min + 0.45 * (x_max - x_min), n_points)
        y = rng.uniform(y_min, y_max, n_points)

    else:
        raise ValueError(f"Unknown sampling method: {sampling_method}")

    lower_z, upper_z = interface_func(x, y)

    lower_df = pd.DataFrame({
        "X": x,
        "Y": y,
        "Z": lower_z,
        "formation": lower_name,
    })

    upper_df = pd.DataFrame({
        "X": x,
        "Y": y,
        "Z": upper_z,
        "formation": upper_name,
    })

    return pd.concat([lower_df, upper_df], ignore_index=True)
