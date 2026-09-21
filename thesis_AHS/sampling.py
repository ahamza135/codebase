import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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
# WBGeo-compatible sampling functions used by the Phase 1 workflow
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
    upper_name="rock2",
):
    """
    Sample the same random XY locations from two interfaces and return
    a WBGeo-style surface-points dataframe.
    """
    rng = np.random.default_rng(seed)

    x = rng.uniform(x_min, x_max, n_points)
    y = rng.uniform(y_min, y_max, n_points)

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


def create_simple_orientations_df(
    x=500.0,
    y=500.0,
    lower_z=400.0,
    upper_z=600.0,
    lower_name="rock1",
    upper_name="rock2",
):
    """
    Create the simple WBGeo orientation dataframe used by the RBF experiments.

    RBF does not use these orientations directly, but the WBGeo input structure
    still expects them.
    """
    return pd.DataFrame({
        "X": [x, x],
        "Y": [y, y],
        "Z": [upper_z, lower_z],
        "G_x": [0.0, 0.0],
        "G_y": [0.0, 0.0],
        "G_z": [1.0, 1.0],
        "formation": [upper_name, lower_name],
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
    Phase 1 sampling helper.

    The old named sampling cases are kept because the existing benchmark and
    comparison scripts still depend on them.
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

        cluster_centers_x = rng.uniform(
            x_min + 150,
            x_max - 150,
            n_clusters,
        )
        cluster_centers_y = rng.uniform(
            y_min + 150,
            y_max - 150,
            n_clusters,
        )

        points_per_cluster = n_points // n_clusters
        x_list = []
        y_list = []

        for cx, cy in zip(cluster_centers_x, cluster_centers_y):
            x_cluster = rng.normal(cx, 80, points_per_cluster)
            y_cluster = rng.normal(cy, 80, points_per_cluster)
            x_list.append(x_cluster)
            y_list.append(y_cluster)

        x = np.clip(
            np.concatenate(x_list),
            x_min,
            x_max,
        )
        y = np.clip(
            np.concatenate(y_list),
            y_min,
            y_max,
        )

    elif sampling_method == "one_side_sparse":
        n_points = 35
        x = rng.uniform(
            x_min,
            x_min + 0.45 * (x_max - x_min),
            n_points,
        )
        y = rng.uniform(
            y_min,
            y_max,
            n_points,
        )

    else:
        raise ValueError(
            f"Unknown sampling method: {sampling_method}"
        )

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

    return pd.concat(
        [lower_df, upper_df],
        ignore_index=True,
    )


# ------------------------------------------------------------
# Phase 2 sampling
#
# delta controls the spacing of the starting regular grid.
# sampling_sigma controls how much the regular points are moved.
# The actual displacement standard deviation is sampling_sigma * delta.
# ------------------------------------------------------------

def _reflect_into_bounds(values, lower, upper):
    """
    Reflect coordinates back into the model domain instead of clipping them.
    This avoids stacking several moved points directly on the boundary.
    """
    values = np.asarray(values, dtype=float)
    width = float(upper - lower)

    if width <= 0:
        raise ValueError("Upper bound must be larger than lower bound.")

    shifted = np.mod(values - lower, 2.0 * width)

    reflected = np.where(
        shifted <= width,
        shifted,
        2.0 * width - shifted,
    )

    return lower + reflected


def generate_perturbed_regular_xy(
    delta,
    sampling_sigma,
    x_min,
    x_max,
    y_min,
    y_max,
    seed=0,
):
    """
    Build a regular XY grid and perturb each point reproducibly.

    delta:
        spacing of the starting regular grid

    sampling_sigma:
        relative amount of random movement
        0.0 -> regular grid
        0.1 -> displacement std = 10% of delta
        0.5 -> displacement std = 50% of delta

    The same seed gives the same random directions for the same grid.
    """
    delta = float(delta)
    sampling_sigma = float(sampling_sigma)

    if delta <= 0:
        raise ValueError("delta must be greater than zero.")

    if sampling_sigma < 0:
        raise ValueError("sampling_sigma must be zero or greater.")

    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Sampling bounds are not valid.")

    # Keep delta as the actual spacing instead of converting it to a point count.
    x_axis = np.arange(
        x_min,
        x_max + 0.5 * delta,
        delta,
        dtype=float,
    )
    y_axis = np.arange(
        y_min,
        y_max + 0.5 * delta,
        delta,
        dtype=float,
    )

    x_axis = x_axis[x_axis <= x_max]
    y_axis = y_axis[y_axis <= y_max]

    if x_axis.size == 0 or y_axis.size == 0:
        raise ValueError(
            "delta is too large for the selected model domain."
        )

    X_regular, Y_regular = np.meshgrid(
        x_axis,
        y_axis,
        indexing="xy",
    )

    x_regular = X_regular.ravel()
    y_regular = Y_regular.ravel()

    displacement_std = sampling_sigma * delta

    if displacement_std == 0.0:
        x_perturbed = x_regular.copy()
        y_perturbed = y_regular.copy()

    else:
        rng = np.random.default_rng(seed)

        dx = rng.normal(
            0.0,
            displacement_std,
            size=x_regular.size,
        )
        dy = rng.normal(
            0.0,
            displacement_std,
            size=y_regular.size,
        )

        x_perturbed = _reflect_into_bounds(
            x_regular + dx,
            x_min,
            x_max,
        )
        y_perturbed = _reflect_into_bounds(
            y_regular + dy,
            y_min,
            y_max,
        )

    return (
        x_regular,
        y_regular,
        x_perturbed,
        y_perturbed,
    )


def sample_two_layer_surface_points_perturbed_grid(
    delta,
    sampling_sigma,
    x_min,
    x_max,
    y_min,
    y_max,
    interface_func,
    seed=0,
    lower_name="rock1",
    upper_name="rock2",
):
    """
    Create WBGeo surface points from the perturbed regular grid.

    The XY points are moved first and Z is then recalculated from the
    analytical interfaces at the new positions. This changes the sampling
    geometry without adding artificial vertical measurement error.
    """
    (
        _,
        _,
        x,
        y,
    ) = generate_perturbed_regular_xy(
        delta=delta,
        sampling_sigma=sampling_sigma,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        seed=seed,
    )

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

    return pd.concat(
        [lower_df, upper_df],
        ignore_index=True,
    )


# ------------------------------------------------------------
# Sampling previews
# These are for checking delta and sampling_sigma visually before Morris.
# ------------------------------------------------------------

def plot_perturbed_sampling_2d(
    delta,
    sampling_sigma,
    x_min,
    x_max,
    y_min,
    y_max,
    seed=0,
    output_path=None,
    show_plot=True,
):
    """
    Compare the original regular XY positions with the perturbed positions.
    Lines show the displacement of each point.
    """
    (
        x_regular,
        y_regular,
        x_perturbed,
        y_perturbed,
    ) = generate_perturbed_regular_xy(
        delta=delta,
        sampling_sigma=sampling_sigma,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        seed=seed,
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    for x0, y0, x1, y1 in zip(
        x_regular,
        y_regular,
        x_perturbed,
        y_perturbed,
    ):
        ax.plot(
            [x0, x1],
            [y0, y1],
            linewidth=0.6,
            alpha=0.35,
        )

    ax.scatter(
        x_regular,
        y_regular,
        s=30,
        marker="o",
        facecolors="none",
        label="Original regular grid",
    )

    ax.scatter(
        x_perturbed,
        y_perturbed,
        s=35,
        marker="x",
        label="Perturbed points",
    )

    ax.set_title(
        (
            "Sampling pattern\n"
            f"delta = {delta:g}, "
            f"sampling_sigma = {sampling_sigma:g}, "
            f"seed = {seed}"
        )
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    plt.tight_layout()

    if output_path is not None:
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

    if show_plot:
        plt.show(block=True)

    plt.close(fig)


def plot_perturbed_sampling_3d(
    delta,
    sampling_sigma,
    x_min,
    x_max,
    y_min,
    y_max,
    interface_func,
    seed=0,
    lower_name="rock1",
    upper_name="rock2",
    output_path=None,
    show_plot=True,
):
    """
    Show the perturbed points on both analytical interfaces in 3D.

    This is only a sampling check; no WBGeo interpolation is run here.
    """
    (
        _,
        _,
        x,
        y,
    ) = generate_perturbed_regular_xy(
        delta=delta,
        sampling_sigma=sampling_sigma,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        seed=seed,
    )

    lower_z, upper_z = interface_func(x, y)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        x,
        y,
        lower_z,
        s=28,
        label=lower_name,
        depthshade=False,
    )

    ax.scatter(
        x,
        y,
        upper_z,
        s=28,
        label=upper_name,
        depthshade=False,
    )

    ax.set_title(
        (
            "Perturbed sampling on analytical interfaces\n"
            f"delta = {delta:g}, "
            f"sampling_sigma = {sampling_sigma:g}, "
            f"seed = {seed}"
        )
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.view_init(
        elev=25,
        azim=-130,
    )

    ax.legend(frameon=False)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()

    if output_path is not None:
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

    if show_plot:
        plt.show(block=True)

    plt.close(fig)
