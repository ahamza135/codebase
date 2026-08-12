# %%
# Imports

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid
from core.object_components import InputData_StructuralElements
from core.structural_modeling_components import general

from thesis_AHS.ground_truth.ground_truth import (
    sinfold_two_layer_interfaces,
    two_layer_lithology_block,
)
from thesis_AHS.sampling import (
    sample_two_layer_surface_points_by_method,
    create_simple_orientations_df,
)
from thesis_AHS.metrics import (
    rmse,
    mae,
    quality_match_percent,
    lithology_match_percent,
)


# %%
# Experiment settings

RESULTS_DIR = "results"

GRID_EXTENT = (0, 1000, 0, 1000, 0, 1000)
GRID_RESOLUTION = (50, 50, 50)

TOLERANCE = 10.0

SCENARIOS = {
    "flat": {
        "label": "Flat layercake",
        "z0": 400.0,
        "thickness": 200.0,
        "amplitude": 0.0,
        "wavelength": 1000.0,
        "complexity": "flat",
    },
    "gentle_fold": {
        "label": "Gentle fold",
        "z0": 400.0,
        "thickness": 200.0,
        "amplitude": 80.0,
        "wavelength": 1000.0,
        "complexity": "gentle folding",
    },
    "tight_fold": {
        "label": "Tight fold",
        "z0": 400.0,
        "thickness": 200.0,
        "amplitude": 140.0,
        "wavelength": 600.0,
        "complexity": "tight folding",
    },
}

SAMPLING_METHODS = [
    "regular_dense",
    "irregular_dense",
    "irregular_sparse",
    "one_side_sparse",
]

SAMPLING_LABELS = {
    "regular_dense": "Regular dense",
    "irregular_dense": "Irregular dense",
    "irregular_sparse": "Irregular sparse",
    "one_side_sparse": "One-side sparse",
}

KERNELS = [
    "default",
    "linear",
    "cubic",
]

KERNEL_LABELS = {
    "default": "Default kernel",
    "linear": "Linear kernel",
    "cubic": "Cubic kernel",
}

SEEDS = [0, 1, 2, 3, 4]

PLOT_SEED = 0

CREATE_2D_PLOTS = True
CREATE_3D_PLOTS = True
SHOW_PLOTS = False

# Downsample 3D surfaces to keep figures clean and light.
PLOT_3D_SURFACE_STEP = 3


# %%
# RBF and WBGeo helper functions

def apply_rbf_kernel(group, kernel_name, rbf_params=None):
    """
    Apply RBF interpolation settings.

    Phase 1:
        rbf_params=None keeps the existing benchmark behaviour.

    Phase 2:
        rbf_params can provide custom numerical RBF parameters,
        for example smoothing, epsilon, and neighbors.
    """
    # Custom parameter mode for sensitivity analysis.
    if rbf_params is not None:
        params = {
            "kernel": kernel_name,
            "smoothing": 0.05,
            "epsilon": None,
            "neighbors": None,
        }

        params.update(rbf_params)

        group.configure_interpolation_params(**params)

        print(f"Applied custom RBF parameters: {kernel_name}")
        print(group.get_interpolation_params())
        return

    # Existing Phase 1 behaviour.
    if kernel_name == "default":
        print("Using WBGeo default RBF parameters.")
        return

    group.configure_interpolation_params(
        kernel=kernel_name,
        smoothing=0.05,
        epsilon=None,
        neighbors=None,
    )

    print(f"Applied RBF kernel: {kernel_name}")
    print(group.get_interpolation_params())


def get_group_by_name(frame, group_name):
    """
    Return a structural group from a WBGeo structural frame by name.
    """
    for group in frame.structural_groups:
        if group.name == group_name:
            return group

    raise ValueError(f"Group not found: {group_name}")


# %%
# Evaluation functions

def extract_interface_z_from_scalar_field(scalar_field, target_scalar_value, grid):
    """
    Extract predicted interface Z by finding, for each X-Y column,
    the Z level where the scalar field is closest to the target scalar value.
    """
    z_axis = np.asarray(grid.gridz)
    nx, ny, nz = scalar_field.shape

    predicted_z = np.zeros((nx, ny), dtype=float)

    for ix in range(nx):
        for iy in range(ny):
            profile = scalar_field[ix, iy, :]
            iz = np.argmin(np.abs(profile - target_scalar_value))
            predicted_z[ix, iy] = z_axis[iz]

    return predicted_z


def evaluate_result_against_ground_truth(result, grid, interface_func, tolerance):
    """
    Compare reconstructed rock1/rock2 interfaces and lithology volume
    with the analytical ground truth.
    """
    frame = result.structural_frame
    group = get_group_by_name(frame, "Strat_Series1")

    scalar_field = group.get_scalar_field()

    scalar_values = {
        elem.name: elem.get_scalar_value()
        for elem in group.structural_elements
    }

    x_axis = np.asarray(grid.gridx)
    y_axis = np.asarray(grid.gridy)
    X, Y = np.meshgrid(x_axis, y_axis, indexing="ij")

    true_lower, true_upper = interface_func(X, Y)

    pred_lower = extract_interface_z_from_scalar_field(
        scalar_field,
        scalar_values["rock1"],
        grid,
    )

    pred_upper = extract_interface_z_from_scalar_field(
        scalar_field,
        scalar_values["rock2"],
        grid,
    )

    metrics = {
        "rmse_lower": rmse(true_lower, pred_lower),
        "mae_lower": mae(true_lower, pred_lower),
        "quality_lower_percent": quality_match_percent(
            true_lower,
            pred_lower,
            tolerance,
        ),
        "rmse_upper": rmse(true_upper, pred_upper),
        "mae_upper": mae(true_upper, pred_upper),
        "quality_upper_percent": quality_match_percent(
            true_upper,
            pred_upper,
            tolerance,
        ),
    }

    metrics["quality_mean_percent"] = (
        metrics["quality_lower_percent"] + metrics["quality_upper_percent"]
    ) / 2.0

    # Analytical 3D lithology ground truth.
    # The IDs are taken from the WBGeo structural elements so the comparison
    # uses the same lithology labels as the predicted lithology block.
    element_ids = {
        elem.name: elem.id
        for elem in group.structural_elements
    }

    true_lithology = two_layer_lithology_block(
        x_axis=np.asarray(grid.gridx),
        y_axis=np.asarray(grid.gridy),
        z_axis=np.asarray(grid.gridz),
        interface_func=interface_func,
        below_value=0,
        middle_value=element_ids["rock1"],
        above_value=element_ids["rock2"],
    )

    if hasattr(frame, "get_LithBlock"):
        predicted_lithology = frame.get_LithBlock()
    else:
        predicted_lithology = getattr(frame, "lith_block", None)

    if predicted_lithology is None:
        raise ValueError("WBGeo did not return a lithology block.")

    predicted_lithology = np.asarray(predicted_lithology)

    metrics["lithology_match_percent"] = lithology_match_percent(
        true_lithology,
        predicted_lithology,
    )

    surfaces = {
        "X": X,
        "Y": Y,
        "true_lower": true_lower,
        "true_upper": true_upper,
        "pred_lower": pred_lower,
        "pred_upper": pred_upper,
    }

    return metrics, surfaces


# %%
# Single-case runner

def run_single_case(
    scenario_name,
    sampling_method,
    kernel_name,
    seed=42,
    verbose=False,
    rbf_params=None,
):
    """
    Run one WBGeo interpolation case:
    one scenario + one sampling method + one RBF kernel.
    """
    scenario = SCENARIOS[scenario_name]

    print("\n" + "=" * 80)
    print(f"Scenario: {scenario_name}")
    print(f"Sampling method: {sampling_method}")
    print(f"Kernel: {kernel_name}")
    print(f"Seed: {seed}")
    print("=" * 80)

    x_min, x_max, y_min, y_max, z_min, z_max = GRID_EXTENT

    grid = RegularGrid(
        extent=GRID_EXTENT,
        resolution=GRID_RESOLUTION,
    )

    interface_func = lambda x, y: sinfold_two_layer_interfaces(
        x,
        y,
        z0=scenario["z0"],
        thickness=scenario["thickness"],
        amplitude=scenario["amplitude"],
        wavelength=scenario["wavelength"],
    )

    surface_points_df = sample_two_layer_surface_points_by_method(
        sampling_method=sampling_method,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        interface_func=interface_func,
        seed=seed,
        lower_name="rock1",
        upper_name="rock2",
    )

    orientations_df = create_simple_orientations_df(
        lower_z=scenario["z0"],
        upper_z=scenario["z0"] + scenario["thickness"],
        lower_name="rock1",
        upper_name="rock2",
    )

    data_elements = InputData_StructuralElements(
        name=f"{scenario_name}_{sampling_method}_{kernel_name}_seed{seed}",
        mapping_object={"Strat_Series1": ("rock2", "rock1")},
        surface_points=surface_points_df,
        orientations=orientations_df,
    )

    frame = general.build_structural_frame(
        input_data_elements=data_elements,
        grid=grid,
    )

    group = get_group_by_name(frame, "Strat_Series1")
    group.set_interpolation_method("Radial Basis Function")

    apply_rbf_kernel(
        group,
        kernel_name,
        rbf_params=rbf_params,
    )

    result = general.compute_structural_model(
        frame,
        extract_meshes=False,
        verbose=verbose,
    )

    metrics, surfaces = evaluate_result_against_ground_truth(
        result=result,
        grid=grid,
        interface_func=interface_func,
        tolerance=TOLERANCE,
    )

    return {
        "scenario": scenario_name,
        "scenario_label": scenario["label"],
        "complexity": scenario["complexity"],
        "sampling_method": sampling_method,
        "kernel": kernel_name,
        "seed": seed,
        "tolerance": TOLERANCE,
        **metrics,
    }, surfaces, surface_points_df


# %%
# Plotting functions

def plot_comparison(
    all_surfaces,
    all_surface_points,
    results_df,
    scenario_label,
    output_path,
    show_plot=False,
):
    """
    Plot 4 sampling methods x 3 kernels as clean X-Z cross-sections.

    Rows = sampling methods
    Columns = RBF kernels
    """
    fig, axes = plt.subplots(
        nrows=len(SAMPLING_METHODS),
        ncols=len(KERNELS),
        figsize=(14, 11),
        sharex=True,
        sharey=True,
    )

    for row, sampling_method in enumerate(SAMPLING_METHODS):
        for col, kernel in enumerate(KERNELS):
            ax = axes[row, col]

            key = (sampling_method, kernel)
            surfaces = all_surfaces[key]
            points = all_surface_points[key]

            X = surfaces["X"]
            true_lower = surfaces["true_lower"]
            true_upper = surfaces["true_upper"]
            pred_lower = surfaces["pred_lower"]
            pred_upper = surfaces["pred_upper"]

            # Middle Y cross-section
            mid_y = X.shape[1] // 2
            x_line = X[:, mid_y]

            # Ground truth interfaces
            ax.plot(
                x_line,
                true_lower[:, mid_y],
                color="black",
                linewidth=2.2,
                label="Ground truth lower",
            )
            ax.plot(
                x_line,
                true_upper[:, mid_y],
                color="dimgray",
                linewidth=2.2,
                label="Ground truth upper",
            )

            # Predicted interfaces
            ax.plot(
                x_line,
                pred_lower[:, mid_y],
                color="#1f77b4",
                linestyle="--",
                linewidth=1.8,
                label="Predicted lower",
            )
            ax.plot(
                x_line,
                pred_upper[:, mid_y],
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.8,
                label="Predicted upper",
            )

            # Sample points projected into X-Z view
            ax.scatter(
                points["X"],
                points["Z"],
                s=9,
                color="tab:green",
                alpha=0.25,
                edgecolors="none",
                label="Input samples",
            )

            # Quality match values for the representative seed
            row_match = results_df[
                (results_df["sampling_method"] == sampling_method)
                & (results_df["kernel"] == kernel)
            ].iloc[0]

            interface_match = row_match["quality_mean_percent"]
            lithology_match = row_match["lithology_match_percent"]

            ax.text(
                0.03,
                0.95,
                f"Interface: {interface_match:.1f}%\nLithology: {lithology_match:.1f}%",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="white",
                    edgecolor="lightgray",
                    alpha=0.9,
                ),
            )

            # Column titles only on top row
            if row == 0:
                ax.set_title(
                    KERNEL_LABELS[kernel],
                    fontsize=12,
                    fontweight="bold",
                    pad=12,
                )

            # Row labels only on left column
            if col == 0:
                ax.set_ylabel(
                    f"{SAMPLING_LABELS[sampling_method]}\nZ",
                    fontsize=11,
                    fontweight="bold",
                )
            else:
                ax.set_ylabel("")

            # X label only bottom row
            if row == len(SAMPLING_METHODS) - 1:
                ax.set_xlabel("X", fontsize=11)

            ax.grid(True, alpha=0.25, linewidth=0.6)
            ax.tick_params(axis="both", labelsize=9)

    # One shared legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=10,
    )

    fig.suptitle(
        f"{scenario_label}: Sampling and Kernel Effects on RBF Reconstruction",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )

    fig.text(
        0.5,
        0.945,
        "X-Z cross-section comparison of analytical ground truth and WBGeo RBF reconstruction",
        ha="center",
        fontsize=11,
    )

    plt.tight_layout(rect=[0.04, 0.08, 1.0, 0.93])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    if show_plot:
        plt.show(block=True)

    plt.close(fig)


# %%
# 3D plotting functions

def plot_comparison_3d(
    all_surfaces,
    all_surface_points,
    results_df,
    scenario_label,
    output_path,
    surface_step=PLOT_3D_SURFACE_STEP,
    show_plot=False,
):
    """
    Plot 4 sampling methods x 3 kernels as clean 3D interface comparisons.

    The 3D figure shows:
        - analytical ground-truth interfaces as translucent surfaces
        - predicted interfaces as wireframes
        - sampled input points as small 3D markers

    Rows = sampling methods
    Columns = RBF kernels
    """
    fig = plt.figure(figsize=(16, 13))

    for row, sampling_method in enumerate(SAMPLING_METHODS):
        for col, kernel in enumerate(KERNELS):
            panel_index = row * len(KERNELS) + col + 1
            ax = fig.add_subplot(
                len(SAMPLING_METHODS),
                len(KERNELS),
                panel_index,
                projection="3d",
            )

            key = (sampling_method, kernel)
            surfaces = all_surfaces[key]
            points = all_surface_points[key]

            X = surfaces["X"]
            Y = surfaces["Y"]
            true_lower = surfaces["true_lower"]
            true_upper = surfaces["true_upper"]
            pred_lower = surfaces["pred_lower"]
            pred_upper = surfaces["pred_upper"]

            # Downsample surfaces to avoid clutter and heavy rendering.
            Xs = X[::surface_step, ::surface_step]
            Ys = Y[::surface_step, ::surface_step]
            true_lower_s = true_lower[::surface_step, ::surface_step]
            true_upper_s = true_upper[::surface_step, ::surface_step]
            pred_lower_s = pred_lower[::surface_step, ::surface_step]
            pred_upper_s = pred_upper[::surface_step, ::surface_step]

            # Ground-truth surfaces
            ax.plot_surface(
                Xs,
                Ys,
                true_lower_s,
                color="lightgray",
                alpha=0.35,
                linewidth=0,
                antialiased=True,
                shade=True,
            )
            ax.plot_surface(
                Xs,
                Ys,
                true_upper_s,
                color="silver",
                alpha=0.28,
                linewidth=0,
                antialiased=True,
                shade=True,
            )

            # Predicted wireframes
            ax.plot_wireframe(
                Xs,
                Ys,
                pred_lower_s,
                color="#1f77b4",
                linewidth=0.8,
                rstride=1,
                cstride=1,
                alpha=0.9,
            )
            ax.plot_wireframe(
                Xs,
                Ys,
                pred_upper_s,
                color="#ff7f0e",
                linewidth=0.8,
                rstride=1,
                cstride=1,
                alpha=0.9,
            )

            # Input samples
            ax.scatter(
                points["X"],
                points["Y"],
                points["Z"],
                s=8,
                color="tab:green",
                alpha=0.35,
                depthshade=False,
            )

            row_match = results_df[
                (results_df["sampling_method"] == sampling_method)
                & (results_df["kernel"] == kernel)
            ].iloc[0]

            interface_match = row_match["quality_mean_percent"]
            lithology_match = row_match["lithology_match_percent"]

            if row == 0:
                ax.set_title(
                    KERNEL_LABELS[kernel],
                    fontsize=11,
                    fontweight="bold",
                    pad=10,
                )

            if col == 0:
                ax.text2D(
                    -0.18,
                    0.5,
                    SAMPLING_LABELS[sampling_method],
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=10,
                    fontweight="bold",
                )

            ax.text2D(
                0.03,
                0.93,
                f"Interface: {interface_match:.1f}%\nLithology: {lithology_match:.1f}%",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor="white",
                    edgecolor="lightgray",
                    alpha=0.9,
                ),
            )

            ax.set_xlabel("X", fontsize=8, labelpad=-1)
            ax.set_ylabel("Y", fontsize=8, labelpad=-1)
            ax.set_zlabel("Z", fontsize=8, labelpad=-1)

            ax.set_xlim(GRID_EXTENT[0], GRID_EXTENT[1])
            ax.set_ylim(GRID_EXTENT[2], GRID_EXTENT[3])
            ax.set_zlim(GRID_EXTENT[4], GRID_EXTENT[5])

            ax.view_init(elev=23, azim=-128)
            ax.tick_params(axis="both", labelsize=7, pad=0)

            try:
                ax.set_box_aspect((1.0, 1.0, 0.65))
            except Exception:
                pass

            ax.grid(True, alpha=0.2)

    legend_handles = [
        Patch(facecolor="lightgray", edgecolor="lightgray", alpha=0.35, label="Ground truth lower"),
        Patch(facecolor="silver", edgecolor="silver", alpha=0.28, label="Ground truth upper"),
        Line2D([0], [0], color="#1f77b4", linewidth=1.8, label="Predicted lower"),
        Line2D([0], [0], color="#ff7f0e", linewidth=1.8, label="Predicted upper"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="tab:green",
            markersize=6,
            alpha=0.55,
            label="Input samples",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=10,
    )

    fig.suptitle(
        f"{scenario_label}: 3D Ground Truth and WBGeo RBF Reconstruction",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )

    fig.text(
        0.5,
        0.952,
        "Translucent surfaces show analytical ground truth; wireframes show reconstructed interfaces",
        ha="center",
        fontsize=11,
    )

    plt.tight_layout(rect=[0.03, 0.08, 1.0, 0.93])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    if show_plot:
        plt.show(block=True)

    plt.close(fig)

# %%
# Single-case plotting functions

def plot_single_case_2d(
    surfaces,
    surface_points_df,
    metrics_row,
    scenario_label,
    sampling_method,
    kernel_name,
    output_path,
    show_plot=False,
):
    """
    Plot one individual case as a clean 2D X-Z cross-section.
    """
    X = surfaces["X"]
    true_lower = surfaces["true_lower"]
    true_upper = surfaces["true_upper"]
    pred_lower = surfaces["pred_lower"]
    pred_upper = surfaces["pred_upper"]

    mid_y = X.shape[1] // 2
    x_line = X[:, mid_y]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        x_line,
        true_lower[:, mid_y],
        color="black",
        linewidth=2.4,
        label="Ground truth lower",
    )
    ax.plot(
        x_line,
        true_upper[:, mid_y],
        color="dimgray",
        linewidth=2.4,
        label="Ground truth upper",
    )

    ax.plot(
        x_line,
        pred_lower[:, mid_y],
        color="#1f77b4",
        linestyle="--",
        linewidth=2.0,
        label="Predicted lower",
    )
    ax.plot(
        x_line,
        pred_upper[:, mid_y],
        color="#ff7f0e",
        linestyle="--",
        linewidth=2.0,
        label="Predicted upper",
    )

    ax.scatter(
        surface_points_df["X"],
        surface_points_df["Z"],
        s=14,
        color="tab:green",
        alpha=0.35,
        edgecolors="none",
        label="Input samples",
    )

    interface_match = metrics_row["quality_mean_percent"]
    lithology_match = metrics_row["lithology_match_percent"]

    ax.text(
        0.03,
        0.95,
        f"Interface match: {interface_match:.1f}%\nLithology match: {lithology_match:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="lightgray",
            alpha=0.95,
        ),
    )

    ax.set_title(
        f"{scenario_label} | {SAMPLING_LABELS[sampling_method]} | {KERNEL_LABELS[kernel_name]}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    if show_plot:
        plt.show(block=True)

    plt.close(fig)


def plot_single_case_3d(
    surfaces,
    surface_points_df,
    metrics_row,
    scenario_label,
    sampling_method,
    kernel_name,
    output_path,
    surface_step=PLOT_3D_SURFACE_STEP,
    show_plot=False,
):
    """
    Plot one individual case as a clean 3D ground-truth vs prediction figure.
    """
    X = surfaces["X"]
    Y = surfaces["Y"]
    true_lower = surfaces["true_lower"]
    true_upper = surfaces["true_upper"]
    pred_lower = surfaces["pred_lower"]
    pred_upper = surfaces["pred_upper"]

    Xs = X[::surface_step, ::surface_step]
    Ys = Y[::surface_step, ::surface_step]
    true_lower_s = true_lower[::surface_step, ::surface_step]
    true_upper_s = true_upper[::surface_step, ::surface_step]
    pred_lower_s = pred_lower[::surface_step, ::surface_step]
    pred_upper_s = pred_upper[::surface_step, ::surface_step]

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(
        Xs,
        Ys,
        true_lower_s,
        color="lightgray",
        alpha=0.35,
        linewidth=0,
        antialiased=True,
        shade=True,
    )
    ax.plot_surface(
        Xs,
        Ys,
        true_upper_s,
        color="silver",
        alpha=0.28,
        linewidth=0,
        antialiased=True,
        shade=True,
    )

    ax.plot_wireframe(
        Xs,
        Ys,
        pred_lower_s,
        color="#1f77b4",
        linewidth=0.9,
        rstride=1,
        cstride=1,
        alpha=0.9,
    )
    ax.plot_wireframe(
        Xs,
        Ys,
        pred_upper_s,
        color="#ff7f0e",
        linewidth=0.9,
        rstride=1,
        cstride=1,
        alpha=0.9,
    )

    ax.scatter(
        surface_points_df["X"],
        surface_points_df["Y"],
        surface_points_df["Z"],
        s=12,
        color="tab:green",
        alpha=0.4,
        depthshade=False,
    )

    interface_match = metrics_row["quality_mean_percent"]
    lithology_match = metrics_row["lithology_match_percent"]

    ax.text2D(
        0.03,
        0.95,
        f"Interface match: {interface_match:.1f}%\nLithology match: {lithology_match:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="lightgray",
            alpha=0.95,
        ),
    )

    ax.set_title(
        f"{scenario_label} | {SAMPLING_LABELS[sampling_method]} | {KERNEL_LABELS[kernel_name]}",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel("X", labelpad=4)
    ax.set_ylabel("Y", labelpad=4)
    ax.set_zlabel("Z", labelpad=4)

    ax.set_xlim(GRID_EXTENT[0], GRID_EXTENT[1])
    ax.set_ylim(GRID_EXTENT[2], GRID_EXTENT[3])
    ax.set_zlim(GRID_EXTENT[4], GRID_EXTENT[5])

    ax.view_init(elev=25, azim=-130)

    try:
        ax.set_box_aspect((1.0, 1.0, 0.65))
    except Exception:
        pass

    legend_handles = [
        Patch(facecolor="lightgray", edgecolor="lightgray", alpha=0.35, label="Ground truth lower"),
        Patch(facecolor="silver", edgecolor="silver", alpha=0.28, label="Ground truth upper"),
        Line2D([0], [0], color="#1f77b4", linewidth=2.0, label="Predicted lower"),
        Line2D([0], [0], color="#ff7f0e", linewidth=2.0, label="Predicted upper"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="tab:green",
            markersize=7,
            alpha=0.55,
            label="Input samples",
        ),
    ]

    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    if show_plot:
        plt.show(block=True)

    plt.close(fig)


def run_and_plot_single_case(
    scenario_name="gentle_fold",
    sampling_method="irregular_sparse",
    kernel_name="default",
    seed=0,
    create_2d_plot=True,
    create_3d_plot=True,
    show_plots=SHOW_PLOTS,
):
    """
    Run and plot one individual experiment case.

    This is useful for detailed inspection of one scenario/sampling/kernel/seed
    combination without running the full comparison grid.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    metrics_row, surfaces, surface_points_df = run_single_case(
        scenario_name=scenario_name,
        sampling_method=sampling_method,
        kernel_name=kernel_name,
        seed=seed,
        verbose=False,
    )

    scenario_label = SCENARIOS[scenario_name]["label"]

    base_name = (
        f"phase1_single_{scenario_name}_"
        f"{sampling_method}_{kernel_name}_seed{seed}"
    )

    if create_2d_plot:
        output_2d_path = os.path.join(
            RESULTS_DIR,
            f"{base_name}_2d.png",
        )

        plot_single_case_2d(
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            metrics_row=metrics_row,
            scenario_label=scenario_label,
            sampling_method=sampling_method,
            kernel_name=kernel_name,
            output_path=output_2d_path,
            show_plot=show_plots,
        )

        print("\nSingle-case 2D plot saved to:")
        print(output_2d_path)

    if create_3d_plot:
        output_3d_path = os.path.join(
            RESULTS_DIR,
            f"{base_name}_3d.png",
        )

        plot_single_case_3d(
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            metrics_row=metrics_row,
            scenario_label=scenario_label,
            sampling_method=sampling_method,
            kernel_name=kernel_name,
            output_path=output_3d_path,
            surface_step=PLOT_3D_SURFACE_STEP,
            show_plot=show_plots,
        )

        print("\nSingle-case 3D plot saved to:")
        print(output_3d_path)

    print("\nSingle-case metrics:")
    print(pd.Series(metrics_row))

    return metrics_row, surfaces, surface_points_df


# %%
# Debug runners

def run_debug_single_case():
    """
    Run one small test case without running the full benchmark.
    Useful for checking whether the workflow still works after edits.
    """
    metrics_row, surfaces, surface_points_df = run_single_case(
        scenario_name="gentle_fold",
        sampling_method="irregular_sparse",
        kernel_name="default",
        seed=0,
        verbose=False,
    )

    print("\nDebug single-case metrics:")
    print(pd.Series(metrics_row))

    return metrics_row, surfaces, surface_points_df


def run_one_scenario(
    scenario_name,
    seeds=None,
    plot_seed=PLOT_SEED,
    create_plot=True,
    create_2d_plot=CREATE_2D_PLOTS,
    create_3d_plot=CREATE_3D_PLOTS,
    show_plots=SHOW_PLOTS,
):
    """
    Run all sampling methods and kernels for one scenario.

    This is useful when testing one scenario independently instead of running
    the full Phase 1 benchmark suite.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if seeds is None:
        seeds = SEEDS

    # Backward-compatible switch:
    # create_plot=False disables both 2D and 3D diagnostic figures.
    if not create_plot:
        create_2d_plot = False
        create_3d_plot = False

    scenario = SCENARIOS[scenario_name]

    print("\n" + "#" * 90)
    print(f"Running scenario: {scenario_name} ({scenario['label']})")
    print("#" * 90)

    scenario_rows = []
    all_surfaces = {}
    all_surface_points = {}
    plot_rows = []

    for sampling_method in SAMPLING_METHODS:
        for kernel in KERNELS:
            for seed in seeds:
                metrics_row, surfaces, surface_points_df = run_single_case(
                    scenario_name=scenario_name,
                    sampling_method=sampling_method,
                    kernel_name=kernel,
                    seed=seed,
                    verbose=False,
                )

                scenario_rows.append(metrics_row)

                # Keep only one seed for visualization.
                if seed == plot_seed:
                    plot_rows.append(metrics_row)
                    all_surfaces[(sampling_method, kernel)] = surfaces
                    all_surface_points[(sampling_method, kernel)] = surface_points_df

    scenario_plot_df = pd.DataFrame(plot_rows)

    if create_2d_plot:
        plot_2d_path = os.path.join(
            RESULTS_DIR,
            f"phase1_{scenario_name}_sampling_kernel_lithology_2d_seed{plot_seed}.png",
        )

        plot_comparison(
            all_surfaces=all_surfaces,
            all_surface_points=all_surface_points,
            results_df=scenario_plot_df,
            scenario_label=scenario["label"],
            output_path=plot_2d_path,
            show_plot=show_plots,
        )

        print("\n2D scenario plot saved to:")
        print(plot_2d_path)

    if create_3d_plot:
        plot_3d_path = os.path.join(
            RESULTS_DIR,
            f"phase1_{scenario_name}_sampling_kernel_lithology_3d_seed{plot_seed}.png",
        )

        plot_comparison_3d(
            all_surfaces=all_surfaces,
            all_surface_points=all_surface_points,
            results_df=scenario_plot_df,
            scenario_label=scenario["label"],
            output_path=plot_3d_path,
            surface_step=PLOT_3D_SURFACE_STEP,
            show_plot=show_plots,
        )

        print("\n3D scenario plot saved to:")
        print(plot_3d_path)

    return scenario_rows


# %%
# Full Phase 1 benchmark runner

def run_sampling_kernel_experiment():
    """
    Run the full Phase 1 benchmark suite:
    scenarios x sampling methods x kernels x seeds.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_rows = []

    for scenario_name in SCENARIOS:
        scenario_rows = run_one_scenario(
            scenario_name=scenario_name,
            seeds=SEEDS,
            plot_seed=PLOT_SEED,
            create_plot=True,
            create_2d_plot=CREATE_2D_PLOTS,
            create_3d_plot=CREATE_3D_PLOTS,
            show_plots=SHOW_PLOTS,
        )

        all_rows.extend(scenario_rows)

    all_results_df = pd.DataFrame(all_rows)

    all_results_path = os.path.join(
        RESULTS_DIR,
        "phase1_benchmark_suite_results_all_seeds.csv",
    )
    all_results_df.to_csv(all_results_path, index=False)

    summary_columns = [
        "lithology_match_percent",
        "quality_mean_percent",
        "rmse_lower",
        "rmse_upper",
        "mae_lower",
        "mae_upper",
    ]

    summary_df = (
        all_results_df
        .groupby(
            [
                "scenario",
                "scenario_label",
                "complexity",
                "sampling_method",
                "kernel",
            ],
            as_index=False,
        )[summary_columns]
        .agg(["mean", "std"])
    )

    # Flatten column names after aggregation.
    summary_df.columns = [
        "_".join(col).rstrip("_")
        if isinstance(col, tuple)
        else col
        for col in summary_df.columns
    ]

    summary_path = os.path.join(
        RESULTS_DIR,
        "phase1_benchmark_suite_summary.csv",
    )
    summary_df.to_csv(summary_path, index=False)

    print("\nAll-seed Phase 1 benchmark results saved to:")
    print(all_results_path)

    print("\nSummary statistics saved to:")
    print(summary_path)

    print("\nSummary:")
    print(summary_df)

    return all_results_df, summary_df


# %%
# Script entry point

if __name__ == "__main__":
    run_sampling_kernel_experiment()