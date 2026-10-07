"""
Phase 2 - Targeted smoothing-range diagnostic
==============================================

Purpose
-------
The preliminary Morris analyses found zero detectable smoothing effect in
the original range 0.001 to 0.10.

Before removing smoothing from the final Morris design, this experiment
tests a wider range while keeping the geological scenario, sampling pattern,
kernel, and all other interpolation settings fixed.

This is a controlled one-factor diagnostic, not a new Morris experiment.

Method
------
Only smoothing changes between runs.

Fixed:
    scenario = gentle_fold
    kernel = thin_plate_spline
    epsilon = None
    delta = 200
    sampling_sigma = 0.20
    sampling seed = 0
    neighbors = None

Tested smoothing values:
    0
    0.001
    0.01
    0.1
    1
    10

For every successful case:
    - WBGeo reconstruction is evaluated against analytical ground truth
    - lithology match is recorded
    - interface match is recorded
    - RMSE and MAE are recorded
    - 2D reconstruction is saved and displayed
    - 3D reconstruction is saved and displayed

Two summary plots are also generated:
    - smoothing versus match metrics
    - smoothing versus error metrics

Interpretation
--------------
If reconstruction quality stays effectively unchanged across the expanded
range, smoothing can be removed from the final Morris screening with much
stronger justification.

If quality begins to change at larger smoothing values, the final Morris
range should be redefined to include the responsive interval.
"""

# %%
# ============================================================
# USER SETTINGS
# Normal experiment changes should be made only in this block.
# ============================================================

SCENARIO_NAME = "gentle_fold"

KERNEL_NAME = "thin_plate_spline"

# Representative sampling condition held fixed for every smoothing run.
DELTA = 200.0
SAMPLING_SIGMA = 0.20
SAMPLING_SEED = 0

# Wider one-factor sweep.
SMOOTHING_VALUES = [
    0.0,
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
]

# Epsilon was removed after the previous thin-plate comparison.
EPSILON = None
NEIGHBORS = None

# Visual documentation
CREATE_2D_PLOTS = True
CREATE_3D_PLOTS = True
SHOW_CASE_PLOTS = True
SHOW_SUMMARY_PLOTS = True

# Output
RESULTS_DIR = "results/phase2_smoothing_diagnostic"


# %%
# ============================================================
# IMPLEMENTATION
# Normally no changes are required below this line.
# ============================================================

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.structural_modeling_components.structural_objects.grids.grid_classes import (
    RegularGrid,
)
from core.object_components import InputData_StructuralElements
from core.structural_modeling_components import general

from thesis_AHS import experiment_sampling_kernel_quality as phase1

from thesis_AHS.ground_truth.ground_truth import (
    sinfold_two_layer_interfaces,
)

from thesis_AHS.sampling import (
    sample_two_layer_surface_points_perturbed_grid,
    create_simple_orientations_df,
)


# %%
# Reuse the established benchmark definitions.

GRID_EXTENT = phase1.GRID_EXTENT
GRID_RESOLUTION = phase1.GRID_RESOLUTION
TOLERANCE = phase1.TOLERANCE
SCENARIOS = phase1.SCENARIOS
PLOT_3D_SURFACE_STEP = phase1.PLOT_3D_SURFACE_STEP

PLOT_SAMPLING_KEY = "perturbed_regular_grid"

phase1.SAMPLING_LABELS[
    PLOT_SAMPLING_KEY
] = "Perturbed regular grid"

phase1.KERNEL_LABELS[
    KERNEL_NAME
] = "Thin-plate spline"


# %%
# Output paths

CASE_PLOTS_DIR = os.path.join(
    RESULTS_DIR,
    "case_plots",
)

SUMMARY_CSV = os.path.join(
    RESULTS_DIR,
    "smoothing_diagnostic_summary.csv",
)

CONFIG_JSON = os.path.join(
    RESULTS_DIR,
    "smoothing_diagnostic_configuration.json",
)

MATCH_PLOT = os.path.join(
    RESULTS_DIR,
    "smoothing_vs_match_metrics.png",
)

ERROR_PLOT = os.path.join(
    RESULTS_DIR,
    "smoothing_vs_error_metrics.png",
)


# %%
def validate_user_settings():
    """
    Validate the settings before any WBGeo calculation starts.
    """
    if DELTA <= 0:
        raise ValueError(
            "DELTA must be greater than zero."
        )

    if SAMPLING_SIGMA < 0:
        raise ValueError(
            "SAMPLING_SIGMA must be zero or greater."
        )

    if not SMOOTHING_VALUES:
        raise ValueError(
            "SMOOTHING_VALUES cannot be empty."
        )

    if any(
        value < 0
        for value in SMOOTHING_VALUES
    ):
        raise ValueError(
            "Smoothing values must be zero or greater."
        )

    if len(
        set(SMOOTHING_VALUES)
    ) != len(
        SMOOTHING_VALUES
    ):
        raise ValueError(
            "SMOOTHING_VALUES contains duplicates."
        )

    if SCENARIO_NAME not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {SCENARIO_NAME}"
        )


# %%
def print_experiment_configuration():
    """
    Print the complete adjustable setup before execution.
    """
    print("\n" + "=" * 76)
    print("SMOOTHING-RANGE DIAGNOSTIC")
    print("=" * 76)

    print(
        f"Scenario:              {SCENARIO_NAME}"
    )
    print(
        f"Kernel:                {KERNEL_NAME}"
    )
    print(
        f"Delta:                 {DELTA}"
    )
    print(
        f"Sampling sigma:        {SAMPLING_SIGMA}"
    )
    print(
        f"Sampling seed:         {SAMPLING_SEED}"
    )
    print(
        f"Epsilon:               {EPSILON}"
    )
    print(
        f"Neighbors:             {NEIGHBORS}"
    )
    print(
        f"Smoothing values:      {SMOOTHING_VALUES}"
    )
    print(
        f"Expected WBGeo runs:   {len(SMOOTHING_VALUES)}"
    )
    print("=" * 76)


# %%
def make_output_directories():
    """
    Create output directories before the experiment starts.
    """
    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    os.makedirs(
        CASE_PLOTS_DIR,
        exist_ok=True,
    )


# %%
def save_configuration():
    """
    Save the exact diagnostic setup for reproducibility.
    """
    configuration = {
        "purpose": (
            "Targeted smoothing-range diagnostic"
        ),
        "scenario": SCENARIO_NAME,
        "kernel": KERNEL_NAME,
        "delta": DELTA,
        "sampling_sigma": SAMPLING_SIGMA,
        "sampling_seed": SAMPLING_SEED,
        "smoothing_values": (
            SMOOTHING_VALUES
        ),
        "epsilon": EPSILON,
        "neighbors": NEIGHBORS,
        "grid_extent": list(
            GRID_EXTENT
        ),
        "grid_resolution": list(
            GRID_RESOLUTION
        ),
        "interface_tolerance": TOLERANCE,
    }

    with open(
        CONFIG_JSON,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configuration,
            file,
            indent=4,
        )


# %%
def build_interface_function():
    """
    Return the analytical interface function for the selected scenario.
    """
    scenario = SCENARIOS[
        SCENARIO_NAME
    ]

    return lambda x, y: (
        sinfold_two_layer_interfaces(
            x,
            y,
            z0=scenario["z0"],
            thickness=(
                scenario["thickness"]
            ),
            amplitude=(
                scenario["amplitude"]
            ),
            wavelength=(
                scenario["wavelength"]
            ),
        )
    )


# %%
def build_fixed_surface_points(
    interface_func,
):
    """
    Generate one sampling realization that is reused for every smoothing value.

    Holding the observations fixed is essential because smoothing is the only
    factor that should change in this diagnostic.
    """
    return (
        sample_two_layer_surface_points_perturbed_grid(
            delta=DELTA,
            sampling_sigma=SAMPLING_SIGMA,
            x_min=GRID_EXTENT[0],
            x_max=GRID_EXTENT[1],
            y_min=GRID_EXTENT[2],
            y_max=GRID_EXTENT[3],
            interface_func=interface_func,
            seed=SAMPLING_SEED,
            lower_name="rock1",
            upper_name="rock2",
        )
    )


# %%
def run_one_smoothing_case(
    run_number,
    smoothing,
    interface_func,
    surface_points_df,
):
    """
    Run one WBGeo reconstruction with only smoothing changed.
    """
    scenario = SCENARIOS[
        SCENARIO_NAME
    ]

    grid = RegularGrid(
        extent=GRID_EXTENT,
        resolution=GRID_RESOLUTION,
    )

    orientations_df = (
        create_simple_orientations_df(
            lower_z=scenario["z0"],
            upper_z=(
                scenario["z0"]
                + scenario["thickness"]
            ),
            lower_name="rock1",
            upper_name="rock2",
        )
    )

    data_elements = (
        InputData_StructuralElements(
            name=(
                f"smoothing_diagnostic_"
                f"run{run_number:02d}"
            ),
            mapping_object={
                "Strat_Series1": (
                    "rock2",
                    "rock1",
                )
            },
            surface_points=(
                surface_points_df
            ),
            orientations=(
                orientations_df
            ),
        )
    )

    frame = general.build_structural_frame(
        input_data_elements=data_elements,
        grid=grid,
    )

    group = phase1.get_group_by_name(
        frame,
        "Strat_Series1",
    )

    group.set_interpolation_method(
        "Radial Basis Function"
    )

    group.configure_interpolation_params(
        kernel=KERNEL_NAME,
        smoothing=float(
            smoothing
        ),
        epsilon=EPSILON,
        neighbors=NEIGHBORS,
    )

    result = (
        general.compute_structural_model(
            frame,
            extract_meshes=False,
            verbose=False,
        )
    )

    metrics, surfaces = (
        phase1.evaluate_result_against_ground_truth(
            result=result,
            grid=grid,
            interface_func=interface_func,
            tolerance=TOLERANCE,
        )
    )

    row = {
        "run": int(
            run_number
        ),
        "scenario": SCENARIO_NAME,
        "kernel": KERNEL_NAME,
        "delta": DELTA,
        "sampling_sigma": (
            SAMPLING_SIGMA
        ),
        "sampling_seed": (
            SAMPLING_SEED
        ),
        "smoothing": float(
            smoothing
        ),
        "epsilon": EPSILON,
        "neighbors": NEIGHBORS,
        "n_xy_points": int(
            len(surface_points_df) / 2
        ),
        "status": "success",
        "error_message": "",
        **metrics,
    }

    row["mean_rmse"] = float(
        np.mean([
            row["rmse_lower"],
            row["rmse_upper"],
        ])
    )

    row["mean_mae"] = float(
        np.mean([
            row["mae_lower"],
            row["mae_upper"],
        ])
    )

    return (
        row,
        surfaces,
    )


# %%
def create_case_plots(
    run_number,
    smoothing,
    metrics_row,
    surfaces,
    surface_points_df,
):
    """
    Save and optionally display the 2D and 3D reconstruction for one case.
    """
    smoothing_tag = (
        f"{smoothing:g}"
        .replace(".", "p")
    )

    base_name = (
        f"run_{run_number:02d}_"
        f"smoothing_{smoothing_tag}"
    )

    scenario_label = (
        SCENARIOS[
            SCENARIO_NAME
        ]["label"]
    )

    if CREATE_2D_PLOTS:
        output_2d = os.path.join(
            CASE_PLOTS_DIR,
            f"{base_name}_2d.png",
        )

        phase1.plot_single_case_2d(
            surfaces=surfaces,
            surface_points_df=(
                surface_points_df
            ),
            metrics_row=metrics_row,
            scenario_label=(
                scenario_label
            ),
            sampling_method=(
                PLOT_SAMPLING_KEY
            ),
            kernel_name=KERNEL_NAME,
            output_path=output_2d,
            show_plot=SHOW_CASE_PLOTS,
        )

    if CREATE_3D_PLOTS:
        output_3d = os.path.join(
            CASE_PLOTS_DIR,
            f"{base_name}_3d.png",
        )

        phase1.plot_single_case_3d(
            surfaces=surfaces,
            surface_points_df=(
                surface_points_df
            ),
            metrics_row=metrics_row,
            scenario_label=(
                scenario_label
            ),
            sampling_method=(
                PLOT_SAMPLING_KEY
            ),
            kernel_name=KERNEL_NAME,
            output_path=output_3d,
            surface_step=(
                PLOT_3D_SURFACE_STEP
            ),
            show_plot=SHOW_CASE_PLOTS,
        )


# %%
def add_baseline_differences(
    results_df,
):
    """
    Express every metric relative to the zero-smoothing baseline.
    """
    successful = results_df[
        results_df["status"]
        == "success"
    ]

    baseline_rows = successful[
        successful["smoothing"]
        == 0.0
    ]

    if baseline_rows.empty:
        return results_df

    baseline = (
        baseline_rows.iloc[0]
    )

    results_df = (
        results_df.copy()
    )

    results_df[
        "delta_lithology_match"
    ] = (
        results_df[
            "lithology_match_percent"
        ]
        - baseline[
            "lithology_match_percent"
        ]
    )

    results_df[
        "delta_interface_match"
    ] = (
        results_df[
            "quality_mean_percent"
        ]
        - baseline[
            "quality_mean_percent"
        ]
    )

    results_df[
        "delta_mean_rmse"
    ] = (
        results_df[
            "mean_rmse"
        ]
        - baseline[
            "mean_rmse"
        ]
    )

    results_df[
        "delta_mean_mae"
    ] = (
        results_df[
            "mean_mae"
        ]
        - baseline[
            "mean_mae"
        ]
    )

    return results_df


# %%
def plot_summary_metrics(
    results_df,
):
    """
    Plot how reconstruction quality changes as smoothing increases.
    """
    plot_df = (
        results_df[
            results_df["status"]
            == "success"
        ]
        .sort_values(
            "smoothing"
        )
    )

    # Match metrics
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        plot_df["smoothing"],
        plot_df[
            "lithology_match_percent"
        ],
        marker="o",
        label="Lithology match",
    )

    ax.plot(
        plot_df["smoothing"],
        plot_df[
            "quality_mean_percent"
        ],
        marker="o",
        label="Interface match",
    )

    ax.set_xscale(
        "symlog",
        linthresh=0.001,
    )

    ax.set_xlabel(
        "Smoothing"
    )
    ax.set_ylabel(
        "Match (%)"
    )
    ax.set_title(
        (
            "Smoothing Diagnostic: "
            "Match Metrics"
        ),
        fontweight="bold",
    )

    ax.grid(
        True,
        alpha=0.25,
    )
    ax.legend(
        frameon=False
    )

    plt.tight_layout()

    plt.savefig(
        MATCH_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    if SHOW_SUMMARY_PLOTS:
        plt.show(
            block=True
        )

    plt.close(fig)

    # Error metrics
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        plot_df["smoothing"],
        plot_df["mean_rmse"],
        marker="o",
        label="Mean RMSE",
    )

    ax.plot(
        plot_df["smoothing"],
        plot_df["mean_mae"],
        marker="o",
        label="Mean MAE",
    )

    ax.set_xscale(
        "symlog",
        linthresh=0.001,
    )

    ax.set_xlabel(
        "Smoothing"
    )
    ax.set_ylabel(
        "Error"
    )
    ax.set_title(
        (
            "Smoothing Diagnostic: "
            "Error Metrics"
        ),
        fontweight="bold",
    )

    ax.grid(
        True,
        alpha=0.25,
    )
    ax.legend(
        frameon=False
    )

    plt.tight_layout()

    plt.savefig(
        ERROR_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    if SHOW_SUMMARY_PLOTS:
        plt.show(
            block=True
        )

    plt.close(fig)


# %%
def print_summary(
    results_df,
):
    """
    Print the key response values and changes relative to smoothing = 0.
    """
    columns = [
        "smoothing",
        "lithology_match_percent",
        "quality_mean_percent",
        "mean_rmse",
        "mean_mae",
        "delta_lithology_match",
        "delta_interface_match",
        "delta_mean_rmse",
        "delta_mean_mae",
        "status",
    ]

    available_columns = [
        column
        for column in columns
        if column in results_df.columns
    ]

    print("\n" + "=" * 76)
    print("SMOOTHING DIAGNOSTIC SUMMARY")
    print("=" * 76)

    print(
        results_df[
            available_columns
        ].to_string(
            index=False
        )
    )


# %%
def run_smoothing_diagnostic():
    """
    Run the complete one-factor smoothing diagnostic.
    """
    validate_user_settings()
    make_output_directories()
    save_configuration()
    print_experiment_configuration()

    interface_func = (
        build_interface_function()
    )

    surface_points_df = (
        build_fixed_surface_points(
            interface_func
        )
    )

    rows = []

    for run_number, smoothing in enumerate(
        SMOOTHING_VALUES,
        start=1,
    ):
        print("\n" + "-" * 76)
        print(
            f"Run {run_number}/"
            f"{len(SMOOTHING_VALUES)}"
        )
        print(
            f"Smoothing = {smoothing}"
        )

        try:
            (
                metrics_row,
                surfaces,
            ) = run_one_smoothing_case(
                run_number=run_number,
                smoothing=smoothing,
                interface_func=(
                    interface_func
                ),
                surface_points_df=(
                    surface_points_df
                ),
            )

            rows.append(
                metrics_row
            )

            # Save partial results immediately.
            partial_df = pd.DataFrame(
                rows
            )

            partial_df.to_csv(
                SUMMARY_CSV,
                index=False,
            )

            create_case_plots(
                run_number=run_number,
                smoothing=smoothing,
                metrics_row=(
                    metrics_row
                ),
                surfaces=surfaces,
                surface_points_df=(
                    surface_points_df
                ),
            )

            print(
                "Lithology match: "
                f"{metrics_row['lithology_match_percent']:.3f}%"
            )
            print(
                "Interface match: "
                f"{metrics_row['quality_mean_percent']:.3f}%"
            )
            print(
                "Mean RMSE: "
                f"{metrics_row['mean_rmse']:.4f}"
            )
            print(
                "Mean MAE: "
                f"{metrics_row['mean_mae']:.4f}"
            )

        except Exception as error:
            failure_row = {
                "run": run_number,
                "scenario": (
                    SCENARIO_NAME
                ),
                "kernel": (
                    KERNEL_NAME
                ),
                "delta": DELTA,
                "sampling_sigma": (
                    SAMPLING_SIGMA
                ),
                "sampling_seed": (
                    SAMPLING_SEED
                ),
                "smoothing": float(
                    smoothing
                ),
                "epsilon": EPSILON,
                "neighbors": NEIGHBORS,
                "status": "failed",
                "error_message": (
                    str(error)
                ),
            }

            rows.append(
                failure_row
            )

            pd.DataFrame(
                rows
            ).to_csv(
                SUMMARY_CSV,
                index=False,
            )

            print(
                "Run failed:"
            )
            print(
                error
            )

    results_df = pd.DataFrame(
        rows
    )

    results_df = (
        add_baseline_differences(
            results_df
        )
    )

    results_df.to_csv(
        SUMMARY_CSV,
        index=False,
    )

    successful_runs = results_df[
        results_df["status"]
        == "success"
    ]

    if len(successful_runs) >= 2:
        plot_summary_metrics(
            results_df
        )

    print_summary(
        results_df
    )

    print(
        "\nResults saved under:"
    )
    print(
        RESULTS_DIR
    )

    return results_df


# %%
if __name__ == "__main__":
    smoothing_results = (
        run_smoothing_diagnostic()
    )
