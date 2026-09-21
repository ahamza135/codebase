"""
Phase 2 - Thin-plate RBF single-case integration test
======================================================

Purpose
-------
This file is the bridge between the validated Phase 2 sampling method and
the later Morris sensitivity experiment.

It checks one complete WBGeo reconstruction using:

    analytical ground truth
        ->
    regular grid controlled by delta
        ->
    random point perturbation controlled by sampling_sigma
        ->
    thin-plate spline RBF
        ->
    ground-truth quality metrics
        ->
    2D and 3D reconstruction plots

Why run a single case first?
----------------------------
The sampling method has already been validated independently. Before adding
Morris, this script verifies that the new sampling dataframe can pass through
the full WBGeo interpolation and evaluation workflow.

Current fixed test settings
---------------------------
Scenario:
    gentle_fold

RBF kernel:
    thin_plate_spline

Sampling:
    delta = 250
    sampling_sigma = 0.15
    sampling seed = 0

RBF parameters:
    smoothing = 0.05
    epsilon = 1.0
    neighbors = None

epsilon is deliberately retained in this first thin-plate experiment because
the initial sensitivity study will include it as requested. A later experiment
will repeat the analysis without epsilon so its independent usefulness can be
compared directly.

Outputs
-------
- one CSV row with the complete configuration and quality metrics
- 2D reconstruction plot
- 3D reconstruction plot
"""

# %%
# Imports

import os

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
# ------------------------------------------------------------
# Experiment settings
# ------------------------------------------------------------

RESULTS_DIR = "results/phase2_thinplate_single_case"

SCENARIO_NAME = "gentle_fold"

KERNEL_NAME = "thin_plate_spline"

DELTA = 250.0
SAMPLING_SIGMA = 0.15
SAMPLING_SEED = 0

SMOOTHING = 0.05

# Kept explicitly for the first professor-requested setup.
EPSILON = 1.0

NEIGHBORS = None

SHOW_PLOTS = True
CREATE_2D_PLOT = True
CREATE_3D_PLOT = True

RESULTS_CSV = os.path.join(
    RESULTS_DIR,
    "thinplate_single_case_metrics.csv",
)

PLOT_2D_PATH = os.path.join(
    RESULTS_DIR,
    "thinplate_single_case_2d.png",
)

PLOT_3D_PATH = os.path.join(
    RESULTS_DIR,
    "thinplate_single_case_3d.png",
)


# %%
# Reuse the established Phase 1 model domain and evaluation settings.

GRID_EXTENT = phase1.GRID_EXTENT
GRID_RESOLUTION = phase1.GRID_RESOLUTION
TOLERANCE = phase1.TOLERANCE
SCENARIOS = phase1.SCENARIOS
PLOT_3D_SURFACE_STEP = phase1.PLOT_3D_SURFACE_STEP


# %%
# Labels required by the existing Phase 1 plotting helpers.
#
# This does not add the new setup to the old Phase 1 benchmark loops.

SAMPLING_LABEL = "Perturbed regular grid"
PLOT_SAMPLING_KEY = "perturbed_regular_grid"

phase1.SAMPLING_LABELS[PLOT_SAMPLING_KEY] = SAMPLING_LABEL
phase1.KERNEL_LABELS[KERNEL_NAME] = "Thin-plate spline"


# %%
def build_interface_function():
    """
    Return the selected analytical two-interface ground truth.
    """
    scenario = SCENARIOS[SCENARIO_NAME]

    return lambda x, y: sinfold_two_layer_interfaces(
        x,
        y,
        z0=scenario["z0"],
        thickness=scenario["thickness"],
        amplitude=scenario["amplitude"],
        wavelength=scenario["wavelength"],
    )


# %%
def build_surface_points(interface_func):
    """
    Generate the new Phase 2 sampling configuration.

    delta controls the spacing of the starting regular grid.
    sampling_sigma controls the random displacement relative to delta.
    """
    (
        x_min,
        x_max,
        y_min,
        y_max,
        _,
        _,
    ) = GRID_EXTENT

    return sample_two_layer_surface_points_perturbed_grid(
        delta=DELTA,
        sampling_sigma=SAMPLING_SIGMA,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        interface_func=interface_func,
        seed=SAMPLING_SEED,
        lower_name="rock1",
        upper_name="rock2",
    )


# %%
def run_thinplate_single_case():
    """
    Run one complete WBGeo thin-plate RBF reconstruction.

    This function intentionally does not use the old Phase 1 sampling runner,
    because the new Phase 2 sampling is controlled numerically by delta and
    sampling_sigma rather than by a categorical sampling-method name.
    """
    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    scenario = SCENARIOS[SCENARIO_NAME]

    print("\n" + "=" * 76)
    print("PHASE 2 THIN-PLATE SINGLE-CASE TEST")
    print("=" * 76)

    print(f"Scenario:        {SCENARIO_NAME}")
    print(f"Kernel:          {KERNEL_NAME}")
    print(f"delta:           {DELTA}")
    print(f"sampling_sigma:  {SAMPLING_SIGMA}")
    print(f"sampling seed:   {SAMPLING_SEED}")
    print(f"smoothing:       {SMOOTHING}")
    print(f"epsilon:         {EPSILON}")
    print(f"neighbors:       {NEIGHBORS}")

    # --------------------------------------------------------
    # Ground truth and sampling
    # --------------------------------------------------------

    interface_func = build_interface_function()

    surface_points_df = build_surface_points(
        interface_func=interface_func,
    )

    n_surface_rows = len(surface_points_df)
    n_xy_points = n_surface_rows // 2

    print(f"XY sample locations: {n_xy_points}")
    print(f"Surface-point rows:  {n_surface_rows}")

    # --------------------------------------------------------
    # WBGeo input
    # --------------------------------------------------------

    grid = RegularGrid(
        extent=GRID_EXTENT,
        resolution=GRID_RESOLUTION,
    )

    orientations_df = create_simple_orientations_df(
        lower_z=scenario["z0"],
        upper_z=(
            scenario["z0"]
            + scenario["thickness"]
        ),
        lower_name="rock1",
        upper_name="rock2",
    )

    data_elements = InputData_StructuralElements(
        name=(
            f"{SCENARIO_NAME}_"
            f"thinplate_"
            f"delta{DELTA:g}_"
            f"sigma{SAMPLING_SIGMA:g}_"
            f"seed{SAMPLING_SEED}"
        ),
        mapping_object={
            "Strat_Series1": (
                "rock2",
                "rock1",
            )
        },
        surface_points=surface_points_df,
        orientations=orientations_df,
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

    # --------------------------------------------------------
    # Thin-plate RBF configuration
    # --------------------------------------------------------

    group.configure_interpolation_params(
        kernel=KERNEL_NAME,
        smoothing=SMOOTHING,
        epsilon=EPSILON,
        neighbors=NEIGHBORS,
    )

    print("\nApplied RBF parameters:")
    print(
        group.get_interpolation_params()
    )

    # --------------------------------------------------------
    # Compute reconstruction
    # --------------------------------------------------------

    result = general.compute_structural_model(
        frame,
        extract_meshes=False,
        verbose=False,
    )

    # --------------------------------------------------------
    # Ground-truth evaluation
    # --------------------------------------------------------

    metrics, surfaces = (
        phase1.evaluate_result_against_ground_truth(
            result=result,
            grid=grid,
            interface_func=interface_func,
            tolerance=TOLERANCE,
        )
    )

    metrics_row = {
        "scenario": SCENARIO_NAME,
        "scenario_label": scenario["label"],
        "kernel": KERNEL_NAME,
        "delta": DELTA,
        "sampling_sigma": SAMPLING_SIGMA,
        "sampling_seed": SAMPLING_SEED,
        "n_xy_points": n_xy_points,
        "n_surface_rows": n_surface_rows,
        "smoothing": SMOOTHING,
        "epsilon": EPSILON,
        "neighbors": NEIGHBORS,
        "tolerance": TOLERANCE,
        **metrics,
    }

    results_df = pd.DataFrame(
        [metrics_row]
    )

    results_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    print("\n" + "-" * 76)
    print("QUALITY METRICS")
    print("-" * 76)
    print(pd.Series(metrics_row))

    # --------------------------------------------------------
    # 2D reconstruction
    # --------------------------------------------------------

    if CREATE_2D_PLOT:
        phase1.plot_single_case_2d(
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            metrics_row=metrics_row,
            scenario_label=scenario["label"],
            sampling_method=PLOT_SAMPLING_KEY,
            kernel_name=KERNEL_NAME,
            output_path=PLOT_2D_PATH,
            show_plot=SHOW_PLOTS,
        )

        print(
            f"\n2D reconstruction saved to:\n"
            f"{PLOT_2D_PATH}"
        )

    # --------------------------------------------------------
    # 3D reconstruction
    # --------------------------------------------------------

    if CREATE_3D_PLOT:
        phase1.plot_single_case_3d(
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            metrics_row=metrics_row,
            scenario_label=scenario["label"],
            sampling_method=PLOT_SAMPLING_KEY,
            kernel_name=KERNEL_NAME,
            output_path=PLOT_3D_PATH,
            surface_step=PLOT_3D_SURFACE_STEP,
            show_plot=SHOW_PLOTS,
        )

        print(
            f"\n3D reconstruction saved to:\n"
            f"{PLOT_3D_PATH}"
        )

    print("\n" + "=" * 76)
    print("THIN-PLATE SINGLE-CASE TEST COMPLETE")
    print("=" * 76)

    return (
        metrics_row,
        surfaces,
        surface_points_df,
    )


# %%
# Run the complete single-case test.

if __name__ == "__main__":
    (
        thinplate_metrics,
        thinplate_surfaces,
        thinplate_surface_points,
    ) = run_thinplate_single_case()
