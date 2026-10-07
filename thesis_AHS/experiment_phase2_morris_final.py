"""
Phase 2 - Final Morris sensitivity experiment
==============================================

Purpose
-------
Run the larger Morris screening experiment after the pilot studies established
a defensible parameter space.

Final Morris factors
--------------------
1. log10_smoothing
2. delta
3. sampling_sigma

Actual RBF smoothing is calculated as:

    smoothing = 10 ** log10_smoothing

Why logarithmic smoothing?
--------------------------
The smoothing diagnostic showed almost no response from 0 to about 1e3,
noticeable change near 1e4, and strong deterioration around 1e5 and above.

Sampling smoothing on a logarithmic scale therefore represents the effective
orders of magnitude much better than a linear parameter range.

Fixed interpolation settings
----------------------------
kernel = thin_plate_spline
epsilon = None
neighbors = None

Final Morris design
-------------------
3 factors
10 trajectories
4 levels

Expected model evaluations:
    10 * (3 + 1) = 40

Responses
---------
- interface match %
- lithology match %
- mean RMSE
- mean MAE

Interface match is used as the main geometric response, while the other
responses are retained to test robustness of the parameter ranking.

Reproducibility
---------------
The experiment stores:
- configuration JSON
- Morris design CSV
- partial/final run table
- Morris rankings for all responses
- normalized cross-response rankings
- sampling, 2D and 3D diagnostic figures

If RESUME_EXISTING_RUNS is True and a compatible results CSV already exists,
completed run numbers are skipped.
"""

# %%
# ============================================================
# USER SETTINGS
# Normal experiment changes should be made only in this block.
# ============================================================

# Geological scenario
SCENARIO_NAME = "gentle_fold"

# RBF interpolation
KERNEL_NAME = "thin_plate_spline"
EPSILON = None
NEIGHBORS = None

# Morris design
MORRIS_TRAJECTORIES = 10
MORRIS_LEVELS = 4
MORRIS_SEED = 123

# Final parameter ranges
LOG10_SMOOTHING_BOUNDS = (
    2.0,
    5.0,
)

DELTA_BOUNDS = (
    150.0,
    300.0,
)

SAMPLING_SIGMA_BOUNDS = (
    0.0,
    0.40,
)

# Reproducible sampling perturbation
SAMPLING_SEED = 0

# Main response used for the displayed Morris plots
PRIMARY_RESPONSE = "interface_match"

# Visual output
SAVE_SAMPLING_PLOTS = True
SAVE_2D_PLOTS = True
SAVE_3D_PLOTS = True

SHOW_CASE_PLOTS = False
SHOW_PRIMARY_MORRIS_PLOTS = True
SHOW_CROSS_RESPONSE_PLOT = True

# Continue from an existing partial run table when possible
RESUME_EXISTING_RUNS = True

# Output folder
RESULTS_DIR = "results/phase2_morris_final"


# %%
# ============================================================
# IMPLEMENTATION
# Normally no changes are required below this line.
# ============================================================

import json
import os
from importlib.metadata import PackageNotFoundError, version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from SALib.sample import morris as morris_sample
from SALib.analyze import morris as morris_analyze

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
    plot_perturbed_sampling_2d,
)


# %%
# ------------------------------------------------------------
# Reuse established benchmark definitions
# ------------------------------------------------------------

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
# ------------------------------------------------------------
# Responses
# ------------------------------------------------------------

RESPONSES = {
    "interface_match": {
        "column": "quality_mean_percent",
        "label": "Interface match (%)",
        "direction": "higher_is_better",
    },
    "lithology_match": {
        "column": "lithology_match_percent",
        "label": "Lithology match (%)",
        "direction": "higher_is_better",
    },
    "mean_rmse": {
        "column": "mean_rmse",
        "label": "Mean interface RMSE",
        "direction": "lower_is_better",
    },
    "mean_mae": {
        "column": "mean_mae",
        "label": "Mean interface MAE",
        "direction": "lower_is_better",
    },
}


# %%
# ------------------------------------------------------------
# Morris problem
# ------------------------------------------------------------

PROBLEM = {
    "num_vars": 3,
    "names": [
        "log10_smoothing",
        "delta",
        "sampling_sigma",
    ],
    "bounds": [
        list(LOG10_SMOOTHING_BOUNDS),
        list(DELTA_BOUNDS),
        list(SAMPLING_SIGMA_BOUNDS),
    ],
}


# %%
# ------------------------------------------------------------
# Output paths
# ------------------------------------------------------------

CASE_PLOTS_DIR = os.path.join(
    RESULTS_DIR,
    "case_plots",
)

SAMPLING_PLOTS_DIR = os.path.join(
    RESULTS_DIR,
    "sampling_plots",
)

MORRIS_PLOTS_DIR = os.path.join(
    RESULTS_DIR,
    "morris_plots",
)

CONFIG_JSON = os.path.join(
    RESULTS_DIR,
    "experiment_configuration.json",
)

DESIGN_CSV = os.path.join(
    RESULTS_DIR,
    "morris_design.csv",
)

RUNS_CSV = os.path.join(
    RESULTS_DIR,
    "morris_runs.csv",
)

RAW_RANKING_CSV = os.path.join(
    RESULTS_DIR,
    "morris_rankings_all_responses.csv",
)

RELATIVE_RANKING_CSV = os.path.join(
    RESULTS_DIR,
    "morris_relative_importance.csv",
)

RELATIVE_IMPORTANCE_PLOT = os.path.join(
    RESULTS_DIR,
    "morris_relative_importance_all_responses.png",
)


# %%
def expected_run_count():
    return (
        MORRIS_TRAJECTORIES
        * (
            PROBLEM["num_vars"]
            + 1
        )
    )


def validate_user_settings():
    if SCENARIO_NAME not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {SCENARIO_NAME}"
        )

    if (
        LOG10_SMOOTHING_BOUNDS[0]
        >= LOG10_SMOOTHING_BOUNDS[1]
    ):
        raise ValueError(
            "LOG10_SMOOTHING_BOUNDS must be ordered low to high."
        )

    if (
        DELTA_BOUNDS[0] <= 0
        or DELTA_BOUNDS[0]
        >= DELTA_BOUNDS[1]
    ):
        raise ValueError(
            "DELTA_BOUNDS are invalid."
        )

    if (
        SAMPLING_SIGMA_BOUNDS[0] < 0
        or SAMPLING_SIGMA_BOUNDS[0]
        >= SAMPLING_SIGMA_BOUNDS[1]
    ):
        raise ValueError(
            "SAMPLING_SIGMA_BOUNDS are invalid."
        )

    if MORRIS_TRAJECTORIES < 2:
        raise ValueError(
            "MORRIS_TRAJECTORIES must be at least 2."
        )

    if MORRIS_LEVELS < 4:
        raise ValueError(
            "MORRIS_LEVELS should be at least 4."
        )

    if PRIMARY_RESPONSE not in RESPONSES:
        raise ValueError(
            f"Unknown PRIMARY_RESPONSE: {PRIMARY_RESPONSE}"
        )


def make_output_directories():
    for path in [
        RESULTS_DIR,
        CASE_PLOTS_DIR,
        SAMPLING_PLOTS_DIR,
        MORRIS_PLOTS_DIR,
    ]:
        os.makedirs(
            path,
            exist_ok=True,
        )


# %%
def print_dependency_versions():
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "SALib",
        "matplotlib",
    ]

    print("\nDependency versions:")

    for package_name in packages:
        try:
            package_version = version(
                package_name
            )
        except PackageNotFoundError:
            package_version = "not found"

        print(
            f"  {package_name}: "
            f"{package_version}"
        )


def print_experiment_configuration():
    smoothing_min = (
        10.0
        ** LOG10_SMOOTHING_BOUNDS[0]
    )
    smoothing_max = (
        10.0
        ** LOG10_SMOOTHING_BOUNDS[1]
    )

    print("\n" + "=" * 80)
    print("FINAL MORRIS EXPERIMENT CONFIGURATION")
    print("=" * 80)

    print(f"Scenario:                 {SCENARIO_NAME}")
    print(f"Kernel:                   {KERNEL_NAME}")
    print(f"Epsilon:                  {EPSILON}")
    print(f"Neighbors:                {NEIGHBORS}")

    print(
        f"log10 smoothing bounds:   "
        f"{LOG10_SMOOTHING_BOUNDS}"
    )
    print(
        f"Actual smoothing range:   "
        f"{smoothing_min:g} - {smoothing_max:g}"
    )
    print(f"Delta bounds:             {DELTA_BOUNDS}")
    print(
        f"Sampling sigma bounds:    "
        f"{SAMPLING_SIGMA_BOUNDS}"
    )

    print(
        f"Morris trajectories:      "
        f"{MORRIS_TRAJECTORIES}"
    )
    print(
        f"Morris levels:            "
        f"{MORRIS_LEVELS}"
    )
    print(
        f"Expected WBGeo runs:      "
        f"{expected_run_count()}"
    )

    print(f"Sampling seed:            {SAMPLING_SEED}")
    print(f"Morris seed:              {MORRIS_SEED}")
    print(f"Primary response:         {PRIMARY_RESPONSE}")
    print(f"Resume existing runs:     {RESUME_EXISTING_RUNS}")

    print("=" * 80)


# %%
def save_configuration():
    configuration = {
        "scenario": SCENARIO_NAME,
        "kernel": KERNEL_NAME,
        "epsilon": EPSILON,
        "neighbors": NEIGHBORS,
        "problem": PROBLEM,
        "log10_smoothing_bounds": list(
            LOG10_SMOOTHING_BOUNDS
        ),
        "actual_smoothing_bounds": [
            10.0
            ** LOG10_SMOOTHING_BOUNDS[0],
            10.0
            ** LOG10_SMOOTHING_BOUNDS[1],
        ],
        "delta_bounds": list(
            DELTA_BOUNDS
        ),
        "sampling_sigma_bounds": list(
            SAMPLING_SIGMA_BOUNDS
        ),
        "morris_trajectories": (
            MORRIS_TRAJECTORIES
        ),
        "morris_levels": MORRIS_LEVELS,
        "morris_seed": MORRIS_SEED,
        "sampling_seed": SAMPLING_SEED,
        "expected_runs": expected_run_count(),
        "primary_response": PRIMARY_RESPONSE,
        "responses": RESPONSES,
        "grid_extent": list(
            GRID_EXTENT
        ),
        "grid_resolution": list(
            GRID_RESOLUTION
        ),
        "interface_tolerance": TOLERANCE,
        "resume_existing_runs": (
            RESUME_EXISTING_RUNS
        ),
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
def generate_morris_design():
    parameter_values = (
        morris_sample.sample(
            PROBLEM,
            N=MORRIS_TRAJECTORIES,
            num_levels=MORRIS_LEVELS,
            optimal_trajectories=None,
            seed=MORRIS_SEED,
        )
    )

    design_df = pd.DataFrame(
        parameter_values,
        columns=PROBLEM["names"],
    )

    design_df.insert(
        0,
        "run",
        np.arange(
            1,
            len(design_df) + 1,
        ),
    )

    design_df["smoothing"] = (
        10.0
        ** design_df[
            "log10_smoothing"
        ]
    )

    design_df.to_csv(
        DESIGN_CSV,
        index=False,
    )

    return (
        parameter_values,
        design_df,
    )


# %%
def build_interface_function():
    scenario = SCENARIOS[
        SCENARIO_NAME
    ]

    return lambda x, y: (
        sinfold_two_layer_interfaces(
            x,
            y,
            z0=scenario["z0"],
            thickness=scenario[
                "thickness"
            ],
            amplitude=scenario[
                "amplitude"
            ],
            wavelength=scenario[
                "wavelength"
            ],
        )
    )


# %%
def run_one_case(
    run_number,
    log10_smoothing,
    delta,
    sampling_sigma,
    interface_func,
):
    scenario = SCENARIOS[
        SCENARIO_NAME
    ]

    smoothing = float(
        10.0
        ** float(
            log10_smoothing
        )
    )

    surface_points_df = (
        sample_two_layer_surface_points_perturbed_grid(
            delta=float(delta),
            sampling_sigma=float(
                sampling_sigma
            ),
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
                f"final_morris_"
                f"run{run_number:03d}"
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
    )

    frame = (
        general.build_structural_frame(
            input_data_elements=data_elements,
            grid=grid,
        )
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
        smoothing=smoothing,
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
        "run": int(run_number),
        "scenario": SCENARIO_NAME,
        "kernel": KERNEL_NAME,
        "log10_smoothing": float(
            log10_smoothing
        ),
        "smoothing": smoothing,
        "delta": float(delta),
        "sampling_sigma": float(
            sampling_sigma
        ),
        "sampling_seed": SAMPLING_SEED,
        "epsilon": EPSILON,
        "neighbors": NEIGHBORS,
        "n_xy_points": int(
            len(surface_points_df) / 2
        ),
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
        surface_points_df,
    )


# %%
def save_case_visuals(
    run_number,
    metrics_row,
    surfaces,
    surface_points_df,
):
    base_name = (
        f"run_{run_number:03d}"
    )

    if SAVE_SAMPLING_PLOTS:
        sampling_path = os.path.join(
            SAMPLING_PLOTS_DIR,
            f"{base_name}_sampling_xy.png",
        )

        plot_perturbed_sampling_2d(
            delta=metrics_row[
                "delta"
            ],
            sampling_sigma=metrics_row[
                "sampling_sigma"
            ],
            x_min=GRID_EXTENT[0],
            x_max=GRID_EXTENT[1],
            y_min=GRID_EXTENT[2],
            y_max=GRID_EXTENT[3],
            seed=SAMPLING_SEED,
            output_path=sampling_path,
            show_plot=SHOW_CASE_PLOTS,
        )

    scenario_label = (
        SCENARIOS[
            SCENARIO_NAME
        ]["label"]
    )

    if SAVE_2D_PLOTS:
        output_2d = os.path.join(
            CASE_PLOTS_DIR,
            f"{base_name}_2d.png",
        )

        phase1.plot_single_case_2d(
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            metrics_row=metrics_row,
            scenario_label=scenario_label,
            sampling_method=PLOT_SAMPLING_KEY,
            kernel_name=KERNEL_NAME,
            output_path=output_2d,
            show_plot=SHOW_CASE_PLOTS,
        )

    if SAVE_3D_PLOTS:
        output_3d = os.path.join(
            CASE_PLOTS_DIR,
            f"{base_name}_3d.png",
        )

        phase1.plot_single_case_3d(
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            metrics_row=metrics_row,
            scenario_label=scenario_label,
            sampling_method=PLOT_SAMPLING_KEY,
            kernel_name=KERNEL_NAME,
            output_path=output_3d,
            surface_step=PLOT_3D_SURFACE_STEP,
            show_plot=SHOW_CASE_PLOTS,
        )


# %%
def load_existing_results():
    """
    Load previously completed rows when resume mode is enabled.
    """
    if (
        not RESUME_EXISTING_RUNS
        or not os.path.exists(
            RUNS_CSV
        )
    ):
        return pd.DataFrame()

    existing_df = pd.read_csv(
        RUNS_CSV
    )

    if "run" not in existing_df.columns:
        raise ValueError(
            "Existing results file has no 'run' column."
        )

    print(
        f"\nResume mode: found "
        f"{len(existing_df)} completed rows."
    )

    return existing_df


# %%
def evaluate_morris_design(
    parameter_values,
):
    interface_func = (
        build_interface_function()
    )

    existing_df = (
        load_existing_results()
    )

    rows = (
        existing_df
        .to_dict(
            orient="records"
        )
        if not existing_df.empty
        else []
    )

    completed_runs = set()

    if not existing_df.empty:
        completed_runs = set(
            existing_df[
                "run"
            ]
            .astype(int)
            .tolist()
        )

    total_runs = len(
        parameter_values
    )

    print("\n" + "=" * 80)
    print("RUNNING FINAL MORRIS DESIGN")
    print("=" * 80)

    for run_number, values in enumerate(
        parameter_values,
        start=1,
    ):
        if (
            RESUME_EXISTING_RUNS
            and run_number
            in completed_runs
        ):
            print(
                f"Skipping completed run "
                f"{run_number}/{total_runs}"
            )
            continue

        (
            log10_smoothing,
            delta,
            sampling_sigma,
        ) = values

        smoothing = (
            10.0
            ** float(
                log10_smoothing
            )
        )

        print("\n" + "-" * 80)
        print(
            f"Run {run_number}/"
            f"{total_runs}"
        )
        print(
            f"log10_smoothing = "
            f"{log10_smoothing:.4f}"
        )
        print(
            f"smoothing = "
            f"{smoothing:.4f}"
        )
        print(
            f"delta = "
            f"{delta:.3f}"
        )
        print(
            f"sampling_sigma = "
            f"{sampling_sigma:.4f}"
        )

        (
            row,
            surfaces,
            surface_points_df,
        ) = run_one_case(
            run_number=run_number,
            log10_smoothing=log10_smoothing,
            delta=delta,
            sampling_sigma=sampling_sigma,
            interface_func=interface_func,
        )

        rows.append(
            row
        )

        runs_df = (
            pd.DataFrame(
                rows
            )
            .sort_values(
                "run"
            )
            .reset_index(
                drop=True
            )
        )

        runs_df.to_csv(
            RUNS_CSV,
            index=False,
        )

        save_case_visuals(
            run_number=run_number,
            metrics_row=row,
            surfaces=surfaces,
            surface_points_df=surface_points_df,
        )

        print(
            "Interface match: "
            f"{row['quality_mean_percent']:.3f}%"
        )
        print(
            "Lithology match: "
            f"{row['lithology_match_percent']:.3f}%"
        )
        print(
            "Mean RMSE: "
            f"{row['mean_rmse']:.4f}"
        )
        print(
            "Mean MAE: "
            f"{row['mean_mae']:.4f}"
        )

    final_df = (
        pd.DataFrame(
            rows
        )
        .sort_values(
            "run"
        )
        .reset_index(
            drop=True
        )
    )

    if len(final_df) != total_runs:
        raise RuntimeError(
            f"Expected {total_runs} completed runs, "
            f"but found {len(final_df)}."
        )

    return final_df


# %%
def analyze_one_response(
    parameter_values,
    runs_df,
    response_name,
    response_info,
):
    model_output = (
        runs_df[
            response_info[
                "column"
            ]
        ]
        .to_numpy(
            dtype=float
        )
    )

    sensitivity = (
        morris_analyze.analyze(
            PROBLEM,
            parameter_values,
            model_output,
            num_resamples=1000,
            conf_level=0.95,
            print_to_console=False,
            num_levels=MORRIS_LEVELS,
            seed=MORRIS_SEED,
            scaled=False,
        )
    )

    ranking_df = pd.DataFrame({
        "response": response_name,
        "response_label": (
            response_info[
                "label"
            ]
        ),
        "response_direction": (
            response_info[
                "direction"
            ]
        ),
        "parameter": (
            PROBLEM[
                "names"
            ]
        ),
        "mu": sensitivity[
            "mu"
        ],
        "mu_star": sensitivity[
            "mu_star"
        ],
        "morris_sigma": sensitivity[
            "sigma"
        ],
        "mu_star_conf": sensitivity[
            "mu_star_conf"
        ],
    })

    return (
        ranking_df
        .sort_values(
            "mu_star",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


# %%
def plot_one_response(
    ranking_df,
    response_name,
    response_label,
):
    response_dir = os.path.join(
        MORRIS_PLOTS_DIR,
        response_name,
    )

    os.makedirs(
        response_dir,
        exist_ok=True,
    )

    plot_df = (
        ranking_df
        .sort_values(
            "mu_star",
            ascending=True,
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.barh(
        plot_df[
            "parameter"
        ],
        plot_df[
            "mu_star"
        ],
    )

    ax.set_title(
        (
            "Morris Parameter Importance\n"
            f"{response_label}"
        ),
        fontweight="bold",
    )

    ax.set_xlabel(
        r"$\mu^*$"
    )
    ax.set_ylabel(
        "Parameter"
    )
    ax.grid(
        axis="x",
        alpha=0.25,
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            response_dir,
            "mu_star_ranking.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )

    if (
        SHOW_PRIMARY_MORRIS_PLOTS
        and response_name
        == PRIMARY_RESPONSE
    ):
        plt.show(
            block=True
        )

    plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.scatter(
        ranking_df[
            "mu_star"
        ],
        ranking_df[
            "morris_sigma"
        ],
        s=80,
    )

    for _, row in (
        ranking_df.iterrows()
    ):
        ax.annotate(
            row[
                "parameter"
            ],
            (
                row[
                    "mu_star"
                ],
                row[
                    "morris_sigma"
                ],
            ),
            xytext=(6, 5),
            textcoords="offset points",
        )

    ax.set_title(
        (
            "Morris Importance and "
            "Effect Variability\n"
            f"{response_label}"
        ),
        fontweight="bold",
    )

    ax.set_xlabel(
        r"$\mu^*$"
    )
    ax.set_ylabel(
        r"Morris $\sigma$"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            response_dir,
            "mu_star_vs_sigma.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )

    if (
        SHOW_PRIMARY_MORRIS_PLOTS
        and response_name
        == PRIMARY_RESPONSE
    ):
        plt.show(
            block=True
        )

    plt.close(fig)


# %%
def add_relative_importance(
    raw_rankings_df,
):
    parts = []

    for _, group_df in (
        raw_rankings_df.groupby(
            "response",
            sort=False,
        )
    ):
        group_df = (
            group_df.copy()
        )

        maximum = (
            group_df[
                "mu_star"
            ].max()
        )

        if (
            np.isfinite(maximum)
            and maximum > 0
        ):
            group_df[
                "relative_mu_star"
            ] = (
                group_df[
                    "mu_star"
                ]
                / maximum
            )
        else:
            group_df[
                "relative_mu_star"
            ] = 0.0

        parts.append(
            group_df
        )

    return pd.concat(
        parts,
        ignore_index=True,
    )


def plot_relative_importance(
    relative_df,
):
    pivot_df = (
        relative_df
        .pivot(
            index="parameter",
            columns="response",
            values="relative_mu_star",
        )
        .reindex(
            PROBLEM[
                "names"
            ]
        )
    )

    ax = pivot_df.plot(
        kind="bar",
        figsize=(10, 6),
    )

    ax.set_title(
        (
            "Relative Morris Parameter "
            "Importance Across Quality Metrics"
        ),
        fontweight="bold",
    )

    ax.set_xlabel(
        "Parameter"
    )
    ax.set_ylabel(
        (
            "Relative "
            r"$\mu^*$ "
            "(maximum within response = 1)"
        )
    )

    ax.set_ylim(
        0.0,
        1.10,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    plt.xticks(
        rotation=0
    )

    plt.tight_layout()

    plt.savefig(
        RELATIVE_IMPORTANCE_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    if SHOW_CROSS_RESPONSE_PLOT:
        plt.show(
            block=True
        )

    plt.close()


# %%
def analyze_all_responses(
    parameter_values,
    runs_df,
):
    all_rankings = []

    for (
        response_name,
        response_info,
    ) in RESPONSES.items():

        ranking_df = (
            analyze_one_response(
                parameter_values=parameter_values,
                runs_df=runs_df,
                response_name=response_name,
                response_info=response_info,
            )
        )

        all_rankings.append(
            ranking_df
        )

        plot_one_response(
            ranking_df=ranking_df,
            response_name=response_name,
            response_label=response_info[
                "label"
            ],
        )

    raw_rankings_df = (
        pd.concat(
            all_rankings,
            ignore_index=True,
        )
    )

    raw_rankings_df.to_csv(
        RAW_RANKING_CSV,
        index=False,
    )

    relative_df = (
        add_relative_importance(
            raw_rankings_df
        )
    )

    relative_df.to_csv(
        RELATIVE_RANKING_CSV,
        index=False,
    )

    plot_relative_importance(
        relative_df
    )

    return (
        raw_rankings_df,
        relative_df,
    )


# %%
def print_final_summary(
    runs_df,
    raw_rankings_df,
):
    print("\n" + "=" * 80)
    print("FINAL MORRIS SUMMARY")
    print("=" * 80)

    print("\nResponse ranges:")

    rows = []

    for (
        response_name,
        response_info,
    ) in RESPONSES.items():

        values = runs_df[
            response_info[
                "column"
            ]
        ]

        rows.append({
            "response": response_name,
            "minimum": float(
                values.min()
            ),
            "mean": float(
                values.mean()
            ),
            "maximum": float(
                values.max()
            ),
            "range": float(
                values.max()
                - values.min()
            ),
        })

    print(
        pd.DataFrame(
            rows
        ).to_string(
            index=False
        )
    )

    for response_name in (
        RESPONSES.keys()
    ):
        subset = (
            raw_rankings_df[
                raw_rankings_df[
                    "response"
                ]
                == response_name
            ]
            .sort_values(
                "mu_star",
                ascending=False,
            )
        )

        print("\n" + "-" * 80)
        print(
            RESPONSES[
                response_name
            ]["label"]
        )

        print(
            subset[
                [
                    "parameter",
                    "mu",
                    "mu_star",
                    "morris_sigma",
                    "mu_star_conf",
                ]
            ].to_string(
                index=False
            )
        )


# %%
def run_final_morris():
    validate_user_settings()
    make_output_directories()
    save_configuration()

    print_dependency_versions()
    print_experiment_configuration()

    (
        parameter_values,
        design_df,
    ) = generate_morris_design()

    print("\nMorris design saved to:")
    print(DESIGN_CSV)

    print("\nFirst design rows:")
    print(
        design_df.head().to_string(
            index=False
        )
    )

    runs_df = (
        evaluate_morris_design(
            parameter_values
        )
    )

    (
        raw_rankings_df,
        relative_df,
    ) = analyze_all_responses(
        parameter_values=parameter_values,
        runs_df=runs_df,
    )

    print_final_summary(
        runs_df=runs_df,
        raw_rankings_df=raw_rankings_df,
    )

    print("\nResults saved under:")
    print(RESULTS_DIR)

    return {
        "design": design_df,
        "runs": runs_df,
        "rankings": raw_rankings_df,
        "relative_rankings": relative_df,
    }


# %%
if __name__ == "__main__":
    final_morris_results = (
        run_final_morris()
    )
