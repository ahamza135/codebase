# %%
# Phase 2 - Morris screening for the RBF interpolation
#
# For this first test I keep the setup small: one scenario, one sampling
# configuration and one seed. Smoothing and epsilon are varied with Morris,
# while the kernel and number of neighbours stay fixed.
#
# The script saves the individual run results, Morris ranking and the
# reconstruction/sensitivity plots.


# %%
# Imports

import os
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree

try:
    from SALib.sample import morris as morris_sample
    from SALib.analyze import morris as morris_analyze
except ImportError as exc:
    raise ImportError(
        "SALib is required for Phase 2 Morris screening.\n"
        "Install SALib 1.5.1 using:\n"
        'python -m pip install "numpy==1.26.4" "SALib==1.5.1"'
    ) from exc


# Reuse the Phase 1 interpolation, metrics and plotting instead of duplicating them.
from thesis_AHS import experiment_sampling_kernel_quality as phase1

from thesis_AHS.ground_truth.ground_truth import (
    sinfold_two_layer_interfaces,
)

from thesis_AHS.sampling import (
    sample_two_layer_surface_points_by_method,
)


# %%
# Phase 1 references

GRID_EXTENT = phase1.GRID_EXTENT
SCENARIOS = phase1.SCENARIOS
PLOT_3D_SURFACE_STEP = phase1.PLOT_3D_SURFACE_STEP


# %%
# Phase 2 experiment settings

RESULTS_DIR = "results"

# Fixed setup for the first Morris test.
SCENARIO_NAME = "gentle_fold"
SAMPLING_METHOD = "irregular_sparse"
SAMPLING_SEED = 0

# Gaussian is used here because epsilon has a separate effect for this kernel.
KERNEL_NAME = "gaussian"

# Only add a label for plotting; the Phase 1 kernel list stays unchanged.
phase1.KERNEL_LABELS["gaussian"] = "Gaussian kernel"

# Keep neighbours fixed for now.
NEIGHBORS = None


# %%
# Plot settings

# Reconstruction plots
CREATE_CASE_2D_PLOTS = True
CREATE_CASE_3D_PLOTS = True

# Show the reconstruction plots as well as saving them.
SHOW_CASE_PLOTS = True

# Morris plots
CREATE_MORRIS_PLOTS = True

# Show the Morris plots as well as saving them.
SHOW_MORRIS_PLOTS = True


# %%
# Morris settings

# Keep the first design small: 4 trajectories and 2 factors = 12 WBGeo runs.

MORRIS_TRAJECTORIES = 4
MORRIS_LEVELS = 4
MORRIS_SEED = 123


# %%
# Pilot parameter bounds

# Pilot bounds only. These can still be changed before the full Morris run.

SMOOTHING_BOUNDS = (
    0.001,
    0.10,
)

# Scale epsilon using the point spacing of the selected sampling case.

EPSILON_REFERENCE_MULTIPLIERS = (
    0.5,
    2.0,
)


# %%
# Output files

RUNS_CSV = os.path.join(
    RESULTS_DIR,
    "phase2_morris_rbf_prototype_runs.csv",
)

RANKING_CSV = os.path.join(
    RESULTS_DIR,
    "phase2_morris_rbf_prototype_ranking.csv",
)

MORRIS_SCATTER_PATH = os.path.join(
    RESULTS_DIR,
    "phase2_morris_mu_star_vs_sigma.png",
)

MORRIS_RANKING_PATH = os.path.join(
    RESULTS_DIR,
    "phase2_morris_mu_star_ranking.png",
)


# %%
# Package versions

def print_dependency_versions():
    """Print the main package versions used for this run."""

    print("\nPackage versions")
    print("-" * 50)

    for package_name in (
        "SALib",
        "scipy",
        "numpy",
        "pandas",
    ):
        try:
            package_version = version(package_name)

            print(
                f"{package_name}: "
                f"{package_version}"
            )

        except PackageNotFoundError:

            print(
                f"{package_name}: "
                f"NOT INSTALLED"
            )


# %%
# Reference sampling

def build_reference_surface_points():
    """
    Recreate the selected Phase 1 sampling case.

    I only use these points here to estimate a sensible scale for epsilon.
    """

    scenario = SCENARIOS[
        SCENARIO_NAME
    ]

    (
        x_min,
        x_max,
        y_min,
        y_max,
        _,
        _,
    ) = GRID_EXTENT

    interface_func = lambda x, y: (
        sinfold_two_layer_interfaces(
            x,
            y,
            z0=scenario["z0"],
            thickness=scenario["thickness"],
            amplitude=scenario["amplitude"],
            wavelength=scenario["wavelength"],
        )
    )

    surface_points_df = (
        sample_two_layer_surface_points_by_method(
            sampling_method=SAMPLING_METHOD,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            interface_func=interface_func,
            seed=SAMPLING_SEED,
            lower_name="rock1",
            upper_name="rock2",
        )
    )

    return surface_points_df


# %%
# Sample spacing

def calculate_mean_nearest_neighbour_distance(
    surface_points_df,
):
    """Return the mean nearest-neighbour distance between the sample points."""

    coordinates = surface_points_df[
        [
            "X",
            "Y",
            "Z",
        ]
    ].to_numpy(
        dtype=float
    )

    if len(coordinates) < 2:

        raise ValueError(
            "At least two sampling points are required."
        )

    tree = cKDTree(
        coordinates
    )

    # k=2: the first result is the point itself, the second is its nearest neighbour.

    distances, _ = tree.query(
        coordinates,
        k=2,
    )

    nearest_distances = (
        distances[:, 1]
    )

    nearest_distances = (
        nearest_distances[
            np.isfinite(
                nearest_distances
            )
            & (
                nearest_distances > 0
            )
        ]
    )

    if nearest_distances.size == 0:

        raise ValueError(
            "Could not calculate a positive "
            "nearest-neighbour distance."
        )

    return float(
        np.mean(
            nearest_distances
        )
    )


# %%
# Epsilon scale

def calculate_reference_epsilon():
    """
    Set a reference epsilon from the mean point spacing.

    epsilon_reference = 1 / mean nearest-neighbour distance
    """

    surface_points_df = (
        build_reference_surface_points()
    )

    mean_nn_distance = (
        calculate_mean_nearest_neighbour_distance(
            surface_points_df
        )
    )

    epsilon_reference = (
        1.0
        / mean_nn_distance
    )

    return (
        epsilon_reference,
        mean_nn_distance,
    )


# %%
# Morris setup

def build_morris_problem():
    """
    Define the Morris problem for the current test.

    Smoothing and epsilon are varied. Scenario, sampling, seed, kernel and
    neighbours stay fixed so the parameter effects can be isolated.
    """

    (
        epsilon_reference,
        mean_nn_distance,
    ) = calculate_reference_epsilon()

    epsilon_bounds = (
        EPSILON_REFERENCE_MULTIPLIERS[0]
        * epsilon_reference,

        EPSILON_REFERENCE_MULTIPLIERS[1]
        * epsilon_reference,
    )

    problem = {
        "num_vars": 2,

        "names": [
            "smoothing",
            "epsilon",
        ],

        "bounds": [
            list(
                SMOOTHING_BOUNDS
            ),

            list(
                epsilon_bounds
            ),
        ],
    }

    print(
        "\nMorris prototype definition"
    )

    print(
        "-" * 60
    )

    print(
        f"Scenario:        "
        f"{SCENARIO_NAME}"
    )

    print(
        f"Sampling method: "
        f"{SAMPLING_METHOD}"
    )

    print(
        f"Sampling seed:   "
        f"{SAMPLING_SEED}"
    )

    print(
        f"Kernel:          "
        f"{KERNEL_NAME}"
    )

    print(
        f"Neighbors:       "
        f"{NEIGHBORS}"
    )

    print(
        f"Mean nearest-neighbour distance: "
        f"{mean_nn_distance:.6g}"
    )

    print(
        f"Reference epsilon: "
        f"{epsilon_reference:.6g}"
    )

    print(
        f"Smoothing bounds: "
        f"{SMOOTHING_BOUNDS}"
    )

    print(
        f"Epsilon bounds: "
        f"{epsilon_bounds}"
    )

    return problem


# %%
# Morris design

def generate_morris_design(
    problem=None,
):
    """Generate the Morris parameter combinations without running WBGeo."""

    if problem is None:

        problem = (
            build_morris_problem()
        )

    parameter_values = (
        morris_sample.sample(
            problem,
            N=MORRIS_TRAJECTORIES,
            num_levels=MORRIS_LEVELS,
            optimal_trajectories=None,
            seed=MORRIS_SEED,
        )
    )

    design_df = pd.DataFrame(
        parameter_values,
        columns=problem["names"],
    )

    print(
        "\nGenerated Morris design"
    )

    print(
        "-" * 60
    )

    print(
        f"Factors: "
        f"{parameter_values.shape[1]}"
    )

    print(
        f"WBGeo runs required: "
        f"{parameter_values.shape[0]}"
    )

    print(
        "\nParameter combinations:"
    )

    print(
        design_df.to_string(
            index=True
        )
    )

    return (
        parameter_values,
        design_df,
    )


# %%
# Reconstruction plots

def create_case_plots(
    metrics_row,
    surfaces,
    surface_points_df,
    case_name,
):
    """
    Save the 2D and 3D reconstruction plots for one run.

    They are also shown on screen when SHOW_CASE_PLOTS is True.
    """

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    scenario_label = (
        SCENARIOS[
            SCENARIO_NAME
        ]["label"]
    )


    # 2D cross-section

    if CREATE_CASE_2D_PLOTS:

        output_2d_path = os.path.join(
            RESULTS_DIR,
            f"{case_name}_2d.png",
        )

        phase1.plot_single_case_2d(
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            metrics_row=metrics_row,
            scenario_label=scenario_label,
            sampling_method=SAMPLING_METHOD,
            kernel_name=KERNEL_NAME,
            output_path=output_2d_path,
            show_plot=SHOW_CASE_PLOTS,
        )

        print(
            "\n2D reconstruction saved:"
        )

        print(
            output_2d_path
        )


    # 3D view

    if CREATE_CASE_3D_PLOTS:

        output_3d_path = os.path.join(
            RESULTS_DIR,
            f"{case_name}_3d.png",
        )

        phase1.plot_single_case_3d(
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            metrics_row=metrics_row,
            scenario_label=scenario_label,
            sampling_method=SAMPLING_METHOD,
            kernel_name=KERNEL_NAME,
            output_path=output_3d_path,
            surface_step=PLOT_3D_SURFACE_STEP,
            show_plot=SHOW_CASE_PLOTS,
        )

        print(
            "\n3D reconstruction saved:"
        )

        print(
            output_3d_path
        )


# %%
# One-case test

def run_phase2_smoke_test():
    """
    Run one Gaussian case before starting the full Morris test.

    This is mainly a quick check that the Phase 2 parameters pass correctly
    through the Phase 1 WBGeo workflow and still return the expected metrics
    and plots.
    """

    print_dependency_versions()

    problem = (
        build_morris_problem()
    )

    (
        smoothing_min,
        smoothing_max,
    ) = problem["bounds"][0]

    (
        epsilon_min,
        epsilon_max,
    ) = problem["bounds"][1]

    smoothing = (
        smoothing_min
        + smoothing_max
    ) / 2.0

    epsilon = (
        epsilon_min
        + epsilon_max
    ) / 2.0


    print(
        "\nRunning ONE Phase 2 smoke-test case"
    )

    print(
        "-" * 60
    )

    print(
        f"smoothing = "
        f"{smoothing:.8g}"
    )

    print(
        f"epsilon   = "
        f"{epsilon:.8g}"
    )

    print(
        f"neighbors = "
        f"{NEIGHBORS}"
    )


    (
        metrics_row,
        surfaces,
        surface_points_df,
    ) = phase1.run_single_case(

        scenario_name=SCENARIO_NAME,

        sampling_method=SAMPLING_METHOD,

        kernel_name=KERNEL_NAME,

        seed=SAMPLING_SEED,

        verbose=False,

        rbf_params={
            "smoothing": smoothing,
            "epsilon": epsilon,
            "neighbors": NEIGHBORS,
        },
    )


    print(
        "\nPhase 2 smoke-test metrics"
    )

    print(
        "-" * 60
    )

    print(
        pd.Series(
            metrics_row
        )
    )


    create_case_plots(
        metrics_row=metrics_row,
        surfaces=surfaces,
        surface_points_df=surface_points_df,
        case_name="phase2_smoke_test",
    )


    return (
        metrics_row,
        surfaces,
        surface_points_df,
    )


# %%
# Run Morris cases

def evaluate_morris_samples(
    parameter_values,
):
    """
    Run WBGeo for each row of the Morris design.

    Lithology match is the main Morris response, but the interface metrics are
    kept as well. The CSV is updated after every run so completed cases are not
    lost if something fails later.
    """

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    number_of_runs = (
        parameter_values.shape[0]
    )

    outputs = np.empty(
        number_of_runs,
        dtype=float,
    )

    rows = []


    for (
        run_index,
        values,
    ) in enumerate(
        parameter_values,
        start=1,
    ):

        smoothing = float(
            values[0]
        )

        epsilon = float(
            values[1]
        )


        print(
            "\n"
            + "=" * 70
        )

        print(
            f"Morris run "
            f"{run_index}/"
            f"{number_of_runs}"
        )

        print(
            "=" * 70
        )

        print(
            f"smoothing = "
            f"{smoothing:.8g}"
        )

        print(
            f"epsilon   = "
            f"{epsilon:.8g}"
        )

        print(
            f"neighbors = "
            f"{NEIGHBORS}"
        )


        (
            metrics_row,
            surfaces,
            surface_points_df,
        ) = phase1.run_single_case(

            scenario_name=SCENARIO_NAME,

            sampling_method=SAMPLING_METHOD,

            kernel_name=KERNEL_NAME,

            seed=SAMPLING_SEED,

            verbose=False,

            rbf_params={
                "smoothing": smoothing,
                "epsilon": epsilon,
                "neighbors": NEIGHBORS,
            },
        )


        lithology_match = float(
            metrics_row[
                "lithology_match_percent"
            ]
        )

        outputs[
            run_index - 1
        ] = lithology_match


        # Store the metrics for this run

        rows.append(
            {
                "run":
                    run_index,

                "scenario":
                    SCENARIO_NAME,

                "sampling_method":
                    SAMPLING_METHOD,

                "sampling_seed":
                    SAMPLING_SEED,

                "kernel":
                    KERNEL_NAME,

                "smoothing":
                    smoothing,

                "epsilon":
                    epsilon,

                "neighbors":
                    NEIGHBORS,

                "lithology_match_percent":
                    lithology_match,

                "quality_mean_percent":
                    metrics_row[
                        "quality_mean_percent"
                    ],

                "rmse_lower":
                    metrics_row[
                        "rmse_lower"
                    ],

                "rmse_upper":
                    metrics_row[
                        "rmse_upper"
                    ],

                "mae_lower":
                    metrics_row[
                        "mae_lower"
                    ],

                "mae_upper":
                    metrics_row[
                        "mae_upper"
                    ],
            }
        )


        runs_df = pd.DataFrame(
            rows
        )

        runs_df.to_csv(
            RUNS_CSV,
            index=False,
        )


        print(
            f"\nLithology match = "
            f"{lithology_match:.4f}%"
        )


        # Save/show the reconstruction for this parameter combination

        case_name = (
            f"phase2_morris_"
            f"run{run_index:02d}_"
            f"{SCENARIO_NAME}_"
            f"{SAMPLING_METHOD}_"
            f"{KERNEL_NAME}"
        )

        create_case_plots(
            metrics_row=metrics_row,
            surfaces=surfaces,
            surface_points_df=surface_points_df,
            case_name=case_name,
        )


    runs_df = pd.DataFrame(
        rows
    )

    return (
        outputs,
        runs_df,
    )


# %%
# Morris analysis

def analyze_morris(
    problem,
    parameter_values,
    outputs,
):
    """
    Calculate the Morris elementary-effect statistics.

    mu keeps the direction of the effect, mu* is used for the main importance
    ranking, and sigma shows how much the effect changes across the sampled
    parameter space.
    """

    sensitivity = (
        morris_analyze.analyze(

            problem,

            parameter_values,

            outputs,

            num_resamples=100,

            conf_level=0.95,

            scaled=False,

            print_to_console=False,

            num_levels=MORRIS_LEVELS,

            seed=MORRIS_SEED,
        )
    )


    ranking_df = pd.DataFrame(
        {
            "parameter":
                sensitivity[
                    "names"
                ],

            "mu":
                np.asarray(
                    sensitivity[
                        "mu"
                    ],
                    dtype=float,
                ),

            "mu_star":
                np.asarray(
                    sensitivity[
                        "mu_star"
                    ],
                    dtype=float,
                ),

            "sigma":
                np.asarray(
                    sensitivity[
                        "sigma"
                    ],
                    dtype=float,
                ),

            "mu_star_conf":
                np.asarray(
                    sensitivity[
                        "mu_star_conf"
                    ],
                    dtype=float,
                ),
        }
    )


    ranking_df = (
        ranking_df.sort_values(
            "mu_star",
            ascending=False,
            ignore_index=True,
        )
    )


    ranking_df.to_csv(
        RANKING_CSV,
        index=False,
    )


    print(
        "\nMorris parameter ranking by mu*"
    )

    print(
        "-" * 70
    )

    print(
        ranking_df.to_string(
            index=False
        )
    )


    return (
        sensitivity,
        ranking_df,
    )


# %%
# Morris plots

def plot_morris_results(
    ranking_df,
):
    """
    Plot the Morris results as mu* versus sigma and as a mu* ranking.

    Both figures are saved and can also be displayed.
    """

    if not CREATE_MORRIS_PLOTS:
        return


    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )


    # mu* versus sigma

    fig_scatter, ax_scatter = (
        plt.subplots(
            figsize=(8, 6)
        )
    )


    ax_scatter.scatter(
        ranking_df["mu_star"],
        ranking_df["sigma"],
        s=120,
        alpha=0.85,
    )


    for _, row in ranking_df.iterrows():

        ax_scatter.annotate(

            row["parameter"],

            (
                row["mu_star"],
                row["sigma"],
            ),

            xytext=(8, 6),

            textcoords="offset points",

            fontsize=11,

            fontweight="bold",
        )


    ax_scatter.set_xlabel(
        r"$\mu^*$ - Mean Absolute Elementary Effect",
        fontsize=11,
    )

    ax_scatter.set_ylabel(
        r"$\sigma$ - Standard Deviation of Elementary Effects",
        fontsize=11,
    )

    ax_scatter.set_title(
        "Morris Screening: Parameter Importance and Effect Variability",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    ax_scatter.grid(
        True,
        alpha=0.25,
    )

    plt.tight_layout()


    fig_scatter.savefig(
        MORRIS_SCATTER_PATH,
        dpi=300,
        bbox_inches="tight",
    )


    print(
        "\nMorris mu* vs sigma plot saved:"
    )

    print(
        MORRIS_SCATTER_PATH
    )


    # mu* ranking

    ranking_plot_df = (
        ranking_df.sort_values(
            "mu_star",
            ascending=True,
        )
    )


    fig_bar, ax_bar = (
        plt.subplots(
            figsize=(8, 5)
        )
    )


    ax_bar.barh(
        ranking_plot_df[
            "parameter"
        ],

        ranking_plot_df[
            "mu_star"
        ],
    )


    ax_bar.set_xlabel(
        r"$\mu^*$ - Mean Absolute Elementary Effect",
        fontsize=11,
    )

    ax_bar.set_ylabel(
        "RBF Parameter",
        fontsize=11,
    )

    ax_bar.set_title(
        "Morris Screening: Parameter Importance Ranking",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )


    ax_bar.grid(
        axis="x",
        alpha=0.25,
    )


    plt.tight_layout()


    fig_bar.savefig(
        MORRIS_RANKING_PATH,
        dpi=300,
        bbox_inches="tight",
    )


    print(
        "\nMorris ranking plot saved:"
    )

    print(
        MORRIS_RANKING_PATH
    )


    # Show both figures after they have been saved.
    if SHOW_MORRIS_PLOTS:

        plt.show(
            block=True
        )


    plt.close(
        fig_scatter
    )

    plt.close(
        fig_bar
    )


# %%
# Full pilot run

def run_morris_prototype():
    """
    Run the complete pilot Morris workflow.

    The Morris design is passed through the same WBGeo and ground-truth
    evaluation used in Phase 1. After all cases finish, the elementary effects,
    ranking and sensitivity plots are calculated.
    """

    print_dependency_versions()


    problem = (
        build_morris_problem()
    )


    (
        parameter_values,
        design_df,
    ) = generate_morris_design(
        problem=problem
    )


    (
        outputs,
        runs_df,
    ) = evaluate_morris_samples(
        parameter_values=
            parameter_values
    )


    (
        sensitivity,
        ranking_df,
    ) = analyze_morris(

        problem=
            problem,

        parameter_values=
            parameter_values,

        outputs=
            outputs,
    )


    plot_morris_results(
        ranking_df=
            ranking_df
    )


    print(
        "\n"
        + "=" * 70
    )

    print(
        "MORRIS PROTOTYPE FINISHED SUCCESSFULLY"
    )

    print(
        "=" * 70
    )


    print(
        "\nNumerical run results:"
    )

    print(
        runs_df.to_string(
            index=False
        )
    )


    print(
        "\nParameter ranking:"
    )

    print(
        ranking_df.to_string(
            index=False
        )
    )


    print(
        "\nSaved Phase 2 outputs:"
    )

    print(
        RUNS_CSV
    )

    print(
        RANKING_CSV
    )

    print(
        MORRIS_SCATTER_PATH
    )

    print(
        MORRIS_RANKING_PATH
    )


    return (
        runs_df,
        ranking_df,
        sensitivity,
    )





# %%
# Pilot result check
#
# Look at the score range and the best/worst cases before increasing the
# number of Morris trajectories. This also helps decide whether the current
# parameter bounds are reasonable.


def inspect_pilot_results(
    runs_csv=RUNS_CSV,
    show_plots=True,
):
    """
    Inspect the finished pilot without rerunning WBGeo.

    The existing CSV is used to print basic statistics, show the best and worst
    parameter combinations, and plot each Morris factor against lithology match.
    """

    if not os.path.exists(runs_csv):
        raise FileNotFoundError(
            f"Pilot results file not found: {runs_csv}"
        )

    df = pd.read_csv(runs_csv)

    required_columns = [
        "smoothing",
        "epsilon",
        "lithology_match_percent",
        "quality_mean_percent",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns in pilot CSV: "
            f"{missing_columns}"
        )


    # Overall score summary

    print(
        "\n"
        + "=" * 75
    )

    print(
        "PHASE 2 MORRIS PILOT INSPECTION"
    )

    print(
        "=" * 75
    )

    print(
        f"\nNumber of completed runs: "
        f"{len(df)}"
    )


    print(
        "\nLithology-match statistics"
    )

    print(
        "-" * 50
    )

    print(
        df[
            "lithology_match_percent"
        ].describe()
    )


    print(
        "\nInterface-match statistics"
    )

    print(
        "-" * 50
    )

    print(
        df[
            "quality_mean_percent"
        ].describe()
    )


    # Best lithology-match cases

    best_cases = (
        df.sort_values(
            "lithology_match_percent",
            ascending=False,
        )
        .head(5)
    )


    print(
        "\nBest parameter combinations "
        "by lithology match"
    )

    print(
        "-" * 75
    )

    print(
        best_cases[
            [
                "run",
                "smoothing",
                "epsilon",
                "lithology_match_percent",
                "quality_mean_percent",
            ]
        ].to_string(
            index=False
        )
    )


    # Worst lithology-match cases

    worst_cases = (
        df.sort_values(
            "lithology_match_percent",
            ascending=True,
        )
        .head(5)
    )


    print(
        "\nWorst parameter combinations "
        "by lithology match"
    )

    print(
        "-" * 75
    )

    print(
        worst_cases[
            [
                "run",
                "smoothing",
                "epsilon",
                "lithology_match_percent",
                "quality_mean_percent",
            ]
        ].to_string(
            index=False
        )
    )


    # Simple correlation check for context only; Morris remains the sensitivity method.

    correlation_columns = [
        "smoothing",
        "epsilon",
        "lithology_match_percent",
        "quality_mean_percent",
    ]

    correlation_df = (
        df[
            correlation_columns
        ]
        .corr()
    )


    print(
        "\nDiagnostic correlation matrix"
    )

    print(
        "-" * 75
    )

    print(
        correlation_df
    )


    # Epsilon versus lithology match

    fig_epsilon, ax_epsilon = (
        plt.subplots(
            figsize=(8, 6)
        )
    )


    scatter_epsilon = (
        ax_epsilon.scatter(
            df["epsilon"],
            df["lithology_match_percent"],
            s=85,
            alpha=0.8,
        )
    )


    for _, row in df.iterrows():

        ax_epsilon.annotate(
            f"{int(row['run'])}",
            (
                row["epsilon"],
                row["lithology_match_percent"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )


    ax_epsilon.set_xlabel(
        "Gaussian epsilon",
        fontsize=11,
    )

    ax_epsilon.set_ylabel(
        "Lithology match (%)",
        fontsize=11,
    )

    ax_epsilon.set_title(
        "Pilot Morris Runs: Epsilon vs Lithology Match",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    ax_epsilon.grid(
        True,
        alpha=0.25,
    )

    plt.tight_layout()


    epsilon_plot_path = os.path.join(
        RESULTS_DIR,
        "phase2_pilot_epsilon_vs_lithology_match.png",
    )


    fig_epsilon.savefig(
        epsilon_plot_path,
        dpi=300,
        bbox_inches="tight",
    )


    # Smoothing versus lithology match

    fig_smoothing, ax_smoothing = (
        plt.subplots(
            figsize=(8, 6)
        )
    )


    ax_smoothing.scatter(
        df["smoothing"],
        df["lithology_match_percent"],
        s=85,
        alpha=0.8,
    )


    for _, row in df.iterrows():

        ax_smoothing.annotate(
            f"{int(row['run'])}",
            (
                row["smoothing"],
                row["lithology_match_percent"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )


    ax_smoothing.set_xlabel(
        "RBF smoothing",
        fontsize=11,
    )

    ax_smoothing.set_ylabel(
        "Lithology match (%)",
        fontsize=11,
    )

    ax_smoothing.set_title(
        "Pilot Morris Runs: Smoothing vs Lithology Match",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    ax_smoothing.grid(
        True,
        alpha=0.25,
    )

    plt.tight_layout()


    smoothing_plot_path = os.path.join(
        RESULTS_DIR,
        "phase2_pilot_smoothing_vs_lithology_match.png",
    )


    fig_smoothing.savefig(
        smoothing_plot_path,
        dpi=300,
        bbox_inches="tight",
    )


    print(
        "\nDiagnostic figures saved:"
    )

    print(
        epsilon_plot_path
    )

    print(
        smoothing_plot_path
    )


    if show_plots:

        plt.show(
            block=True
        )


    plt.close(
        fig_epsilon
    )

    plt.close(
        fig_smoothing
    )


    return (
        df,
        best_cases,
        worst_cases,
        correlation_df,
    )

# %%
# Inspect the finished 12-run pilot without rerunning WBGeo.

pilot_df, best_cases, worst_cases, pilot_correlations = (
    inspect_pilot_results(
        show_plots=True
    )
)

# %%
# Optional: run one Gaussian test case only.
#
# metrics_row, surfaces, surface_points_df = run_phase2_smoke_test()


# %%
# Run the complete 12-case Morris pilot.

if __name__ == "__main__":

    runs_df, ranking_df, sensitivity = (
        run_morris_prototype()
    )