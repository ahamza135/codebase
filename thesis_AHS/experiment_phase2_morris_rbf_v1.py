# %%
# Phase 2 - Morris screening prototype for WBGeo RBF interpolation
#
# Purpose:
#   1. Reuse the established Phase 1 benchmark framework.
#   2. Test custom numerical RBF parameters through run_single_case().
#   3. Build a small Morris design.
#   4. Use lithology_match_percent as the primary model output.
#   5. Calculate mu, mu*, sigma, and parameter ranking.
#
# Important:
#   - Just a  prototype.
#   - Sampling method, scenario, kernel, and seed are fixed.
#   - Morris factors are numerical only: smoothing and epsilon.
#   - neighbors is kept fixed at None for this first test.

# %%
# Imports

import os
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

try:
    from SALib.sample import morris as morris_sample
    from SALib.analyze import morris as morris_analyze
except ImportError as exc:
    raise ImportError(
        "SALib is required for Phase 2 Morris screening.\n"
        "Install it in the active PyCharm environment with:\n"
        "python -m pip install SALib"
    ) from exc

from thesis_AHS.experiment_sampling_kernel_quality import (
    GRID_EXTENT,
    SCENARIOS,
    run_single_case,
)
from thesis_AHS.ground_truth.ground_truth import (
    sinfold_two_layer_interfaces,
)
from thesis_AHS.sampling import (
    sample_two_layer_surface_points_by_method,
)


# %%
# Prototype settings

RESULTS_DIR = "results"

# Fixed experimental conditions for the first Morris prototype.
SCENARIO_NAME = "gentle_fold"
SAMPLING_METHOD = "irregular_sparse"
SAMPLING_SEED = 0
KERNEL_NAME = "gaussian"

# Keep neighbors fixed for the first prototype.
NEIGHBORS = None

# Deliberately small Morris design.
# Number of WBGeo runs = trajectories * (number_of_factors + 1)
# Here: 4 * (2 + 1) = 12 runs.
MORRIS_TRAJECTORIES = 4
MORRIS_LEVELS = 4
MORRIS_SEED = 123

# Pilot bounds only.
# These are for validating the complete Morris pipeline, not final thesis bounds.
SMOOTHING_BOUNDS = (0.001, 0.10)

# For the Gaussian RBF, epsilon scales distance inside the kernel.
# We derive a reference epsilon from the selected sample spacing:
#
#     epsilon_reference = 1 / mean_nearest_neighbour_distance
#
# This makes epsilon * typical_distance approximately O(1).
EPSILON_REFERENCE_MULTIPLIERS = (0.5, 2.0)

RUNS_CSV = os.path.join(
    RESULTS_DIR,
    "phase2_morris_rbf_prototype_runs.csv",
)

RANKING_CSV = os.path.join(
    RESULTS_DIR,
    "phase2_morris_rbf_prototype_ranking.csv",
)


# %%
# Dependency check

def print_dependency_versions():
    """
    Print package versions used by the prototype.

    Useful for recording the computational environment later in the thesis.
    """
    print("\nPackage versions")
    print("-" * 40)

    for package_name in ("SALib", "scipy", "numpy", "pandas"):
        try:
            print(f"{package_name}: {version(package_name)}")
        except PackageNotFoundError:
            print(f"{package_name}: NOT INSTALLED")


# %%
# Reference sampling configuration

def build_reference_surface_points():
    """
    Recreate the exact Phase 1 sampling configuration selected for the
    first Morris prototype.

    No interpolation is performed here. The points are used only to derive
    a characteristic spatial scale for the Gaussian epsilon pilot range.
    """
    scenario = SCENARIOS[SCENARIO_NAME]

    x_min, x_max, y_min, y_max, _, _ = GRID_EXTENT

    interface_func = lambda x, y: sinfold_two_layer_interfaces(
        x,
        y,
        z0=scenario["z0"],
        thickness=scenario["thickness"],
        amplitude=scenario["amplitude"],
        wavelength=scenario["wavelength"],
    )

    surface_points_df = sample_two_layer_surface_points_by_method(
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

    return surface_points_df


def calculate_mean_nearest_neighbour_distance(surface_points_df):
    """
    Calculate the mean non-zero nearest-neighbour distance in XYZ space.
    """
    coordinates = surface_points_df[
        ["X", "Y", "Z"]
    ].to_numpy(dtype=float)

    if len(coordinates) < 2:
        raise ValueError(
            "At least two surface points are required."
        )

    tree = cKDTree(coordinates)

    # k=2:
    # first neighbour = the point itself
    # second neighbour = nearest different point
    distances, _ = tree.query(coordinates, k=2)

    nearest_distances = distances[:, 1]

    nearest_distances = nearest_distances[
        np.isfinite(nearest_distances)
        & (nearest_distances > 0.0)
    ]

    if nearest_distances.size == 0:
        raise ValueError(
            "Could not calculate a positive nearest-neighbour distance."
        )

    return float(np.mean(nearest_distances))


def calculate_reference_epsilon():
    """
    Calculate the Gaussian epsilon reference value for the selected
    sampling configuration.
    """
    surface_points_df = build_reference_surface_points()

    mean_nn_distance = calculate_mean_nearest_neighbour_distance(
        surface_points_df
    )

    epsilon_reference = 1.0 / mean_nn_distance

    return epsilon_reference, mean_nn_distance


# %%
# Morris problem definition

def build_morris_problem():
    """
    Build the first Morris problem.

    Fixed:
        scenario
        sampling method
        sampling seed
        Gaussian kernel
        neighbors=None

    Morris factors:
        smoothing
        epsilon
    """
    epsilon_reference, mean_nn_distance = (
        calculate_reference_epsilon()
    )

    epsilon_bounds = (
        EPSILON_REFERENCE_MULTIPLIERS[0] * epsilon_reference,
        EPSILON_REFERENCE_MULTIPLIERS[1] * epsilon_reference,
    )

    problem = {
        "num_vars": 2,
        "names": [
            "smoothing",
            "epsilon",
        ],
        "bounds": [
            list(SMOOTHING_BOUNDS),
            list(epsilon_bounds),
        ],
    }

    print("\nMorris prototype definition")
    print("-" * 50)
    print(f"Scenario:        {SCENARIO_NAME}")
    print(f"Sampling method: {SAMPLING_METHOD}")
    print(f"Sampling seed:   {SAMPLING_SEED}")
    print(f"Kernel:          {KERNEL_NAME}")
    print(f"Neighbors:       {NEIGHBORS}")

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
# Morris design only
#
# This block does NOT run WBGeo. It allows us to inspect the Morris
# parameter combinations before doing any expensive interpolation.

def generate_morris_design(problem=None):
    """
    Generate the small Morris input matrix without running WBGeo.
    """
    if problem is None:
        problem = build_morris_problem()

    parameter_values = morris_sample.sample(
        problem,
        N=MORRIS_TRAJECTORIES,
        num_levels=MORRIS_LEVELS,
        optimal_trajectories=None,
        seed=MORRIS_SEED,
    )

    design_df = pd.DataFrame(
        parameter_values,
        columns=problem["names"],
    )

    print("\nGenerated Morris design")
    print("-" * 50)
    print(
        f"Factors: {parameter_values.shape[1]}"
    )
    print(
        f"WBGeo runs required: {parameter_values.shape[0]}"
    )
    print("\nParameter combinations:")
    print(design_df.to_string(index=True))

    return parameter_values, design_df


# %%
# One-run Phase 2 smoke test

def run_phase2_smoke_test():
    """
    Run ONE Gaussian RBF case using custom Phase 2 parameters.

    This should be tested before running the 12-case Morris prototype.

    Purpose:
        Phase 2 parameter values
            ->
        Phase 1 run_single_case()
            ->
        WBGeo Gaussian RBF
            ->
        existing Phase 1 ground-truth metrics
    """
    print_dependency_versions()

    problem = build_morris_problem()

    smoothing_min, smoothing_max = problem["bounds"][0]
    epsilon_min, epsilon_max = problem["bounds"][1]

    smoothing = (
        smoothing_min + smoothing_max
    ) / 2.0

    epsilon = (
        epsilon_min + epsilon_max
    ) / 2.0

    print("\nRunning ONE Phase 2 smoke-test case")
    print("-" * 50)
    print(f"smoothing = {smoothing:.8g}")
    print(f"epsilon   = {epsilon:.8g}")
    print(f"neighbors = {NEIGHBORS}")

    metrics_row, _, _ = run_single_case(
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

    print("\nPhase 2 smoke-test metrics")
    print("-" * 50)
    print(pd.Series(metrics_row))

    return metrics_row


# %%
# WBGeo evaluation of Morris samples

def evaluate_morris_samples(
    parameter_values,
):
    """
    Run WBGeo for every row in the Morris design.

    Primary Morris output:
        lithology_match_percent

    Other Phase 1 metrics are also saved for later inspection.

    The CSV is updated after every successful run so completed work is
    not lost if a later run fails.
    """
    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    outputs = np.empty(
        parameter_values.shape[0],
        dtype=float,
    )

    rows = []

    for run_index, values in enumerate(
        parameter_values,
        start=1,
    ):
        smoothing, epsilon = map(float, values)

        print("\n" + "=" * 70)
        print(
            f"Morris run {run_index}/"
            f"{len(parameter_values)}"
        )
        print("=" * 70)

        print(f"smoothing = {smoothing:.8g}")
        print(f"epsilon   = {epsilon:.8g}")
        print(f"neighbors = {NEIGHBORS}")

        metrics_row, _, _ = run_single_case(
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
            metrics_row["lithology_match_percent"]
        )

        outputs[run_index - 1] = lithology_match

        rows.append(
            {
                "run": run_index,
                "scenario": SCENARIO_NAME,
                "sampling_method": SAMPLING_METHOD,
                "sampling_seed": SAMPLING_SEED,
                "kernel": KERNEL_NAME,
                "smoothing": smoothing,
                "epsilon": epsilon,
                "neighbors": NEIGHBORS,
                "lithology_match_percent": lithology_match,
                "quality_mean_percent":
                    metrics_row["quality_mean_percent"],
                "rmse_lower":
                    metrics_row["rmse_lower"],
                "rmse_upper":
                    metrics_row["rmse_upper"],
                "mae_lower":
                    metrics_row["mae_lower"],
                "mae_upper":
                    metrics_row["mae_upper"],
            }
        )

        runs_df = pd.DataFrame(rows)

        runs_df.to_csv(
            RUNS_CSV,
            index=False,
        )

        print(
            f"Lithology match = "
            f"{lithology_match:.4f}%"
        )

    runs_df = pd.DataFrame(rows)

    return outputs, runs_df


# %%
# Morris analysis

def analyze_morris(
    problem,
    parameter_values,
    outputs,
):
    """
    Calculate Morris elementary-effect summary statistics.

    Main interpretation:
        mu*   = overall factor importance
        sigma = nonlinear and/or interaction behaviour
        mu    = signed mean elementary effect
    """
    sensitivity = morris_analyze.analyze(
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

    ranking_df = pd.DataFrame(
        {
            "parameter":
                sensitivity["names"],
            "mu":
                np.asarray(
                    sensitivity["mu"],
                    dtype=float,
                ),
            "mu_star":
                np.asarray(
                    sensitivity["mu_star"],
                    dtype=float,
                ),
            "sigma":
                np.asarray(
                    sensitivity["sigma"],
                    dtype=float,
                ),
            "mu_star_conf":
                np.asarray(
                    sensitivity["mu_star_conf"],
                    dtype=float,
                ),
        }
    )

    ranking_df = ranking_df.sort_values(
        "mu_star",
        ascending=False,
        ignore_index=True,
    )

    ranking_df.to_csv(
        RANKING_CSV,
        index=False,
    )

    print("\nMorris parameter ranking by mu*")
    print("-" * 60)
    print(
        ranking_df.to_string(index=False)
    )

    print("\nSaved output files")
    print("-" * 60)
    print(RUNS_CSV)
    print(RANKING_CSV)

    return sensitivity, ranking_df


# %%
# Complete small Morris prototype

def run_morris_prototype():
    """
    Run the complete first Morris screening prototype.

    Workflow:

        Morris parameter design
                ->
        WBGeo Gaussian RBF
                ->
        analytical ground-truth comparison
                ->
        lithology_match_percent
                ->
        Morris elementary effects
                ->
        mu / mu* / sigma
                ->
        parameter ranking

    Current size:
        2 numerical factors
        4 trajectories
        12 WBGeo runs
    """
    print_dependency_versions()

    problem = build_morris_problem()

    parameter_values, _ = generate_morris_design(
        problem=problem
    )

    outputs, runs_df = evaluate_morris_samples(
        parameter_values=parameter_values,
    )

    sensitivity, ranking_df = analyze_morris(
        problem=problem,
        parameter_values=parameter_values,
        outputs=outputs,
    )

    return (
        runs_df,
        ranking_df,
        sensitivity,
    )


# %%
# Script entry point
#
# Deliberately run only ONE smoke-test case when the file is executed
# directly. After this works, call run_morris_prototype() explicitly.

if __name__ == "__main__":
    run_phase2_smoke_test()


# %%
print("\nSTARTING MORRIS PROTOTYPE")

runs_df, ranking_df, sensitivity = run_morris_prototype()

print("\nMORRIS PROTOTYPE FINISHED")
print("\nRUN RESULTS:")
print(runs_df)

print("\nPARAMETER RANKING:")
print(ranking_df)
