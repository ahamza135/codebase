"""
Phase 2 sampling validation
===========================

Purpose
-------
Check the new numerical sampling approach before connecting it to WBGeo
or Morris sensitivity analysis.

Sampling parameters
-------------------
delta
    Spacing of the starting regular XY grid.

sampling_sigma
    Random displacement level relative to delta.

    displacement standard deviation = sampling_sigma * delta

This test keeps delta fixed and increases sampling_sigma so that we can
visually verify the transition from a regular grid to increasingly
irregular sampling.

Important
---------
After XY positions are perturbed, the Z values are recalculated from the
analytical ground-truth interfaces. Therefore this experiment changes only
the sampling geometry and does not introduce artificial vertical error.

Current validation setup
------------------------
Scenario: gentle fold
Domain: X,Y = 0 ... 1000
delta = 250
sampling_sigma = [0.00, 0.15, 0.40]
sampling seed = 0

Expected number of XY locations:
5 x 5 = 25

Because two interfaces are sampled at every XY location, the WBGeo-style
surface dataframe contains 50 rows per case.
"""

# %%
import os

import numpy as np
import pandas as pd

from thesis_AHS.ground_truth.ground_truth import (
    sinfold_two_layer_interfaces,
)

from thesis_AHS.sampling import (
    generate_perturbed_regular_xy,
    sample_two_layer_surface_points_perturbed_grid,
    plot_perturbed_sampling_2d,
    plot_perturbed_sampling_3d,
)


# %%
# ------------------------------------------------------------
# Experiment settings
# ------------------------------------------------------------

RESULTS_DIR = "results/phase2_sampling_validation"

X_MIN = 0.0
X_MAX = 1000.0
Y_MIN = 0.0
Y_MAX = 1000.0

DELTA = 250.0

SAMPLING_SIGMAS = [
    0.00,
    0.15,
    0.40,
]

SAMPLING_SEED = 0

SHOW_PLOTS = True
SAVE_PLOTS = True

SCENARIO = {
    "name": "gentle_fold",
    "z0": 400.0,
    "thickness": 200.0,
    "amplitude": 80.0,
    "wavelength": 1000.0,
}


# %%
def build_interface_function():
    """
    Return the same analytical gentle-fold function used by the benchmark.
    """
    return lambda x, y: sinfold_two_layer_interfaces(
        x,
        y,
        z0=SCENARIO["z0"],
        thickness=SCENARIO["thickness"],
        amplitude=SCENARIO["amplitude"],
        wavelength=SCENARIO["wavelength"],
    )


# %%
def calculate_sampling_statistics(
    x_regular,
    y_regular,
    x_perturbed,
    y_perturbed,
):
    """
    Quantify how far the sampling points moved from the regular grid.
    """
    displacement = np.sqrt(
        (x_perturbed - x_regular) ** 2
        + (y_perturbed - y_regular) ** 2
    )

    return {
        "n_xy_points": int(len(x_regular)),
        "mean_displacement": float(
            np.mean(displacement)
        ),
        "median_displacement": float(
            np.median(displacement)
        ),
        "max_displacement": float(
            np.max(displacement)
        ),
    }


# %%
def validate_one_sampling_case(
    sampling_sigma,
    interface_func,
):
    """
    Generate, check, summarize and plot one sampling configuration.
    """
    (
        x_regular,
        y_regular,
        x_perturbed,
        y_perturbed,
    ) = generate_perturbed_regular_xy(
        delta=DELTA,
        sampling_sigma=sampling_sigma,
        x_min=X_MIN,
        x_max=X_MAX,
        y_min=Y_MIN,
        y_max=Y_MAX,
        seed=SAMPLING_SEED,
    )

    surface_points_df = (
        sample_two_layer_surface_points_perturbed_grid(
            delta=DELTA,
            sampling_sigma=sampling_sigma,
            x_min=X_MIN,
            x_max=X_MAX,
            y_min=Y_MIN,
            y_max=Y_MAX,
            interface_func=interface_func,
            seed=SAMPLING_SEED,
            lower_name="rock1",
            upper_name="rock2",
        )
    )

    # --------------------------------------------------------
    # Numerical checks
    # --------------------------------------------------------

    if not np.all(
        (x_perturbed >= X_MIN)
        & (x_perturbed <= X_MAX)
    ):
        raise ValueError(
            "A perturbed X coordinate left the model domain."
        )

    if not np.all(
        (y_perturbed >= Y_MIN)
        & (y_perturbed <= Y_MAX)
    ):
        raise ValueError(
            "A perturbed Y coordinate left the model domain."
        )

    expected_rows = 2 * len(x_perturbed)

    if len(surface_points_df) != expected_rows:
        raise ValueError(
            "Unexpected number of two-interface surface points."
        )

    # sigma = 0 must reproduce the original regular XY grid.
    if sampling_sigma == 0.0:
        if not np.allclose(
            x_regular,
            x_perturbed,
        ):
            raise ValueError(
                "sampling_sigma = 0 changed X coordinates."
            )

        if not np.allclose(
            y_regular,
            y_perturbed,
        ):
            raise ValueError(
                "sampling_sigma = 0 changed Y coordinates."
            )

    # Check that the stored Z values correspond exactly to the
    # analytical interfaces at the new XY positions.
    lower_expected, upper_expected = interface_func(
        x_perturbed,
        y_perturbed,
    )

    lower_df = surface_points_df[
        surface_points_df["formation"] == "rock1"
    ]
    upper_df = surface_points_df[
        surface_points_df["formation"] == "rock2"
    ]

    if not np.allclose(
        lower_df["Z"].to_numpy(),
        lower_expected,
    ):
        raise ValueError(
            "Lower-interface Z values do not match ground truth."
        )

    if not np.allclose(
        upper_df["Z"].to_numpy(),
        upper_expected,
    ):
        raise ValueError(
            "Upper-interface Z values do not match ground truth."
        )

    stats = calculate_sampling_statistics(
        x_regular=x_regular,
        y_regular=y_regular,
        x_perturbed=x_perturbed,
        y_perturbed=y_perturbed,
    )

    stats.update({
        "scenario": SCENARIO["name"],
        "delta": DELTA,
        "sampling_sigma": sampling_sigma,
        "sampling_seed": SAMPLING_SEED,
        "surface_dataframe_rows": int(
            len(surface_points_df)
        ),
    })

    # --------------------------------------------------------
    # Visual checks
    # --------------------------------------------------------

    sigma_tag = str(sampling_sigma).replace(
        ".",
        "p",
    )

    plot_2d_path = None
    plot_3d_path = None

    if SAVE_PLOTS:
        plot_2d_path = os.path.join(
            RESULTS_DIR,
            f"sampling_2d_sigma_{sigma_tag}.png",
        )
        plot_3d_path = os.path.join(
            RESULTS_DIR,
            f"sampling_3d_sigma_{sigma_tag}.png",
        )

    plot_perturbed_sampling_2d(
        delta=DELTA,
        sampling_sigma=sampling_sigma,
        x_min=X_MIN,
        x_max=X_MAX,
        y_min=Y_MIN,
        y_max=Y_MAX,
        seed=SAMPLING_SEED,
        output_path=plot_2d_path,
        show_plot=SHOW_PLOTS,
    )

    plot_perturbed_sampling_3d(
        delta=DELTA,
        sampling_sigma=sampling_sigma,
        x_min=X_MIN,
        x_max=X_MAX,
        y_min=Y_MIN,
        y_max=Y_MAX,
        interface_func=interface_func,
        seed=SAMPLING_SEED,
        lower_name="rock1",
        upper_name="rock2",
        output_path=plot_3d_path,
        show_plot=SHOW_PLOTS,
    )

    return stats, surface_points_df


# %%
def run_sampling_validation():
    """
    Run all sampling-validation cases and save a compact summary table.
    """
    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    interface_func = build_interface_function()

    summaries = []
    dataframes = {}

    print("\n" + "=" * 72)
    print("PHASE 2 SAMPLING VALIDATION")
    print("=" * 72)
    print(f"Scenario: {SCENARIO['name']}")
    print(f"Delta: {DELTA}")
    print(f"Sampling sigmas: {SAMPLING_SIGMAS}")
    print(f"Seed: {SAMPLING_SEED}")
    print("=" * 72)

    for sampling_sigma in SAMPLING_SIGMAS:
        print(
            f"\nChecking sampling_sigma = "
            f"{sampling_sigma:.2f}"
        )

        stats, surface_points_df = (
            validate_one_sampling_case(
                sampling_sigma=sampling_sigma,
                interface_func=interface_func,
            )
        )

        summaries.append(stats)
        dataframes[sampling_sigma] = (
            surface_points_df
        )

        print(
            f"XY points: "
            f"{stats['n_xy_points']}"
        )
        print(
            f"Surface rows: "
            f"{stats['surface_dataframe_rows']}"
        )
        print(
            f"Mean displacement: "
            f"{stats['mean_displacement']:.2f}"
        )
        print(
            f"Maximum displacement: "
            f"{stats['max_displacement']:.2f}"
        )
        print("Checks passed.")

    summary_df = pd.DataFrame(
        summaries
    )

    summary_path = os.path.join(
        RESULTS_DIR,
        "sampling_validation_summary.csv",
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 72)
    print("SAMPLING VALIDATION COMPLETE")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary: {summary_path}")

    return summary_df, dataframes


# %%
# Run this cell to perform the complete validation.
if __name__ == "__main__":
    validation_summary, validation_data = (
        run_sampling_validation()
    )
