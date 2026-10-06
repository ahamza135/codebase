"""
Phase 2 - Multi-response Morris analysis
=========================================

Purpose
-------
Re-analyze the completed WITHOUT-EPSILON Morris experiment using several
model-response metrics.

No WBGeo models are recomputed in this file.

The completed run table already contains the Morris input combinations and
all quality metrics required for this comparison. The original Morris
parameter matrix is reconstructed directly from the factor columns in the
saved run order.

Factors
-------
1. smoothing
2. delta
3. sampling_sigma

Responses
---------
1. lithology_match_percent
2. quality_mean_percent
3. mean_rmse
4. mean_mae

The first two responses are quality scores where larger values are better.
RMSE and MAE are error measures where smaller values are better.

Why this step is needed
-----------------------
The preliminary runs showed that lithology match is close to 100% for most
cases, while interface-based metrics vary much more strongly. Repeating the
Morris analysis with several already-recorded outputs allows us to check
whether the parameter ranking depends on the selected reconstruction metric.

Important
---------
Raw Morris mu_star values from different responses have different numerical
scales and should not be compared directly across response types.

For cross-response visualization, this script therefore also calculates a
relative mu_star within each response:

    relative_mu_star = mu_star / max(mu_star)

This is only a visualization aid. The original Morris statistics are kept
unchanged in the output CSV.
"""

# %%
# Imports

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from SALib.analyze import morris as morris_analyze


# %%
# ------------------------------------------------------------
# Paths and experiment settings
# ------------------------------------------------------------

RUNS_CSV = os.path.join(
    "results",
    "phase2_morris_thinplate_sampling",
    "without_epsilon",
    "morris_runs.csv",
)

RESULTS_DIR = os.path.join(
    "results",
    "phase2_morris_thinplate_sampling",
    "without_epsilon",
    "multiresponse_analysis",
)

RAW_RANKING_CSV = os.path.join(
    RESULTS_DIR,
    "multiresponse_morris_raw.csv",
)

RELATIVE_RANKING_CSV = os.path.join(
    RESULTS_DIR,
    "multiresponse_morris_relative.csv",
)

RESPONSE_SUMMARY_CSV = os.path.join(
    RESULTS_DIR,
    "multiresponse_response_summary.csv",
)

CORRELATION_CSV = os.path.join(
    RESULTS_DIR,
    "multiresponse_metric_correlations.csv",
)

RELATIVE_IMPORTANCE_PLOT = os.path.join(
    RESULTS_DIR,
    "multiresponse_relative_mu_star.png",
)

CORRELATION_PLOT = os.path.join(
    RESULTS_DIR,
    "multiresponse_metric_correlations.png",
)

MORRIS_LEVELS = 4
MORRIS_SEED = 123

SHOW_SUMMARY_PLOTS = True
SHOW_PER_RESPONSE_PLOTS = False


# %%
# ------------------------------------------------------------
# Morris problem
# ------------------------------------------------------------

PROBLEM = {
    "num_vars": 3,
    "names": [
        "smoothing",
        "delta",
        "sampling_sigma",
    ],
    "bounds": [
        [0.001, 0.10],
        [150.0, 300.0],
        [0.0, 0.40],
    ],
}


# %%
# ------------------------------------------------------------
# Response definitions
# ------------------------------------------------------------

RESPONSES = {
    "lithology_match": {
        "column": "lithology_match_percent",
        "label": "Lithology match (%)",
        "direction": "higher_is_better",
    },
    "interface_match": {
        "column": "quality_mean_percent",
        "label": "Interface match (%)",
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
# Load and prepare the completed WBGeo results
# ------------------------------------------------------------

def load_completed_runs():
    """
    Load the completed without-epsilon Morris run table.

    The run order is preserved because it corresponds to the original
    Morris design order.
    """
    if not os.path.exists(RUNS_CSV):
        raise FileNotFoundError(
            "Could not find the completed Morris run table:\n"
            f"{RUNS_CSV}"
        )

    runs_df = pd.read_csv(
        RUNS_CSV
    )

    required_columns = [
        "run",
        "smoothing",
        "delta",
        "sampling_sigma",
        "rmse_lower",
        "rmse_upper",
        "mae_lower",
        "mae_upper",
        "quality_mean_percent",
        "lithology_match_percent",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in runs_df.columns
    ]

    if missing_columns:
        raise ValueError(
            "The Morris run table is missing required columns: "
            f"{missing_columns}"
        )

    runs_df = (
        runs_df
        .sort_values("run")
        .reset_index(drop=True)
    )

    # One continuous error value per reconstruction.
    runs_df["mean_rmse"] = (
        runs_df[
            [
                "rmse_lower",
                "rmse_upper",
            ]
        ]
        .mean(axis=1)
    )

    runs_df["mean_mae"] = (
        runs_df[
            [
                "mae_lower",
                "mae_upper",
            ]
        ]
        .mean(axis=1)
    )

    return runs_df


# %%
# ------------------------------------------------------------
# Validate that the saved runs can be used as a Morris design
# ------------------------------------------------------------

def validate_morris_run_table(
    runs_df,
):
    """
    Check the basic Morris structure before analysis.

    For r trajectories and k parameters, the expected number of rows is:

        r * (k + 1)

    The current pilot used 4 trajectories and 3 factors, so 16 rows are
    expected.
    """
    n_factors = PROBLEM[
        "num_vars"
    ]

    step_size = n_factors + 1
    n_runs = len(runs_df)

    if n_runs % step_size != 0:
        raise ValueError(
            "The number of saved runs is not compatible with "
            "a complete Morris trajectory design."
        )

    n_trajectories = (
        n_runs // step_size
    )

    if runs_df[
        PROBLEM["names"]
    ].isna().any().any():
        raise ValueError(
            "The Morris factor columns contain missing values."
        )

    print("\nMorris run-table check")
    print("----------------------")
    print(
        f"Factors: {PROBLEM['names']}"
    )
    print(
        f"Saved runs: {n_runs}"
    )
    print(
        f"Recovered trajectories: "
        f"{n_trajectories}"
    )
    print(
        f"Levels: {MORRIS_LEVELS}"
    )

    return n_trajectories


# %%
# ------------------------------------------------------------
# Response summary
# ------------------------------------------------------------

def build_response_summary(
    runs_df,
):
    """
    Summarize the numerical range of every model response.
    """
    rows = []

    for response_name, info in (
        RESPONSES.items()
    ):
        values = runs_df[
            info["column"]
        ]

        rows.append({
            "response": response_name,
            "label": info["label"],
            "direction": info[
                "direction"
            ],
            "minimum": float(
                values.min()
            ),
            "mean": float(
                values.mean()
            ),
            "maximum": float(
                values.max()
            ),
            "standard_deviation": float(
                values.std(ddof=1)
            ),
            "range": float(
                values.max()
                - values.min()
            ),
        })

    summary_df = pd.DataFrame(
        rows
    )

    summary_df.to_csv(
        RESPONSE_SUMMARY_CSV,
        index=False,
    )

    return summary_df


# %%
# ------------------------------------------------------------
# Morris analysis for one response
# ------------------------------------------------------------

def analyze_one_response(
    runs_df,
    response_name,
    response_info,
):
    """
    Calculate Morris statistics for one recorded reconstruction metric.
    """
    parameter_values = (
        runs_df[
            PROBLEM["names"]
        ]
        .to_numpy(
            dtype=float
        )
    )

    model_output = (
        runs_df[
            response_info["column"]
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

    result_df = pd.DataFrame({
        "response": response_name,
        "response_label": (
            response_info["label"]
        ),
        "response_direction": (
            response_info["direction"]
        ),
        "parameter": (
            PROBLEM["names"]
        ),
        "mu": sensitivity["mu"],
        "mu_star": (
            sensitivity[
                "mu_star"
            ]
        ),
        "morris_sigma": (
            sensitivity["sigma"]
        ),
        "mu_star_conf": (
            sensitivity[
                "mu_star_conf"
            ]
        ),
    })

    result_df = (
        result_df
        .sort_values(
            "mu_star",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return (
        result_df,
        sensitivity,
    )


# %%
# ------------------------------------------------------------
# Per-response Morris figures
# ------------------------------------------------------------

def plot_one_response(
    ranking_df,
    response_name,
    response_label,
):
    """
    Save a ranking plot and mu_star-versus-sigma plot for one response.
    """
    response_dir = os.path.join(
        RESULTS_DIR,
        response_name,
    )

    os.makedirs(
        response_dir,
        exist_ok=True,
    )

    # mu_star ranking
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
        plot_df["parameter"],
        plot_df["mu_star"],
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

    ranking_path = os.path.join(
        response_dir,
        "mu_star_ranking.png",
    )

    plt.savefig(
        ranking_path,
        dpi=300,
        bbox_inches="tight",
    )

    if SHOW_PER_RESPONSE_PLOTS:
        plt.show(
            block=True
        )

    plt.close(fig)

    # mu_star versus Morris sigma
    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.scatter(
        ranking_df["mu_star"],
        ranking_df[
            "morris_sigma"
        ],
        s=80,
    )

    for _, row in (
        ranking_df.iterrows()
    ):
        ax.annotate(
            row["parameter"],
            (
                row["mu_star"],
                row[
                    "morris_sigma"
                ],
            ),
            xytext=(6, 5),
            textcoords=(
                "offset points"
            ),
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

    scatter_path = os.path.join(
        response_dir,
        "mu_star_vs_sigma.png",
    )

    plt.savefig(
        scatter_path,
        dpi=300,
        bbox_inches="tight",
    )

    if SHOW_PER_RESPONSE_PLOTS:
        plt.show(
            block=True
        )

    plt.close(fig)


# %%
# ------------------------------------------------------------
# Cross-response relative importance
# ------------------------------------------------------------

def add_relative_importance(
    raw_results_df,
):
    """
    Scale mu_star within each response so the most influential parameter
    equals 1.0.

    This allows ranking patterns to be compared visually across responses
    with different units. It does not replace the raw Morris statistics.
    """
    relative_parts = []

    for response_name, group_df in (
        raw_results_df.groupby(
            "response",
            sort=False,
        )
    ):
        group_df = (
            group_df.copy()
        )

        maximum = group_df[
            "mu_star"
        ].max()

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

        relative_parts.append(
            group_df
        )

    return pd.concat(
        relative_parts,
        ignore_index=True,
    )


def plot_relative_importance(
    relative_df,
):
    """
    Compare the within-response Morris rankings on a common 0-1 scale.
    """
    pivot_df = (
        relative_df
        .pivot(
            index="parameter",
            columns="response",
            values="relative_mu_star",
        )
        .reindex(
            PROBLEM["names"]
        )
    )

    ax = pivot_df.plot(
        kind="bar",
        figsize=(10, 6),
    )

    ax.set_title(
        (
            "Relative Morris Parameter Importance "
            "Across Quality Metrics"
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

    if SHOW_SUMMARY_PLOTS:
        plt.show(
            block=True
        )

    plt.close()


# %%
# ------------------------------------------------------------
# Metric correlations
# ------------------------------------------------------------

def calculate_metric_correlations(
    runs_df,
):
    """
    Check how strongly the four response metrics move together.
    """
    columns = [
        "lithology_match_percent",
        "quality_mean_percent",
        "mean_rmse",
        "mean_mae",
    ]

    correlation_df = (
        runs_df[
            columns
        ]
        .corr()
    )

    correlation_df.to_csv(
        CORRELATION_CSV
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    image = ax.imshow(
        correlation_df.to_numpy(),
        vmin=-1.0,
        vmax=1.0,
    )

    ax.set_xticks(
        np.arange(
            len(columns)
        )
    )
    ax.set_yticks(
        np.arange(
            len(columns)
        )
    )

    short_labels = [
        "Lithology match",
        "Interface match",
        "Mean RMSE",
        "Mean MAE",
    ]

    ax.set_xticklabels(
        short_labels,
        rotation=30,
        ha="right",
    )
    ax.set_yticklabels(
        short_labels,
    )

    for row in range(
        len(columns)
    ):
        for column in range(
            len(columns)
        ):
            value = (
                correlation_df.iloc[
                    row,
                    column,
                ]
            )

            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
            )

    ax.set_title(
        "Correlation Between Reconstruction Metrics",
        fontweight="bold",
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Pearson correlation",
    )

    plt.tight_layout()

    plt.savefig(
        CORRELATION_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    if SHOW_SUMMARY_PLOTS:
        plt.show(
            block=True
        )

    plt.close(fig)

    return correlation_df


# %%
# ------------------------------------------------------------
# Console summary
# ------------------------------------------------------------

def print_multiresponse_summary(
    response_summary_df,
    relative_df,
):
    """
    Print the metric ranges and parameter rankings in one compact report.
    """
    print("\n" + "=" * 82)
    print(
        "MULTI-RESPONSE MORRIS ANALYSIS"
    )
    print("=" * 82)

    print(
        "\nResponse ranges:"
    )

    print(
        response_summary_df[
            [
                "response",
                "minimum",
                "mean",
                "maximum",
                "range",
            ]
        ].to_string(
            index=False
        )
    )

    for response_name in (
        RESPONSES.keys()
    ):
        subset = (
            relative_df[
                relative_df[
                    "response"
                ]
                == response_name
            ]
            .sort_values(
                "mu_star",
                ascending=False,
            )
        )

        print(
            "\n"
            + "-" * 82
        )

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
                    "relative_mu_star",
                ]
            ].to_string(
                index=False
            )
        )


# %%
# ------------------------------------------------------------
# Main runner
# ------------------------------------------------------------

def run_multiresponse_morris_analysis():
    """
    Reuse the completed without-epsilon Morris runs and analyze four responses.
    """
    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    runs_df = (
        load_completed_runs()
    )

    validate_morris_run_table(
        runs_df
    )

    response_summary_df = (
        build_response_summary(
            runs_df
        )
    )

    all_rankings = []

    for response_name, response_info in (
        RESPONSES.items()
    ):
        (
            ranking_df,
            _,
        ) = analyze_one_response(
            runs_df=runs_df,
            response_name=(
                response_name
            ),
            response_info=(
                response_info
            ),
        )

        all_rankings.append(
            ranking_df
        )

        plot_one_response(
            ranking_df=ranking_df,
            response_name=(
                response_name
            ),
            response_label=(
                response_info[
                    "label"
                ]
            ),
        )

    raw_results_df = pd.concat(
        all_rankings,
        ignore_index=True,
    )

    raw_results_df.to_csv(
        RAW_RANKING_CSV,
        index=False,
    )

    relative_df = (
        add_relative_importance(
            raw_results_df
        )
    )

    relative_df.to_csv(
        RELATIVE_RANKING_CSV,
        index=False,
    )

    plot_relative_importance(
        relative_df
    )

    correlation_df = (
        calculate_metric_correlations(
            runs_df
        )
    )

    print_multiresponse_summary(
        response_summary_df=(
            response_summary_df
        ),
        relative_df=relative_df,
    )

    print(
        "\nMetric correlation matrix:"
    )
    print(
        correlation_df.round(
            3
        )
    )

    print(
        "\nResults saved to:"
    )
    print(
        RESULTS_DIR
    )

    return {
        "runs": runs_df,
        "response_summary": (
            response_summary_df
        ),
        "raw_rankings": (
            raw_results_df
        ),
        "relative_rankings": (
            relative_df
        ),
        "correlations": (
            correlation_df
        ),
    }


# %%
# Script entry point

if __name__ == "__main__":
    multiresponse_results = (
        run_multiresponse_morris_analysis()
    )
