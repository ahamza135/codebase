"""Headless sensitivity figures generated from shared Morris results."""

import io

import numpy as np

from thesis_AHS.responses import RESPONSES
from thesis_AHS.storage import atomic_write


NORMALIZATION_LABEL = "normalized within each response; maximum = 1"


def _figure(size):
    # Standalone Agg canvases do not register GUI figures or call pyplot.show().
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _save(figure, path):
    stream = io.BytesIO()
    figure.savefig(stream, format="png", dpi=180)
    atomic_write(path, stream.getvalue(), replace=True)
    figure.clear()
    return path


def write_sensitivity_figures(result):
    configuration = result.inputs.experiment.configuration
    directory = result.inputs.experiment.directory / "figures/morris"
    context = f"{configuration['scenario']} | {configuration['interpolation']['method']} | {configuration['interpolation']['settings']['kernel']}"
    paths = []
    for name in configuration["evaluation"]["responses"]:
        response = RESPONSES[name]
        subset = result.rankings.loc[result.rankings["response"] == name]
        figure = _figure((8, 5))
        axis = figure.subplots()
        ordered = subset.sort_values("mu_star", kind="stable")
        axis.barh(ordered["parameter"], ordered["mu_star"], color="#2878a5")
        axis.set(title=f"Morris importance: {response.label}\n{context}", xlabel="mu_star (mean absolute elementary effect)", ylabel="Parameter")
        axis.grid(axis="x", alpha=0.25)
        paths.append(_save(figure, directory / name / "mu_star_ranking.png"))
        figure = _figure((8, 6))
        axis = figure.subplots()
        axis.scatter(subset["mu_star"], subset["morris_sigma"], s=65)
        for row in subset.to_dict(orient="records"):
            axis.annotate(row["parameter"], (row["mu_star"], row["morris_sigma"]), xytext=(6, 6), textcoords="offset points")
        axis.set(title=f"Morris effect magnitude and variability: {response.label}\n{context}", xlabel="mu_star", ylabel="Morris sigma (elementary-effect variability)")
        axis.margins(0.25)
        axis.grid(alpha=0.25)
        paths.append(_save(figure, directory / name / "mu_star_vs_sigma.png"))
    figure = _figure((11, 7))
    axis = figure.subplots()
    names = result.inputs.problem["names"]
    responses = configuration["evaluation"]["responses"]
    positions = np.arange(len(names))
    width = 0.8 / len(responses)
    for index, name in enumerate(responses):
        subset = result.relative_importance.loc[result.relative_importance["response"] == name].set_index("parameter").loc[names]
        axis.bar(positions + (index - (len(responses) - 1) / 2) * width, subset["relative_mu_star"], width=width, label=RESPONSES[name].label)
    axis.set_xticks(positions, names)
    axis.set_ylim(0, 1.12)
    axis.set_title(f"Relative Morris importance\n{context}\n{NORMALIZATION_LABEL}")
    axis.set_ylabel("Relative mu_star = mu_star / maximum mu_star within response")
    axis.set_xlabel("Parameter\nNormalization is not percentage of explained variance. All-zero responses remain at 0.")
    axis.legend(loc="upper right")
    axis.grid(axis="y", alpha=0.25)
    paths.append(_save(figure, directory / "relative_importance.png"))
    return paths
