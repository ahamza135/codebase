"""Headless Sobol figures with raw estimates and uncertainty left visible."""

import numpy as np

from thesis_AHS.responses import RESPONSES
from thesis_AHS.visualization import _figure, _save


def write_sobol_figures(result):
    configuration = result.inputs.experiment.configuration
    directory = result.inputs.experiment.directory / "figures/sobol"
    names = result.inputs.problem["names"]
    context = f"{configuration['scenario']} | N={configuration['sensitivity']['base_sample_size']} | raw variance indices"
    paths = []
    confidence = configuration["sensitivity"]["analysis"]["conf_level"]
    for response in configuration["evaluation"]["responses"]:
        indices = result.indices.loc[result.indices["response"] == response].set_index("parameter").loc[names]
        label = RESPONSES[response].label
        figure = _figure((9, 5))
        axis = figure.subplots()
        positions = np.arange(len(names))
        for offset, kind, color in ((-0.19, "S1", "#2878a5"), (0.19, "ST", "#dd8452")):
            valid = np.isfinite(indices[kind]) & np.isfinite(indices[kind + "_conf"])
            if valid.any():
                axis.bar(positions[valid] + offset, indices.loc[valid, kind], 0.36,
                         yerr=indices.loc[valid, kind + "_conf"], capsize=4, label=kind, color=color)
        axis.set(xticks=positions, xticklabels=names, ylabel="Sobol index",
                 title=f"{label}: S1 and ST\n{context}\n{confidence:.0%} bootstrap intervals (half-widths)")
        if indices["status"].eq("undefined").any():
            axis.text(0.02, 0.98, "Undefined estimates omitted; see CSV status/reason", transform=axis.transAxes, va="top")
        if axis.containers:
            axis.legend()
        axis.axhline(0, color="grey", linewidth=0.8)
        axis.grid(axis="y", alpha=0.2)
        paths.append(_save(figure, directory / response / "s1_st.png"))

        figure = _figure((8, 6))
        axis = figure.subplots()
        interactions = result.interactions.loc[result.interactions["response"] == response]
        matrix = np.full((len(names), len(names)), np.nan)
        annotations = {}
        for row in interactions.itertuples():
            first, second = names.index(row.parameter_1), names.index(row.parameter_2)
            if np.isfinite(row.S2):
                matrix[first, second] = matrix[second, first] = row.S2
                annotations[(first, second)] = annotations[(second, first)] = f"{row.S2:.3f}\n+/- {row.S2_conf:.3f}"
        if np.isfinite(matrix).any():
            limit = max(0.01, float(np.nanmax(np.abs(matrix))))
            plotted = axis.imshow(np.ma.masked_invalid(matrix), cmap="coolwarm", vmin=-limit, vmax=limit)
            figure.colorbar(plotted, ax=axis, label="Raw S2 (signed finite-sample estimates)")
            for (first, second), text in annotations.items():
                axis.text(second, first, text, ha="center", va="center", fontsize=9)
        else:
            axis.text(0.5, 0.5, "S2 undefined or not requested\nSee CSV status/reason", transform=axis.transAxes, ha="center")
        axis.set(xticks=positions, yticks=positions, xticklabels=names, yticklabels=names,
                 title=f"{label}: pairwise interactions\n{context}\nS2 +/- {confidence:.0%} confidence half-width")
        paths.append(_save(figure, directory / response / "s2_interactions.png"))

        figure = _figure((8, 5))
        axis = figure.subplots()
        valid = np.isfinite(indices["ST_minus_S1"])
        if valid.any():
            axis.bar(positions[valid], indices.loc[valid, "ST_minus_S1"], color="#55a868")
        else:
            axis.text(0.5, 0.5, "Undefined estimates; see CSV status/reason", transform=axis.transAxes, ha="center")
        axis.axhline(0, color="grey", linewidth=0.8)
        axis.set(xticks=positions, xticklabels=names, ylabel="ST - S1 (no clipping)",
                 title=f"{label}: interaction participation\n{context}\nPoint estimates; no derived confidence interval")
        paths.append(_save(figure, directory / response / "interaction_participation.png"))

        figure = _figure((12, 4))
        axes = figure.subplots(1, 3)
        convergence = result.convergence.loc[result.convergence["response"] == response]
        for axis, kind in zip(axes, ("S1", "ST", "S2")):
            subset = convergence.loc[convergence["index"] == kind]
            plotted = False
            for (first, second), group in subset.groupby(["parameter_1", "parameter_2"], sort=False):
                group = group.loc[np.isfinite(group["estimate"]) & np.isfinite(group["confidence_half_width"])]
                if len(group):
                    axis.errorbar(group["base_N"], group["estimate"], yerr=group["confidence_half_width"],
                                  marker="o", capsize=3, label=f"{first} x {second}" if second else first)
                    plotted = True
            if plotted:
                axis.legend(fontsize=7)
            else:
                axis.text(0.5, 0.5, "Undefined / not requested", transform=axis.transAxes, ha="center")
            axis.set(xlabel="Base N (complete prefixes)", ylabel=kind, xscale="log", xticks=sorted(convergence["base_N"].unique()))
            axis.set_xticklabels([str(value) for value in sorted(convergence["base_N"].unique())])
            axis.axhline(0, color="grey", linewidth=0.8)
            axis.grid(alpha=0.2)
        figure.suptitle(f"{label}: saved-prefix convergence\n{confidence:.0%} bootstrap intervals; nested estimates are correlated")
        paths.append(_save(figure, directory / response / "convergence.png"))
    return paths
