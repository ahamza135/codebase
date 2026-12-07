"""Shared figure handling of the 2D (matplotlib) plots.

Every 2D plot can draw into existing axes (``ax``, e.g. one subplot of a
larger figure) and can skip showing the figure (``show=False``), so callers
can add to it, such as an outcrop photo below a model section. The plots
return their figure and axes.
"""
from typing import Optional, Tuple

import matplotlib.pyplot as plt


def figure_and_axes(ax: Optional[plt.Axes], figsize: Tuple[float, float]) -> Tuple[plt.Figure, plt.Axes, bool]:
    """The given axes and their figure, or a new figure; the flag says whether the figure is new."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax, True
    return ax.figure, ax, False


def finish_figure(fig: plt.Figure, own_figure: bool, show: bool, tight: bool = True) -> None:
    """Lay out a figure the plot created itself (a caller's figure is the caller's to arrange) and show it."""
    if own_figure and tight:
        fig.tight_layout()
    if show:
        plt.show()
