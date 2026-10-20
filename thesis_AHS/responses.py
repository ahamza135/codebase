"""Shared response meanings; columns retain the established benchmark names."""

from dataclasses import dataclass
from types import MappingProxyType

from thesis_AHS.configuration import RESPONSE_COLUMNS


@dataclass(frozen=True)
class Response:
    column: str
    label: str
    direction: str


RESPONSES = MappingProxyType({
    "interface_match": Response(RESPONSE_COLUMNS["interface_match"], "Interface match (%)", "higher_is_better"),
    "lithology_match": Response(RESPONSE_COLUMNS["lithology_match"], "Lithology match (%)", "higher_is_better"),
    "mean_rmse": Response(RESPONSE_COLUMNS["mean_rmse"], "Mean interface RMSE", "lower_is_better"),
    "mean_mae": Response(RESPONSE_COLUMNS["mean_mae"], "Mean interface MAE", "lower_is_better"),
})
