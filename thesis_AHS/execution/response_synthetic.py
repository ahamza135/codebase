"""Small deterministic synthetic fields for execution tests; never a native fit."""

import numpy as np
from thesis_AHS.response_contract import VERSION, classify_field


def synthetic_evaluator(state, settings):
    x = np.arange(2., dtype=float); y = np.arange(3., dtype=float); z = np.arange(5.) * 10
    field = np.broadcast_to(z / 10., (2, 3, 5)).copy()
    return classify_field(field, (x, y, z), (np.full((2, 3), 10.), np.full((2, 3), 20.)), version=VERSION)
