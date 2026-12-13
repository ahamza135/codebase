"""Versioned interface evaluation. The historical evaluator is not redirected."""

from dataclasses import asdict, replace
import numpy as np

from thesis_AHS.evaluation import evaluate_reconstruction, extract_interface_z_from_scalar_field
from thesis_AHS.metrics import rmse, mae, quality_match_percent


MODE = "linear_crossing_v2"


class UnbracketedInterface(ValueError):
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(f"Interface has {diagnostics['no_crossing_count']} unbracketed columns; no production metrics published.")


def selected_crossings(scalar_field, target, grid):
    """Expose genuine roots on partial fields without relaxing strict extraction.

    Missing columns retain NaN and explicit diagnostics. All root decisions are
    delegated to the compatibility extractor below, including plateaus and ties.
    This interface is opt-in; existing strict callers retain their exception.
    """
    try:
        return extract_interface(scalar_field, target, grid)
    except UnbracketedInterface as error:
        field = np.asarray(scalar_field, dtype=float)
        selected = np.full(field.shape[:2], np.nan)
        missing = {tuple(index) for index in error.diagnostics["no_crossing_columns"]}
        for index in np.ndindex(field.shape[:2]):
            if index not in missing:
                selected[index] = extract_interface(
                    field[index][None, None, :], target, grid,
                )[0][0, 0]
        return selected, error.diagnostics


def extract_interface(scalar_field, target, grid, *, mode=MODE, no_crossing="fail"):
    """Choose the root nearest the historical nearest-grid depth, then lower Z.

    Exact zeros are roots (a zero plateau contributes its individual samples).
    Strict sign changes are interpolated without an arbitrary zero tolerance.
    Default failure retains all missing-column indices. The explicitly requested
    nearest_flagged diagnostic fallback is never the production policy.
    """
    field = np.asarray(scalar_field, dtype=float)
    z = np.asarray(grid.gridz, dtype=float)
    if (field.ndim != 3 or len(z) != field.shape[-1] or len(z) < 2
            or not np.isfinite(field).all() or not np.isfinite(z).all()
            or not np.isfinite(target) or not np.all(np.diff(z) > 0)):
        raise ValueError("Finite XYZ scalar field and strictly increasing Z axis required.")
    if mode not in {"nearest_grid_v1", MODE} or no_crossing not in {"fail", "nearest_flagged"}:
        raise ValueError("Unknown versioned extraction or no-crossing policy.")
    historical = extract_interface_z_from_scalar_field(field, target, grid)
    if mode == "nearest_grid_v1":
        return historical, {"mode":mode, "crossings_inspected":False}
    result = np.empty(field.shape[:2]); missing = []; multiple = []
    for index in np.ndindex(field.shape[:2]):
        f = field[index]-target
        roots = list(z[f == 0])
        brackets = np.flatnonzero(((f[:-1] < 0) & (f[1:] > 0)) | ((f[:-1] > 0) & (f[1:] < 0)))
        for i in brackets:
            # Scaling keeps the algebraic linear interpolation finite for very
            # large signed scalars; this is f0/(f0-f1), with opposite signs.
            scale = max(abs(f[i]), abs(f[i+1]))
            t = (f[i]/scale)/((f[i]/scale)-(f[i+1]/scale))
            roots.append(z[i]+t*(z[i+1]-z[i]))
        if not roots:
            missing.append(list(index)); result[index] = historical[index]
        else:
            result[index] = min(roots, key=lambda root:(abs(root-historical[index]), root))
            if len(roots) > 1: multiple.append(list(index))
    diagnostics = {"mode":mode, "target_scalar_value":float(target), "no_crossing_policy":no_crossing,
                   "no_crossing_count":len(missing), "no_crossing_columns":missing,
                   "multiple_crossing_count":len(multiple), "multiple_crossing_columns":multiple,
                   "root_rule":"nearest historical nearest-grid depth, then lowest Z",
                   "fallback_used":bool(missing) and no_crossing == "nearest_flagged"}
    if missing and no_crossing == "fail": raise UnbracketedInterface(diagnostics)
    return result, diagnostics


def evaluate_versioned(reconstruction, interface_func, tolerance, *, mode=MODE, no_crossing="fail"):
    # Reuse the existing volumetric lithology response and exact metric helpers.
    old, surfaces = evaluate_reconstruction(reconstruction, interface_func, tolerance)
    if mode == "nearest_grid_v1": return asdict(old), surfaces, {"mode":mode}
    updated = {}; diagnostics = {}; invalid = False
    for label, rock in (("lower","rock1"),("upper","rock2")):
        try:
            pred, check = extract_interface(reconstruction.scalar_field, reconstruction.scalar_values[rock],
                                            reconstruction.grid, mode=mode, no_crossing=no_crossing)
        except UnbracketedInterface as error:
            diagnostics[label] = error.diagnostics; invalid = True
            continue  # Inspect the other interface too, but publish no metrics.
        truth = surfaces["true_"+label]; surfaces["pred_"+label] = pred
        updated["rmse_"+label] = float(rmse(truth,pred))
        updated["mae_"+label] = float(mae(truth,pred))
        updated["quality_"+label+"_percent"] = float(quality_match_percent(truth,pred,tolerance))
        diagnostics[label] = check
    if invalid:
        raise UnbracketedInterface({"mode":mode,"no_crossing_policy":no_crossing,
            "no_crossing_count":sum(d["no_crossing_count"] for d in diagnostics.values()),**diagnostics})
    updated.update(mean_rmse=(updated["rmse_lower"]+updated["rmse_upper"])/2,
                   mean_mae=(updated["mae_lower"]+updated["mae_upper"])/2,
                   quality_mean_percent=(updated["quality_lower_percent"]+updated["quality_upper_percent"])/2)
    return asdict(replace(old,**updated)), surfaces, {"mode":mode, **diagnostics}
