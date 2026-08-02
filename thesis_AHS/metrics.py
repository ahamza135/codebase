import numpy as np

def rmse(z_true, z_pred):
    return np.sqrt(np.mean((z_pred - z_true)**2))

def mae(z_true, z_pred):
    return np.mean(np.abs(z_pred - z_true))

def quality_match_percent(z_true, z_pred, tolerance):
    """
    Percentage of points where prediction is close enough to ground truth.
    """
    error = np.abs(z_pred - z_true)
    return 100.0 * np.mean(error <= tolerance)

def lithology_match_percent(lith_true, lith_pred):
    """
    Percentage of grid cells where predicted lithology matches ground truth.
    """
    if lith_true.shape != lith_pred.shape:
        raise ValueError(
            f"Shape mismatch: lith_true has shape {lith_true.shape}, "
            f"but lith_pred has shape {lith_pred.shape}"
        )

    return 100.0 * np.mean(lith_true == lith_pred)