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