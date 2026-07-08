import numpy as np

def rmse(z_true, z_pred):
    return np.sqrt(np.mean((z_pred - z_true)**2))

def mae(z_true, z_pred):
    return np.mean(np.abs(z_pred - z_true))
