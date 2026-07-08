import numpy as np

# ---------- Uniform grid sampling ----------
def sample_uniform_grid(nx, ny, x_min, x_max, y_min, y_max, gt_func):
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    X, Y = np.meshgrid(x, y)
    Z = gt_func(X, Y)
    return X.ravel(), Y.ravel(), Z.ravel(), X, Y, Z

# ---------- Random sampling ----------
def sample_random(n_points, x_min, x_max, y_min, y_max, gt_func, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, n_points)
    y = rng.uniform(y_min, y_max, n_points)
    z = gt_func(x, y)
    return x, y, z

#TODO: (Easy) Sparse vs Dense
#TODO: (Medium) Clustering
#TODO: (Medium, but later) Realistic (Drillholes, or something like only surface data, ...)
