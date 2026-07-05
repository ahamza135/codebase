import numpy as np

# ---------- Flat layer ----------
def flat_layer(x, y, z0=0.0):
    return z0 * np.ones_like(x)

# ---------- Single sinusoidal fold ----------
def single_fold(x, y, z0=0.0, amplitude=50.0, wavelength=200.0):
    k = 2 * np.pi / wavelength
    return z0 + amplitude * np.sin(k * x)

# ---------- Multi-fold (optional) ----------
def multi_fold(x, y, z0=0.0):
    return (
        z0
        + 40 * np.sin(2 * np.pi * x / 200)
        + 20 * np.sin(2 * np.pi * y / 150)
    )
def geological_fold(
    x, y,
    z0=0.0,
    amplitude=50.0,
    wavelength_x=200.0,
    wavelength_y=150.0
):
    return (
        z0
        + amplitude * np.sin(2 * np.pi * x / wavelength_x)
        + 0.5 * amplitude * np.sin(2 * np.pi * y / wavelength_y)
    )