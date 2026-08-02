import numpy as np


def flat_two_layer_interfaces(x, y, lower_z=400.0, thickness=200.0):
    """
    Two horizontal interfaces defining a simple flat layer.
    rock1 = lower interface
    rock2 = upper interface
    """
    lower = lower_z * np.ones_like(x)
    upper = lower + thickness
    return lower, upper


def sinfold_two_layer_interfaces(
    x,
    y,
    z0=400.0,
    thickness=200.0,
    amplitude=100.0,
    wavelength=1000.0
):
    """
    Two sinusoidal interfaces defining a folded layer.
    The fold varies only along X and is extended along Y.
    In X-Z cross-section, this appears as a sine wave.
    """
    lower = z0 + amplitude * np.sin(2 * np.pi * x / wavelength)
    upper = lower + thickness
    return lower, upper

# ---------- Backward-compatible single-surface functions ----------
# These are kept only so older prototype experiment files still run.

def flat_layer(x, y, z0=100.0):
    """
    Old single-surface flat interface.
    Kept for compatibility with experiment_flat.py.
    """
    return z0 * np.ones_like(x)


def single_fold(x, y, z0=100.0, amplitude=50.0, wavelength=1000.0):
    """
    Old single-surface sinusoidal fold.
    Varies only along X, so it appears as a sine wave in X-Z cross-section.
    """
    return z0 + amplitude * np.sin(2 * np.pi * x / wavelength)


def geological_fold(
    x,
    y,
    z0=100.0,
    amplitude=50.0,
    wavelength_x=1000.0,
    wavelength_y=None
):
    """
    Compatibility fold function.
    Important: this now ignores Y variation to avoid peak-like fold geometry.
    """
    return z0 + amplitude * np.sin(2 * np.pi * x / wavelength_x)

def two_layer_lithology_block(
    x_axis,
    y_axis,
    z_axis,
    interface_func,
    below_value=0,
    middle_value=1,
    above_value=2,
):
    """
    Create an analytical 3D lithology block for a two-interface model.

    Zones:
        below lower interface        -> below_value
        between lower and upper      -> middle_value
        above upper interface        -> above_value

    The output shape is:
        (nx, ny, nz)
    """
    X, Y, Z = np.meshgrid(
        x_axis,
        y_axis,
        z_axis,
        indexing="ij",
    )

    lower, upper = interface_func(X[:, :, 0], Y[:, :, 0])

    lower_3d = lower[:, :, np.newaxis]
    upper_3d = upper[:, :, np.newaxis]

    lithology = np.full(Z.shape, below_value, dtype=int)

    lithology[(Z >= lower_3d) & (Z < upper_3d)] = middle_value
    lithology[Z >= upper_3d] = above_value

    return lithology