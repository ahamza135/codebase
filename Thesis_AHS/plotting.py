import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

def plot_surface(X, Y, Z, title="Surface"):
    plt.figure(figsize=(6, 5))
    plt.contourf(X, Y, Z, cmap="viridis")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.tight_layout()
    plt.show()

def plot_error_map(X, Y, E, title="Error Map"):
    plt.figure(figsize=(6, 5))
    plt.contourf(X, Y, E, cmap="coolwarm")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.tight_layout()
    plt.show()

def plot_surface_3d(X, Y, Z, title="3D Surface"):
    # PyVista requires 3D dimensions: (nx, ny, nz)
    nx, ny = X.shape
    nz = 1  # dummy dimension

    # Create a structured grid
    grid = pv.StructuredGrid()

    # Points must be (N, 3)
    points = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    grid.points = points

    # Set dimensions (nx, ny, nz)
    grid.dimensions = (nx, ny, nz)

    # Plot
    plotter = pv.Plotter()
    plotter.add_mesh(grid, cmap="viridis")
    plotter.add_axes()
    plotter.add_title(title)
    plotter.show()
