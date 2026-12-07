"""
Octree-informed structured mesh: a rectilinear hexahedral mesh with cell sizes from the octree.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from core.meshing_components.implicit.octree_informed import (
    create_octree_informed_structured_mesh,
    octree_informed_edges,
)
from core.meshing_components.mesh_format.exodus.Exo_format import exodus_type_for, export_mesh_results_to_exodus
from core.meshing_components.pre_checks import pre_check_octree_grid
from core.object_components import InputData_StructuralElements, MeshType, StructuralModelResults
from core.structural_modeling_components import general
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid

INTERFACE_Z = 0.53  # the upper of two horizontal surfaces


def _layers() -> InputData_StructuralElements:
    xs = np.linspace(0.05, 0.95, 5)
    rows = [{"X": float(x), "Y": float(y), "Z": z, "formation": name}
            for name, z in (("top", INTERFACE_Z), ("bottom", 0.21)) for x in xs for y in xs]
    return InputData_StructuralElements(
        name="layers", mapping_object={"Series": ("top", "bottom")}, surface_points=pd.DataFrame(rows),
        orientations=pd.DataFrame([dict(r, G_x=0.0, G_y=0.0, G_z=1.0) for r in rows]))


def _compute(grid) -> StructuralModelResults:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = general.build_structural_frame(input_data_elements=_layers(), grid=grid)
        return general.compute_structural_model(frame, extract_meshes=False, verbose=False)


@pytest.fixture(scope="module")
def octree_result() -> StructuralModelResults:
    return _compute(OctreeGrid(extent=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), base_resolution=(2, 2, 2), max_level=3))


def test_only_models_on_a_computed_octree_are_accepted(octree_result):
    grid = octree_result.structural_frame.grid
    with pytest.raises(ValueError, match="needs a structural model computed on an OctreeGrid"):
        pre_check_octree_grid(_compute(grid.equivalent_regular_grid()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uncomputed = StructuralModelResults(
            structural_frame=general.build_structural_frame(input_data_elements=_layers(), grid=grid))
    with pytest.raises(ValueError, match="not been computed"):
        create_octree_informed_structured_mesh(uncomputed)


def test_the_mesh_is_a_rectilinear_grid_with_the_octrees_lithology(octree_result):
    frame = octree_result.structural_frame
    mesh = create_octree_informed_structured_mesh(octree_result, n_cells_x=6, n_cells_y=5, n_cells_z=8)
    assert mesh.mesh_type == MeshType.OCTREE_INFORMED
    assert len(mesh.nodes) == 7 * 6 * 9
    hexahedra = np.concatenate([block.data for block in mesh.elements])
    block_ids = np.concatenate(mesh.cell_data["block_id"])
    assert hexahedra.shape == (6 * 5 * 8, 8)
    # Each block's cells carry the lithology of the octree cell at their center.
    centers = mesh.nodes[hexahedra].mean(axis=1)
    np.testing.assert_array_equal(block_ids, np.asarray(frame.lith_block)[frame.cells.locate(frame.grid, centers)])
    assert set(mesh.point_sets) == {"left", "right", "front", "back", "bottom", "top"}


def test_cells_are_finer_at_the_interface_within_size_and_growth_limits(octree_result):
    frame = octree_result.structural_frame
    h = frame.grid.finest_spacing[2]
    ex, ey, ez = octree_informed_edges(frame.grid, frame.cells, (0, 0, 8), alpha=0.9, max_growth=1.5)
    sizes = np.diff(ez)
    assert ez[0] == 0.0 and ez[-1] == 1.0 and np.all(sizes >= h - 1e-12)
    assert np.max(np.maximum(sizes[1:] / sizes[:-1], sizes[:-1] / sizes[1:])) <= 1.5 + 1e-9
    at_interface = np.searchsorted(ez, INTERFACE_Z) - 1
    assert sizes[at_interface] < 1.0 / 8  # finer than uniform at the interface
    assert sizes.max() > 1.0 / 8           # coarser elsewhere
    # Horizontal layers: no density along x and y, so those stay uniform.
    np.testing.assert_allclose(np.diff(ex), 1.0 / len(np.diff(ex)))


def test_alpha_zero_gives_a_uniform_grid_and_bad_parameters_are_refused(octree_result):
    frame = octree_result.structural_frame
    for edges in octree_informed_edges(frame.grid, frame.cells, (4, 4, 4), alpha=0.0):
        np.testing.assert_allclose(np.diff(edges), 0.25)
    with pytest.raises(ValueError, match="alpha"):
        octree_informed_edges(frame.grid, frame.cells, (4, 4, 4), alpha=1.5)
    with pytest.raises(ValueError, match="max_growth"):
        octree_informed_edges(frame.grid, frame.cells, (4, 4, 4), max_growth=0.5)
    with pytest.raises(ValueError, match="must lie in"):
        octree_informed_edges(frame.grid, frame.cells, (4, 4, 17))  # finer than the finest cells


def test_exodus_export_takes_the_hexahedral_path(octree_result):
    mesh = create_octree_informed_structured_mesh(octree_result, n_cells_x=4, n_cells_y=4, n_cells_z=4)
    assert exodus_type_for(mesh).value == "imp"
    assert len(export_mesh_results_to_exodus(mesh, type=exodus_type_for(mesh)).getvalue()) > 0
