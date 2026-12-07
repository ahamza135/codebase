"""
Pre-checks shared by the meshing components.
"""

from core.object_components import StructuralModelResults
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid


def pre_check_regular_grid(geomodel_result: StructuralModelResults) -> None:
    """
    Pre-check for the implicit and the structured mesh: they need a structural
    model computed on a RegularGrid.

    Both read the regular grid's layout: the implicit mesh one hexahedron per
    voxel of the lithology block, the structured mesh the marching-cubes surfaces
    whose vertices lie on the grid lines. A model on an OctreeGrid has neither
    (one hexahedron per octree cell would not be a conforming mesh). Raises to
    block the connection rather than fail somewhere inside the mesher or, for
    the structured mesh, silently build an oversized mesh. The unstructured mesh
    and the octree-informed structured mesh accept octree models.
    """
    if not isinstance(geomodel_result, StructuralModelResults):
        return
    if isinstance(geomodel_result.structural_frame.grid, OctreeGrid):
        raise ValueError(
            "This mesh needs a structural model computed on a RegularGrid. For a model on an "
            "OctreeGrid, use 'Create Octree-Informed Structured Mesh' or 'Create Unstructured "
            "Explicit Mesh'."
        )


def pre_check_octree_grid(geomodel_result: StructuralModelResults) -> None:
    """
    Pre-check: the octree-informed mesh needs a structural model computed on an OctreeGrid.

    Its cell spacing comes from where the octree is refined, which a model on a
    RegularGrid doesn't have. Raises to block the connection.
    """
    frame = geomodel_result.structural_frame
    if not isinstance(frame.grid, OctreeGrid):
        raise ValueError(
            "The octree-informed mesh needs a structural model computed on an OctreeGrid. "
            "Use the other meshing components for models on a RegularGrid."
        )
    if frame.cells is None or frame.lith_block is None:
        raise ValueError("The structural model has not been computed yet (no octree cells or lithology).")
