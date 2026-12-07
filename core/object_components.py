import collections
import os
from dataclasses import field
from enum import StrEnum

import meshio
import pydantic
import pyvista
import typing
import numpy as np
from pydantic.dataclasses import dataclass
from typing import Optional, Tuple
from pydantic_numpy import NpNDArrayFp64, NpNDArrayInt64
import pandas as pd
from typing import Dict, List, Any
from typing import Optional, Union, List
from pydantic_numpy.typing import NpNDArrayInt64, NpNDArrayFp64
from py_api_wbgeo.nodesapi import wbgeo_type, AnnotatedScriptType


from core.meshing_components.geometry.Elements import Elements
from core.meshing_components.geometry.Nodes import Nodes
from pydantic import BaseModel, field_serializer, field_validator, BeforeValidator, PlainSerializer, \
  PlainValidator, Field, ConfigDict, PrivateAttr

from core.structural_modeling_components.structural_objects.structural_objects import StructuralFrame, FaultFrame
from core.utility.pydantic_bridge import PandasDataFrame, MeshIOCellBlock
from core import workbench_palette as palette

@wbgeo_type(name="Structural Input Data",
            color=palette.STRUCTURAL_INPUT,
            identifier='InputData_StructuralElements')
@dataclass
class InputData_StructuralElements:
    """
    A class to represent the input input_data for a geological model.

        Attributes:
            name (str): The name of the model.
            mapping_object (dict): Mapping of structural groups to structural elements.
            surface_points (pd.DataFrame): DataFrame containing surface points.
            orientations (Optional[pd.DataFrame]): DataFrame containing orientations.
    """
    name: str
    mapping_object: Dict[str, Tuple[str, ...]]
    surface_points: PandasDataFrame
    orientations: Optional[PandasDataFrame] = None

    @field_validator('mapping_object', mode='before')
    @classmethod
    def coerce_mapping_values_to_tuples(cls, v):
        if isinstance(v, dict):
            return {k: (val,) if isinstance(val, str) else tuple(val) for k, val in v.items()}
        return v

    def __post_init__(self):
        # reorder surface_points DataFrame by formation column for colormaps
        formation_order = [item for sublist in self.mapping_object.values() for item in
                           (sublist if isinstance(sublist, (list, tuple)) else [sublist])]
        formation_cat_type = pd.CategoricalDtype(categories=formation_order, ordered=True)
        # On a copy: writing the categorical column into the caller's DataFrame turned every
        # formation outside the mapping (e.g. the faults) into NaN there, so a fault input built
        # from the same DataFrame afterwards found no fault points.
        self.surface_points = self.surface_points.assign(
            formation=self.surface_points['formation'].astype(formation_cat_type))
        self.surface_points = self.surface_points.sort_values(by='formation').reset_index(drop=True)
        self.surface_points['formation'] = self.surface_points['formation'].astype(str)

        # Remove duplicate surface points (same X, Y, Z, formation)
        _before = len(self.surface_points)
        self.surface_points = self.surface_points.drop_duplicates(
            subset=['X', 'Y', 'Z', 'formation']).reset_index(drop=True)
        _removed = _before - len(self.surface_points)
        if _removed > 0:
            print(f"[InputData_StructuralElements '{self.name}'] "
                  f"Removed {_removed} duplicate surface point(s) (identical X, Y, Z, formation).")

        # Remove duplicate orientations (same X, Y, Z, formation)
        if self.orientations is not None and not self.orientations.empty:
            _before = len(self.orientations)
            self.orientations = self.orientations.drop_duplicates(
                subset=['X', 'Y', 'Z', 'formation']).reset_index(drop=True)
            _removed = _before - len(self.orientations)
            if _removed > 0:
                print(f"[InputData_StructuralElements '{self.name}'] "
                      f"Removed {_removed} duplicate orientation(s) (identical X, Y, Z, formation).")


@wbgeo_type(name="Fault Input Data",
            color=palette.STRUCTURAL_INPUT,
            identifier='InputData_FaultElements')
@dataclass
class InputData_FaultElements:
    """
    A class to represent the input input_data for a geological model.

        Attributes:
            name (str): The name of the model.
            fault_surface_points (pd.DataFrame): DataFrame containing surface points.
            fault_orientations (pd.DataFrame): DataFrame containing orientations.
    """
    name: str
    fault_surface_points: PandasDataFrame
    fault_orientations: PandasDataFrame  # Might be optional in future when not only UCK is used here
    fault_names: List[str]  # This allows us to use one input data file

    def __post_init__(self):
        # Remove duplicate fault surface points (same X, Y, Z, formation)
        _before = len(self.fault_surface_points)
        self.fault_surface_points = self.fault_surface_points.drop_duplicates(
            subset=['X', 'Y', 'Z', 'formation']).reset_index(drop=True)
        _removed = _before - len(self.fault_surface_points)
        if _removed > 0:
            print(f"[InputData_FaultElements '{self.name}'] "
                  f"Removed {_removed} duplicate fault surface point(s) (identical X, Y, Z, formation).")

        # Remove duplicate fault orientations (same X, Y, Z, formation)
        _before = len(self.fault_orientations)
        self.fault_orientations = self.fault_orientations.drop_duplicates(
            subset=['X', 'Y', 'Z', 'formation']).reset_index(drop=True)
        _removed = _before - len(self.fault_orientations)
        if _removed > 0:
            print(f"[InputData_FaultElements '{self.name}'] "
                  f"Removed {_removed} duplicate fault orientation(s) (identical X, Y, Z, formation).")


@wbgeo_type(name="Structural Model", color=palette.STRUCTURAL_MODEL, identifier='StructuralModelResults')
@dataclass
class StructuralModelResults:
    """
    A class to represent the results of a geological model.

        Attributes:.
            structural_frame (StructuralFrame): The structural frame of the model.
    """
    # TODO: ALEX: This is the simplest version I could think of - does this work for you
    structural_frame: StructuralFrame  # this is a deepcopy of the structural frame object


@wbgeo_type(name="Fault Model", color=palette.FAULT_MODEL, identifier='FaultModelResults')
@dataclass
class FaultModelResults:
    """
    A class to represent the results of a fault model.

        Attributes:.
            fault_frame (FaultFrame): The fault frame of the model.
            cross_cutting (bool): True if any two faults in fault_frame cross-cut
                (overlapping isovalue bands). When True, fault_frame.domain_map,
                domain_masks, and each fault's domain_pairs/separated_domains were
                never computed (left at their None defaults) -- fault surfaces are
                still available for inspection, but this result cannot be wired
                into Compute Structural Model (see build_structural_frame).
    """
    # TODO: ALEX: This is the simplest version I could think of - does this work for you
    fault_frame: FaultFrame  # this is a deepcopy of the structural frame object
    cross_cutting: bool = False

class MeshType(StrEnum):
    """
    Which meshing component produced a MeshResults -- the mesh generation
    approaches available (create_implicit_structured_mesh,
    create_structured_mesh_data, create_unstructured_mesh_data, and
    create_octree_informed_structured_mesh for models on an OctreeGrid). Set
    automatically by each of those on the MeshResults they return, so
    downstream consumers (e.g. SfepyHydrothermalProblemBuilder) can read a
    mesh's own provenance instead of requiring it to be passed separately
    and kept in sync by hand.
    """
    IMPLICIT = "implicit"
    STRUCTURED = "structured"
    UNSTRUCTURED = "unstructured"
    OCTREE_INFORMED = "octree_informed"

MeshTypeType = typing.Annotated[
    MeshType,
    AnnotatedScriptType(
        name="MeshType",
        identifier="MeshTypeType",
        controlled="Select|implicit|structured|unstructured|octree_informed",
        color=palette.PARAMETER,
    ),
]


class SliceAxis(StrEnum):
    """Axis a 2D section is taken normal to (plot inspectors). A StrEnum so the Workbench passes the value."""
    X = "x"
    Y = "y"
    Z = "z"


SliceAxisType = typing.Annotated[
    SliceAxis,
    AnnotatedScriptType(
        name="SliceAxis",
        identifier="SliceAxisType",
        controlled="Select|" + "|".join(a.value for a in SliceAxis),
        color=palette.PARAMETER,
    ),
]

@wbgeo_type(name="Mesh", color=palette.MESH, identifier='MeshResults')

class MeshResults(BaseModel):
    """
    Container class holding unstructured mesh results.

    Attributes
    ----------
    nodes : np.ndarray
        Array of node coordinates with shape (N, 3)

    elements : list[meshio.CellBlock]
        Mesh elements stored as MeshIO CellBlocks.

    cell_data : dict[str, list[np.ndarray]], optional
        Per-cell data arrays (aligned with elements list)

    point_sets : dict[str, np.ndarray], optional
        Per-node data arrays (same length as nodes)

    mesh_type : MeshType, optional
        Which meshing component produced this mesh -- set automatically by
        create_implicit_structured_mesh/create_structured_mesh_data/
        create_unstructured_mesh_data. None for manually-constructed
        MeshResults (e.g. in tests) that don't need that provenance.
    """

    nodes: NpNDArrayFp64
    elements: List[MeshIOCellBlock]

    point_sets: Optional[Dict[str, NpNDArrayInt64]] = None
    cell_data: Optional[Dict[str, List[NpNDArrayInt64]]] = None
    mesh_type: Optional[MeshTypeType] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # transient / derived
    _mesh: Optional[pyvista.MultiBlock] = PrivateAttr(default=None)
    _vtm_in = PrivateAttr(default=None)

    # =====================================================
    # 🔹 PyVista mesh interface
    # =====================================================
    @property
    def mesh(self):
        if self._mesh is None:
            self._mesh = self.vtm_in.create_mesh()
        return self._mesh

    @mesh.setter
    def mesh(self, m):
        self._mesh = m

    # =====================================================
    # 🔹 VTM input builder
    # =====================================================
    @property
    def vtm_in(self):
        if self._vtm_in is None:
            from core.meshing_components.mesh_format.vtm.VTM_format import VTMInputs

            self._vtm_in = VTMInputs(
                self.nodes,
                self.elements,
            )

        return self._vtm_in

    # =====================================================
    # 🔹 Optional helper (very useful for debugging)
    # =====================================================
    def to_meshio(self):
        """
        Convert to meshio.Mesh (useful for writing Exodus, VTK, etc.)
        """
        import meshio

        return meshio.Mesh(
            points=self.nodes,
            cells=self.elements,
            point_sets=self.point_sets if self.point_sets else {},
            cell_data=self.cell_data if self.cell_data else {}
        )


@wbgeo_type(name="Simulation Results", color=palette.SIMULATION_RUN, identifier='SimulationResults')
@dataclass
class SimulationResults:
    """
    Container class for all simulation results timesteps.

    Attributes
    ----------
    nodes_by_time : Dict[float, NpNDArrayFp64]
        Node coordinates for each timestep.

    cells_by_time : Dict[float, NpNDArrayInt64]
        Cell connectivity for each timestep.

    celltypes_by_time : Dict[float, NpNDArrayInt64]
        Cell types for each timestep.

    node_data_by_time : Dict[float, Dict[str, NpNDArrayFp64]]
        Node-based data arrays for each timestep.

    cell_data_by_time : Dict[float, Dict[str, NpNDArrayFp64]]
        Cell-based data arrays for each timestep.

    solver : Optional[str]
        Which simulator produced the result: "sfepy" or "golem". None for a
        result built by hand (e.g. in a test).

    solver_output : Dict[str, str]
        Raw solver console output per stage ("pressure"/"heat" for a SfePy
        hydrothermal run, "custom" for a custom SfePy file, "golem" for
        GOLEM), so convergence can be checked on successful runs too.

    solver_tables : Dict[str, Dict[str, NpNDArrayFp64]]
        Tabular solver output that is not part of the mesh fields, per file
        name and column, e.g. GOLEM's postprocessor CSVs
        ({"wbgeo.csv": {"time": [...], "flow_rate": [...]}}). Written back
        as CSV files on export.

    input_files : Dict[str, str]
        The input file(s) the solver ran, by file name, for provenance.

    block_names : Dict[int, str]
        Name of each element block, by the block id used in the result's
        cell data (ObjectId for GOLEM, mat_id for SfePy).

    The result is self-contained: it holds everything an export needs, so
    no solver output folder has to be kept on disk after a run. Only
    declared fields survive the Workbench, which stores a result as JSON of
    these fields.

    Arrays that are the same in every saved time step (the geometry of an
    unchanged mesh, static cell/node data such as mat_id or ObjectId, a
    steady-state field) are written to JSON only once and shared again
    between the time steps when the result is loaded (GitHub issue #3).
    The per-time-step dicts above look the same either way; the older JSON
    with one copy per time step can still be read.
    """
    nodes_by_time: Dict[float, NpNDArrayFp64] = field(default_factory=dict)
    cells_by_time: Dict[float, NpNDArrayInt64] = field(default_factory=dict)
    celltypes_by_time: Dict[float, NpNDArrayInt64] = field(default_factory=dict)
    node_data_by_time: Dict[float, Dict[str, NpNDArrayFp64]] = field(default_factory=dict)
    cell_data_by_time: Dict[float, Dict[str, NpNDArrayFp64]] = field(default_factory=dict)
    solver: Optional[str] = None
    solver_output: Dict[str, str] = field(default_factory=dict)
    solver_tables: Dict[str, Dict[str, NpNDArrayFp64]] = field(default_factory=dict)
    input_files: Dict[str, str] = field(default_factory=dict)
    block_names: Dict[int, str] = field(default_factory=dict)

    @field_serializer("nodes_by_time", "cells_by_time", "celltypes_by_time", mode="wrap", when_used="json")
    def _serialize_geometry(self, value, handler):
        times = list(value)
        if len(times) > 1 and all(_same_array(value[times[0]], value[t]) for t in times[1:]):
            shared = next(iter(handler({times[0]: value[times[0]]}).values()))
            return {_SHARED_KEY: shared, _TIMES_KEY: times}
        return handler(value)

    @field_validator("nodes_by_time", "cells_by_time", "celltypes_by_time", mode="wrap")
    @classmethod
    def _validate_geometry(cls, value, handler):
        if isinstance(value, dict) and _SHARED_KEY in value:
            times = [float(t) for t in value[_TIMES_KEY]]
            shared = next(iter(handler({times[0]: value[_SHARED_KEY]}).values()))
            return {t: shared for t in times}
        return handler(value)

    @field_serializer("node_data_by_time", "cell_data_by_time", mode="wrap", when_used="json")
    def _serialize_step_data(self, value, handler):
        times = list(value)
        if len(times) > 1:
            first = value[times[0]]
            static = [name for name, array in first.items()
                      if all(name in value[t] and _same_array(array, value[t][name]) for t in times[1:])]
            if static:
                shared = next(iter(handler({times[0]: {name: first[name] for name in static}}).values()))
                steps = {t: {name: a for name, a in value[t].items() if name not in static} for t in times}
                return {_SHARED_KEY: shared, _STEPS_KEY: handler(steps)}
        return handler(value)

    @field_validator("node_data_by_time", "cell_data_by_time", mode="wrap")
    @classmethod
    def _validate_step_data(cls, value, handler):
        if isinstance(value, dict) and _SHARED_KEY in value:
            steps = handler(value[_STEPS_KEY])
            shared = next(iter(handler({0.0: value[_SHARED_KEY]}).values()))
            return {t: {**shared, **step} for t, step in steps.items()}
        return handler(value)


# JSON keys of the compact per-time-step format of SimulationResults (see its docstring).
# They cannot clash with time-step keys, which are numbers.
_SHARED_KEY = "__shared__"
_TIMES_KEY = "__times__"
_STEPS_KEY = "__steps__"


def _same_array(a, b) -> bool:
    """Whether a and b are the same array object or equal arrays of the same shape and dtype."""
    if a is b:
        return True
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)

ExtentData = typing.Annotated[
  Tuple[float, float, float, float, float, float],
  AnnotatedScriptType(name='extent', color=palette.PARAMETER, identifier='mesh::ExtentData',
                      controlled='Tuple|xmin|xmax|ymin|ymax|zmin|zmax')
]
