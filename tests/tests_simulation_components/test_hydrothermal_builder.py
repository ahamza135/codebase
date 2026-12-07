import json
import math

import meshio
import numpy as np
import pytest
from pydantic_core import to_jsonable_python

from core.object_components import MeshResults, MeshType
from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
    SfepyHydrothermalProblemBuilder,
    RockUnitProperties,
    FluidProperties,
    LINEAR_SOLVERS,
    check_mesh_has_known_type,
    check_mesh_has_lithology_mapping,
    enumerate_rock_units,
    map_mat_id_to_lithology,
    extract_referenced_groups,
    check_custom_sfepy_regions,
    check_mesh_has_no_engineering_objects,
    lithology_to_group_idx,
    compute_fault_zone_cell_mask,
)


# -----------------------------------------------------------------------------
# RockUnitProperties / FluidProperties -- pure math
# -----------------------------------------------------------------------------

def test_rock_unit_properties_effective_conductivity_blends_solid_and_fluid():
    fluid = FluidProperties(k_fluid=0.6)
    rock = RockUnitProperties(name="rock1", porosity=0.2, k_solid=2.5)
    assert rock.effective_conductivity(fluid) == pytest.approx(0.2 * 0.6 + 0.8 * 2.5)


def test_rock_unit_properties_zero_porosity_reduces_to_solid_values():
    fluid = FluidProperties(k_fluid=0.6, rho_c_fluid=4.186e6)
    rock = RockUnitProperties(name="dry_rock", porosity=0.0, k_solid=3.1, rho_c_solid=2.1e6)
    assert rock.effective_conductivity(fluid) == pytest.approx(3.1)
    assert rock.effective_heat_capacity(fluid) == pytest.approx(2.1e6)


# -----------------------------------------------------------------------------
# enumerate_rock_units
# -----------------------------------------------------------------------------

def test_enumerate_rock_units_includes_basement_and_real_lithologies(model1_structural_result):
    units = enumerate_rock_units(model1_structural_result)
    names_by_id = dict(units)
    assert names_by_id[0] == "basement"
    assert set(names_by_id.values()) == {"basement", "rock1", "rock2"}
    # ids must be a contiguous 0..N-1 range
    assert sorted(names_by_id.keys()) == list(range(len(units)))


# -----------------------------------------------------------------------------
# check_mesh_has_known_type / check_mesh_has_lithology_mapping (pre-checks)
# -----------------------------------------------------------------------------

def test_check_mesh_has_known_type_passes_for_real_mesh(model1_implicit_mesh):
    check_mesh_has_known_type(model1_implicit_mesh)  # must not raise


def test_check_mesh_has_known_type_raises_for_none(model1_implicit_mesh):
    bad_mesh = model1_implicit_mesh.model_copy(update={"mesh_type": None})
    with pytest.raises(ValueError, match="mesh_type is None"):
        check_mesh_has_known_type(bad_mesh)


def test_check_mesh_has_lithology_mapping_passes_for_real_mesh(model1_implicit_mesh):
    check_mesh_has_lithology_mapping(model1_implicit_mesh)  # must not raise


def test_check_mesh_has_lithology_mapping_raises_when_missing(model1_implicit_mesh):
    bad_mesh = model1_implicit_mesh.model_copy(update={"cell_data": None})
    with pytest.raises(ValueError, match="no lithology mapping"):
        check_mesh_has_lithology_mapping(bad_mesh)


def test_map_mat_id_to_lithology_drops_non_volume_sentinel_blocks(model1_implicit_mesh, model1_structural_result):
    # -1 is meshing's sentinel for a non-volume block (fault surface, well,
    # source, boundary/"extended" surface) -- must be dropped, not raise
    # and not show up as a "lithology".
    block_ids = list(model1_implicit_mesh.cell_data["block_id"])
    block_ids.append(np.full(5, -1, dtype=np.int64))
    extra_block = model1_implicit_mesh.elements[0].__class__(
        model1_implicit_mesh.elements[0].type,
        model1_implicit_mesh.elements[0].data[:5],
    )
    mesh_with_extra_block = model1_implicit_mesh.model_copy(update={
        "elements": list(model1_implicit_mesh.elements) + [extra_block],
        "cell_data": {"block_id": block_ids},
    })
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=mesh_with_extra_block, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert -1 not in builder.mat_id_to_lithology.values()
    # the appended sentinel block's mat_id (last index) must not be a key
    assert (len(mesh_with_extra_block.elements) - 1) not in builder.mat_id_to_lithology


def test_map_mat_id_to_lithology_standalone_matches_builder(model1_implicit_mesh, model1_structural_result):
    """The refactor extracting map_mat_id_to_lithology out of the builder
    must not change what it computes."""
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert map_mat_id_to_lithology(model1_implicit_mesh) == builder.mat_id_to_lithology


# -----------------------------------------------------------------------------
# extract_referenced_groups / check_custom_sfepy_regions (SfepyCustomBuilder's
# static validation)
# -----------------------------------------------------------------------------

def test_extract_referenced_groups_finds_all_matches():
    text = "'Omega0': 'cells of group 0',\n'Omega5': 'cells of group 5',"
    assert extract_referenced_groups(text) == {0, 5}


def test_extract_referenced_groups_empty_for_no_matches():
    assert extract_referenced_groups("no regions here at all") == set()


def test_extract_referenced_groups_works_for_define_style_file():
    # SfePy's alternative input-file style: a define() function instead of
    # a module-level `regions = {...}` dict -- the text-regex approach must
    # work for this style too, unlike an exec()-then-read-the-`regions`-
    # attribute approach, which would find nothing (no top-level `regions`
    # name exists in a define()-style file).
    text = '''
def define():
    regions = {
        'Omega0': 'cells of group 0',
        'Omega1': 'cells of group 1',
    }
    return locals()
'''
    assert extract_referenced_groups(text) == {0, 1}


def test_check_custom_sfepy_regions_passes_for_matching_groups(model1_implicit_mesh):
    valid = map_mat_id_to_lithology(model1_implicit_mesh)
    text = "\n".join(f"'Omega{m}': 'cells of group {m}'," for m in valid)
    check_custom_sfepy_regions(text, model1_implicit_mesh)  # must not raise


def test_check_custom_sfepy_regions_raises_for_unknown_group(model1_implicit_mesh):
    text = "'Omega99': 'cells of group 99',"
    with pytest.raises(ValueError, match="do not exist"):
        check_custom_sfepy_regions(text, model1_implicit_mesh)


def test_check_custom_sfepy_regions_does_not_raise_for_unused_group(model1_implicit_mesh):
    # Referencing only a subset of the mesh's valid groups is a soft
    # (logged) signal, not an error -- may be intentional.
    valid = map_mat_id_to_lithology(model1_implicit_mesh)
    some_group = next(iter(valid))
    text = f"'Omega{some_group}': 'cells of group {some_group}',"
    check_custom_sfepy_regions(text, model1_implicit_mesh)  # must not raise


def test_check_custom_sfepy_regions_accepts_extra_valid_group(model1_implicit_mesh):
    # e.g. SfepyCustomBuilder.fault_group_id -- an id injected at run time,
    # never present in mesh_results.cell_data at all.
    injected_group = len(model1_implicit_mesh.elements)
    text = f"'Omega_fault': 'cells of group {injected_group}',"
    check_custom_sfepy_regions(text, model1_implicit_mesh, extra_valid_groups={injected_group})  # must not raise


def test_check_custom_sfepy_regions_still_rejects_unknown_group_with_extra_valid_groups(model1_implicit_mesh):
    injected_group = len(model1_implicit_mesh.elements)
    text = "'Omega99': 'cells of group 99',"
    with pytest.raises(ValueError, match="do not exist"):
        check_custom_sfepy_regions(text, model1_implicit_mesh, extra_valid_groups={injected_group})


# -----------------------------------------------------------------------------
# check_mesh_has_no_engineering_objects (pre-check)
# -----------------------------------------------------------------------------

def test_check_mesh_has_no_engineering_objects_passes_for_real_mesh(model1_implicit_mesh):
    check_mesh_has_no_engineering_objects(model1_implicit_mesh)  # must not raise


def test_check_mesh_has_no_engineering_objects_raises_for_well(model1_implicit_mesh):
    well_block = meshio.CellBlock("line", np.array([[0, 1]]))
    mesh_with_well = model1_implicit_mesh.model_copy(update={
        "elements": list(model1_implicit_mesh.elements) + [well_block],
    })
    with pytest.raises(ValueError, match=r"Unsupported cell type\(s\) detected"):
        check_mesh_has_no_engineering_objects(mesh_with_well)


def test_check_mesh_has_no_engineering_objects_raises_for_source(model1_implicit_mesh):
    source_block = meshio.CellBlock("vertex", np.array([[0]]))
    mesh_with_source = model1_implicit_mesh.model_copy(update={
        "elements": list(model1_implicit_mesh.elements) + [source_block],
    })
    with pytest.raises(ValueError, match=r"Unsupported cell type\(s\) detected"):
        check_mesh_has_no_engineering_objects(mesh_with_source)


# -----------------------------------------------------------------------------
# SfepyHydrothermalProblemBuilder construction
# -----------------------------------------------------------------------------

def test_builder_construction_basic(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert builder.mesh_type == MeshType.IMPLICIT
    assert set(builder.rock_properties.keys()) == {"basement", "rock1", "rock2"}
    assert set(builder.mat_id_to_lithology.values()) == {0, 1, 2}
    assert builder.fault_zone_cell_mask is None
    assert builder.fault_group_id is None
    assert builder.end_time is not None and builder.end_time > 0
    assert builder.fluid == FluidProperties()


def test_builder_fills_defaults_for_unspecified_rock_units(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        rock_properties={"rock1": RockUnitProperties(name="rock1", porosity=0.3)},
        linear_solver="iterative",
    )
    assert builder.rock_properties["rock1"].porosity == pytest.approx(0.3)
    # basement/rock2 not specified -> filled with RockUnitProperties(name=...) defaults
    assert builder.rock_properties["basement"].porosity == pytest.approx(RockUnitProperties(name="basement").porosity)


def test_builder_invalid_linear_solver_raises(model1_implicit_mesh, model1_structural_result):
    with pytest.raises(ValueError, match="linear_solver"):
        SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
            linear_solver="not_a_real_solver",
        )


def test_builder_accepts_all_linear_solvers(monkeypatch, model1_implicit_mesh, model1_structural_result):
    import core.simulation_components.simulation_packages.sfepy.sfepy_model_builder as builder_module

    # Test solver selection independently of optional PETSc installation.
    original_find_spec = builder_module.importlib.util.find_spec
    monkeypatch.setattr(
        builder_module.importlib.util, "find_spec",
        lambda name: object() if name == "petsc4py" else original_find_spec(name),
    )
    for solver in LINEAR_SOLVERS:
        builder = SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
            linear_solver=solver,
        )
        assert builder.linear_solver == solver


def test_builder_rejects_mesh_with_no_type(model1_implicit_mesh, model1_structural_result):
    bad_mesh = model1_implicit_mesh.model_copy(update={"mesh_type": None})
    with pytest.raises(ValueError, match="mesh_type is None"):
        SfepyHydrothermalProblemBuilder(mesh_results=bad_mesh, geomodel_result=model1_structural_result, linear_solver="iterative")


def test_builder_rejects_mesh_with_no_lithology_mapping(model1_implicit_mesh, model1_structural_result):
    bad_mesh = model1_implicit_mesh.model_copy(update={"cell_data": None})
    with pytest.raises(ValueError, match="no lithology mapping"):
        SfepyHydrothermalProblemBuilder(mesh_results=bad_mesh, geomodel_result=model1_structural_result, linear_solver="iterative")


def test_builder_survives_json_roundtrip(model1_implicit_mesh, model1_structural_result):
    """
    Mimics exactly what the real Workbench backend does to every @wbgeo_type
    value between component executions (see examples/pydantic_nodesapi_simulation.py's
    copy_fn): serialize via pydantic_core.to_jsonable_python + json.dumps,
    then reconstruct via Cls(**json.loads(...)). Derived/private attributes
    (rock_units, mat_id_to_lithology, ...) are computed in __post_init__, not
    stored as dataclass fields, so this also verifies they survive being
    dropped from the JSON and recomputed on the other side.
    """
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result, end_time=5e9,
        linear_solver="iterative",
    )
    as_json = json.dumps(to_jsonable_python(builder))
    rebuilt = SfepyHydrothermalProblemBuilder(**json.loads(as_json))

    assert rebuilt.mesh_type == builder.mesh_type
    assert rebuilt.rock_units == builder.rock_units
    assert rebuilt.mat_id_to_lithology == builder.mat_id_to_lithology
    assert rebuilt.rock_properties.keys() == builder.rock_properties.keys()
    assert rebuilt.end_time == pytest.approx(builder.end_time)


def test_default_diffusion_timescale_is_positive_and_finite(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert math.isfinite(builder.end_time)
    assert builder.end_time > 0


def test_explicit_end_time_is_not_overridden(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result, end_time=1234.5,
        linear_solver="iterative",
    )
    assert builder.end_time == pytest.approx(1234.5)


def test_default_end_time_is_offset_by_start_time(model1_implicit_mesh, model1_structural_result):
    base = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    shifted = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        start_time=100.0, linear_solver="iterative",
    )
    assert shifted.end_time == pytest.approx(base.end_time + 100.0)


def test_end_time_before_start_time_raises(model1_implicit_mesh, model1_structural_result):
    with pytest.raises(ValueError, match="end_time must be greater than start_time"):
        SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
            start_time=10.0, end_time=5.0, linear_solver="iterative",
        )


@pytest.mark.parametrize("initial_temperature, expected", [(None, "T_initial = None"), (25.0, "T_initial = 25.0")])
def test_heat_input_file_initial_temperature(
    model1_implicit_mesh, model1_structural_result, tmp_path, initial_temperature, expected,
):
    """None keeps the linear t_bottom -> t_top profile; a number gives a constant
    initial temperature (same semantics as GolemHydrothermalProblemBuilder)."""
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        initial_temperature=initial_temperature, include_flow=False, linear_solver="iterative",
    )
    out_path = str(tmp_path / "heat.py")
    builder.build_heat_input_file(out_path, str(tmp_path / "velocity.npz"))
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert expected in content

    namespace = {}
    exec(content[content.index("def ic_temp"):content.index("functions = {")], {"np": np}, namespace)
    coor = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 50.0], [0.0, 0.0, 100.0]])
    values = namespace["ic_temp"](coor)
    if initial_temperature is None:
        np.testing.assert_allclose(values, [builder.t_bottom, 0.5 * (builder.t_bottom + builder.t_top), builder.t_top])
    else:
        np.testing.assert_allclose(values, [25.0, 25.0, 25.0])


# -----------------------------------------------------------------------------
# compute_cell_materials
# -----------------------------------------------------------------------------

def test_compute_cell_materials_without_fault_zone_only_uses_lithology_names(
    model1_implicit_mesh, model1_structural_result
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    materials = builder.compute_cell_materials()
    total_cells = sum(len(mat_id_block.data) for mat_id_block in
                      [model1_implicit_mesh.elements[i] for i in builder.mat_id_to_lithology])
    assert len(materials) == total_cells
    assert set(np.unique(materials).tolist()) <= {"basement", "rock1", "rock2"}


# -----------------------------------------------------------------------------
# Generated SfePy input files -- text is syntactically valid + references
# the right regions, without actually invoking sfepy-run.
# -----------------------------------------------------------------------------

def test_build_pressure_input_file_is_valid_python_and_references_all_lithologies(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    out_path = str(tmp_path / "pressure.py")
    builder.build_pressure_input_file(out_path)
    content = open(out_path).read()
    compile(content, out_path, "exec")  # raises SyntaxError if malformed

    for mat_id in builder.mat_id_to_lithology:
        assert f"Omega{mat_id}" in content
    assert "Gamma_Top" in content
    assert "Gamma_Bottom" in content
    assert "Omega_fault" not in content  # no fault zone active


def test_build_heat_input_file_pure_conduction_is_valid_python(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        include_flow=False,
        linear_solver="iterative",
    )
    out_path = str(tmp_path / "heat.py")
    builder.build_heat_input_file(out_path)
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert "dw_advect_div_free" not in content  # include_flow=False -> no advection term


def test_build_pressure_input_file_direct_solver_uses_scipy_direct(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="direct",
    )
    out_path = str(tmp_path / "pressure.py")
    builder.build_pressure_input_file(out_path)
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert "ls.scipy_direct" in content
    assert "ls.scipy_iterative" not in content


def test_build_heat_input_file_with_flow_requires_velocity_path(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        include_flow=True,
        linear_solver="iterative",
    )
    with pytest.raises(ValueError, match="velocity_npz_path"):
        builder.build_heat_input_file(str(tmp_path / "heat.py"))

    out_path = str(tmp_path / "heat.py")
    builder.build_heat_input_file(out_path, velocity_npz_path="dummy_velocity.npz")
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert "dw_advect_div_free" in content
    assert "dummy_velocity.npz" in content


# -----------------------------------------------------------------------------
# Fault zone -- detection + fault_activity gating (model2, real fault)
# -----------------------------------------------------------------------------

_FAULT_ZONE_PROPS = RockUnitProperties(
    name="fault_zone", porosity=0.02, permeability=1e-19, k_solid=0.5, rho_c_solid=2.3e6
)


def test_fault_zone_detected_on_faulted_model(model2_implicit_mesh, model2_faulted_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_implicit_mesh, geomodel_result=model2_faulted_structural_result,
        fault_zone_properties=_FAULT_ZONE_PROPS, fault_zone_n_voxels=1,
        linear_solver="iterative",
    )
    assert builder.fault_zone_cell_mask is not None
    assert builder.fault_zone_cell_mask.any()
    assert builder.fault_group_id == len(model2_implicit_mesh.elements)


def test_standalone_fault_zone_functions_match_builder(model2_implicit_mesh, model2_faulted_structural_result):
    """The refactor extracting lithology_to_group_idx/compute_fault_zone_cell_mask
    out of SfepyHydrothermalProblemBuilder must not change what they compute."""
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_implicit_mesh, geomodel_result=model2_faulted_structural_result,
        fault_zone_properties=_FAULT_ZONE_PROPS, fault_zone_n_voxels=1,
        linear_solver="iterative",
    )
    assert lithology_to_group_idx(model2_faulted_structural_result) == builder._lithology_to_group_idx()

    mask = compute_fault_zone_cell_mask(model2_implicit_mesh, model2_faulted_structural_result, 1)
    assert mask is not None
    assert int(mask.sum()) == int(builder.fault_zone_cell_mask.sum()) == 658  # pinned regression number


def test_fault_zone_none_on_fault_free_model(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        fault_zone_properties=_FAULT_ZONE_PROPS,
        linear_solver="iterative",
    )
    assert builder.fault_zone_cell_mask is None
    assert builder.fault_group_id is None


def test_fault_zone_respects_restricted_fault_activity(
    model2_faulted_structural_result, model2_implicit_mesh,
    model2_faulted_structural_result_restricted_activity, model2_implicit_mesh_restricted_activity,
):
    """
    A fault restricted (via set_fault_activity_by_group, called before
    compute_structural_model) to only affect its older stratigraphic group
    must exclude the younger group's cells from the fault zone -- this was a
    real bug in an earlier version (raw get_domain_mask() ignored
    fault_activity entirely). Cross-checks the two known-good cell counts at
    this exact fixture resolution (30x15x15): 658 fully-active, 504 restricted
    (geometric zone; the former voxel version gave 764 / 596).
    """
    full_builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_implicit_mesh, geomodel_result=model2_faulted_structural_result,
        fault_zone_properties=_FAULT_ZONE_PROPS, fault_zone_n_voxels=1,
        linear_solver="iterative",
    )
    full_count = int(full_builder.fault_zone_cell_mask.sum())
    assert full_count == 658

    restricted_builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_implicit_mesh_restricted_activity,
        geomodel_result=model2_faulted_structural_result_restricted_activity,
        fault_zone_properties=_FAULT_ZONE_PROPS, fault_zone_n_voxels=1,
        linear_solver="iterative",
    )
    restricted_count = int(restricted_builder.fault_zone_cell_mask.sum())
    assert restricted_count == 504
    assert restricted_count < full_count


def test_compute_cell_materials_labels_fault_zone_cells(model2_implicit_mesh, model2_faulted_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_implicit_mesh, geomodel_result=model2_faulted_structural_result,
        fault_zone_properties=_FAULT_ZONE_PROPS, fault_zone_n_voxels=1,
        linear_solver="iterative",
    )
    materials = builder.compute_cell_materials()
    assert "fault_zone" in set(np.unique(materials).tolist())


def test_fault_zone_region_lines_include_omega_fault(model2_implicit_mesh, model2_faulted_structural_result, tmp_path):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_implicit_mesh, geomodel_result=model2_faulted_structural_result,
        fault_zone_properties=_FAULT_ZONE_PROPS, fault_zone_n_voxels=1, include_flow=False,
        linear_solver="iterative",
    )
    out_path = str(tmp_path / "heat.py")
    builder.build_heat_input_file(out_path)
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert "Omega_fault" in content
    assert f"cells of group {builder.fault_group_id}" in content


def test_fault_zone_pressure_input_file_includes_fault_material(
    model2_implicit_mesh, model2_faulted_structural_result, tmp_path
):
    """include_flow=True + a fault zone -> build_pressure_input_file must add
    a separate 'm_fault'/Omega_fault diffusion term, not just the heat file."""
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_implicit_mesh, geomodel_result=model2_faulted_structural_result,
        fault_zone_properties=_FAULT_ZONE_PROPS, fault_zone_n_voxels=1, include_flow=True,
        linear_solver="iterative",
    )
    out_path = str(tmp_path / "pressure.py")
    builder.build_pressure_input_file(out_path)
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert "m_fault" in content
    assert "dw_diffusion.i.Omega_fault(m_fault.perm_over_mu, q, p)" in content


# ---------------------------------------------------------------------------
# Octree-informed structured mesh (structural model on an OctreeGrid)
# ---------------------------------------------------------------------------

def test_octree_informed_mesh_takes_the_implicit_hexahedral_path(model1_octree_structural_result,
                                                                 model1_octree_informed_mesh):
    from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import MESH_TYPE_CODES
    assert model1_octree_informed_mesh.mesh_type == MeshType.OCTREE_INFORMED
    assert MESH_TYPE_CODES[MeshType.OCTREE_INFORMED] == "imp"
    builder = SfepyHydrothermalProblemBuilder(mesh_results=model1_octree_informed_mesh,
                                         geomodel_result=model1_octree_structural_result,
                                         rock_properties={}, fluid=FluidProperties(), include_flow=False, num_steps=1, linear_solver="iterative")
    assert builder.fault_zone_cell_mask is None
    assert len(builder.compute_cell_materials()) == 6 * 6 * 6


def test_fault_zone_on_an_octree_model(model2_octree_structural_result, model2_octree_informed_mesh):
    """The geometric fault zone works on an OctreeGrid model and the octree-informed mesh."""
    builder = SfepyHydrothermalProblemBuilder(mesh_results=model2_octree_informed_mesh,
                                         geomodel_result=model2_octree_structural_result, rock_properties={},
                                         fluid=FluidProperties(), include_flow=False, num_steps=1, linear_solver="iterative",
                                         fault_zone_properties=_FAULT_ZONE_PROPS, fault_zone_n_voxels=1)
    mask = builder.fault_zone_cell_mask
    assert mask is not None and 0 < mask.sum() < len(mask)
    assert (builder.compute_cell_materials() == _FAULT_ZONE_PROPS.name).sum() == mask.sum()


def test_fault_zone_is_the_band_within_n_plus_half_cells_of_the_fault_surface(
        model2_implicit_mesh, model2_faulted_structural_result):
    """Geometric definition: centroid within fault_zone_n_voxels + 0.5 grid cells of the fault surface."""
    import pyvista as pv
    from core.structural_modeling_components.structural_objects.structural_objects import FaultMeshType
    frame = model2_faulted_structural_result.structural_frame
    h = np.asarray(frame.grid.spacing, dtype=float)
    fault = frame.fault_frame.fault_elements[0]
    faces = np.asarray(fault.edges[FaultMeshType.UNMASKED]).reshape(-1, 3)
    surface = pv.PolyData(np.asarray(fault.vertices[FaultMeshType.UNMASKED]) / h,
                          np.column_stack([np.full(len(faces), 3), faces]).ravel())
    centroids = np.concatenate([model2_implicit_mesh.nodes[b.data].mean(axis=1) for b in model2_implicit_mesh.elements])
    distance = np.abs(pv.PolyData(centroids / h).compute_implicit_distance(surface)["implicit_distance"])
    one = compute_fault_zone_cell_mask(model2_implicit_mesh, model2_faulted_structural_result, 1)
    two = compute_fault_zone_cell_mask(model2_implicit_mesh, model2_faulted_structural_result, 2)
    np.testing.assert_array_equal(one, distance <= 1.5)  # the single fault affects every group here
    assert np.all(two[one]) and two.sum() > one.sum()


def test_petsc_solver_fails_early_when_petsc4py_missing(
    monkeypatch, model1_implicit_mesh, model1_structural_result,
):
    import core.simulation_components.simulation_packages.sfepy.sfepy_model_builder as builder_module

    original_find_spec = builder_module.importlib.util.find_spec
    monkeypatch.setattr(
        builder_module.importlib.util, "find_spec",
        lambda name: None if name == "petsc4py" else original_find_spec(name),
    )
    with pytest.raises(ImportError, match="linear_solver='petsc' requires petsc4py"):
        SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh,
            geomodel_result=model1_structural_result,
            linear_solver="petsc",
        )


def test_petsc_missing_dependency_fails_early(monkeypatch, model1_implicit_mesh, model1_structural_result):
    import core.simulation_components.simulation_packages.sfepy.sfepy_model_builder as builder_module

    original_find_spec = builder_module.importlib.util.find_spec
    monkeypatch.setattr(
        builder_module.importlib.util, "find_spec",
        lambda name: None if name == "petsc4py" else original_find_spec(name),
    )
    with pytest.raises(ImportError, match="petsc4py"):
        SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh,
            geomodel_result=model1_structural_result,
        )
