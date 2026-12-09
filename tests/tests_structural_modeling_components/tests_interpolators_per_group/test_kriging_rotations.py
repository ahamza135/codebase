"""Default-compatible 3D rotations for native OK/UK, independent of thesis code."""

from importlib import import_module
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter, ValidationError
from pykrige.core import _adjust_for_anisotropy
from pykrige.ok3d import OrdinaryKriging3D
from pykrige.uk3d import UniversalKriging3D
from scipy.spatial.transform import Rotation

from core.structural_modeling_components.interpolator_functions.interpolator_parameters import (
    OKParams, UKParams, kriging_variogram_parameters,
)


ANGLES = ("anisotropy_angle_x", "anisotropy_angle_y", "anisotropy_angle_z")
ROTATIONS = [(0.,0.,0.), (20.,0.,0.), (0.,-15.,0.), (0.,0.,35.), (20.,-15.,35.)]
METHODS = [("ordinary_kriging", OKParams, OrdinaryKriging3D),
           ("universal_kriging", UKParams, UniversalKriging3D)]


def inputs():
    xy = np.random.default_rng(43).random((12,2))
    z = .3+.06*np.sin(6*xy[:,0])+.025*xy[:,1]**2
    points = pd.DataFrame(np.concatenate([np.column_stack([xy,z]),np.column_stack([xy,z+.3])]), columns=["X","Y","Z"])
    points["formation"] = ["old"]*12+["young"]*12
    grid = SimpleNamespace(resolution=(5,4,3), gridx=np.linspace(0,1,5), gridy=np.linspace(0,1,4), gridz=np.linspace(0,1,3))
    return points, grid


def model_group(cls, angles=(0.,0.,0.), scales=(.7,1.6)):
    params = cls(variogram_model="gaussian", range=1.7, nugget=.05,
                 anisotropy_scaling_y=scales[0], anisotropy_scaling_z=scales[1], **dict(zip(ANGLES,angles)))
    group = SimpleNamespace(name="Series", structural_elements=[SimpleNamespace(name="young"),SimpleNamespace(name="old")], get_interpolation_params=lambda:params)
    return group, params


def direct_model(constructor, points, params, *, omit_angles=False):
    settings = dict(variogram_model=params.variogram_model, variogram_parameters=kriging_variogram_parameters(params),
                    anisotropy_scaling_y=params.anisotropy_scaling_y, anisotropy_scaling_z=params.anisotropy_scaling_z)
    if not omit_angles:
        settings.update({key:getattr(params,key) for key in ANGLES})
    if constructor is UniversalKriging3D:
        settings["drift_terms"] = ["regional_linear"]
    return constructor(points.X.to_numpy(),points.Y.to_numpy(),points.Z.to_numpy(),points.formation.map({"old":1.,"young":2.}).to_numpy(),**settings)


@pytest.mark.parametrize("cls", [OKParams, UKParams])
def test_rotation_defaults_and_legacy_json(cls):
    model = cls.model_validate_json('{"range": 800, "nugget": 0.05}')
    assert [getattr(model,k) for k in ANGLES] == [0.,0.,0.]
    assert cls.model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize("cls", [OKParams, UKParams])
@pytest.mark.parametrize("angle", [-720.,-90.,0.,30.,450.])
def test_finite_angles_are_not_restricted_to_thesis_bounds(cls, angle):
    model = cls(**dict.fromkeys(ANGLES,angle))
    assert [getattr(model,k) for k in ANGLES] == [angle]*3
    assert cls.model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize("cls", [OKParams, UKParams])
@pytest.mark.parametrize("name", ANGLES)
@pytest.mark.parametrize("value", [float("nan"),float("inf"),-float("inf"),None,"not an angle",[],{}])
def test_rotation_invalid_values_rejected(cls, name, value):
    with pytest.raises(ValidationError):
        cls(**{name:value})


@pytest.mark.parametrize("cls", [OKParams, UKParams])
def test_assignment_validation_and_native_float_coercion(cls):
    model = cls(anisotropy_angle_x="12.5")
    assert model.anisotropy_angle_x == 12.5  # existing native float coercion policy
    with pytest.raises(ValidationError):
        model.anisotropy_angle_x = float("nan")


@pytest.mark.parametrize("method,cls,constructor", METHODS)
@pytest.mark.parametrize("angles", ROTATIONS)
@pytest.mark.parametrize("entry", ["regular_grid","fitted_field"])
def test_rotation_predictions_match_independent_pykrige(method, cls, constructor, angles, entry):
    points,grid = inputs(); original = points.copy(deep=True)
    group,params = model_group(cls,angles)
    module = import_module("core.structural_modeling_components.interpolator_functions."+method)
    direct = direct_model(constructor,points,params)
    query = np.stack(np.meshgrid(grid.gridx,grid.gridy,grid.gridz,indexing="ij"),axis=-1).reshape(-1,3)
    if entry == "regular_grid":
        actual, scalars = getattr(module,"interpolate_group_"+method)(group=group,grid=grid,group_surface_points_df=points)
        expected = direct.execute("grid",grid.gridx,grid.gridy,grid.gridz,backend="vectorized")[0]
        np.testing.assert_array_equal(actual,expected)
        assert actual.shape == (3,4,5)
    else:
        fitted = getattr(module,"fit_group_"+method)(group=group,group_surface_points_df=points)
        actual = fitted.evaluate(query)
        expected = direct.execute("points",*query.T,backend="vectorized")[0]
        np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
        scalars = fitted.scalar_values
    assert scalars == {"old":1.,"young":2.}
    pd.testing.assert_frame_equal(points,original)


@pytest.mark.parametrize("method,cls,constructor", METHODS)
def test_zero_angles_equal_pykrige_baseline_with_angle_arguments_omitted(method, cls, constructor):
    points,grid=inputs();group,params=model_group(cls)
    baseline=direct_model(constructor,points,params,omit_angles=True).execute("grid",grid.gridx,grid.gridy,grid.gridz,backend="vectorized")[0]
    module=import_module("core.structural_modeling_components.interpolator_functions."+method)
    actual=getattr(module,"interpolate_group_"+method)(group=group,grid=grid,group_surface_points_df=points)[0]
    np.testing.assert_array_equal(actual,baseline)


@pytest.mark.parametrize("method,cls,constructor", METHODS)
def test_isotropic_invariance_and_anisotropic_directional_response(method, cls, constructor):
    points,grid=inputs();module=import_module("core.structural_modeling_components.interpolator_functions."+method)
    fields={}
    for scales in [(1.,1.),(.7,1.6)]:
        for angles in [ROTATIONS[0],ROTATIONS[-1]]:
            group,_=model_group(cls,angles,scales)
            fields[scales,angles]=getattr(module,"interpolate_group_"+method)(group=group,grid=grid,group_surface_points_df=points)[0]
    np.testing.assert_allclose(fields[(1.,1.),ROTATIONS[0]],fields[(1.,1.),ROTATIONS[-1]],atol=1e-10,rtol=0)
    assert np.max(np.abs(fields[(.7,1.6),ROTATIONS[0]]-fields[(.7,1.6),ROTATIONS[-1]])) > 1e-6


@pytest.mark.parametrize("angles", [(90.,0.,0.),(0.,90.,0.),(0.,0.,90.),ROTATIONS[-1]])
def test_pykrige_coordinate_convention_is_passive_xyz_then_scaling(angles):
    points=np.array([[.2,.7,-.3],[1.2,-.4,.8],[.8,1.1,.5]])
    original=points.copy();center=np.array([.5,.4,.1]);scales=np.array([1.,.7,1.6])
    # Independent analytical check only: production code delegates all rotations.
    expected=Rotation.from_euler("xyz",-np.array(angles),degrees=True).apply(points-center)*scales+center
    actual=_adjust_for_anisotropy(points.copy(),center,scales[1:],angles)
    np.testing.assert_allclose(actual,expected,atol=1e-15,rtol=0)
    np.testing.assert_array_equal(points,original)


@pytest.mark.parametrize("method,cls,constructor", METHODS)
def test_workbench_form_roundtrip_and_structural_grid_and_fitted_execution(method, cls, constructor):
    from core.object_components import InputData_StructuralElements
    from core.structural_modeling_components import general,structural_workbench_components as workbench
    from core.structural_modeling_components.interpolator_functions.fitted_field import snap_to_isovalues
    from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid
    points,_=inputs();before=points.copy(deep=True)
    data=InputData_StructuralElements(name="rotation_test",mapping_object={"Series":("young","old")},surface_points=points)
    grid=RegularGrid(extent=(0,1,0,1,0,1),resolution=(5,4,3))
    form_object=workbench.structural_modeling_smart_options(data,grid)
    form=TypeAdapter(type(form_object)).dump_python(form_object)
    def walk(node):
        if isinstance(node,dict):
            yield node
            for child in node.values():yield from walk(child)
        elif isinstance(node,list):
            for child in node:yield from walk(child)
    key="ok" if method=="ordinary_kriging" else "uk"
    controls=next(n["inner"] for n in walk(form) if n.get("id")==key)
    for angle in ANGLES:
        field=next(n for n in controls if n.get("id")==angle)
        assert field["smart_type"]=="float" and field["defaultValue"]==0.
        assert field["label"]==angle and "degrees" in field["description"]
    _,params=model_group(cls,ROTATIONS[-1])
    label="Ordinary Kriging" if key=="ok" else "Universal Kriging"
    flattened={"root.frame.Series.method":label,**{"root.frame.Series."+key+"."+k:v for k,v in params.model_dump().items()}}
    options=workbench.structural_modeling_smart_options_to_data(json.dumps(flattened))
    assert workbench.StructuralFrameInputOptions.model_validate_json(options.model_dump_json())==options
    frame=workbench._build_frame_with_options(data,grid,None,options)
    group=frame["Series"]
    assert [getattr(group.get_interpolation_params(),k) for k in ANGLES]==list(ROTATIONS[-1])
    result=general.compute_structural_model(frame,extract_meshes=False,verbose=False)
    native=result.structural_frame["Series"].get_scalar_field()
    from core.structural_modeling_components.structural_model_file import structural_model_to_bytes,structural_model_from_bytes
    loaded=structural_model_from_bytes(structural_model_to_bytes(result))
    loaded_params=loaded.structural_frame["Series"].get_interpolation_params()
    assert isinstance(loaded_params,cls)
    assert loaded.structural_frame["Series"].interpolation_method==group.interpolation_method
    assert [getattr(loaded_params,k) for k in ANGLES]==list(ROTATIONS[-1])
    np.testing.assert_array_equal(loaded.structural_frame["Series"].get_scalar_field(),native)
    np.testing.assert_array_equal(loaded.structural_frame.lith_block,result.structural_frame.lith_block)
    direct=direct_model(constructor,data.surface_points,params)
    expected=direct.execute("grid",grid.gridx,grid.gridy,grid.gridz,backend="vectorized")[0].transpose(2,1,0)
    np.testing.assert_allclose(native,snap_to_isovalues(expected,[1.,2.]),atol=1e-10,rtol=0)
    module=import_module("core.structural_modeling_components.interpolator_functions."+method)
    fitted=getattr(module,"fit_group_"+method)(group=group,group_surface_points_df=data.surface_points)
    query=np.stack(np.meshgrid(grid.gridx,grid.gridy,grid.gridz,indexing="ij"),axis=-1).reshape(-1,3)
    np.testing.assert_allclose(snap_to_isovalues(fitted.evaluate(query),[1.,2.]).reshape(grid.resolution),native,atol=1e-10,rtol=0)
    pd.testing.assert_frame_equal(points,before)


@pytest.mark.parametrize("cls", [OKParams, UKParams])
def test_structural_configuration_rejects_unsupported_rotation_axis(cls):
    from core.structural_modeling_components.structural_objects.structural_objects import StructuralGroup
    group=StructuralGroup(name="Series")
    group.set_interpolation_params(cls())
    with pytest.raises(AttributeError,match="not a valid parameter"):
        group.configure_interpolation_params(anisotropy_angle_w=15.)
