"""Analytical sub-cell checks and strict historical nearest-grid compatibility."""

from types import SimpleNamespace
import numpy as np
import pytest

from thesis_AHS.interface_extraction import extract_interface,evaluate_versioned,UnbracketedInterface
from thesis_AHS.evaluation import extract_interface_z_from_scalar_field,evaluate_reconstruction
from thesis_AHS.interpolation import Reconstruction


@pytest.mark.parametrize("depth",[.1,.35,1.,1.75,2.9])
@pytest.mark.parametrize("slope",[-7.,.3,2.])
def test_linear_field_recovers_between_cells_to_precision(depth,slope):
    z=np.array([0.,1.,2.,3.]);field=np.broadcast_to(5+slope*(z-depth),(2,3,4))
    result,check=extract_interface(field,5.,SimpleNamespace(gridz=z))
    np.testing.assert_allclose(result,depth,atol=3e-15,rtol=0)
    assert check['no_crossing_count']==0


@pytest.mark.parametrize('profile,expected',[( [1.,0.,0.,-1.],1.),([-1.,1.,-.01,.2],1.+1/1.01),([-1.,1.,-1.,1.],.5)])
def test_exact_zeros_plateaus_and_deterministic_multiple_roots(profile,expected):
    field=np.asarray(profile)[None,None,:]
    z,check=extract_interface(field,0.,SimpleNamespace(gridz=np.arange(4.)))
    np.testing.assert_allclose(z,expected,atol=1e-14,rtol=0)
    assert check['multiple_crossing_count']==1


def test_no_crossing_is_explicit_and_strict_by_default():
    f=np.ones((2,2,3));grid=SimpleNamespace(gridz=np.array([0.,1.,2.]))
    with pytest.raises(UnbracketedInterface) as error:extract_interface(f,0.,grid)
    assert error.value.diagnostics['no_crossing_columns']==[[0,0],[0,1],[1,0],[1,1]]
    fallback,check=extract_interface(f,0.,grid,no_crossing='nearest_flagged')
    assert check['fallback_used'] and check['no_crossing_count']==4
    np.testing.assert_array_equal(fallback,np.zeros((2,2)))


def test_nearest_mode_is_exactly_legacy_including_ties():
    rng=np.random.default_rng(19);f=rng.normal(size=(4,5,7));grid=SimpleNamespace(gridz=np.linspace(0,1000,7))
    actual,_=extract_interface(f,.6,grid,mode='nearest_grid_v1')
    np.testing.assert_array_equal(actual,extract_interface_z_from_scalar_field(f,.6,grid))


@pytest.mark.parametrize('z,field',[( [0.,0.,1.],np.ones((1,1,3))),([0.,1.,2.],np.full((1,1,3),np.nan)),([2.,1.,0.],np.ones((1,1,3)))])
def test_invalid_profiles_rejected(z,field):
    with pytest.raises(ValueError):extract_interface(field,0.,SimpleNamespace(gridz=z))


def test_versioned_metrics_improve_exact_linear_depths_without_changing_lithology():
    z=np.arange(9.);x=np.arange(2.);y=np.arange(3.)
    lower,upper=2.3,5.7
    f=np.broadcast_to(1+(z-lower)/(upper-lower),(2,3,9)).copy()
    lith=np.where(f<1,0,np.where(f<2,1,2))
    recon=Reconstruction(SimpleNamespace(gridx=x,gridy=y,gridz=z),f,{'rock1':1.,'rock2':2.},{'rock1':1,'rock2':2},lith)
    truth=lambda x,y:(np.full_like(x,lower),np.full_like(x,upper))
    old,_,_=evaluate_versioned(recon,truth,.1,mode='nearest_grid_v1')
    legacy,_=evaluate_reconstruction(recon,truth,.1)
    assert old==legacy.__dict__
    new,_,check=evaluate_versioned(recon,truth,.1)
    assert old['mean_rmse']==pytest.approx(.3) and old['quality_mean_percent']==0
    assert new['mean_rmse']<1e-14 and new['mean_mae']<1e-14
    assert new['quality_mean_percent']==100 and new['lithology_match_percent']==old['lithology_match_percent']
