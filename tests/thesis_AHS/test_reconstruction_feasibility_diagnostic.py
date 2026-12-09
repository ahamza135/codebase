"""Task 6 evidence checks: no new extraction, metrics or scientific policy."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from validation.validate_reconstruction_feasibility import (
    crossings, profile_evidence, conditioning, pairing_outcome, panel_definitions,
    materialize, settings_for, reference_identity, digest,
)
from thesis_AHS.interface_extraction import extract_interface, UnbracketedInterface

@pytest.mark.parametrize('values,target,expected',[([0.,2.],1.,1),([1.,1.],1.,2),([2.,3.],1.,0),([0.,2.,0.],1.,2)])
def test_crossing_count(values,target,expected):assert crossings(values,target)==expected

def test_saved_profile_missing_positions():
    g=SimpleNamespace(interfaces=lambda x,y:(np.full_like(x,300.),np.full_like(x,600.)))
    field=np.array([[[1.5,2.5],[.5,2.5]],[[1.2,2.2],[.5,2.5]]])
    rows,s=profile_evidence(field,[10.,20.],[30.,40.],[100.,900.],g,'linear')
    assert s['lower']['no_crossing_count']==2
    assert s['upper']['no_crossing_count']==0
    assert all(r['truth_inside_centers'] and r['truth_inside_domain'] for r in rows)
    assert [(r['x'],r['y']) for r in rows]==[(10.,30.),(20.,30.)]

@pytest.mark.parametrize('a,expected',[(np.eye(3),True),(np.diag([1.,1.,0.]),False)])
def test_rank_diagnostic(a,expected):assert conditioning(a)['full_rank'] is expected

@pytest.mark.parametrize('c,r,label',[(True,True,'candidate_valid_reference_valid'),(False,True,'candidate_invalid_reference_valid'),(True,False,'candidate_valid_reference_invalid'),(False,False,'candidate_invalid_reference_invalid')])
def test_pair_categories(c,r,label):assert pairing_outcome(c,r)==label

def test_predeclared_panel_counts_and_coverage():
    panel=panel_definitions();assert len(panel)==42
    assert len({e['case_id'] for e in panel})==42
    assert {e['configuration']['replication']['replicate_id'] for e in panel}=={0,1,2}
    assert {e['configuration']['fixed']['n_locations'] for e in panel}=={12,27,49}
    assert all(e['configuration']['sampling']['candidate_count']==64 for e in panel)
    assert len({(e['configuration']['interpolation']['method'],str(e['configuration']['interpolation']['conditions'])) for e in panel})==7

def test_reference_identity_ignores_candidate_settings_but_not_data():
    e=panel_definitions()[0];c,g,d,o=materialize(e['configuration']);s=settings_for(c,d,o)
    a=digest(reference_identity(c,g,d,o,s));other=deepcopy(c);other['fixed']['log10_smoothing']=4.
    assert digest(reference_identity(other,g,d,o,s))==a
    other['fixed']['coverage']=.9
    assert digest(reference_identity(other,g,d,o,s))!=a

def test_reference_identity_changes_with_evaluation():
    e=panel_definitions()[0];c,g,d,o=materialize(e['configuration']);s=settings_for(c,d,o)
    a=digest(reference_identity(c,g,d,o,s));c['grid']['resolution']=[13,11,21]
    assert digest(reference_identity(c,g,d,o,s))!=a

def test_no_crossing_never_becomes_zero_error():
    with pytest.raises(UnbracketedInterface):extract_interface(np.full((1,1,3),1.5),1.,SimpleNamespace(gridz=np.array([0.,500.,1000.])))

def test_linear_profile_recovers_true_subcell_depth():
    z=np.array([100.,300.,500.]);surface,_=extract_interface((z/200)[None,None,:],1.2,SimpleNamespace(gridz=z))
    assert surface[0,0]==pytest.approx(240.,abs=1e-12)


def test_atomic_ledger_explicit_replace(tmp_path):
    from validation.validate_reconstruction_feasibility import write,read
    p=tmp_path/'ledger.json';write(p,[1])
    with pytest.raises(FileExistsError):write(p,[2])
    assert read(p)==[1]
    write(p,[1,2],replace=True);assert read(p)==[1,2]
