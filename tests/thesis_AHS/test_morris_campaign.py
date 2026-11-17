"""Expanded Morris preparation: SALib designs and analytical sampling only."""

from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from thesis_AHS import morris_campaign as campaign
from thesis_AHS.morris_campaign_parameters import (
    COMMON, LOCATION_MAPPING, factor_table, location_level, names_for_method, problem_for,
)
from thesis_AHS.storage import json_bytes,read_json


@pytest.fixture(scope="module")
def definitions():
    return campaign.experiments(read_json(campaign.DEFAULT_CONFIG))


@pytest.fixture(scope="module")
def designs(definitions):
    configs=definitions[1]
    return {d:campaign.generate_morris(problem_for(configs[i]["factors"]),configs[i]["sensitivity"]) for d,i in ((13,0),(18,6))}


def midpoint(config):
    p=problem_for(config["factors"])
    return {n:0. if n=="n_locations" else (b[0]+b[1])/2 for n,b in zip(p["names"],p["bounds"])}


def test_condition_matrix_factor_counts_and_automated_workload(definitions):
    plan,configs=definitions
    assert len(configs)==24 and len({c["experiment_id"] for c in configs})==24
    report=campaign.workload_report(configs)
    assert report["total_evaluations"]==8520
    assert {k:v["evaluations"] for k,v in report["methods"].items()}=={"rbf":1680,"ordinary_kriging":3420,"universal_kriging":3420}
    assert all(row["prepared_evaluations"]==(280 if row["method"]=="rbf" else 380) for row in report["experiments"])
    assert report["worker_core_hours"]==pytest.approx((1680*13.1311873320+3420*43.3298028430+3420*47.5708624184)/3600)
    assert report["allocated_single_core_hours"]==pytest.approx((1680*16.6+3420*48.8+3420*53.2)/3600)
    assert report["allocation_with_contingency_core_hours"]==pytest.approx(report["allocated_single_core_hours"]*1.25)
    assert report["queue_wait_included"] is False and report["queue_wait_seconds"] is None
    assert report["calibration"]["source_detail"].startswith("Aggregated")
    for c in configs:
        names=problem_for(c["factors"])["names"]
        assert tuple(names)==names_for_method(c["interpolation"]["method"])
        assert tuple(names[:11])==COMMON
        assert not {"degree","kernel","variogram_model","drift_terms","replicate_id","master_seed","sill"}&set(names)


def test_joint_geometry_enclosure_is_a_full_domain_proof(definitions):
    plan,_=definitions
    proof=campaign.geometry_domain_proof(plan["geometry"],plan["common_factors"])
    assert proof["passed"]
    assert proof["all_interfaces_z_lower_bound"]==pytest.approx(70.81688194767071)
    assert proof["all_interfaces_z_upper_bound"]==pytest.approx(979.1831180523293)
    assert proof["minimum_vertical_separation"]==120
    assert proof["minimum_upward_normal_z_bound"]>0
    # Interior parameter values as well as extremal combinations: a check of the
    # analytic certificate, never the basis for claiming full-box safety.
    from thesis_AHS.ground_truth.configurable_fold import ConfigurableFold
    rng=np.random.default_rng(43); xy=rng.uniform(0,1000,size=(200,2))
    bounds={f["name"]:f["bounds"] for f in plan["common_factors"]}
    for _ in range(40):
        args={name:float(rng.uniform(*bounds[name])) for name in ("wavelength","fold_steepness","fold_axis_azimuth","tilt_x","tilt_y","stack_thickness")}
        geometry=ConfigurableFold(**args,**plan["geometry"]["settings"],domain=plan["geometry"]["domain"])
        lo,hi=geometry.interfaces(xy[:,0],xy[:,1])
        assert lo.min()>=proof["all_interfaces_z_lower_bound"] and hi.max()<=proof["all_interfaces_z_upper_bound"]
        assert np.all(hi>lo)


def test_joint_invalid_box_rejected_before_salib_or_output(definitions,tmp_path,monkeypatch):
    plan=deepcopy(definitions[0]); plan["common_factors"][-1]["bounds"][1]=600.
    config=tmp_path/"unsafe.json"; config.write_bytes(json_bytes(plan))
    monkeypatch.setattr(campaign,"generate_morris",lambda *args:pytest.fail("Unsafe geometry must be rejected before sampling"))
    with pytest.raises(ValueError,match="geometry factor box"): campaign.prepare_campaign(config,tmp_path/"invalid")
    assert not (tmp_path/"invalid").exists()


@pytest.mark.parametrize("u,n",list(zip(LOCATION_MAPPING["design_levels"],LOCATION_MAPPING["physical_levels"])))
def test_explicit_ordinal_location_mapping(u,n):
    level,value=location_level(u,LOCATION_MAPPING)
    assert value==n and type(value) is int
    assert level==LOCATION_MAPPING["physical_levels"].index(n)


@pytest.mark.parametrize("u",[.1,.5,.200001,-.01,1.01,True,float("nan")])
def test_arbitrary_integer_rounding_is_forbidden(u):
    with pytest.raises(ValueError): location_level(u,LOCATION_MAPPING)


def test_transform_ranges_and_schema_v2_resolution(definitions):
    from thesis_AHS.configuration import validate_configuration
    from thesis_AHS.configuration_v2 import resolve_sampling_configuration
    for index in (0,6,15):
        c=definitions[1][index]; assert validate_configuration(c)==c
        table={r["factor"]:r for r in factor_table(c)}
        for bound in (0,1):
            values={f["name"]:([0.,1.][bound] if f["name"]=="n_locations" else f["bounds"][bound]) for f in c["factors"]}
            case,resolved=campaign.resolved_case(c,values)
            direct=resolve_sampling_configuration(c,values)
            assert resolved["design_values"]==values
            assert direct["physical_values"]==case["fixed"]
            assert case["fixed"]["n_locations"]==[12,49][bound]
            assert len(case["factors"])==0 and case["purpose"]=="interpolation_validation"
            if c["interpolation"]["method"]=="rbf":
                assert resolved["physical_values"]["a_z"]==[.5,2][bound]
                assert resolved["physical_values"]["smoothing"]==[100,10000][bound]
                assert table["log10_smoothing"]["physical_lower"]==100
            else:
                assert case["fixed"]["nugget"]==[0,.2][bound] and case["fixed"]["sill"]==1
                assert case["fixed"]["anisotropy_scaling_y"]==[.5,2][bound]
                assert case["fixed"]["anisotropy_scaling_z"]==[.5,2][bound]


def test_salib_optimized_designs_and_determinism(definitions,designs):
    for d,index in ((13,0),(18,6)):
        c=definitions[1][index]; problem=problem_for(c["factors"]); X=designs[d]
        assert X.shape==(20*(d+1),d)
        state=np.random.get_state()
        np.testing.assert_array_equal(X,campaign.generate_morris(problem,c["sensitivity"]))
        after=np.random.get_state(); assert state[0]==after[0] and np.array_equal(state[1],after[1]) and state[2:]==after[2:]
        assert campaign.validate_design(X,problem,c["sensitivity"])["rows_removed"]==0


@pytest.mark.parametrize("mutation",["missing","reorder","off-lattice","two-factors","nan"])
def test_morris_structural_validation_not_only_row_count(definitions,designs,mutation):
    c=definitions[1][0]; p=problem_for(c["factors"]); X=designs[13].copy()
    if mutation=="missing": X=X[:-1]
    elif mutation=="reorder": X[[1,3]]=X[[3,1]]
    elif mutation=="off-lattice": X[0,0]=.5
    elif mutation=="two-factors": X[1,0]=.5
    else: X[0,1]=np.nan
    with pytest.raises(ValueError): campaign.validate_design(X,p,c["sensitivity"])


def test_duplicate_vertices_retained_and_reported(definitions,designs):
    c=definitions[1][0]; p=problem_for(c["factors"]); X=designs[13].copy()
    X[14:28]=X[:14]
    report=campaign.validate_design(X,p,c["sensitivity"])
    assert report["duplicate_vertices_across_trajectories"]>=14 and report["rows_removed"]==0 and len(X)==280


@pytest.mark.parametrize("mutation",["order","condition","memory","threads","seed","mapping","authorization","drift","replicate"])
def test_invalid_configuration_isolation_and_resources(definitions,mutation):
    plan=deepcopy(definitions[0])
    if mutation=="order": plan["common_factors"][0:2]=reversed(plan["common_factors"][0:2])
    elif mutation=="condition": plan["conditions"][1]=deepcopy(plan["conditions"][0])
    elif mutation=="memory": plan["resources"]["ordinary_kriging"]["memory_mib"]=4096
    elif mutation=="threads": plan["environment"]["OPENBLAS_NUM_THREADS"]="2"
    elif mutation=="seed": plan["replication"]["master_seed"]=1
    elif mutation=="mapping": plan["integer_mapping"]["n_locations"]["physical_levels"][2]=28
    elif mutation=="authorization": plan["execution_authorized"]=True
    elif mutation=="drift": plan["conditions"][-1]["conditions"]["drift_terms"]=[]
    else: plan["replication"]["replicate_ids"]=[0,0,1]
    with pytest.raises(ValueError): campaign.experiments(plan)


def test_reuses_sampling_noise_and_polynomial_support_no_interpolation(definitions,monkeypatch):
    import thesis_AHS.interpolation_v2 as adapter
    monkeypatch.setattr(adapter,"run_interpolation_v2",lambda *a,**kw:pytest.fail("Dry-run cannot fit a model"))
    cache={}; c=definitions[1][3]; values=midpoint(c)
    case,resolved=campaign.resolved_case(c,values)
    check=campaign.observation_preflight(case,cache)
    assert check["n_locations"]==12 and check["n_total_observations"]>=19 and check["domain_valid"]
    repeated=campaign.observation_preflight(case,cache)
    assert check==repeated and len(cache)==1
    other=deepcopy(case); other["replication"]["replicate_id"]=1
    assert campaign.observation_preflight(other,cache)["observations_sha256"]!=check["observations_sha256"]


@pytest.fixture(scope="module")
def small_prepared(tmp_path_factory):
    root=tmp_path_factory.mktemp("expanded_morris")
    plan=read_json(campaign.DEFAULT_CONFIG)
    plan["sensitivity"].update(trajectories=8,optimal_trajectories=2)
    config=root/"configuration.json"; config.write_bytes(json_bytes(plan))
    path=campaign.prepare_campaign(config,root/"campaign",progress=lambda _:None)
    return path


def test_freeze_matched_designs_provenance_and_no_models(small_prepared):
    result=campaign.validate_frozen_campaign(small_prepared)
    assert result["valid"] and result["experiments"]==24 and result["total_runs"]==852 and result["matched_designs"]==2
    m=read_json(small_prepared/"campaign_manifest.json")
    assert m["unique_designs_generated"]==2 and m["model_evaluations_executed"]==0 and not m["production_authorized"]
    assert not list(small_prepared.rglob("run_*.json")) and not list(small_prepared.rglob("*.sh"))
    for group in (m["experiments"][:6],m["experiments"][6:]):
        assert len({e["design_sha256"] for e in group})==1
    with pytest.raises(FileExistsError): campaign.prepare_campaign(small_prepared/"campaign_configuration.json",small_prepared,progress=lambda _:None)


def test_frozen_tampering_and_source_change_refused(small_prepared,tmp_path,monkeypatch):
    import shutil
    path=tmp_path/"copy"; shutil.copytree(small_prepared,path)
    entry=read_json(path/"campaign_manifest.json")["experiments"][0]
    target=path/entry["directory"]/"design.csv"
    target.write_bytes(target.read_bytes()+b"\n")
    with pytest.raises(ValueError,match="hash|mismatch"): campaign.validate_frozen_campaign(path)
    native=campaign.provenance(); native["packages"]["numpy"]="changed"
    monkeypatch.setattr(campaign,"provenance",lambda:native)
    with pytest.raises(ValueError,match="source/environment"): campaign.validate_frozen_campaign(small_prepared)


def test_phase_d_evidence_receives_true_design_transforms_and_replicates(definitions):
    from thesis_AHS.screening_selection import screening_source,screening_evidence,build_selection
    configs=definitions[1][:3]; sources=[]
    for c in configs:
        ranks=[dict(response=response,parameter=f["name"],mu=1.,mu_star=2.,morris_sigma=3.,mu_star_conf=.5)
               for response in c["evaluation"]["responses"] for f in c["factors"]]
        sources.append(screening_source(c,ranks,provenance={"origin":"synthetic test statistics"}))
    frame=screening_evidence(sources); selection=build_selection(sources)
    assert len(frame)==3*13*4
    assert set(frame.loc[frame.factor=="n_locations","transformation"])=={LOCATION_MAPPING["policy"]}
    assert set(frame.loc[frame.factor=="log2_a_z","transformation"])=={"power2"}
    assert not selection["approved"] and all(f["final_status"]=="REVIEW" for f in selection["factors"])
    assert all(f["summary"]["realization_evidence"][0]["realizations"]==3 for f in selection["factors"])


def test_matched_mean_keeps_realization_and_bootstrap_uncertainty_separate(definitions,designs):
    configs=definitions[1][:3]; X=designs[13]
    tables=[[{"run":i+1,"status":"success","quality_mean_percent":10.+rep,"lithology_match_percent":20.+rep,
              "mean_rmse":30.+rep,"mean_mae":40.+rep} for i in range(len(X))] for rep in range(3)]
    result=campaign.matched_replicate_responses(configs,[X,X,X],tables)
    assert result["matched_mean"][0]["quality_mean_percent"]==11
    assert result["realization_sample_std"][0]["quality_mean_percent"]==1
    assert not result["mean_is_an_additional_realization"] and len(result["per_replicate"])==3
    tables[1][0]["status"]="failed"
    with pytest.raises(ValueError,match="Failed"): campaign.matched_replicate_responses(configs,[X,X,X],tables)
    tables[1]=tables[1][1:]
    with pytest.raises(ValueError,match="Missing"): campaign.matched_replicate_responses(configs,[X,X,X],tables)


def test_measured_runtime_projection_is_automated_and_never_invented(definitions,tmp_path):
    path=tmp_path/"pilot.csv"
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["run_id","method","status","runtime_seconds"]); writer.writeheader()
        # Deliberately synthetic test data, not claimed as observed CLAIX measurements.
        for i in range(15): writer.writerow(dict(run_id=i+1,method=["rbf","ordinary_kriging","universal_kriging"][i//5],status="success",runtime_seconds=[10,20,30][i//5]))
    report=campaign.workload_report(definitions[1],path)
    assert report["projected_core_hours"]==pytest.approx((1680*10+3420*20+3420*30)/3600)
    assert report["runtime_evidence_sha256"]
    path.write_text(path.read_text().replace("success","failed",1))
    with pytest.raises(ValueError): campaign.workload_report(definitions[1],path)
