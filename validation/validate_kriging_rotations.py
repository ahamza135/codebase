"""Task 5 standalone rotation diagnostics; no production design or authorization.

Uses native WBGeo, independent PyKrige and the existing paired evaluator. All
outputs go to an explicitly selected fresh directory; failures remain recorded.
"""

import argparse
from copy import deepcopy
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
from time import perf_counter
from types import ModuleType, SimpleNamespace
import traceback
import warnings

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from pykrige.ok3d import OrdinaryKriging3D
from pykrige.uk3d import UniversalKriging3D

from thesis_AHS import morris_campaign as campaign
from thesis_AHS.configuration_v2 import resolve_sampling_configuration
from thesis_AHS.interface_extraction import evaluate_versioned
from thesis_AHS.interpolation_v2 import native_backend_configuration,observation_frame,resolve_definition,run_interpolation_v2
from thesis_AHS.paired_reference import evaluate_pair
from thesis_AHS.realizations_v2 import mean_spacing,observation_identity,sample_realized
from thesis_AHS.storage import read_json
from validation.validate_interpolation_capabilities import backend_field,example_configuration,tiny_inputs
from validation.validate_native_interpolation import write_json,save


PINNED = "b4ab364938a9e9167c502d53bad1fb767e8ea9e8"
ANGLES = ("anisotropy_angle_x","anisotropy_angle_y","anisotropy_angle_z")
ROTATIONS = [("zero",(0.,0.,0.)),("x",(20.,0.,0.)),("y",(0.,-15.,0.)),("z",(0.,0.,35.)),("combined",(20.,-15.,35.))]
CORE = Path("core/structural_modeling_components/interpolator_functions")


def backend_validation(output):
    from core.structural_modeling_components.interpolator_functions.interpolator_parameters import OKParams,UKParams,kriging_variogram_parameters
    points,grid=tiny_inputs();before=points.copy(deep=True)
    query=np.stack(np.meshgrid(grid.gridx,grid.gridy,grid.gridz,indexing="ij"),axis=-1).reshape(-1,3)
    rows=[]
    for method,cls,constructor in [("ordinary_kriging",OKParams,OrdinaryKriging3D),("universal_kriging",UKParams,UniversalKriging3D)]:
        module=import_module("core.structural_modeling_components.interpolator_functions."+method)
        raw_path=(CORE/(method+".py")).as_posix()
        source=subprocess.check_output(["git","show",PINNED+":"+raw_path])
        pinned=ModuleType("task5_pinned_"+method)
        exec(compile(source,PINNED+":"+raw_path,"exec"),pinned.__dict__)
        fields={}
        for label,angles in ROTATIONS:
            params=cls(variogram_model="gaussian",range=1.7,nugget=.05,anisotropy_scaling_y=.7,anisotropy_scaling_z=1.6,**dict(zip(ANGLES,angles)))
            group=SimpleNamespace(name="task5_backend",structural_elements=[SimpleNamespace(name="rock2"),SimpleNamespace(name="rock1")],get_interpolation_params=lambda:params)
            kwargs=dict(variogram_model="gaussian",variogram_parameters=kriging_variogram_parameters(params),anisotropy_scaling_y=.7,anisotropy_scaling_z=1.6,**dict(zip(ANGLES,angles)))
            if method=="universal_kriging":kwargs["drift_terms"]=["regional_linear"]
            direct=constructor(points.X.to_numpy(),points.Y.to_numpy(),points.Z.to_numpy(),points.formation.map({"rock1":1.,"rock2":2.}).to_numpy(),**kwargs)
            actual=getattr(module,"interpolate_group_"+method)(group=group,grid=grid,group_surface_points_df=points)[0]
            expected=direct.execute("grid",grid.gridx,grid.gridy,grid.gridz,backend="vectorized")[0]
            fitted=getattr(module,"fit_group_"+method)(group=group,group_surface_points_df=points).evaluate(query)
            fitted_expected=direct.execute("points",*query.T,backend="vectorized")[0]
            grid_difference=float(np.max(np.abs(actual-expected)))
            fitted_difference=float(np.max(np.abs(fitted-fitted_expected)))
            np.testing.assert_array_equal(actual,expected)
            np.testing.assert_allclose(fitted,fitted_expected,atol=1e-10,rtol=0)
            fields[label]=actual
            row=dict(method=method,case=label,angles_degrees=list(angles),direct_grid_maximum_difference=grid_difference,fitted_maximum_difference=fitted_difference)
            if label=="zero":
                baseline=getattr(pinned,"interpolate_group_"+method)(group=group,grid=grid,group_surface_points_df=points)[0]
                row["pinned_zero_rotation_maximum_difference"]=float(np.max(np.abs(actual-baseline)))
                row["pinned_module_sha256"]=hashlib.sha256(source).hexdigest()
                np.testing.assert_array_equal(actual,baseline)
            row["difference_from_anisotropic_zero"]=float(np.max(np.abs(actual-fields["zero"])))
            rows.append(row)
        iso=[]
        for angles in [(0.,0.,0.),ROTATIONS[-1][1]]:
            params=cls(variogram_model="gaussian",range=1.7,nugget=.05,**dict(zip(ANGLES,angles)))
            iso.append(backend_field(method,params.model_dump(),points,grid))
        difference=float(np.max(np.abs(iso[0]-iso[1])))
        np.testing.assert_allclose(*iso,atol=1e-10,rtol=0)
        rows.append(dict(method=method,case="isotropic_invariance",isotropic_maximum_difference=difference))
    pd.testing.assert_frame_equal(points,before)
    write_json(output/"backend_comparison.json",rows)
    pd.DataFrame(rows).to_csv(output/"backend_comparison.csv",index=False,mode="x")
    return rows


def plot_case(model,surfaces,observations,path,title):
    figure=Figure(figsize=(7,4.5));ax=figure.subplots();iy=len(model.grid.gridy)//2
    for label,color in [("lower","tab:blue"),("upper","tab:orange")]:
        ax.plot(surfaces["X"][:,iy],surfaces["true_"+label][:,iy],color=color,linestyle="--",label="true "+label)
        ax.plot(surfaces["X"][:,iy],surfaces["pred_"+label][:,iy],color=color,label="reconstructed "+label)
    ax.set(xlim=(0,1000),ylim=(0,1000),xlabel="X (model units)",ylabel="Z (model units)",title=title+"; middle Y")
    ax.legend(fontsize=8);figure.tight_layout();save(figure,path.with_name(path.name+"_2d.png"))
    figure=Figure(figsize=(7,6));ax=figure.add_subplot(projection="3d")
    for label,color in [("lower","tab:blue"),("upper","tab:orange")]:
        ax.plot_surface(surfaces["X"],surfaces["Y"],surfaces["pred_"+label],color=color,alpha=.5)
        ax.plot_wireframe(surfaces["X"],surfaces["Y"],surfaces["true_"+label],color="black",linewidth=.4)
    ax.scatter(observations.xy[:,0],observations.xy[:,1],observations.z_observed,c="black",s=6)
    ax.set(xlim=(0,1000),ylim=(0,1000),zlim=(0,1000),xlabel="X",ylabel="Y",zlabel="Z",title=title+"; wireframe = truth")
    ax.set_box_aspect((1,1,1));ax.view_init(elev=25,azim=-55);figure.tight_layout();save(figure,path.with_name(path.name+"_3d.png"))


def run_validation(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    (output/"figures").mkdir();(output/"cases").mkdir()
    source_paths=[str(CORE/(name+".py")) for name in ["interpolator_parameters","ordinary_kriging","universal_kriging","fitted_field"]]+["thesis_AHS/interpolation_v2.py","thesis_AHS/paired_reference.py","thesis_AHS/interface_extraction.py","validation/validate_kriging_rotations.py"]
    source_identity={"diagnostic_identity":"task5_native_kriging_rotations_v1","production_authorized":False,
                     "files_sha256":{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_paths}}
    write_json(output/"source_identity.json",source_identity)
    backend=backend_validation(output)
    plan=read_json("configs/morris_expanded_schema_v2_v2_final.json")
    reference_ratio=plan["range_calibration"]["reference_range_ratio"]
    rows=[];fit_log=[];shared_hash=None
    for method in ["ordinary_kriging","universal_kriging"]:
        config=example_configuration(method);config["experiment_id"]="task5_rotation_diagnostic_"+method
        config["fixed"].update(n_locations=49,coverage=1.,completeness=1.,noise_z_std=0.)
        geometry,design,obs=sample_realized(config)
        obs_hash=observation_identity(obs)
        if shared_hash is None:shared_hash=obs_hash
        assert obs_hash==shared_hash
        spacing=mean_spacing(design,obs)
        config["fixed"]["range"]=reference_ratio*spacing["realized_mean_data_spacing"]
        config["grid"]={"extent":config["geometry"]["domain"],"resolution":[13,11,21]}
        config["evaluation"]=deepcopy(plan["evaluation"])
        reference=resolve_definition(config["interpolation"],config["fixed"])
        native_reference=native_backend_configuration(reference)
        assert native_reference["backend_parameters"]["anisotropy_scaling_y"]==native_reference["backend_parameters"]["anisotropy_scaling_z"]==1.
        assert all(native_reference["backend_parameters"][name]==0. for name in ANGLES)
        identity={"diagnostic_identity":"task5_rotation_data_v1","method":method,"conditions":config["interpolation"]["conditions"],
                  "replication":config["replication"],"realization":design.resolved["realization"],
                  "geometry":geometry.physical_values,"sampling":config["sampling"],
                  "shared_physical_inputs":{k:v for k,v in config["fixed"].items() if k not in reference["input_values"]},
                  "observations_sha256":obs_hash,"reference_settings":reference,"grid":config["grid"],"evaluation":config["evaluation"]}
        identity=json.loads(json.dumps(identity))
        key=campaign.content_hash(identity)
        artifacts={}
        def evaluator(state,settings):
            frame=observation_frame(obs);before=frame.copy(deep=True)
            start=perf_counter();model=None
            try:
                model=run_interpolation_v2(settings,frame,grid_extent=config["grid"]["extent"],grid_resolution=tuple(config["grid"]["resolution"]))
                metrics,surfaces,extraction=evaluate_versioned(model,geometry.interfaces,config["evaluation"]["interface_tolerance"],mode=config["evaluation"]["extraction_mode"],no_crossing=config["evaluation"]["no_crossing_policy"])
                artifacts["model"],artifacts["surfaces"]=model,surfaces
                fit_log.append({"method":method,"reference":settings is state["reference"],"success":True,"runtime_seconds":perf_counter()-start})
                pd.testing.assert_frame_equal(frame,before);assert observation_identity(obs)==obs_hash
                return {"metrics":metrics,"extraction":extraction}
            except Exception as error:
                fit_log.append({"method":method,"reference":settings is state["reference"],"success":False,"runtime_seconds":perf_counter()-start,"error":str(error),"extraction":getattr(error,"diagnostics",None)})
                if model is not None:
                    np.savez_compressed(output/"cases"/(method+"_failure_"+str(len(fit_log))+".npz"),scalar_field=model.scalar_field,lithology=model.lithology,observation_xy=obs.xy,observation_z=obs.z_observed)
                raise
        variants=[("isotropic_zero",(0.,0.,0.),(1.,1.))]+[(label+"_anisotropic",angles,(.7,1.6)) for label,angles in ROTATIONS]+[("combined_alternate_scaling",ROTATIONS[-1][1],(1.3,.6))]
        for label,angles,scales in variants:
            fixed={**config["fixed"],"anisotropy_scaling_y":scales[0],"anisotropy_scaling_z":scales[1],**dict(zip(ANGLES,angles))}
            candidate=resolve_definition(config["interpolation"],fixed)
            state={"config":config,"geometry":geometry,"observations":obs,"candidate":candidate,"reference":reference,"reference_identity":identity,
                   "metadata":{"reference_key":key,"data_identity":{"observations_sha256":obs_hash}}}
            artifacts.clear();start=perf_counter();error=None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    result=evaluate_pair(state,output/"reference_cache",source_identity,evaluator=evaluator)
                    row={"method":method,"case":label,"success":True,**result["candidate"]["metrics"],
                         **{k:v for k,v in result["responses"].items() if "relative" in k},
                         "reference_reused":result["reference_reused"],"reference_key":result["reference_key"],"data_byte_identical":result["data_byte_identical"]}
                    model,surfaces=artifacts["model"],artifacts["surfaces"]
                    np.savez_compressed(output/"cases"/(method+"_"+label+".npz"),**surfaces,scalar_field=model.scalar_field,lithology=model.lithology,observation_xy=obs.xy,observation_z=obs.z_observed)
                    if label in {"isotropic_zero","zero_anisotropic","combined_anisotropic","combined_alternate_scaling"}:
                        plot_case(model,surfaces,obs,output/"figures"/(method+"_"+label),method+" / "+label)
                except Exception as failure:
                    error={"type":type(failure).__name__,"message":str(failure),"extraction":getattr(failure,"diagnostics",None),"traceback":traceback.format_exc()}
                    row={"method":method,"case":label,"success":False,"error":str(failure)}
            row.update(angles_degrees=list(angles),scaling_y=scales[0],scaling_z=scales[1],runtime_seconds=perf_counter()-start,
                       n_locations=len(design.xy),n_observations=len(obs.z_observed),observations_sha256=obs_hash,warning_count=len(caught))
            rows.append(row)
            write_json(output/"cases"/(method+"_"+label+".json"),{"summary":row,"candidate":candidate,"reference":reference,
                "native_candidate":native_backend_configuration(candidate),"native_reference":native_reference,
                "sampling_configuration":config,"geometry":geometry.physical_values,"realization":design.resolved["realization"],"spacing":spacing,
                "result":result if row["success"] else None,"error":error,"warnings":[str(w.message) for w in caught]})
    pd.DataFrame(rows).to_csv(output/"geological_diagnostics.csv",index=False,mode="x")
    write_json(output/"fit_log.json",fit_log)
    manifest={"diagnostic_identity":"task5_native_kriging_rotations_v1","production_authorized":False,"production_models_fitted":0,"sbatch_calls":0,
              "backend_comparison":backend,"geological_candidate_cases":len(rows),"successful_candidates":sum(r["success"] for r in rows),
              "failed_candidates":sum(not r["success"] for r in rows),"geological_fits_including_references":len(fit_log),
              "reference_fits":sum(r["reference"] for r in fit_log),"unique_reference_keys":len({r["reference_key"] for r in rows if r["success"]}),
              "reference_range_ratio":reference_ratio,"observations_sha256":shared_hash,"versions":{n:version(n) for n in ["numpy","scipy","pandas","PyKrige","SALib"]}}
    write_json(output/"validation_manifest.json",manifest)
    print(json.dumps(manifest,indent=2));print(pd.DataFrame(rows).to_string(index=False))
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True)
    run_validation(parser.parse_args().output)
