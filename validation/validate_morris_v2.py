"""Small local v2 validation and design-only spacing calibration; no SA fits."""

import argparse
import csv
from pathlib import Path
import numpy as np

from thesis_AHS import morris_campaign as v1
from thesis_AHS.realizations_v2 import sample_realized, mean_spacing, observation_identity
from thesis_AHS.storage import atomic_write, csv_bytes, json_bytes, read_json, sha256


def distribution(values):
    return dict(zip(("minimum","p05","median","p95","maximum"),map(float,np.quantile(values,[0,.05,.5,.95,1]))))


def calibrate(parent, output):
    """All Kriging rows, including their design multiplicities, receive equal
    weight. Conditions duplicate matched data by design; cache only computation.
    V1 saved latent design coordinates feed the NEW realized physical data.
    """
    parent,output = Path(parent),Path(output)
    v1.validate_frozen_campaign(parent)
    manifest = read_json(parent/"campaign_manifest.json")
    records=[];cache={};units={}; input_hashes={}
    from thesis_AHS.geometry import sample_configurable_geometry
    for entry in manifest["experiments"]:
        if entry["method"] == "rbf": continue
        path=parent/entry["directory"]; config=read_json(path/"configuration.json")
        input_hashes[str(Path(entry["directory"])/"design.csv").replace("\\","/")] = sha256((path/"design.csv").read_bytes())
        with (path/"design.csv").open(newline="") as f: rows=list(csv.DictReader(f))
        for row in rows:
            values={f["name"]:float(row[f["name"]]) for f in config["factors"]}
            case,_=v1.resolved_case(config,values)
            key=v1.content_hash({"replication":case["replication"],"data":{k:case["fixed"][k] for k in v1.COMMON}})
            if key not in cache:
                geometry,design,obs=sample_realized(case,unit_cache=units)
                spacing=mean_spacing(design,obs)
                _,old_design,old_obs=sample_configurable_geometry(case)
                cache[key]={**spacing,"observations_sha256":observation_identity(obs),
                            "legacy_xyz_spacing":mean_spacing(old_design,old_obs)["realized_mean_data_spacing"]}
            records.append({"experiment_id":entry["experiment_id"],"run":int(row["run"]),
                            "replicate_id":config["replication"]["replicate_id"],"data_state_key":key,**cache[key]})
    stats=distribution([r["realized_mean_data_spacing"] for r in records]);median=stats["median"]
    bounds=[300./median,1200./median]
    physical={k:[value*bounds[0],value*bounds[1]] for k,value in stats.items()}
    report={"format":"range_spacing_calibration_v2","source_campaign_id":manifest["campaign_id"],
            "source_manifest_sha256":sha256((parent/"campaign_manifest.json").read_bytes()),
            "source_design_hashes":input_hashes,"population":"all 6840 matched Kriging rows, with original row multiplicity",
            "replicate_policy":"v1 saved design coordinates with v2 coverage-position and fold-phase realizations",
            "row_count":len(records),"unique_data_states":len(cache),"spacing_distribution":stats,
            "legacy_xyz_spacing_distribution":distribution([r["legacy_xyz_spacing"] for r in records]),
            "unique_xy_spacing_distribution":distribution([r["mean_unique_xy_spacing"] for r in records]),
            "spacing_definition":records[0]["spacing_definition"],"old_nominal_physical_bounds":[300.,1200.],
            "median_spacing":median,"ratio_bounds":bounds,"reference_range_ratio":1000./median,
            "induced_physical_ranges_at_spacing_quantiles":physical,
            "models_evaluated":0,"sbatch_calls":0,"range_scientific_review":"pending review of induced range extrema before freeze"}
    atomic_write(output/"spacing_rows.csv",csv_bytes(records))
    atomic_write(output/"spacing_calibration.json",json_bytes(report))
    print({k:v for k,v in report.items() if k not in {"source_design_hashes"}},flush=True)
    return report


def replay_existing(output):
    """Re-evaluate three stored Phase C scalar fields, with ZERO backend fits."""
    from types import SimpleNamespace
    from thesis_AHS.geometry import resolve_geometry
    from thesis_AHS.interpolation import Reconstruction
    from thesis_AHS.interface_extraction import evaluate_versioned,UnbracketedInterface
    from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid
    source=Path('results/scientific_validation/interpolation_phase_c_v1/final')
    with (source/'geological_metrics.csv').open(newline='') as f:baseline={r['method']:r for r in csv.DictReader(f)}
    rows=[]
    for method in ('rbf','ordinary_kriging','universal_kriging'):
        path=source/'geological'/(method+'_arrays.npz');arrays=np.load(path)
        config=read_json(source/'geological'/(method+'_configuration.json'))
        geometry=resolve_geometry(config)
        grid=RegularGrid(extent=config['geometry']['domain'],resolution=(9,7,11))
        recon=Reconstruction(grid=grid,scalar_field=arrays['scalar_field'],scalar_values={'rock1':1.,'rock2':2.},
                             element_ids={'rock1':1,'rock2':2},lithology=arrays['lithology'])
        old,_,_=evaluate_versioned(recon,geometry.interfaces,20.,mode='nearest_grid_v1')
        for key,value in old.items():np.testing.assert_allclose(value,float(baseline[method][key]),atol=1e-12,rtol=0)
        try:new,_,check=evaluate_versioned(recon,geometry.interfaces,20.);strict=True
        except UnbracketedInterface:
            new,_,check=evaluate_versioned(recon,geometry.interfaces,20.,no_crossing='nearest_flagged');strict=False
        row={'method':method,'source_npz_sha256':sha256(path.read_bytes()),'strict_production_valid':strict,
             'no_crossing_lower':check['lower']['no_crossing_count'],'no_crossing_upper':check['upper']['no_crossing_count'],
             'legacy_baseline_max_abs_difference':max(abs(old[k]-float(baseline[method][k])) for k in old)}
        for k in old:row.update({"nearest__"+k:old[k],"linear__"+k:new[k],"change__"+k:new[k]-old[k]})
        rows.append(row)
        atomic_write(Path(output)/(method+'_extraction.json'),json_bytes(check))
    atomic_write(Path(output)/'extraction_comparison.csv',csv_bytes(rows))
    atomic_write(Path(output)/'replay_manifest.json',json_bytes({'backend_fits':0,'saved_scalar_fields':3,
        'source_directory':str(source),'comparison_tolerance':{'atol':1e-12,'rtol':0},'historical_files_modified':0}))
    for row in rows:print({k:v for k,v in row.items() if k in {'method','strict_production_valid','no_crossing_lower','no_crossing_upper'} or any(s in k for s in ('mean_rmse','mean_mae','quality_mean_percent','lithology_match_percent'))})
    return rows


def conditioning_probe(parent,calibration_directory,output):
    """Assemble actual PyKrige augmented matrices WITHOUT fitting/predicting.
    Probe five spacing-quantile data states, both ratio endpoints, nugget
    endpoints and isotropic/two rotated anisotropic controls for OK and UK.
    Raw matrix condition numbers are scale-dependent numerical diagnostics.
    """
    from types import SimpleNamespace
    from pykrige.ok3d import OrdinaryKriging3D
    from pykrige.uk3d import UniversalKriging3D
    from pykrige.core import _adjust_for_anisotropy
    from pykrige import variogram_models
    parent=Path(parent);calibration_directory=Path(calibration_directory)
    calibration=read_json(calibration_directory/'spacing_calibration.json')
    with (calibration_directory/'spacing_rows.csv').open(newline='') as f:table=list(csv.DictReader(f))
    spacing=np.array([float(r['realized_mean_data_spacing']) for r in table])
    rows=[];units={}
    profiles=[(1.,1.,0.,0.,0.),(.5,2.,-30.,30.,90.),(2.,.5,30.,-30.,-90.)]
    for quantile,value in calibration['spacing_distribution'].items():
        row=table[int(np.argmin(abs(spacing-value)))];folder=parent/'experiments'/row['experiment_id']
        config=read_json(folder/'configuration.json')
        with (folder/'design.csv').open(newline='') as f:r=list(csv.DictReader(f))[int(row['run'])-1]
        case,_=v1.resolved_case(config,{f['name']:float(r[f['name']]) for f in config['factors']})
        _,design,obs=sample_realized(case,unit_cache=units)
        xyz=np.column_stack((obs.xy,obs.z_observed));n=len(xyz);center=(xyz.min(axis=0)+xyz.max(axis=0))/2
        for model in ('gaussian','spherical','exponential'):
            function=getattr(variogram_models,model+'_variogram_model')
            for ratio in calibration['ratio_bounds']:
                physical=ratio*float(row['realized_mean_data_spacing'])
                for nugget in (0.,.2):
                    for i,(sy,sz,ax,ay,az) in enumerate(profiles):
                        adjusted=_adjust_for_anisotropy(xyz.copy(),center,[sy,sz],[ax,ay,az])
                        instance=SimpleNamespace(X_ADJUSTED=adjusted[:,0],Y_ADJUSTED=adjusted[:,1],Z_ADJUSTED=adjusted[:,2],
                            variogram_function=function,variogram_model_parameters=[1.-nugget,physical,nugget],
                            UNBIAS=True,regional_linear_drift=True,specified_drift=False,functional_drift=False)
                        for method,matrix in [('ordinary_kriging',OrdinaryKriging3D._get_kriging_matrix(instance,n)),
                                              ('universal_kriging',UniversalKriging3D._get_kriging_matrix(instance,n,n+3))]:
                            singular=np.linalg.svd(matrix,compute_uv=False)
                            condition=float(singular[0]/singular[-1])
                            rank=int(np.sum(singular>singular[0]*len(matrix)*np.finfo(float).eps))
                            rows.append({'spacing_quantile':quantile,'source_run':int(row['run']),'method':method,'variogram':model,
                                         'range_spacing_ratio':ratio,'physical_range':physical,'nugget_fraction':nugget,'anisotropy_profile':i,
                                         'matrix_size':len(matrix),'numerical_rank':rank,'condition_number':condition,
                                         'full_rank':rank==len(matrix),'finite':bool(np.isfinite(condition))})
    atomic_write(Path(output)/'kriging_conditioning_probe.csv',csv_bytes(rows))
    report={'matrix_probes':len(rows),'backend_fits':0,'all_full_rank':all(r['full_rank'] for r in rows),
            'all_finite':all(r['finite'] for r in rows),'condition_number_distribution':distribution([r['condition_number'] for r in rows]),
            'scope':'Five sampled spacing-quantile states and three anisotropy profiles, not a full campaign conditioning certificate',
            'matrix_source':'Installed PyKrige OK3D/UK3D matrix assembly, no constructor/fitting/prediction',
            'note':'Raw augmented-matrix condition depends on coordinate/drift units; no arbitrary conditioning cutoff clips ranges or drops rows.'}
    atomic_write(Path(output)/'kriging_conditioning_probe.json',json_bytes(report));print(report,flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['calibrate','replay','conditioning']);p.add_argument("--parent",type=Path);p.add_argument('--calibration',type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.action=='calibrate':
        if not a.parent:p.error('--parent required for calibration')
        calibrate(a.parent,a.output)
    elif a.action=='conditioning':
        if not a.parent or not a.calibration:p.error('--parent and --calibration required')
        conditioning_probe(a.parent,a.calibration,a.output)
    else:replay_existing(a.output)


if __name__ == "__main__":main()
