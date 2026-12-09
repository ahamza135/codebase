"""Task 6 standalone feasibility investigation; no production execution.

Observe native fits unchanged; preserve strict failures as null metrics and arrays.
"""
import argparse
from copy import deepcopy
from importlib import import_module
import hashlib
import json
import logging
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from thesis_AHS.interface_extraction import extract_interface, evaluate_versioned, UnbracketedInterface
from thesis_AHS.interpolation_v2 import observation_frame, resolve_definition, native_backend_configuration, run_interpolation_v2
from thesis_AHS.realizations_v2 import sample_realized, mean_spacing, observation_identity
from thesis_AHS.paired_reference import relative_responses
from thesis_AHS.storage import atomic_write, json_bytes
from validation.validate_interpolation_capabilities import example_configuration

ANGLES=['anisotropy_angle_'+a for a in 'xyz']
METRICS=['mean_rmse','mean_mae','quality_mean_percent','lithology_match_percent','rmse_lower','rmse_upper','mae_lower','mae_upper']
METHODS=[('rbf',None)]+[(m,v) for m in ['ordinary_kriging','universal_kriging'] for v in ['gaussian','spherical','exponential']]
SHARED=['n_locations','arrangement_beta','coverage','completeness','noise_z_std','wavelength','fold_steepness','fold_axis_azimuth','tilt_x','tilt_y','stack_thickness']
SOURCES=['thesis_AHS/interpolation_v2.py','thesis_AHS/interface_extraction.py','thesis_AHS/paired_reference.py','thesis_AHS/realizations_v2.py',*['core/structural_modeling_components/interpolator_functions/'+n+'.py' for n in ['interpolator_parameters','ordinary_kriging','universal_kriging','radial_basis_function']],'validation/validate_reconstruction_feasibility.py']
LOG=logging.getLogger(__name__)


def require_input(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Required archived diagnostic input is missing: {path}. "
            "Supply the original archive using --reports-root/--archive-root and "
            "the prepared --output directory; no replacement data will be generated.")
    return path


def read(p):return json.loads(require_input(p).read_text(encoding='utf-8'))
def write(p,value,*,replace=False):atomic_write(Path(p),json_bytes(value),replace=replace)
def digest(value):return hashlib.sha256(json_bytes(value)).hexdigest()
def file_hash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def crossings(profile,target):
    f=np.asarray(profile)-target
    return int(np.count_nonzero(f==0)+np.count_nonzero(((f[:-1]<0)&(f[1:]>0))|((f[:-1]>0)&(f[1:]<0))))


def profile_evidence(field,x,y,z,geometry,case_id):
    """Inspect saved XYZ arrays with exact-zero/strict sign-change semantics."""
    truth=geometry.interfaces(*np.meshgrid(x,y,indexing='ij'))
    rows=[];summary={}
    for label,target,t in zip(['lower','upper'],[1.,2.],truth):
        missing=[];multiple=0
        for i,j in np.ndindex(field.shape[:2]):
            v=field[i,j];n=crossings(v,target);multiple+=n>1
            if n==0:
                missing.append([i,j]);rows.append(dict(case_id=case_id,interface=label,i=i,j=j,x=float(x[i]),y=float(y[j]),true_z=float(t[i,j]),target=target,scalar_min=float(v.min()),scalar_max=float(v.max()),scalar_at_first_center=float(v[0]),scalar_at_last_center=float(v[-1]),first_center_z=float(z[0]),last_center_z=float(z[-1]),truth_inside_centers=bool(z[0]<=t[i,j]<=z[-1]),truth_inside_domain=bool(0<=t[i,j]<=1000),crossings=0))
        summary[label]=dict(no_crossing_count=len(missing),no_crossing_fraction=len(missing)/len(x)/len(y),no_crossing_columns=missing,multiple_crossing_count=multiple)
    return rows,summary


def conditioning(matrix):
    s=np.linalg.svd(matrix,compute_uv=False);threshold=s[0]*len(matrix)*np.finfo(float).eps
    rank=int(np.count_nonzero(s>threshold));cond=float(s[0]/s[-1]) if s[-1] else None
    try:residual=float(np.max(np.abs(matrix@np.linalg.inv(matrix)-np.eye(len(matrix)))))
    except np.linalg.LinAlgError:residual=None
    return dict(matrix_size=len(matrix),numerical_rank=rank,full_rank=rank==len(matrix),condition_number=cond,rank_threshold=float(threshold),inverse_consistency_max_abs=residual)


def pairing_outcome(candidate,reference):
    return ('candidate_valid' if candidate else 'candidate_invalid')+'_'+('reference_valid' if reference else 'reference_invalid')


def reference_identity(config,geometry,design,obs,settings):
    return dict(method=settings['method'],condition=settings['conditions'],reference_settings=settings,
        observation_sha256=observation_identity(obs),geometry=geometry.physical_values,
        sampling=config['sampling'],realization=design.resolved['realization'],
        shared_fixed={k:v for k,v in config['fixed'].items() if k in SHARED},
        grid=config['grid'],evaluation=config['evaluation'])


def settings_for(config,design,obs,variant='reference',override=None):
    f=deepcopy(config['fixed']);method=config['interpolation']['method']
    if method=='rbf':
        f.update(log10_smoothing=3.,a_z=1.)
        if variant=='boundary':f.update(log10_smoothing=4.,a_z=2.)
        if variant=='opposite':f.update(log10_smoothing=2.,a_z=.5)
    else:
        ratio=14.474980769068194
        f.update(sill=1.,nugget=.05,anisotropy_scaling_y=1.,anisotropy_scaling_z=1.,**dict.fromkeys(ANGLES,0.))
        if variant=='boundary':
            ratio=17.369976922881833;f.update(nugget=.005,anisotropy_scaling_y=.5,anisotropy_scaling_z=2.,**dict(zip(ANGLES,[-30.,30.,90.])))
        if variant=='opposite':ratio=4.342494230720458;f.update(nugget=.2,anisotropy_scaling_y=2.,anisotropy_scaling_z=.5)
        f['range']=ratio*mean_spacing(design,obs)['realized_mean_data_spacing']
    if override:f.update(override)
    return resolve_definition(config['interpolation'],f)


def materialize(config):
    c=deepcopy(config);grid=c.pop('grid',None);evaluation=c.pop('evaluation',None)
    geometry,design,obs=sample_realized(c)
    if grid:c['grid']=grid
    if evaluation:c['evaluation']=evaluation
    return c,geometry,design,obs


def panel_definitions():
    profiles=[
        ('dense_gentle',dict(n_locations=49,arrangement_beta=0.,coverage=1.,completeness=1.,noise_z_std=0.,wavelength=1200.,fold_steepness=.3,fold_axis_azimuth=0.,tilt_x=0.,tilt_y=0.,stack_thickness=250.),0),
        ('sparse_steep',dict(n_locations=12,arrangement_beta=-8.,coverage=.6,completeness=.6,noise_z_std=5.,wavelength=600.,fold_steepness=1.2,fold_axis_azimuth=150.,tilt_x=.05,tilt_y=-.05,stack_thickness=120.),1),
        ('interior',dict(n_locations=27,arrangement_beta=0.,coverage=.8,completeness=.8,noise_z_std=2.5,wavelength=900.,fold_steepness=.75,fold_axis_azimuth=75.,tilt_x=.01,tilt_y=-.02,stack_thickness=185.),2),
        ('sparse_space_filling',dict(n_locations=12,arrangement_beta=8.,coverage=1.,completeness=1.,noise_z_std=0.,wavelength=1200.,fold_steepness=.3,fold_axis_azimuth=90.,tilt_x=-.05,tilt_y=.05,stack_thickness=120.),0)]
    rows=[]
    for method,variogram in METHODS:
        for profile,fixed,rep in profiles:
            variants=['reference','boundary','opposite'] if profile=='dense_gentle' else ['boundary' if profile=='sparse_steep' else 'opposite' if profile=='sparse_space_filling' else 'reference']
            for variant in variants:
                c=example_configuration(method);c['fixed'].update(fixed);c['replication']['replicate_id']=rep
                if method=='rbf':c['interpolation']['conditions']['degree']=1
                else:c['interpolation']['conditions']['variogram_model']=variogram
                case_id='panel_'+method+'_'+(variogram or 'tps')+'_'+profile+'_'+variant
                c['experiment_id']=case_id;c['grid']={'extent':[0,1000,0,1000,0,1000],'resolution':[50,50,50]}
                c['evaluation']={'interface_tolerance':10.,'extraction_mode':'linear_crossing_v2','no_crossing_policy':'fail'}
                rows.append(dict(case_id=case_id,configuration=c,variant=variant,profile=profile,rationale='Predeclared contrasts inside reviewed bounds; coverage panel, not a random failure-rate sample.'))
    return rows


def preflight_saved_inputs(reports_root):
    """Check all retained Task4/5 inputs before any saved-evidence output."""
    reports_root = Path(reports_root)
    read(reports_root/'Task4/exploratory_failure_input_record.json')
    source = reports_root/'Task5/diagnostics'
    manifest = read(source/'validation_manifest.json')
    log = read(source/'fit_log.json')
    cases = sorted((source/'cases').glob('*.json'))
    expected = manifest['geological_candidate_cases']
    if not cases or len(cases) != expected:
        raise ValueError(f"Incomplete archived Task5 case inventory at {source/'cases'}: "
                         f"expected {expected}, found {len(cases)}; no replacement cases generated.")
    for path in cases:
        record = read(path)
        array = path.with_suffix('.npz')
        if not record['summary']['success']:
            matches = [i+1 for i, row in enumerate(log)
                       if not row['success'] and row['extraction'] == record['error']['extraction']]
            if not matches:
                raise ValueError(f"Archived Task5 failure has no matching fit-log entry: {path}")
            array = source/'cases'/(record['summary']['method']+'_failure_'+str(matches[0])+'.npz')
        require_input(array)
    return cases


def preflight_run_inputs(output, *, reports_root, archive_root):
    """Validate archived replay and conditioning inputs before constructing a fit."""
    cases = preflight_saved_inputs(reports_root)
    inventory = read(Path(output)/'saved_task5_inventory.json')
    if {r['case_id'] for r in inventory} != {p.stem for p in cases} or len(inventory) != len(cases):
        raise ValueError("Prepared Task5 inventory is incomplete or differs from the original archive.")
    for entry in inventory:
        require_input(entry['source_json'])
        array = require_input(entry['source_array'])
        if file_hash(array) != entry['source_array_sha256']:
            raise ValueError(f"Archived Task5 scalar field hash changed: {array}")
    plan = read(Path(output)/'diagnostic_plan.json')
    if not isinstance(plan.get('flagged_states'), list) or not plan['flagged_states']:
        raise ValueError('Declared conditioning flags are missing or empty; supply the original declaration.')
    for flag in plan['flagged_states']:
        source = (Path(archive_root)/'morris_calibration_submission_v1/frozen_submission_verified/experiments'
                  /flag['source_experiment_id'])
        require_input(source/'configuration.json')
        require_input(source/'design.csv')


def prepare(output, *, archive_root):
    p=output/'diagnostic_plan.json'
    if p.exists():raise FileExistsError('Predeclared plan already exists; preserve it.')
    archive_root=Path(archive_root)
    flags=read(archive_root/'expanded_morris_v2/conditioning/flagged_states.json')
    if not isinstance(flags,list) or not flags:
        raise ValueError('Archived conditioning flags are missing or empty; no replacement states generated.')
    panel=panel_definitions()
    output.mkdir(parents=True,exist_ok=True)
    for entry in panel:
        c,g,d,o=materialize(entry['configuration']);candidate=settings_for(c,d,o,entry['variant']);reference=settings_for(c,d,o)
        entry.update(candidate=candidate,reference=reference,observation_sha256=observation_identity(o),realization=d.resolved['realization'],counts=o.counts,geometry=g.physical_values,reference_key=digest(reference_identity(c,g,d,o,reference)))
    plan=dict(identity='task6_native_reconstruction_feasibility_v1',production_authorized=False,
        source_sha256={p:file_hash(p) for p in SOURCES},panel=panel,flagged_states=flags,
        historical_flags_sha256=file_hash(archive_root/'expanded_morris_v2/conditioning/flagged_states.json'),
        stability_requested_nuggets=[0.,.005,.01,.02,.20],stability_repeat_nuggets=[0.,.005],
        maximum_backend_fits=dict(panel_candidates=42,panel_unique_references=28,prior_failure_replays=6,prior_task4_reference=1,stability_candidates=25,stability_unique_references=5,stability_repeat_fits=10,total=117),
        expected_runtime='Approximately 5-30 single-core minutes; grid re-evaluation separately timed. Not an HPC allocation projection.',
        resources=dict(cpus=1,kriging_memory_policy_mib=2048,threads=1,headless=True),
        grid_diagnostic=dict(base=[13,11,21],refined_vertical_cells=101,local_profile_samples=2001,physical_z_extent=[0,1000],outside_domain_accepted=False),
        panel_grid=[50,50,50],panel_rationale='42 candidates (7 method/variogram conditions times 6 states), 28 matched references. Four data/geology states, three replicates; no production failure-rate estimate.',
        no_bound_changes=True,no_failure_policy_changes=True,sbatch_calls=0)
    write(p,plan)
    pd.DataFrame([dict(case_id=e['case_id'],method=e['candidate']['method'],variant=e['variant'],profile=e['profile'],replicate=e['configuration']['replication']['replicate_id'],**e['configuration']['fixed'],conditions=json.dumps(e['candidate']['conditions']),reference_key=e['reference_key']) for e in panel]).to_csv(output/'predeclared_panel.csv',index=False)
    LOG.info('Predeclared %s candidates, %s references; total fit ceiling 117',len(panel),len(set(e['reference_key'] for e in panel)))


def axes(resolution):return [(np.arange(n)+.5)*1000/n for n in resolution]


def saved_evidence(output, *, reports_root):
    reports_root=Path(reports_root)
    cases=preflight_saved_inputs(reports_root)
    output.mkdir(parents=True,exist_ok=True)
    records=[];rows=[];source=reports_root/'Task5/diagnostics'
    for path in cases:
        record=read(path);c,g,d,obs=materialize(record['sampling_configuration'])
        if record['summary']['success']:array=path.with_suffix('.npz')
        else:
            log=read(source/'fit_log.json');number=next(i+1 for i,r in enumerate(log) if not r['success'] and r['extraction']==record['error']['extraction'])
            array=source/'cases'/(record['summary']['method']+'_failure_'+str(number)+'.npz')
        a=np.load(array);x,y,z=axes(c['grid']['resolution'])
        np.testing.assert_array_equal(a['observation_xy'],obs.xy);np.testing.assert_array_equal(a['observation_z'],obs.z_observed)
        failures,check=profile_evidence(a['scalar_field'],x,y,z,g,path.stem);rows.extend(failures)
        records.append(dict(case_id=path.stem,source_json=str(path),source_array=str(array),source_array_sha256=file_hash(array),configuration=c,candidate=record['candidate'],reference=record['reference'],native_candidate=record['native_candidate'],realization=d.resolved['realization'],counts=obs.counts,observation_sha256=observation_identity(obs),reference_key=record['summary'].get('reference_key'),grid_centers=dict(x=[float(x[0]),float(x[-1])],y=[float(y[0]),float(y[-1])],z=[float(z[0]),float(z[-1])]),physical_domain=[0,1000,0,1000,0,1000],scalar_finite=bool(np.isfinite(a['scalar_field']).all()),extraction=check))
    write(output/'saved_task5_inventory.json',records);pd.DataFrame(rows).to_csv(output/'saved_failed_columns.csv',index=False)
    write(output/'task4_missing_scalar_evidence.json',read(Path(reports_root)/'Task4/exploratory_failure_input_record.json'))
    LOG.info('Saved arrays inspected: %s; failed columns: %s; new fits: 0',len(records),len(rows))


class Runner:
    def __init__(self,output):
        self.output=output;self.plan=read(output/'diagnostic_plan.json');self.fits=[];self.cache={};self.rows=[]
        if any(file_hash(p)!=h for p,h in self.plan['source_sha256'].items()):raise ValueError('Predeclared diagnostic sources changed.')
        for sub in ['cases','arrays','figures','profiles']:(output/sub).mkdir(exist_ok=True)

    def evaluate(self,case_id,config,geometry,design,obs,settings,role):
        """Observe the actual regular-grid fit, unchanged. No second fitting path."""
        dest=self.output/'cases'/(case_id+'.json')
        if dest.exists():raise FileExistsError('No overwriting prior diagnostic fit: '+case_id)
        if len(self.fits)>=self.plan['maximum_backend_fits']['total']:raise RuntimeError('Predeclared fit ceiling reached.')
        captured={};method=settings['method']
        module=import_module('core.structural_modeling_components.interpolator_functions.'+dict(rbf='radial_basis_function',ordinary_kriging='ordinary_kriging',universal_kriging='universal_kriging')[method])
        name=dict(rbf='_fit_rbf',ordinary_kriging='_fit_ok',universal_kriging='_fit_uk')[method];original=getattr(module,name)
        def observe(*a,**kw):
            entry=dict(case_id=case_id,role=role,method=method,started=time.time());self.fits.append(entry)
            write(self.output/'fit_ledger.json',self.fits,replace=True);start=time.perf_counter()
            try:
                answer=original(*a,**kw);captured['answer']=answer;entry['fit_success']=True;return answer
            except Exception as error:entry.update(fit_success=False,error=str(error));raise
            finally:entry['fit_seconds']=time.perf_counter()-start;write(self.output/'fit_ledger.json',self.fits,replace=True)
        model=None;metrics=None;extraction=None;error=None;solver_success=False;matrix=None
        obs_hash=observation_identity(obs);native=native_backend_configuration(settings);start=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                with patch.object(module,name,observe):
                    model=run_interpolation_v2(settings,observation_frame(obs),grid_extent=config['grid']['extent'],grid_resolution=tuple(config['grid']['resolution']))
                solver_success=True
                metrics,surfaces,extraction=evaluate_versioned(model,geometry.interfaces,config['evaluation']['interface_tolerance'],mode='linear_crossing_v2',no_crossing='fail')
            except Exception as e:
                error=dict(type=type(e).__name__,message=str(e));extraction=getattr(e,'diagnostics',None)
            if 'answer' in captured and method!='rbf':
                backend=captured['answer'][0];n=len(backend.X_ADJUSTED)
                try:
                    matrix=backend._get_kriging_matrix(n,n+3) if method=='universal_kriging' else backend._get_kriging_matrix(n)
                    matrix_check=conditioning(matrix)
                except Exception as e:matrix_check={'diagnostic_error':str(e)}
            else:matrix_check=None
        elapsed=time.perf_counter()-start
        assert obs_hash==observation_identity(obs)
        record=dict(case_id=case_id,role=role,configuration=config,settings=settings,native=native,geometry=geometry.physical_values,realization=design.resolved['realization'],sampling_metadata=design.resolved,counts=obs.counts,observation_sha256=obs_hash,spacing=mean_spacing(design,obs),solver_success=solver_success,strict_valid=metrics is not None,field_finite=bool(np.isfinite(model.scalar_field).all()) if model else None,maximum_abs_scalar=float(np.max(np.abs(model.scalar_field))) if model else None,metrics=metrics,extraction=extraction,error=error,conditioning=matrix_check,runtime_seconds=elapsed,warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught])
        if model:
            np.savez_compressed(self.output/'arrays'/(case_id+'.npz'),scalar_field=model.scalar_field,lithology=model.lithology,observation_xy=obs.xy,observation_z=obs.z_observed,**{a:getattr(model.grid,'grid'+a) for a in 'xyz'},**({'augmented_matrix':matrix} if matrix is not None else {}))
        write(dest,record)
        self.rows.append(dict(case_id=case_id,role=role,method=method,variogram=settings['conditions'].get('variogram_model'),solver_success=solver_success,strict_valid=metrics is not None,field_finite=record['field_finite'],maximum_abs_scalar=record['maximum_abs_scalar'],runtime_seconds=elapsed,n_locations=len(design.xy),n_observations=len(obs.z_observed),observation_sha256=obs_hash,**{k:metrics[k] if metrics else None for k in METRICS},no_crossing_count=extraction.get('no_crossing_count',0) if extraction else None,**(matrix_check or {}),requested_nugget=native['metadata'].get('requested_nugget_fraction'),effective_nugget=native['metadata'].get('effective_backend_nugget'),warning_count=len(caught),error=error))
        pd.DataFrame(self.rows).to_csv(self.output/'all_evaluations.csv',index=False)
        LOG.info('%s solver=%s strict=%s missing=%s seconds=%.3f',case_id,solver_success,record['strict_valid'],self.rows[-1]['no_crossing_count'],elapsed)
        return record,model,captured.get('answer')

    def reference(self,c,g,d,o,settings,case_id,role='reference'):
        identity=reference_identity(c,g,d,o,settings);key=digest(identity)
        if key not in self.cache:
            record,model,_=self.evaluate(case_id,c,g,d,o,settings,role);self.cache[key]=record
            write(self.output/'reference_catalog.json',{k:dict(case_id=v['case_id'],strict_valid=v['strict_valid'],observation_sha256=v['observation_sha256']) for k,v in self.cache.items()},replace=True)
        else:record=self.cache[key]
        return key,record

    def pair(self,candidate,reference,key):
        outcome=pairing_outcome(candidate['strict_valid'],reference['strict_valid'])
        assert candidate['observation_sha256']==reference['observation_sha256']
        a=np.load(self.output/'arrays'/(candidate['case_id']+'.npz'));b=np.load(self.output/'arrays'/(reference['case_id']+'.npz'))
        identical=all(a[k].tobytes()==b[k].tobytes() for k in ['observation_xy','observation_z','x','y','z'])
        assert identical
        result=dict(candidate_id=candidate['case_id'],reference_id=reference['case_id'],reference_key=key,outcome=outcome,observations_and_grid_byte_identical=identical,candidate_metrics=candidate['metrics'],reference_metrics=reference['metrics'],relative=relative_responses(candidate['metrics'],reference['metrics']) if candidate['strict_valid'] and reference['strict_valid'] else None)
        write(self.output/'cases'/(candidate['case_id']+'_pair.json'),result);return result


def query_same_fit(answer,method,xyz):
    if method=='rbf':
        from core.structural_modeling_components.interpolator_functions.radial_basis_function import RBFFittedField
        return RBFFittedField(*answer).evaluate(xyz)
    backend=answer[0];values=[]
    for chunk in np.array_split(xyz,max(1,int(np.ceil(len(xyz)/4000)))):
        values.append(np.asarray(backend.execute('points',*chunk.T,backend='vectorized')[0]))
    return np.concatenate(values)


def grid_diagnostic(runner,record,model,answer,geometry,archived=None):
    from core.structural_modeling_components.interpolator_functions.fitted_field import snap_to_isovalues
    method=record['settings']['method'];x=model.grid.gridx;y=model.grid.gridy;z=model.grid.gridz
    start=time.perf_counter();raw=query_same_fit(answer,method,np.stack(np.meshgrid(x,y,z,indexing='ij'),axis=-1).reshape(-1,3)).reshape(len(x),len(y),len(z))
    snapped=snap_to_isovalues(raw,[1.,2.]);base_difference=float(np.max(np.abs(snapped-model.scalar_field)))
    if not np.allclose(snapped,model.scalar_field,atol=1e-8,rtol=1e-8):raise ValueError('Same-fit native grid mismatch; stop diagnosis.')
    failed,check=profile_evidence(model.scalar_field,x,y,z,geometry,record['case_id'])
    refined_z=(np.arange(101)+.5)*1000/101
    fine_raw=query_same_fit(answer,method,np.stack(np.meshgrid(x,y,refined_z,indexing='ij'),axis=-1).reshape(-1,3)).reshape(len(x),len(y),len(refined_z));fine=snap_to_isovalues(fine_raw,[1.,2.])
    _,fine_check=profile_evidence(fine,x,y,refined_z,geometry,record['case_id'])
    same_z=np.linspace(z[0],z[-1],101)
    same=query_same_fit(answer,method,np.stack(np.meshgrid(x,y,same_z,indexing='ij'),axis=-1).reshape(-1,3)).reshape(len(x),len(y),101)
    same=snap_to_isovalues(same,[1.,2.]);_,same_check=profile_evidence(same,x,y,same_z,geometry,record['case_id'])
    boundary=query_same_fit(answer,method,np.stack(np.meshgrid(x,y,[0.,1000.],indexing='ij'),axis=-1).reshape(-1,3)).reshape(len(x),len(y),2)
    profiles=[];data={};positions=sorted(set((r['i'],r['j']) for r in failed)) or [(len(x)//2,len(y)//2)];local_z=np.linspace(0,1000,2001)
    for number,(i,j) in enumerate(positions):
        v=query_same_fit(answer,method,np.column_stack((np.full(len(local_z),x[i]),np.full(len(local_z),y[j]),local_z)))
        s=snap_to_isovalues(v,[1.,2.]);truth=geometry.interfaces(np.array(x[i]),np.array(y[j]))
        profiles.append(dict(i=i,j=j,x=float(x[i]),y=float(y[j]),truth=[float(t) for t in truth],scalar_at_physical_boundary=list(map(float,boundary[i,j])),raw_crossings={label:crossings(v,target) for label,target in [('lower',1.),('upper',2.)]},snapped_crossings={label:crossings(s,target) for label,target in [('lower',1.),('upper',2.)]},raw_min=float(v.min()),raw_max=float(v.max())))
        data['profile_'+str(number)]=v
        if number<2:
            fig=Figure(figsize=(6,5));ax=fig.subplots();ax.plot(v,local_z,label='same fit; 2001 Z points');ax.plot(model.scalar_field[i,j],z,'o',label='original cell centres',ms=3)
            for target,t in zip([1.,2.],truth):ax.axvline(target,color='grey',ls='--');ax.axhline(float(t),color='black',ls=':')
            ax.set(xlabel='Scalar value',ylabel='Physical Z',ylim=(0,1000),title=record['case_id']+' XY='+str((round(x[i],1),round(y[j],1))));ax.legend(fontsize=7);fig.tight_layout();fig.savefig(runner.output/'figures'/(record['case_id']+'_profile_'+str(number)+'.png'),dpi=160)
    _,raw_check=profile_evidence(raw,x,y,z,geometry,record['case_id'])
    diag=dict(case_id=record['case_id'],archived_replay_max_abs_difference=float(np.max(np.abs(model.scalar_field-archived))) if archived is not None else None,same_fit_base_max_abs_difference=base_difference,field_refits_for_reevaluation=0,base=check,same_vertical_extent_refined=same_check,refined_cell_centres=fine_check,raw_vs_snapped_base_max_abs=float(np.max(np.abs(snapped-raw))),raw_base=raw_check,changed_by_snapping=int(np.count_nonzero(snapped!=raw)),profiles=profiles,reevaluation_seconds=time.perf_counter()-start,physical_boundaries=[0,1000],original_centres=[float(z[0]),float(z[-1])],refined_centres=[float(refined_z[0]),float(refined_z[-1])],outside_domain_evaluations=0)
    write(runner.output/'profiles'/(record['case_id']+'.json'),diag)
    np.savez_compressed(runner.output/'profiles'/(record['case_id']+'.npz'),base_raw=raw,refined_field=fine,refined_z=refined_z,local_z=local_z,boundary_field=boundary,**data)
    for r in failed:r.update(scalar_at_domain_z0=float(boundary[r['i'],r['j'],0]),scalar_at_domain_z1000=float(boundary[r['i'],r['j'],1]))
    pd.DataFrame(failed).to_csv(runner.output/'profiles'/(record['case_id']+'_failed_columns.csv'),index=False)
    figures(runner.output,record,model,geometry)
    return diag


def figures(output,record,model,geometry):
    x,y,z=model.grid.gridx,model.grid.gridy,model.grid.gridz;X,Y=np.meshgrid(x,y,indexing='ij');true=geometry.interfaces(X,Y)
    surfaces=[];missing=[]
    for target in [1.,2.]:
        try:surface,diag=extract_interface(model.scalar_field,target,model.grid)
        except UnbracketedInterface as e:
            diag=e.diagnostics;surface=np.full(X.shape,np.nan)
            # Diagnostic illustration only: absent columns stay NaN, no fallback.
            for index in np.ndindex(X.shape):
                try:surface[index]=extract_interface(model.scalar_field[index][None,None,:],target,SimpleNamespace(gridz=z))[0][0,0]
                except UnbracketedInterface:pass
        surfaces.append(surface);missing.append(diag['no_crossing_columns'])
    fig=Figure(figsize=(10,4));axs=fig.subplots(1,2)
    for ax,label,t,p,absent in zip(axs,['lower','upper'],true,surfaces,missing):
        im=ax.pcolormesh(X,Y,p,shading='nearest',vmin=0,vmax=1000,cmap='viridis');ax.contour(X,Y,t,colors='white',linewidths=.5)
        if absent:ij=np.array(absent);ax.scatter(x[ij[:,0]],y[ij[:,1]],marker='x',color='red',s=18)
        ax.set(xlim=(0,1000),ylim=(0,1000),xlabel='X',ylabel='Y',title=label+'; blanks/red = missing');ax.set_aspect('equal')
    fig.colorbar(im,ax=list(axs),label='Reconstructed Z',shrink=.8);fig.suptitle(record['case_id'],fontsize=9);fig.savefig(output/'figures'/(record['case_id']+'_map.png'),dpi=160)
    fig=Figure(figsize=(7,4.5));ax=fig.subplots();j=len(y)//2
    for label,t,p,color in zip(['lower','upper'],true,surfaces,['tab:blue','tab:orange']):ax.plot(x,t[:,j],'--',color=color,label='true '+label);ax.plot(x,p[:,j],color=color,label='predicted '+label)
    ax.set(xlim=(0,1000),ylim=(0,1000),xlabel='X',ylabel='Z',title=record['case_id']+'; middle Y');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(output/'figures'/(record['case_id']+'_2d.png'),dpi=160)
    fig=Figure(figsize=(7,6));ax=fig.add_subplot(projection='3d')
    for t,p,color in zip(true,surfaces,['tab:blue','tab:orange']):ax.plot_surface(X,Y,p,color=color,alpha=.6);ax.plot_wireframe(X,Y,t,color='black',linewidth=.35)
    ax.set(xlim=(0,1000),ylim=(0,1000),zlim=(0,1000),xlabel='X',ylabel='Y',zlabel='Z',title=record['case_id']);ax.set_box_aspect((1,1,1));fig.tight_layout();fig.savefig(output/'figures'/(record['case_id']+'_3d.png'),dpi=160)


def replay_prior(runner, *, reports_root):
    prior=read(runner.output/'saved_task5_inventory.json');records=[]
    for entry in prior:
        if not sum(e['no_crossing_count'] for e in entry['extraction'].values()):continue
        original=read(entry['source_json']);c,g,d,o=materialize(original['sampling_configuration'])
        record,model,answer=runner.evaluate('replay_'+entry['case_id'],c,g,d,o,original['candidate'],'prior_failure_replay')
        records.append(grid_diagnostic(runner,record,model,answer,g,np.load(entry['source_array'])['scalar_field']))
    old=read(Path(reports_root)/'Task4/exploratory_failure_input_record.json');c=old['configuration'];c['grid']={'extent':[0,1000,0,1000,0,1000],'resolution':old['grid_resolution']};c['evaluation']={'interface_tolerance':20.,'extraction_mode':'linear_crossing_v2','no_crossing_policy':'fail'}
    c,g,d,o=materialize(c);assert observation_identity(o)==old['observations_sha256']
    candidate=resolve_definition(c['interpolation'],c['fixed'])
    record,model,answer=runner.evaluate('replay_task4_sparse_rbf',c,g,d,o,candidate,'prior_failure_replay')
    records.append(grid_diagnostic(runner,record,model,answer,g))
    key,reference=runner.reference(c,g,d,o,settings_for(c,d,o),'reference_task4_sparse_rbf')
    write(runner.output/'task4_pair.json',runner.pair(record,reference,key));write(runner.output/'grid_diagnostic_summary.json',records)


def run_panel(runner):
    pairs=[]
    for entry in runner.plan['panel']:
        c,g,d,o=materialize(entry['configuration']);assert observation_identity(o)==entry['observation_sha256']
        key,reference=runner.reference(c,g,d,o,entry['reference'],entry['case_id']+'_reference')
        candidate,model,_=runner.evaluate(entry['case_id'],c,g,d,o,entry['candidate'],'panel_candidate')
        pairs.append(runner.pair(candidate,reference,key))
        if entry['profile'] in ['dense_gentle','sparse_steep'] and entry['variant'] in ['reference','boundary']:figures(runner.output,candidate,model,g)
    write(runner.output/'panel_pairs.json',pairs)
    pd.DataFrame([dict(candidate_id=p['candidate_id'],reference_id=p['reference_id'],outcome=p['outcome'],reference_key=p['reference_key'],**{k:p['candidate_metrics'][k] if p['candidate_metrics'] else None for k in METRICS},**({k:v for k,v in p['relative'].items() if k!='relative_response_diagnostics'} if p['relative'] else {})) for p in pairs]).to_csv(runner.output/'panel_pairs.csv',index=False)


def stability(runner, *, archive_root):
    pairs=[];rows=[];repeats=[]
    for index,flag in enumerate(runner.plan['flagged_states']):
        from thesis_AHS import morris_campaign as v1
        source=Path(archive_root)/'morris_calibration_submission_v1/frozen_submission_verified/experiments'/flag['source_experiment_id']
        config=read(source/'configuration.json');table=pd.read_csv(source/'design.csv',float_precision='round_trip');row=table.iloc[int(flag['source_run'])-1]
        case,_=v1.resolved_case(config,{f['name']:float(row[f['name']]) for f in config['factors']})
        assert {k:case['fixed'][k] for k in v1.COMMON}==flag['shared_data_factors']
        case['interpolation']=example_configuration('universal_kriging')['interpolation']
        case['grid']={'extent':[0,1000,0,1000,0,1000],'resolution':[50,50,50]};case['evaluation']={'interface_tolerance':10.,'extraction_mode':'linear_crossing_v2','no_crossing_policy':'fail'}
        c,g,d,o=materialize(case);assert d.resolved['realization']==flag['realization']
        key,ref=runner.reference(c,g,d,o,settings_for(c,d,o),'stability_'+str(index)+'_reference','stability_reference')
        for nugget in runner.plan['stability_requested_nuggets']:
            setting={k:v for k,v in flag['interpolation'].items() if k in ['range','sill','anisotropy_scaling_y','anisotropy_scaling_z',*ANGLES]};setting['nugget']=nugget
            candidate=resolve_definition(c['interpolation'],{**c['fixed'],**setting})
            case_id='stability_flag'+str(index)+'_nugget'+str(nugget).replace('.','_')
            record,model,_=runner.evaluate(case_id,c,g,d,o,candidate,'stability_candidate');pair=runner.pair(record,ref,key);pairs.append(pair)
            rows.append(dict(flag_index=index,source_run=flag['source_run'],anisotropy_profile=flag['anisotropy_profile'],requested_nugget=nugget,effective_nugget=record['native']['metadata']['effective_backend_nugget'],physical_range=setting['range'],solver_success=record['solver_success'],strict_valid=record['strict_valid'],field_finite=record['field_finite'],missing_count=record['extraction'].get('no_crossing_count',0),**record['conditioning'],**{k:record['metrics'][k] if record['metrics'] else None for k in METRICS},runtime_seconds=record['runtime_seconds'],paired_outcome=pair['outcome']))
            if nugget in runner.plan['stability_repeat_nuggets']:
                repeat,repeated,_=runner.evaluate(case_id+'_repeat',c,g,d,o,candidate,'stability_repeat')
                difference=float(np.max(np.abs(model.scalar_field-repeated.scalar_field)));metric_diffs={k:abs(record['metrics'][k]-repeat['metrics'][k]) for k in record['metrics']} if record['metrics'] and repeat['metrics'] else None
                agreement=bool(np.allclose(model.scalar_field,repeated.scalar_field,atol=1e-8,rtol=1e-8))
                repeats.append(dict(flag_index=index,nugget=nugget,scalar_max_abs_difference=difference,metrics_differences=metric_diffs,validity_reproduced=record['strict_valid']==repeat['strict_valid'],repeat_pass=agreement,atol=1e-8,rtol=1e-8))
            pd.DataFrame(rows).to_csv(runner.output/'conditioning_summary.csv',index=False);write(runner.output/'conditioning_repeats.json',repeats,replace=True)
    write(runner.output/'conditioning_pairs.json',pairs)


def execute(output, *, reports_root, archive_root):
    preflight_run_inputs(output,reports_root=reports_root,archive_root=archive_root)
    runner=Runner(output);started=time.perf_counter();replay_prior(runner,reports_root=reports_root);run_panel(runner);stability(runner,archive_root=archive_root)
    rows=runner.rows;write(output/'execution_summary.json',dict(actual_backend_fits=len(runner.fits),fit_ceiling=117,fit_counts_by_role={r:sum(f['role']==r for f in runner.fits) for r in sorted(set(f['role'] for f in runner.fits))},fit_only_seconds=sum(f['fit_seconds'] for f in runner.fits),evaluations_worker_seconds=sum(r['runtime_seconds'] for r in rows),wall_seconds=time.perf_counter()-started,unique_new_references=len(runner.cache),solver_failures=sum(not r['solver_success'] for r in rows),strict_failures=sum(not r['strict_valid'] for r in rows),production_models_fitted=0,sbatch_calls=0))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','saved','run'])
    parser.add_argument('--output',type=Path,required=True,help='Fresh diagnostic directory, or its existing declared inputs for run.')
    parser.add_argument('--reports-root',type=Path,help='Original report root containing Task4/ and Task5/; required for saved/run.')
    parser.add_argument('--archive-root',type=Path,help='Original design_validation archive root; required for prepare/run.')
    args=parser.parse_args(argv)
    if args.stage in {'saved','run'} and args.reports_root is None:
        parser.error('--reports-root is required for saved/run; archived inputs are never synthesized.')
    if args.stage in {'prepare','run'} and args.archive_root is None:
        parser.error('--archive-root is required for prepare/run; archived inputs are never synthesized.')
    try:
        if args.stage=='prepare':prepare(args.output,archive_root=args.archive_root)
        elif args.stage=='saved':saved_evidence(args.output,reports_root=args.reports_root)
        else:execute(args.output,reports_root=args.reports_root,archive_root=args.archive_root)
    except FileNotFoundError as error:
        parser.exit(2,str(error)+'\n')


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    main()
