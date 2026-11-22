"""Design-only stability gates for the approved final Morris v2 freeze.

This module assembles matrices but never constructs/fits a Kriging model,
executes a geological worker, or calls a scheduler.
"""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from thesis_AHS import morris_campaign as v1
from thesis_AHS import morris_campaign_v2 as v2
from thesis_AHS.realizations_v2 import observation_identity
from thesis_AHS.storage import PROJECT_ROOT, atomic_write, csv_bytes, json_bytes, read_json, sha256, utc_now


SEVERE_CONDITION = 1e14  # Severity indicator used in the reviewed precursor report.


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def archived_precursor(directory, expected_hash):
    """Read-only hash/identity checks, never authorize execution of old sources."""
    directory=Path(directory); path=directory/'campaign_manifest.json'
    if sha256(path.read_bytes()) != expected_hash: raise ValueError('Wrong reviewed precursor manifest.')
    manifest=read_json(path)
    if manifest['identity_sha256'] != v1.content_hash({k:v for k,v in manifest.items() if k!='identity_sha256'}):
        raise ValueError('Precursor identity differs.')
    for name,digest in manifest['files'].items():
        if sha256((directory/name).read_bytes()) != digest: raise ValueError('Precursor file changed: '+name)
    for entry in manifest['experiments']:
        folder=directory/entry['directory']; child=read_json(folder/'manifest.json')
        if (sha256((folder/'manifest.json').read_bytes()) != entry['manifest_sha256']
                or child['provenance'] != manifest['provenance']
                or child['identity_sha256'] != v1.content_hash({k:v for k,v in child.items() if k!='identity_sha256'})):
            raise ValueError('Precursor child identity/provenance differs.')
        for name,digest in child['files'].items():
            if sha256((folder/name).read_bytes()) != digest: raise ValueError('Precursor child file changed: '+name)
    return manifest


def compare_precursor(directory, precursor):
    directory,precursor=Path(directory),Path(precursor)
    manifest=read_json(directory/'campaign_manifest.json')
    if manifest['scientific_revision'] != v2.FINAL_REVISION: raise ValueError('Final scientific revision required.')
    old=archived_precursor(precursor,manifest['stability_review']['precursor_manifest_sha256'])
    before_plan=read_json(precursor/'campaign_configuration.json'); after_plan=read_json(directory/'campaign_configuration.json')
    expected=deepcopy(before_plan)
    for key in ('campaign_id','scientific_revision','stability_review'): expected[key]=after_plan[key]
    expected['method_factors']['kriging'][1]['bounds']=[.005,.20]
    if expected != after_plan: raise ValueError('An unapproved campaign setting changed.')
    if (directory/'geometry_domain_proof.json').read_bytes() != (precursor/'geometry_domain_proof.json').read_bytes():
        raise ValueError('Geometry certificate changed.')
    if (directory/'reference_catalog.json').read_bytes() != (precursor/'reference_catalog.json').read_bytes():
        raise ValueError('Reference catalog changed; excluded candidate settings must not change reference keys.')
    report=[]
    for before,after in zip(old['experiments'],manifest['experiments'],strict=True):
        if any(before[k] != after[k] for k in ('method','condition','replicate_id','runs')):
            raise ValueError('Condition matrix changed.')
        a,b=precursor/before['directory'],directory/after['directory']
        ca,cb=read_json(a/'configuration.json'),read_json(b/'configuration.json')
        pa,pb=v2.problem_for(ca['factors']),v2.problem_for(cb['factors'])
        if pa['names'] != pb['names']: raise ValueError('Factor order changed.')
        ra,rb=read_rows(a/'design.csv'),read_rows(b/'design.csv')
        ma,mb=read_rows(a/'resolved_parameters.csv'),read_rows(b/'resolved_parameters.csv')
        max_difference=0.
        for x,y,mx,my in zip(ra,rb,ma,mb,strict=True):
            xa=np.array([float(x[n]) for n in pa['names']]); xb=np.array([float(y[n]) for n in pb['names']])
            ba,bb=np.array(pa['bounds']),np.array(pb['bounds'])
            ua=(xa-ba[:,0])/(ba[:,1]-ba[:,0]); ub=(xb-bb[:,0])/(bb[:,1]-bb[:,0])
            max_difference=max(max_difference,float(np.max(abs(ua-ub))))
            # Canonical six-level coordinates, not bit identity of inverse affine arithmetic.
            np.testing.assert_array_equal(np.rint(ua*5).astype(int),np.rint(ub*5).astype(int))
            np.testing.assert_allclose(ua,ub,atol=2e-12,rtol=0)
            for name in x:
                if name!='nugget_fraction' and x[name]!=y[name]: raise ValueError('Non-nugget design field changed.')
            expected_meta=json.loads(mx['resolved']); actual_meta=json.loads(my['resolved'])
            if after['method']!='rbf':
                nugget=float(y['nugget_fraction'])
                expected_meta['design_values']['nugget_fraction']=nugget
                expected_meta['input_values']['nugget_fraction']=nugget
                expected_meta['physical_values']['nugget']=nugget
            if expected_meta!=actual_meta: raise ValueError('Non-nugget physical state/reference changed.')
        byte_equal=(a/'design.csv').read_bytes()==(b/'design.csv').read_bytes()
        if after['method']=='rbf' and not byte_equal: raise ValueError('RBF design bytes changed.')
        report.append(dict(experiment_id=after['experiment_id'],method=after['method'],rows=len(rb),factor_order_unchanged=True,
            normalized_lattice_identical=True,max_inverse_affine_difference=max_difference,
            design_byte_identical=byte_equal,only_nugget_physical_change=True,realizations_and_reference_keys_unchanged=True))
    return dict(passed=True,provenance=v2.provenance(),prepared_manifest_sha256=sha256((directory/'campaign_manifest.json').read_bytes()),
        experiments=report,reference_catalog_byte_identical=True,geometry_certificate_byte_identical=True,
        candidate_rows=sum(r['rows'] for r in report),models_fitted=0,sbatch_calls=0)


def conditioning_summary(rows):
    if not rows: raise ValueError('No conditioning probes.')
    conditions=np.array([r['condition_number'] for r in rows],dtype=float)
    finite=bool(np.isfinite(conditions).all())
    failed=sum(not r['full_rank'] for r in rows)
    severe=int(np.count_nonzero(conditions>SEVERE_CONDITION))
    by_condition=[]
    for method in ('ordinary_kriging','universal_kriging'):
        for model in ('gaussian','spherical','exponential'):
            subset=[r for r in rows if r['method']==method and r['variogram']==model]
            values=np.array([r['condition_number'] for r in subset])
            by_condition.append(dict(method=method,variogram=model,probes=len(subset),
                rank_failures=sum(not r['full_rank'] for r in subset),
                condition_min=float(values.min()),condition_median=float(np.median(values)),condition_max=float(values.max()),
                severe_count=int(np.count_nonzero(values>SEVERE_CONDITION))))
    return dict(passed=finite and not failed and not severe,probes=len(rows),rank_failures=failed,all_finite=finite,
        condition_min=float(conditions.min()),condition_median=float(np.median(conditions)),condition_max=float(conditions.max()),
        severe_condition_indicator=SEVERE_CONDITION,severe_count=severe,by_condition=by_condition,
        scope='Five final-design spacing-quantile states, two ratio endpoints, two production nugget endpoints, three anisotropy profiles, both methods and three variograms; not an exhaustive joint-domain certificate',
        models_fitted=0,sbatch_calls=0)


def conditioning(directory):
    """Repeat the 360-probe protocol using FINAL frozen observations and bounds."""
    from pykrige.core import _adjust_for_anisotropy
    from pykrige import variogram_models
    from pykrige.ok3d import OrdinaryKriging3D
    from pykrige.uk3d import UniversalKriging3D
    directory=Path(directory); manifest=read_json(directory/'campaign_manifest.json')
    if manifest['scientific_revision']!=v2.FINAL_REVISION or manifest['provenance']!=v2.provenance():
        raise ValueError('Final native campaign required for conditioning.')
    population=[]
    for entry in manifest['experiments']:
        if entry['method']=='rbf': continue
        folder=directory/entry['directory']; config=read_json(folder/'configuration.json')
        designs=read_rows(folder/'design.csv')
        for row,resolved in zip(designs,read_rows(folder/'resolved_parameters.csv'),strict=True):
            meta=json.loads(resolved['resolved'])
            population.append((entry,config,row,meta))
    spacings=np.array([r[3]['spacing']['realized_mean_data_spacing'] for r in population])
    rows=[]; units={}
    for quantile,value in zip(('minimum','p05','median','p95','maximum'),np.quantile(spacings,[0,.05,.5,.95,1])):
        entry,config,row,meta=population[int(np.argmin(abs(spacings-value)))]
        state=v2.resolve_state(config,{f['name']:float(row[f['name']]) for f in config['factors']},unit_cache=units)
        if observation_identity(state['observations'])!=meta['data_identity']['observations_sha256']:
            raise ValueError('Conditioning data differs from frozen observations.')
        obs=state['observations']; xyz=np.column_stack((obs.xy,obs.z_observed)); n=len(xyz)
        bounds={f['name']:f['bounds'] for f in config['factors']}
        for ratio in bounds['range_spacing_ratio']:
            for nugget in bounds['nugget_fraction']:
                for profile,(sy,sz,ax,ay,az) in enumerate(((1.,1.,0.,0.,0.),(.5,2.,-30.,30.,90.),(2.,.5,30.,-30.,-90.))):
                    adjusted=_adjust_for_anisotropy(xyz.copy(),(xyz.min(axis=0)+xyz.max(axis=0))/2,[sy,sz],[ax,ay,az])
                    for model in ('gaussian','spherical','exponential'):
                        instance=SimpleNamespace(X_ADJUSTED=adjusted[:,0],Y_ADJUSTED=adjusted[:,1],Z_ADJUSTED=adjusted[:,2],
                            variogram_function=getattr(variogram_models,model+'_variogram_model'),
                            variogram_model_parameters=[1.-nugget,ratio*state['metadata']['spacing']['realized_mean_data_spacing'],nugget],
                            UNBIAS=True,regional_linear_drift=True,specified_drift=False,functional_drift=False)
                        for method,matrix in (('ordinary_kriging',OrdinaryKriging3D._get_kriging_matrix(instance,n)),
                                              ('universal_kriging',UniversalKriging3D._get_kriging_matrix(instance,n,n+3))):
                            singular=np.linalg.svd(matrix,compute_uv=False)
                            rank=int(np.count_nonzero(singular>singular[0]*len(matrix)*np.finfo(float).eps))
                            rows.append(dict(spacing_quantile=quantile,source_experiment=entry['experiment_id'],source_run=int(row['run']),
                                observations_sha256=observation_identity(obs),method=method,variogram=model,
                                range_spacing_ratio=ratio,physical_range=ratio*state['metadata']['spacing']['realized_mean_data_spacing'],
                                nugget_fraction=nugget,anisotropy_profile=profile,matrix_size=len(matrix),numerical_rank=rank,
                                full_rank=rank==len(matrix),condition_number=float(singular[0]/singular[-1])))
    summary=conditioning_summary(rows)
    summary.update(provenance=v2.provenance(),prepared_manifest_sha256=sha256((directory/'campaign_manifest.json').read_bytes()))
    return summary,rows


def integrity(snapshot):
    before=read_json(snapshot);allowed={'thesis_AHS/morris_campaign_v2.py'}
    changed=[p for p,h in before.items() if p not in allowed
             and (not (PROJECT_ROOT/p).exists() or sha256((PROJECT_ROOT/p).read_bytes())!=h)]
    return dict(passed=not changed,checked_files=len(before)-len(allowed),unexpected_changes=changed,
                allowed_source_changes=sorted(allowed),provenance=v2.provenance())


def test_summary(path):
    root=ET.parse(path).getroot(); cases=list(root.iter('testcase'))
    return dict(cases=len(cases),passed=sum(not any(c.find(t) is not None for t in ('failure','error','skipped')) for c in cases),
        failures=sum(c.find('failure') is not None for c in cases),errors=sum(c.find('error') is not None for c in cases),
        skipped=sum(c.find('skipped') is not None for c in cases),classes=sorted({c.get('classname','') for c in cases}))


def validate_gates(condition,comparison,history,focused,full):
    if not condition['passed'] or condition['rank_failures'] or condition['severe_count']:
        raise ValueError('Conditioning remains unsafe; no readiness.')
    if not comparison['passed'] or not history['passed']: raise ValueError('Design/history compatibility gate failed.')
    for result in (focused,full):
        if result['passed']<=0 or result['failures'] or result['errors']: raise ValueError('Tests failed or were not run.')
    required=('test_morris_campaign_v2','test_interface_extraction_v2','test_uk_stability_v2',
              'test_morris_v2_finalization','test_morris_campaign','test_claix_campaign')
    if any(not any(c.endswith(name) for c in focused['classes']) for name in required):
        raise ValueError('Missing required focused test coverage.')


def certify(directory,gate_directory,focused_xml,full_xml,snapshot):
    """One-time update of a NEW final freeze after every required gate passes."""
    directory,gate_directory=Path(directory),Path(gate_directory)
    manifest_path=directory/'campaign_manifest.json'; manifest=read_json(manifest_path)
    if manifest['scientific_revision']!=v2.FINAL_REVISION or manifest.get('scientific_ready_for_production') is not False:
        raise ValueError('Only a new, uncertified final freeze can be certified.')
    dry=v2.dry_run(directory)
    condition=read_json(gate_directory/'conditioning.json'); comparison=read_json(gate_directory/'compatibility.json')
    history=integrity(snapshot); focused=test_summary(focused_xml); full=test_summary(full_xml)
    validate_gates(condition,comparison,history,focused,full)
    for result in (condition,comparison):
        if result['provenance']!=v2.provenance() or result['prepared_manifest_sha256']!=sha256(manifest_path.read_bytes()):
            raise ValueError('Gate evidence belongs to different sources or campaign.')
    if dry['combined_evaluations'] != dry['candidate_evaluations']+dry['unique_reference_evaluations']:
        raise ValueError('Candidate/reference workload does not reconcile.')
    proof=dict(scientific_ready_for_production=True,production_authorized=False,created_at=utc_now(),
        prepared_manifest_sha256=sha256(manifest_path.read_bytes()),provenance=v2.provenance(),
        conditioning=condition,comparison=comparison,historical_integrity=history,focused_tests=focused,thesis_tests=full,
        counts={k:dry[k] for k in ('experiments','candidate_evaluations','unique_reference_evaluations','combined_evaluations')},
        no_production_result_jsons=True,sbatch_calls=0,
        limitation='Conditioning precheck covers representative states; later execution failures must remain audited, never dropped.')
    artifacts={'scientific_readiness.json':json_bytes(proof),'readiness/focused_tests.xml':Path(focused_xml).read_bytes(),
        'readiness/thesis_tests.xml':Path(full_xml).read_bytes(),'readiness/conditioning.csv':(gate_directory/'conditioning.csv').read_bytes()}
    for name,content in artifacts.items():
        atomic_write(directory/name,content); manifest['files'][name]=sha256(content)
    manifest.update(scientific_ready_for_production=True)
    manifest['identity_sha256']=v1.content_hash({k:v for k,v in manifest.items() if k!='identity_sha256'})
    atomic_write(manifest_path,json_bytes(manifest),replace=True)
    return proof


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','certify'))
    parser.add_argument('--campaign',required=True,type=Path);parser.add_argument('--precursor',type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--snapshot',required=True,type=Path)
    parser.add_argument('--focused-tests',type=Path);parser.add_argument('--thesis-tests',type=Path)
    args=parser.parse_args()
    if args.action=='audit':
        if args.precursor is None: parser.error('--precursor required')
        dry=v2.dry_run(args.campaign)
        comparison=compare_precursor(args.campaign,args.precursor)
        condition,rows=conditioning(args.campaign)
        for name,data in (('dry_run.json',json_bytes(dry)),('compatibility.json',json_bytes(comparison)),
                          ('conditioning.json',json_bytes(condition)),('conditioning.csv',csv_bytes(rows)),
                          ('historical_integrity.json',json_bytes(integrity(args.snapshot)))):
            atomic_write(args.output/name,data)
        print({k:v for k,v in condition.items() if k not in ('provenance','by_condition')})
        print(condition['by_condition'])
        if not condition['passed']: raise SystemExit('STOP: final conditioning precheck failed.')
    else:
        if not args.focused_tests or not args.thesis_tests: parser.error('Both test XML reports required.')
        proof=certify(args.campaign,args.output,args.focused_tests,args.thesis_tests,args.snapshot)
        print({'scientific_ready_for_production':True,'production_authorized':False,**proof['counts']})


if __name__=='__main__': main()
