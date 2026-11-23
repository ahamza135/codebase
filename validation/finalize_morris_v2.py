"""Design-only stability gates for the approved final Morris v2 freeze.

This module assembles matrices but never constructs/fits a Kriging model,
executes a geological worker, or calls a scheduler.
"""

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from thesis_AHS import morris_campaign as v1
from thesis_AHS import morris_campaign_v2 as v2
from thesis_AHS.realizations_v2 import observation_identity
from thesis_AHS.storage import PROJECT_ROOT, atomic_write, csv_bytes, json_bytes, read_json, sha256, utc_now


SEVERE_CONDITION = 1e14  # Severity indicator used in the reviewed precursor report.
CROSS_PLATFORM_ATOL = 2e-12  # Derived floats only; always rtol=0.
_REFERENCE_RANGE_PATHS = frozenset({
    ('reference_interpolation','input_values','range'),
    ('reference_interpolation','physical_values','range'),
})
_METADATA_DERIVED_PATHS = _REFERENCE_RANGE_PATHS | frozenset({
    ('spacing','realized_mean_data_spacing'),
    ('spacing','min_observation_spacing'),
    ('spacing','mean_unique_xy_spacing'),
    ('physical_values','range'),
    ('physical_values','realized_mean_data_spacing'),
    ('resolved_geometry','domain_validation','lower_min'),
    ('resolved_geometry','domain_validation','lower_max'),
    ('resolved_geometry','domain_validation','upper_min'),
    ('resolved_geometry','domain_validation','upper_max'),
    ('resolved_geometry','domain_validation','minimum_separation'),
    ('resolved_geometry','domain_validation','maximum_total_slope'),
    ('resolved_geometry','domain_validation','minimum_upward_normal_z'),
})


def _float_evidence():
    return dict(derived_float_difference_count=0,maximum_absolute_differences_by_path={})


def _compare_values(old,new,*,path=(),derived_paths=frozenset(),evidence=None):
    """Exact JSON structure/types, with a small, explicit derived-float allowlist."""
    label='.'.join(map(str,path)) or '<root>'
    if type(old) is not type(new): raise ValueError('Scientific metadata type changed: '+label)
    if isinstance(old,dict):
        if old.keys()!=new.keys(): raise ValueError('Scientific metadata fields changed: '+label)
        for key in old:
            _compare_values(old[key],new[key],path=path+(key,),derived_paths=derived_paths,
                            evidence=evidence)
    elif isinstance(old,list):
        if len(old)!=len(new): raise ValueError('Scientific metadata length changed: '+label)
        for i,(a,b) in enumerate(zip(old,new)):
            _compare_values(a,b,path=path+(i,),derived_paths=derived_paths,
                            evidence=evidence)
    elif type(old) is float:
        if not math.isfinite(old) or not math.isfinite(new): raise ValueError('Nonfinite metadata: '+label)
        allowed=path in derived_paths
        difference=abs(old-new)
        if allowed:
            if difference>CROSS_PLATFORM_ATOL: raise ValueError('Derived float exceeds cross-platform tolerance: '+label)
            if evidence is not None:
                evidence['derived_float_difference_count']+=int(difference!=0)
                maxima=evidence['maximum_absolute_differences_by_path']
                maxima[label]=max(maxima.get(label,0.),difference)
        elif old!=new: raise ValueError('Exact scientific metadata changed: '+label)
    elif old!=new:
        # In particular: booleans, integers, strings, seeds and categorical values.
        raise ValueError('Exact scientific metadata changed: '+label)


def _reference_structure(identity):
    """Only the serialized observation digest and derived Kriging ranges vary."""
    structure=deepcopy(identity)
    digest=structure['data'].pop('observations_sha256')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid observation SHA in reference identity.')
    if structure['data']['method'] in ('ordinary_kriging','universal_kriging'):
        for container in ('input_values','physical_values'):
            value=structure['reference_interpolation'][container].pop('range')
            if type(value) is not float or not math.isfinite(value) or value<=0:
                raise ValueError('Positive finite derived reference range required.')
    return structure


def compare_reference_catalogs(old,new):
    """Keep multiplicities, validate native keys, then compare semantic identities.

    This proves equality of the complete deterministic data specification; SHA
    digests themselves do not quantify observation roundoff. No cache keys are
    rewritten and nothing permits cross-source reference-cache reuse.
    """
    if len(old)!=len(new): raise ValueError('Reference catalog cardinality changed.')
    groups=[]; structures=[]
    for catalog in (old,new):
        grouped=defaultdict(list); by_key={}
        for key,identity in catalog.items():
            if key!=v1.content_hash(identity): raise ValueError('Reference key does not hash its own complete identity.')
            structure=_reference_structure(identity)
            signature=json.dumps(structure,sort_keys=True,allow_nan=False,separators=(',',':'))
            grouped[signature].append((key,identity)); by_key[key]=signature
        groups.append(grouped); structures.append(by_key)
    if {k:len(v) for k,v in groups[0].items()}!={k:len(v) for k,v in groups[1].items()}:
        raise ValueError('Reference structural identities or multiplicities changed.')
    evidence=_float_evidence()
    for signature,old_entries in groups[0].items():
        # Sorted matching preserves multiplicity, including repeated structural
        # identities; no approximate-number buckets or deduplication are used.
        def order(entry):
            key,identity=entry
            return identity['reference_interpolation']['input_values'].get('range',0.),key
        for (_,a),(_,b) in zip(sorted(old_entries,key=order),sorted(groups[1][signature],key=order),strict=True):
            compatible=deepcopy(b)
            compatible['data']['observations_sha256']=a['data']['observations_sha256']
            _compare_values(a,compatible,derived_paths=_REFERENCE_RANGE_PATHS,evidence=evidence)
    return structures,dict(reference_catalog_semantically_equivalent=True,reference_catalog_entries=len(old),
        structural_identity_multiplicity_exact=True,structural_identity_groups=len(groups[0]),
        reference_catalog_derived_float_evidence=evidence)


def _compare_resolved_metadata(old,new,old_catalog,new_catalog,structures,evidence):
    """Authorize hash differences only through the corresponding catalog entries."""
    old_key,new_key=old['reference_key'],new['reference_key']
    for metadata,catalog in ((old,old_catalog),(new,new_catalog)):
        key=metadata['reference_key']
        if key not in catalog: raise ValueError('Resolved reference key is absent from its native catalog.')
        identity=catalog[key]
        _compare_values(metadata['data_identity'],identity['data'])
        _compare_values(metadata['reference_interpolation'],identity['reference_interpolation'])
    if structures[0][old_key]!=structures[1][new_key]:
        raise ValueError('Resolved rows refer to different deterministic data/reference identities.')
    compatible=deepcopy(new)
    observation_difference=old['data_identity']['observations_sha256']!=new['data_identity']['observations_sha256']
    compatible['data_identity']['observations_sha256']=old['data_identity']['observations_sha256']
    compatible['reference_key']=old_key
    _compare_values(old,compatible,derived_paths=_METADATA_DERIVED_PATHS,evidence=evidence)
    return int(observation_difference),int(old_key!=new_key)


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
    _compare_values(expected,after_plan)
    if (directory/'geometry_domain_proof.json').read_bytes() != (precursor/'geometry_domain_proof.json').read_bytes():
        raise ValueError('Geometry certificate changed.')
    old_catalog=read_json(precursor/'reference_catalog.json'); new_catalog=read_json(directory/'reference_catalog.json')
    structures,catalog_evidence=compare_reference_catalogs(old_catalog,new_catalog)
    report=[]; evidence=_float_evidence(); observation_differences=0; reference_differences=0
    for before,after in zip(old['experiments'],manifest['experiments'],strict=True):
        _compare_values({k:before[k] for k in ('method','condition','replicate_id','runs')},
                        {k:after[k] for k in ('method','condition','replicate_id','runs')})
        a,b=precursor/before['directory'],directory/after['directory']
        ca,cb=read_json(a/'configuration.json'),read_json(b/'configuration.json')
        expected_config=deepcopy(ca)
        for key in ('experiment_id','scientific_revision','stability_review'): expected_config[key]=cb[key]
        if after['method']!='rbf':
            next(f for f in expected_config['factors'] if f['name']=='nugget_fraction')['bounds']=[.005,.20]
        _compare_values(expected_config,cb)
        pa,pb=v2.problem_for(ca['factors']),v2.problem_for(cb['factors'])
        if pa['names'] != pb['names']: raise ValueError('Factor order changed.')
        ra,rb=read_rows(a/'design.csv'),read_rows(b/'design.csv')
        ma,mb=read_rows(a/'resolved_parameters.csv'),read_rows(b/'resolved_parameters.csv')
        max_difference=0.; experiment_observations=0; experiment_references=0
        for x,y,mx,my in zip(ra,rb,ma,mb,strict=True):
            xa=np.array([float(x[n]) for n in pa['names']]); xb=np.array([float(y[n]) for n in pb['names']])
            ba,bb=np.array(pa['bounds']),np.array(pb['bounds'])
            ua=(xa-ba[:,0])/(ba[:,1]-ba[:,0]); ub=(xb-bb[:,0])/(bb[:,1]-bb[:,0])
            max_difference=max(max_difference,float(np.max(abs(ua-ub))))
            # Canonical six-level coordinates, not bit identity of inverse affine arithmetic.
            np.testing.assert_array_equal(np.rint(ua*5).astype(int),np.rint(ub*5).astype(int))
            np.testing.assert_allclose(ua,ub,atol=CROSS_PLATFORM_ATOL,rtol=0)
            for name in x:
                if name!='nugget_fraction' and x[name]!=y[name]: raise ValueError('Non-nugget design field changed.')
            expected_meta=json.loads(mx['resolved']); actual_meta=json.loads(my['resolved'])
            if after['method']!='rbf':
                nugget=float(y['nugget_fraction'])
                expected_meta['design_values']['nugget_fraction']=nugget
                expected_meta['input_values']['nugget_fraction']=nugget
                expected_meta['physical_values']['nugget']=nugget
            obs_diff,key_diff=_compare_resolved_metadata(expected_meta,actual_meta,old_catalog,new_catalog,structures,evidence)
            experiment_observations+=obs_diff; experiment_references+=key_diff
        byte_equal=(a/'design.csv').read_bytes()==(b/'design.csv').read_bytes()
        if after['method']=='rbf' and not byte_equal: raise ValueError('RBF design bytes changed.')
        report.append(dict(experiment_id=after['experiment_id'],method=after['method'],rows=len(rb),factor_order_unchanged=True,
            normalized_lattice_identical=True,max_inverse_affine_difference=max_difference,
            design_byte_identical=byte_equal,only_approved_nugget_and_roundoff_changes=True,realization_controls_exact=True,
            reference_identities_semantically_equivalent=True,reference_keys_unchanged=experiment_references==0,
            observation_hash_difference_count=experiment_observations,reference_key_difference_count=experiment_references))
        observation_differences+=experiment_observations; reference_differences+=experiment_references
    return dict(passed=True,provenance=v2.provenance(),prepared_manifest_sha256=sha256((directory/'campaign_manifest.json').read_bytes()),
        experiments=report,**catalog_evidence,
        reference_catalog_bytes_identical=(directory/'reference_catalog.json').read_bytes()==(precursor/'reference_catalog.json').read_bytes(),
        cross_platform_tolerance=dict(atol=CROSS_PLATFORM_ATOL,rtol=0),
        observation_hash_difference_count=observation_differences,reference_key_difference_count=reference_differences,
        **evidence,structural_fields_exact=True,cross_platform_roundoff_only=True,
        comparison_scope='After the explicitly approved nugget-only transformation',geometry_certificate_byte_identical=True,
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
