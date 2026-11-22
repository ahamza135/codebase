"""Bounded, resumable diagnostic fits for the five frozen UK Gaussian flags.

No campaign is prepared or changed. The observation-only matrix hook delegates
to PyKrige unchanged; it does not change the solver or its inputs.
"""

import argparse
from copy import deepcopy
import csv
import io
import os
from pathlib import Path
import time
import traceback
import warnings
from unittest.mock import patch

import numpy as np

from thesis_AHS import morris_campaign as v1
from thesis_AHS import morris_campaign_v2 as v2
from thesis_AHS.interface_extraction import evaluate_versioned
from thesis_AHS.interpolation_v2 import observation_frame, resolve_definition, run_interpolation_v2
from thesis_AHS.realizations_v2 import sample_realized, observation_identity, mean_spacing, realization
from thesis_AHS.storage import PROJECT_ROOT, atomic_write, csv_bytes, json_bytes, read_json, sha256, utc_now


BASE = PROJECT_ROOT/'results/design_validation/expanded_morris_v2'
PARENT = PROJECT_ROOT/'results/design_validation/morris_calibration_submission_v1/frozen_submission_verified'
FROZEN = BASE/'frozen_v2_final'
OUTPUT = BASE/'targeted_stability_pilot'
ATOL = RTOL = 1e-8
VARIANTS = ('original', 'nugget_005', 'nugget_010', 'nugget_020', 'range_lower', 'combined_005')


def lower_lattice(values, upper):
    """Select a SAVED physical lattice value, tolerating float aliases only."""
    groups = []
    for value in sorted(set(map(float, values))):
        if not groups or not np.isclose(value, groups[-1], atol=2e-12, rtol=0):
            groups.append(value)
    if len(groups) != 6 or not np.isclose(groups[-1], upper, atol=2e-12, rtol=0):
        raise ValueError('Expected all six saved levels with the flagged upper endpoint.')
    return groups, groups[-2]


def variant_settings(flag, lower):
    original = flag['interpolation']
    spacing = original['range']/original['range_spacing_ratio']
    definitions = ((0., False), (.005, False), (.01, False), (.02, False), (0., True), (.005, True))
    result = {}
    for name, (nugget, reduced) in zip(VARIANTS, definitions):
        setting = deepcopy(original)
        setting.update(nugget_fraction=nugget, nugget=nugget*setting['sill'])
        if reduced:
            setting.update(range_spacing_ratio=lower, range=lower*spacing)
        result[name] = setting
    return result


def matrix_diagnostics(matrix):
    if not np.isfinite(matrix).all():
        return dict(matrix_size=len(matrix), numerical_rank=None, condition_number=None, full_rank=False, matrix_finite=False)
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = singular[0]*len(matrix)*np.finfo(float).eps
    rank = int(np.count_nonzero(singular > threshold))
    condition = float(singular[0]/singular[-1]) if singular[-1] else None
    return dict(matrix_size=len(matrix), numerical_rank=rank, condition_number=condition,
                full_rank=rank == len(matrix), matrix_finite=True, rank_threshold=float(threshold))


def probe_matrix(obs, setting):
    """Same installed matrix builder as the original no-fit conditioning probe."""
    from types import SimpleNamespace
    from pykrige.core import _adjust_for_anisotropy
    from pykrige.uk3d import UniversalKriging3D
    from pykrige.variogram_models import gaussian_variogram_model
    xyz = np.column_stack((obs.xy, obs.z_observed))
    adjusted = _adjust_for_anisotropy(xyz.copy(), (xyz.min(axis=0)+xyz.max(axis=0))/2,
        [setting['anisotropy_scaling_y'], setting['anisotropy_scaling_z']],
        [setting['anisotropy_angle_'+a] for a in 'xyz'])
    instance = SimpleNamespace(X_ADJUSTED=adjusted[:,0], Y_ADJUSTED=adjusted[:,1], Z_ADJUSTED=adjusted[:,2],
        variogram_function=gaussian_variogram_model,
        variogram_model_parameters=[setting['sill']-setting['nugget'], setting['range'], setting['nugget']],
        UNBIAS=True, regional_linear_drift=True, specified_drift=False, functional_drift=False)
    return UniversalKriging3D._get_kriging_matrix(instance, len(xyz), len(xyz)+3)


def load_state(flag):
    folder = PARENT/'experiments'/flag['source_experiment_id']
    config = read_json(folder/'configuration.json')
    with (folder/'design.csv').open(newline='') as stream:
        row = list(csv.DictReader(stream))[int(flag['source_run'])-1]
    case, _ = v1.resolved_case(config, {f['name']:float(row[f['name']]) for f in config['factors']})
    if {k:case['fixed'][k] for k in v1.COMMON} != flag['shared_data_factors']:
        raise ValueError('Flag and archived shared factors differ.')
    if case['replication'] != flag['replication'] or realization(case['replication']) != flag['realization']:
        raise ValueError('Flagged realization differs.')
    geometry, design, observations = sample_realized(case)
    with (BASE/'calibration/spacing_rows.csv').open(newline='') as stream:
        source = next(r for r in csv.DictReader(stream) if r['experiment_id'] == flag['source_experiment_id']
                      and int(r['run']) == int(flag['source_run']))
    if observation_identity(observations) != source['observations_sha256']:
        raise ValueError('Observations differ from the original conditioning calibration.')
    spacing = mean_spacing(design, observations)
    np.testing.assert_allclose(spacing['realized_mean_data_spacing']*float(flag['range_spacing_ratio']),
                               float(flag['physical_range']), atol=1e-12, rtol=0)
    return config, geometry, design, observations


def protected_snapshot():
    """Read-only inventory of existing scientific sources, configs and results."""
    result = {}
    for root_name in ('thesis_AHS','core','configs','tests','validation','docs','hpc','results'):
        root = PROJECT_ROOT/root_name
        for directory, children, files in os.walk(root):
            children[:] = [c for c in children if c not in ('__pycache__','.pytest_cache')
                           and Path(directory)/c != OUTPUT]
            for name in files:
                path = Path(directory)/name
                if path.suffix in ('.pyc','.tmp'): continue
                result[path.relative_to(PROJECT_ROOT).as_posix()] = sha256(path.read_bytes())
    return result


def prepare():
    flags_path = BASE/'conditioning/flagged_states.json'
    flags = read_json(flags_path)
    if len(flags) != 5: raise ValueError('Exactly five frozen flags required.')
    # Native v2 provenance remains mandatory; additions to the validation harness
    # do not replace or bypass any frozen source checks.
    manifest = read_json(FROZEN/'campaign_manifest.json')
    if manifest['provenance'] != v2.provenance(): raise ValueError('Frozen native provenance differs.')
    for entry in manifest['experiments']:
        folder = FROZEN/entry['directory']
        if sha256((folder/'design.csv').read_bytes()) != entry['design_sha256']:
            raise ValueError('Frozen design changed.')
    design_path = FROZEN/'experiments/expanded_morris_schema_v2_v2_uk_gaussian_rep0/design.csv'
    with design_path.open(newline='') as stream:
        levels, lower = lower_lattice([r['range_spacing_ratio'] for r in csv.DictReader(stream)],
                                     float(flags[0]['range_spacing_ratio']))
    plan = dict(format='targeted_uk_stability_pilot_v1', flagged_states_sha256=sha256(flags_path.read_bytes()),
        frozen_manifest_sha256=sha256((FROZEN/'campaign_manifest.json').read_bytes()),
        lattice_design_sha256=sha256(design_path.read_bytes()), saved_range_lattice=levels,
        next_lower_range_ratio=lower, states=flags, variants=VARIANTS, repeats=2, planned_fits=60,
        grid_resolution=[50,50,50], grid_extent=[0,1000,0,1000,0,1000], interface_tolerance=10.,
        extraction_mode='linear_crossing_v2', no_crossing_policy='fail',
        repeat_tolerance=dict(atol=ATOL, rtol=RTOL), solver_changes=False, observation_jitter=False,
        production_authorized=False, provenance=manifest['provenance'],
        harness_sha256=sha256(Path(__file__).read_bytes()))
    # Convert tuples to their JSON representation for exact resume comparison.
    import json
    plan = json.loads(json_bytes(plan))
    path = OUTPUT/'pilot_plan.json'
    if path.exists():
        if read_json(path) != plan: raise ValueError('Pilot plan/source changed; no unsafe resume.')
    else:
        snapshot = protected_snapshot()
        atomic_write(OUTPUT/'integrity_before.json', json_bytes(snapshot))
        atomic_write(path, json_bytes(plan))
    return plan


def execute_fit(flag_id, variant, repeat, setting, state, plan):
    """One real WBGeo call; preserve failure records and successful scalar arrays."""
    from pykrige.uk3d import UniversalKriging3D
    config, geometry, design, obs = state
    fit_id = f'state_{flag_id:02d}_{variant}_repeat_{repeat}'
    path = OUTPUT/'fits'/(fit_id+'.json')
    obs_hash = observation_identity(obs)
    identity = v1.content_hash(dict(plan=sha256(json_bytes(plan)), fit_id=fit_id, setting=setting, observations=obs_hash))
    if path.exists():
        old = read_json(path)
        if old['identity'] != identity: raise ValueError('Foreign pilot result; refusing reuse.')
        if old['scalar_artifact']:
            if sha256((OUTPUT/old['scalar_artifact']).read_bytes()) != old['scalar_artifact_sha256']:
                raise ValueError('Scalar artifact changed.')
        return old
    definition = dict(method='universal_kriging', conditions=dict(variogram_model='gaussian', drift_terms=['regional_linear']),
                      settings=dict(neighbors=None))
    canonical = {k:v for k,v in setting.items() if k not in
                 ('method','variogram_model','drift_terms','range_spacing_ratio','nugget_fraction')}
    resolved = resolve_definition(definition, canonical)
    result = dict(fit_id=fit_id, identity=identity, state_id=flag_id, variant=variant, repeat=repeat,
        settings=setting, observations_sha256=obs_hash, realization=plan['states'][flag_id-1]['realization'],
        resolved_geometry=geometry.physical_values, resolved_sampling=design.resolved,
        counts=obs.counts, started_at=utc_now(), solver_success=False, evaluation_success=False,
        scalar_finite=False, metrics_finite=False, metrics=None, scalar_artifact=None,
        error=None, extraction=None, warnings=[], backend_calls=1)
    matrix = probe_matrix(obs, setting)
    result.update(matrix_diagnostics(matrix), matrix_source='installed PyKrige builder; pre-fit diagnostic')
    actual_matrices = []
    original = UniversalKriging3D._get_kriging_matrix
    def observe(instance, *args, **kwargs):
        actual = original(instance, *args, **kwargs)
        actual_matrices.append(actual.copy())
        return actual
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            with patch.object(UniversalKriging3D, '_get_kriging_matrix', observe):
                reconstruction = run_interpolation_v2(resolved, observation_frame(obs),
                    grid_extent=plan['grid_extent'], grid_resolution=tuple(plan['grid_resolution']))
            result['solver_runtime_seconds'] = time.perf_counter()-start
            result['solver_success'] = True
            field = np.asarray(reconstruction.scalar_field, dtype=float)
            result.update(scalar_finite=bool(np.isfinite(field).all()),
                scalar_nonfinite_count=int(np.count_nonzero(~np.isfinite(field))),
                max_abs_scalar=float(np.max(np.abs(field))) if np.isfinite(field).all() else None,
                scalar_shape=list(field.shape))
            buffer = io.BytesIO()
            np.savez_compressed(buffer, scalar_field=field, lithology=reconstruction.lithology)
            artifact = Path('arrays')/(fit_id+'.npz')
            atomic_write(OUTPUT/artifact, buffer.getvalue())
            result.update(scalar_artifact=artifact.as_posix(), scalar_artifact_sha256=sha256(buffer.getvalue()))
            metrics, _, extraction = evaluate_versioned(reconstruction, geometry.interfaces,
                plan['interface_tolerance'], mode=plan['extraction_mode'], no_crossing=plan['no_crossing_policy'])
            result.update(metrics=metrics, extraction=extraction,
                          metrics_finite=bool(all(np.isfinite(v) for v in metrics.values())), evaluation_success=True)
        except Exception as error:
            result['error'] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
            result['extraction'] = getattr(error, 'diagnostics', None)
        result['warnings'] = [dict(category=w.category.__name__, message=str(w.message)) for w in caught]
    result.update(runtime_seconds=time.perf_counter()-start, finished_at=utc_now())
    if actual_matrices:
        result.update(matrix_diagnostics(actual_matrices[-1]), matrix_source='observed actual UK execute matrix, returned unchanged')
    result['observations_unchanged'] = observation_identity(obs) == obs_hash
    if not result['observations_unchanged']: raise ValueError('Backend mutated observational data.')
    atomic_write(path, json_bytes(result))
    print(f'{fit_id}: solver={result["solver_success"]} metrics={result["evaluation_success"]} '
          f'rank={result["numerical_rank"]}/{result["matrix_size"]} cond={result["condition_number"]:.6g} '
          f'seconds={result["runtime_seconds"]:.2f}', flush=True)
    return result


def compare_repeats(a, b, first_field=None, second_field=None):
    result = dict(metrics_max_abs_difference=None, scalar_max_abs_difference=None,
                  metrics_repeatable=False, scalar_repeatable=False)
    if a['metrics_finite'] and b['metrics_finite']:
        x = np.array([a['metrics'][k] for k in sorted(a['metrics'])])
        y = np.array([b['metrics'][k] for k in sorted(a['metrics'])])
        result.update(metrics_max_abs_difference=float(np.max(abs(x-y))),
                      metrics_repeatable=bool(np.allclose(x,y,atol=ATOL,rtol=RTOL)))
    if first_field is not None and second_field is not None:
        result.update(scalar_max_abs_difference=float(np.max(abs(first_field-second_field))),
            scalar_repeatable=bool(np.isfinite(first_field).all() and np.isfinite(second_field).all()
                                   and np.allclose(first_field,second_field,atol=ATOL,rtol=RTOL)))
    return result


def summarize(plan):
    comparisons = []; fits = []
    for i in range(1,6):
        original_metrics = read_json(OUTPUT/'fits'/f'state_{i:02d}_original_repeat_1.json')['metrics']
        for variant in VARIANTS:
            a,b = [read_json(OUTPUT/'fits'/f'state_{i:02d}_{variant}_repeat_{r}.json') for r in (1,2)]
            fits.extend((a,b))
            fields = []
            for fit in (a,b):
                if fit['scalar_artifact']:
                    with np.load(OUTPUT/fit['scalar_artifact'],allow_pickle=False) as arrays:
                        fields.append(arrays['scalar_field'].copy())
                else: fields.append(None)
            row = dict(state_id=i, source_run=plan['states'][i-1]['source_run'],
                spacing_quantile=plan['states'][i-1]['spacing_quantile'],
                anisotropy_profile=plan['states'][i-1]['anisotropy_profile'], variant=variant,
                nugget_fraction=a['settings']['nugget_fraction'], range_spacing_ratio=a['settings']['range_spacing_ratio'],
                physical_range=a['settings']['range'], matrix_size=a['matrix_size'], rank=a['numerical_rank'],
                condition_number=a['condition_number'], solver_successes=sum(f['solver_success'] for f in (a,b)),
                evaluation_successes=sum(f['evaluation_success'] for f in (a,b)),
                scalar_nonfinite_count=a.get('scalar_nonfinite_count'), max_abs_scalar=a.get('max_abs_scalar'),
                warning_count=len(a['warnings']), error=a['error']['message'] if a['error'] else None,
                no_crossing_count=(a['extraction'] or {}).get('no_crossing_count',0),
                runtime_seconds=a['runtime_seconds'], **compare_repeats(a,b,*fields))
            for metric in ('mean_rmse','mean_mae','quality_mean_percent','lithology_match_percent'):
                value = a['metrics'][metric] if a['metrics'] else None
                row[metric] = value
                row['change_'+metric] = value-original_metrics[metric] if value is not None and original_metrics else None
            comparisons.append(row)
    atomic_write(OUTPUT/'comparison.csv', csv_bytes(comparisons), replace=(OUTPUT/'comparison.csv').exists())
    atomic_write(OUTPUT/'fit_results.json',json_bytes(fits),replace=(OUTPUT/'fit_results.json').exists())
    summary = dict(fits=len(fits), solver_successes=sum(f['solver_success'] for f in fits),
        evaluation_successes=sum(f['evaluation_success'] for f in fits),
        finite_scalar_fields=sum(f['scalar_finite'] for f in fits),
        finite_complete_metrics=sum(f['metrics_finite'] for f in fits),
        worker_runtime_seconds=sum(f['runtime_seconds'] for f in fits),
        all_observations_unchanged=all(f['observations_unchanged'] for f in fits),
        repeat_tolerance=plan['repeat_tolerance'], comparisons=comparisons,
        production_bounds_changed=False, campaign_regenerated=False, sbatch_calls=0)
    atomic_write(OUTPUT/'summary.json',json_bytes(summary),replace=(OUTPUT/'summary.json').exists())
    before = read_json(OUTPUT/'integrity_before.json')
    changed = [p for p,h in before.items() if not (PROJECT_ROOT/p).exists() or sha256((PROJECT_ROOT/p).read_bytes())!=h]
    atomic_write(OUTPUT/'integrity_after.json',json_bytes(dict(checked_files=len(before),changed=changed)),
                 replace=(OUTPUT/'integrity_after.json').exists())
    if changed: raise ValueError('Protected files changed: '+repr(changed))
    print({k:v for k,v in summary.items() if k!='comparisons'},flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','report'))
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        if os.environ.get(name) != '1': raise ValueError(f'Set {name}=1 before starting Python.')
    plan = prepare()
    if args.action == 'run':
        for i,flag in enumerate(plan['states'],1):
            state = load_state(flag)
            for name,setting in variant_settings(flag,plan['next_lower_range_ratio']).items():
                for repeat in (1,2): execute_fit(i,name,repeat,setting,state,plan)
        summarize(plan)
    elif args.action == 'report': summarize(plan)
    else: print({k:v for k,v in plan.items() if k not in ('states','provenance')},flush=True)


if __name__ == '__main__': main()
