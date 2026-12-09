# Native WBGeo interpolation integration (Task 4)

This adapter targets pinned upstream `b4ab364938a9e9167c502d53bad1fb767e8ea9e8`,
merged as `eb70b4c83d12ec5b6dceb673940dfc573fc2417a`. It is a standalone diagnostic
compatibility stage, not production campaign certification.

## Historical definitions and native execution

`resolve_definition` and the typed registry retain their historical contracts.
`native_backend_configuration(resolved)` is the explicit execution boundary: it
checks that the physical values still match their inputs and conditions, validates
the native parameter model, and returns `backend_parameters` plus descriptive
`metadata`. `run_interpolation_v2` passes only these supported backend parameters
to the unchanged WBGeo structural model. Diagnostic records save both dictionaries.
No unknown legacy arguments are handed to Pydantic for silent omission.

| Historical input/condition | Native execution | Limitation |
|---|---|---|
| `log10_smoothing` | existing `10**value` -> `smoothing` | No range change or new validation of production bounds |
| `log2_a_z` -> physical `a_z` | `anisotropy_scaling_z=a_z` | One backend transform, not two |
| TPS degree `None` or `1` | native SciPy minimum/default degree 1 | No explicit degree argument in native model |
| TPS degree 2 or above | explicit unsupported-configuration error | Archives remain intact; no silent substitution |
| `nugget_fraction` -> historical `nugget` with fixed full sill 1 | native relative `nugget` unchanged | Internal helper adds `1e-6` |
| absolute `sill` | descriptive full sill 1 only | Non-unit historical sill rejected, not silently rescaled |
| range / spacing-derived physical range | native `range` | Transformation and bounds unchanged |
| Kriging Y/Z scaling | native Y/Z scaling | Positive scaling validated by native model |
| Kriging X/Y/Z angles | zero only | Nonzero values rejected; registry and campaign factors preserved |
| UK `drift_terms` | fixed native `regional_linear` | Empty/other drift not substituted |
| UK `neighbors=None` | omitted from backend configuration | Native UK always uses all points |
| OK `neighbors=None` | native `neighbors=None` | Existing global-neighbour policy retained |
| kernel / variogram | same declared condition | No new kernels or variogram experiments |

The RBF distance remains
`d^2 = dx^2 + dy^2 + a_z^2 * dz^2`. Physical observations, grid coordinates,
geometry and evaluation tolerance are unchanged. Only the native backend scales
fitting and query coordinates. A temporary scaled copy is used solely for the
native polynomial-support preflight (`rbf_input_problem`); it is not passed as
physical data to interpolation. UK support uses native `uk_input_problem`.

The archived registry still describes the historical absolute nugget/sill API.
Its meaning is not changed globally. Native execution currently requires full
sill exactly 1, so the historical resolved nugget equals the requested relative
fraction unambiguously. Native metadata records requested fraction and effective
backend nugget from `kriging_variogram_parameters`; jitter is neither subtracted
nor added a second time. Requested `[0.005,0.20]` remains unchanged. This is not a
new conditioning certification or a claim that the old solver is reproduced.

## Formations, regular grids and extraction

WBGeo input wrapping sorts formations youngest to oldest on a copy, then stores
string-valued labels. For this two-interface model scalar values and element IDs
are `rock1=1`, `rock2=2`; input mapping remains `('rock2','rock1')`. These are
separate contracts: mapping order must not be used to guess element IDs.
Observations are checked before assembly; both interfaces must exist and physical
coordinates must be finite. Caller dataframes remain unchanged.

The thesis adapter accepts regular XYZ resolutions with at least two cells per
axis. Native interpolators return ZYX; the native structural model transposes to
XYZ and snaps values near isovalues before classification. Tests use asymmetric
resolutions to detect transposition errors. Native `>=` classification puts an
exact tie on the younger side. No snap tolerance or extraction code was changed.
Strict `linear_crossing_v2` still refuses unbracketed columns; historical
`nearest_grid_v1` remains available through the existing versioned evaluator.

## Diagnostics and tests

Use the separate D: environment and process-local thread/headless settings:

```powershell
$env:TEMP='D:\Thesis\Temp'
$env:TMP='D:\Thesis\Temp'
$env:PIP_CACHE_DIR='D:\Thesis\PipCache'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
$env:PYVISTA_OFF_SCREEN='true'
Set-Location 'D:\Thesis\WBGeo_Integration'
& 'D:\Thesis\WBGeo_Integration_venv\Scripts\python.exe' -B -m pytest tests/thesis_AHS/test_native_interpolation_adapter.py -q -p no:cacheprovider
& 'D:\Thesis\WBGeo_Integration_venv\Scripts\python.exe' -B -m validation.validate_native_interpolation --output 'D:\Thesis\WBGeo_Integration_Reports\Task4\another_fresh_diagnostic'
```

The script refuses to overwrite an existing diagnostic directory. Five small
geological fits share identical 49-location/98-observation data, replicate, phase,
coverage and geometry. RBF metric scales 0.5/1/2 and OK/UK are tested on a
13x11x21 grid. Three tiny native RBF fits are compared to three independent
SciPy fits with explicitly scaled coordinates. Five 2D and five 3D figures use
common axes. These cases are adapter checks, not parameter optimization or a
scientific comparison of tuned interpolation methods.

The Task 4 report also retains the first sparse/incomplete/noisy exploratory
case failure (17 unbracketed columns). Its strict failure must not be confused
with the separate dense compatibility results. No fallback or tolerance was
introduced to obtain metrics.

## Remaining scientific and execution decisions

- Degree 2 remains a scientific decision, unsupported in this native adapter.
- Restoring rotations requires a focused native WBGeo extension: shared parameter
  fields, validation/serialization and Workbench representation, forwarding to
  both fit-only and regular-grid OK/UK paths, tests of PyKrige rotation order,
  default-zero equivalence and small conditioning checks. Not implemented here.
- Historical provenance correctly rejects changed core sources. Old frozen
  designs, caches and readiness certificates must not be rebound by editing
  hashes. A future integration-specific certificate must bind source revision,
  exact environment, native nugget/jitter semantics, supported degree/rotations,
  realization inputs, extraction mode and new validation evidence.
- Future new result records must persist the native boundary metadata, including
  requested/effective nugget. Historical schemas and records are not rewritten.
- New Windows/CLAIX equivalence and a new tiny cluster pilot are required before
  any production campaign. Previously measured memory/runtime are planning data,
  not validation of this core/environment combination.
- SfePy remains absent and unrelated to this thesis interpolation work.
- No change to production bounds, reference settings, sampling, geometry,
  relative responses, near-zero policy, Morris/Sobol mathematics or authorization
  is made by this compatibility stage.
