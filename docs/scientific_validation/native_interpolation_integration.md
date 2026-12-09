# Native WBGeo interpolation integration (Tasks 4-6)

This adapter targets pinned upstream `b4ab364938a9e9167c502d53bad1fb767e8ea9e8`,
merged as `eb70b4c83d12ec5b6dceb673940dfc573fc2417a`. It is a standalone diagnostic
compatibility stage, not production campaign certification.

Task 4 established the adapter with a temporary zero-rotation restriction.
Task 5 added finite, default-zero X/Y/Z Kriging rotation fields and forwarding
for both grid and fitted-field execution. Its tests cover zero-default
compatibility, independent PyKrige predictions and Workbench serialization.
The table below describes the current implementation; the zero-only restriction
belongs to the historical Task 4 stage. Task 6 investigated reconstruction
feasibility and conditioning without changing production policy.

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
| Kriging X/Y/Z angles | forwarded unchanged to native OK/UK | Task 5 support; finite coordinate-system degrees, default zero |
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

Use an already prepared environment and run from the repository root. Select
fresh output and temporary/cache directories appropriate to the local machine;
no particular drive, username or environment location is required. Set native
thread counts to one and use a headless plotting backend for batch diagnostics.
For example, with the environment activated:

```sh
python -B -m pytest tests/thesis_AHS/test_reconstruction_feasibility_diagnostic.py -q -p no:cacheprovider
python -B -m validation.validate_native_interpolation --output ../diagnostic-reports/task4-fresh
python -B -m validation.validate_kriging_rotations --output ../diagnostic-reports/task5-fresh
```

The diagnostic commands perform fits and are examples for separately authorized
validation; they are not required merely to review or publish the source.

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
- Task 5 implemented the rotation extension described above. Correct forwarding
  does not guarantee complete geological reconstruction; Task 6 found missing
  crossings even at zero rotation. Production interpretation remains a separate
  scientific decision.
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

## Reconstruction-feasibility diagnostic: required archives

`validation.validate_reconstruction_feasibility` is an archive-dependent
investigation, not a self-contained replacement for the historical data. Paths
are explicit command-line arguments:

- `--reports-root`: the report root containing the original `Task4/` and `Task5/`.
- `--archive-root`: the historical `results/design_validation` archive root.
- `--output`: a fresh diagnostic directory for `prepare`/`saved`, or that same
  directory containing their declared inputs for `run`. There is no implicit
  output directory or fallback search in another checkout.

| Stage | Required retained inputs |
|---|---|
| `prepare` | Under archive root: `expanded_morris_v2/conditioning/flagged_states.json` |
| `saved` | Under report root: `Task4/exploratory_failure_input_record.json`; `Task5/diagnostics/validation_manifest.json`, `fit_log.json`, every declared `cases/*.json`, and their original scalar-field NPZ files (including the failure files identified by the log) |
| `run` | All `saved` inputs; output `diagnostic_plan.json` and `saved_task5_inventory.json` from the preceding stages; each referenced Task5 case JSON/field with its recorded hash; under archive root, `morris_calibration_submission_v1/frozen_submission_verified/experiments/<source_experiment_id>/configuration.json` and `design.csv` for every flagged state |

Example argument layout, using local paths chosen by the researcher:

```sh
python -B -m validation.validate_reconstruction_feasibility prepare --archive-root ../historical-design-validation --output ../diagnostic-reports/task6-fresh
python -B -m validation.validate_reconstruction_feasibility saved --reports-root ../retained-reports --output ../diagnostic-reports/task6-fresh
python -B -m validation.validate_reconstruction_feasibility run --reports-root ../retained-reports --archive-root ../historical-design-validation --output ../diagnostic-reports/task6-fresh
```

Missing paths, an incomplete case inventory, missing failure-log mappings or
changed archived field hashes stop with informative errors before backend fits.
No missing archive is replaced by newly generated observations, an easier case
or a fabricated field. The `run` stage deliberately fits the declared diagnostic
cases and needs separate experiment authorization. `saved` only inspects retained
fields and reconstructs their recorded analytical inputs; it performs no fits.

The original failed Task4 field was never archived. Its input record is required
for the later reconstructed-input replay, which does not reproduce or resolve
the original failure. It must not be presented as a recovered original field.

This portability edit changes the diagnostic source hash. Existing Task6 plans,
reports, fields and source pins remain untouched; they continue to describe the
exact earlier source. The existing source guard intentionally rejects executing
an old declaration against changed source. A future authorized rerun requires
a fresh declaration in a new directory. No old certificate or plan should be
rebound by editing hashes. Previous numerical findings remain evidence of their
recorded source/environment, not certification of a newly declared run.
