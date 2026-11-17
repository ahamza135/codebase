# Expanded schema-v2 Morris campaign: design freeze

This stage prepares inputs only. No geological reconstruction, sensitivity
estimation or Slurm submission is authorized. The validated pilot workflow was
committed separately as `684c7d5` (six files, no generated results), following
the user-confirmed CLAIX 15/15 pass. Its validated scientific revision is
`82af1b7f898b2409eb8ee53eebdaf80e8f404804`.

## Conditions, factors and coordinate spaces

Every method/condition/replicate is a separate frozen experiment. Method,
polynomial degree, variogram family and UK drift are conditions, never scalar
Morris dimensions. No SALib groups are inferred from scientific categories.

The first eleven factors have identical order and ranges in every experiment:

| Order | Factor | Design/input bounds | Physical meaning/range |
|---:|---|---|---|
| 1 | n_locations | latent [0,1], six declared states | 12, 19, 27, 34, 42, 49 exact locations |
| 2 | arrangement_beta | [-8,8] | Phase A candidate-selection arrangement control |
| 3 | coverage | [0.60,1.00] | nominal support-window area / domain area |
| 4 | completeness | [0.60,1.00] | complete borehole fraction; actual k=floor(n*c) |
| 5 | noise_z_std | [0,5] | observational Z standard deviation, model-Z units |
| 6 | wavelength | [600,1200] | horizontal model units |
| 7 | fold_steepness | [0.30,1.20] | maximum sinusoidal slope, Z/horizontal unit |
| 8 | fold_axis_azimuth | [0,150] degrees | clockwise from +Y, variation perpendicular to axis |
| 9 | tilt_x | [-0.05,0.05] | regional-plane Z/X gradient |
| 10 | tilt_y | [-0.05,0.05] | regional-plane Z/Y gradient |
| 11 | stack_thickness | [120,250] | positive vertical interface separation |

RBF appends:

| Order | Factor | Design bounds | Transformation / physical range |
|---:|---|---|---|
| 12 | log10_smoothing | [2,4] | smoothing=10^x, [100,10000] |
| 13 | log2_a_z | [-1,1] | a_z=2^x, [0.5,2] |

RBF conditions are TPS with degree=1 or degree=2; epsilon=None and neighbors=None.
The log10 input remains the existing Phase C smoothing input. The explicit log2
design coordinate is converted to the existing physical `a_z` input.

Both Kriging methods append:

| Order | Factor | Design bounds | Transformation / physical range |
|---:|---|---|---|
| 12 | range | [300,1200] | distance in PyKrige adjusted coordinates |
| 13 | nugget_fraction | [0,0.20] | nugget=fraction*sill, [0,0.20] with sill=1 |
| 14 | log2_anisotropy_scaling_y | [-1,1] | scaling_y=2^x, [0.5,2] |
| 15 | log2_anisotropy_scaling_z | [-1,1] | scaling_z=2^x, [0.5,2] |
| 16 | anisotropy_angle_x | [-30,30] degrees | first PyKrige rotation, X |
| 17 | anisotropy_angle_y | [-30,30] degrees | second PyKrige rotation, Y |
| 18 | anisotropy_angle_z | [-90,90] degrees | third PyKrige rotation, Z |

Sill=1 and neighbors=None remain fixed. Sill is not screened because the earlier
backend validation established proportional sill/nugget mean-prediction
invariance. Measurement Z noise is not the variogram nugget. UK explicitly uses
`drift_terms=["regional_linear"]`.

| Method | Separate conditions | Factors | Replicates | Rows per experiment | Total |
|---|---|---:|---|---:|---:|
| RBF TPS | degree 1; degree 2 | 13 | 0,1,2 | 280 | 1680 |
| OK | Gaussian; spherical; exponential | 18 | 0,1,2 | 380 | 3420 |
| UK | Gaussian; spherical; exponential, regional_linear drift | 18 | 0,1,2 | 380 | 3420 |
| Total | 8 conditions / 24 experiments | | | | 8520 |

The implementation derives these counts from active factors, selected
trajectories, conditions and replicates; the table is not a hardcoded run-count
input. Candidate trajectories are not geological evaluations.

## Explicit ordinal location-count mapping

The frozen lookup is:

| Latent coordinate | 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| Exact physical n | 12 | 19 | 27 | 34 | 42 | 49 |

These are near-equally spaced ordinal states spanning 12–49. The six values are
declared explicitly, not obtained by rounding arbitrary design floats. Only
the six lattice coordinates are accepted (absolute tolerance 2e-12 solely for
floating-point representation). Morris steps span three lattice intervals:
the associated physical count jump can be 22 or 23, not a constant derivative
per borehole. Interpret its Morris importance over this declared ordinal span.

`design.csv` retains SALib's unrounded coordinates. `physical_parameters.csv`
retains the lattice index, every input value and all canonical/derived physical
values, including physical smoothing, anisotropy and amplitude. Repeated design
vertices across trajectories are counted and retained: no row deduplication,
rounding, failure removal or imputation is allowed. Repeated matched replicate
designs are intentional.

This new design-coordinate registry composes the Phase A/B/C registry rather
than changing its historical integer-quantile semantics. Schema-v1 and the
previous schema-v2 validation definitions keep their original behavior.

## Joint geometry-domain certificate

Keep base elevation B=400 and origin=(0,0), as in the technical pilot, and the
complete XY/Z domain [0,1000]^3. The unchanged analytical family is

`L(x,y)=B+A*sin(2*pi*q/lambda)+tilt_x*x+tilt_y*y`,
`U(x,y)=L(x,y)+H`,
`A=steepness*lambda/(2*pi)`,
`q=cos(theta)*x-sin(theta)*y`.

For **all** wavelengths, steepnesses, azimuths, tilts, thicknesses and XY points
in the declared box, independently:

* `0 <= A <= 1.2*1200/(2*pi)=229.1831180523293`;
* `-100 <= tilt_x*x+tilt_y*y <= 100`;
* `L >= 400-229.1831180523293-100 = 70.81688194767071`;
* `U <= 400+229.1831180523293+100+250 = 979.1831180523293`;
* `U-L=H >= 120 > 0`;
* `||gradient L|| <= 1.2+sqrt(0.05^2+0.05^2)=1.2707106781186548`;
* upward unit-normal Z is at least `1/sqrt(1+1.2707106781186548^2)`
  `=0.6184272234914184 > 0`.

The phase magnitude is bounded by `2*pi*sqrt(1000^2+1000^2)/600`
`=14.809609793861222`, far below the existing numerical guard. All quantities
are finite and wavelength is strictly positive. The functions remain analytical
single-valued height fields without crossing or overturning. This is a
conservative **joint-box proof**, not an endpoint-only or sampled-grid argument.
No bound adjustment is needed. Each selected row is additionally checked using
the existing exact full-domain extrema validator.

The certificate concerns true interfaces. Noise is added afterwards with the
unchanged independent stream; preparation also checks the actual declared
realizations for observation support, finite/in-domain Z, ordering and RBF
polynomial rank. Gaussian noise is mathematically unbounded; three validated
realizations are not an all-seeds noise-domain certificate.

## Morris settings and matched realizations

SALib 1.5.1 `SALib.sample.morris.sample` is called with N=100 candidates,
optimal_trajectories=20, num_levels=6, local_optimization=true, seed=123. The
caller NumPy random state is preserved. No trajectory optimizer or estimator is
reimplemented. Structural validation checks shape, finite values, bounds,
six-level lattice, one changed factor per step, every factor visited once per
trajectory, and the expected normalized step 6/(2*5)=0.6.

One saved design is generated per identical factor problem/settings and reused
exactly across all three replicates. Matching is also retained across RBF degree
conditions, and across the six OK/UK variogram conditions. There are two distinct
coordinate designs (D=13 and D=18). Their shared factors need not have identical
coordinates between dimensions: comparisons across these two problems are not
paired trajectories.

Candidate count=64, master_seed=0, replicate IDs=0,1,2. Realization is not a
continuous SA input. The unchanged arrangement/completeness/noise streams stay
independent and deterministic. Actual observation counts are n+floor(n*c), not
2*n; the minimum box-wide observation count is 12+floor(12*0.6)=19, with seven
lower-interface observations. RBF degree 2 needs ten polynomial terms; actual
rank is checked without fitting an interpolator.

Later analyze each replicate separately using the existing SALib mathematics.
`matched_replicate_responses` validates complete design-ordered response tables
and returns separate vectors, their rowwise arithmetic mean, and descriptive
between-realization sample standard deviations. Analyze the mean response as a
distinct target, not as a fourth realization. Its indices/absolute elementary
effects need not equal the mean of individual indices/absolute effects.
Bootstrap resamples=1000, confidence=0.95, analysis seed=123, scaled=false.
Trajectory bootstrap uncertainty is distinct from realization uncertainty.

## Phase-D handoff

The existing `screening_selection.screening_source`, `screening_evidence` and
`build_selection` accept each new frozen configuration and its future completed
rankings. The small adapter supplies correct ordinal/log2/fraction metadata and
optimized-Morris settings. Reports remain separate per method/condition and can
compare matched realizations. All factors remain REVIEW until explicit
scientific decisions; no threshold, combined response score or estimator change
is introduced. Synthetic unit tests verify this interface; no production
rankings or factor decisions are manufactured during preparation.

The earlier reduced-Sobol generator is unchanged for its existing schema-v1/v2
definitions. It explicitly refuses these new campaign envelopes until the
future selected-factor Sobol design/distribution policy is approved, including
how retained ordinal states will be distributed. It must not quietly interpret
the new lookup as the old uniform-discrete 12–49 CDF or delete Morris columns.

## Resources, runtime and provenance

All cases request one CPU in normal CLAIX `c23ms`, never devel. RBF memory is
900 MiB provisionally; OK/UK memory is **2048 MiB (2 GiB)**, based on the formal
pilot finding that high-count Kriging exceeded 900 MiB. The submission preview
uses a provisional 10-minute per-case ceiling, independently configurable from
the measured mean runtimes below. Thread limits are all 1 for OMP,
MKL, OpenBLAS and NUMEXPR; MPLBACKEND=Agg and PYVISTA_OFF_SCREEN=true.

Calibration comes from the **completed CLAIX schema-v2 technical pilot**,
whose measured means were supplied by the researcher on 2026-11-17. The source
record is `configs/validation/claix_schema_v2_pilot_calibration.json`; its SHA256
and source description are included in every new `workload_report.json`.
These are aggregated measurements (five cases per method), not reconstructed
individual observations. Median/minimum/maximum are therefore not invented.

| Method | Runs | Worker seconds/case | Worker core-hours | Slurm elapsed seconds/case | Allocated single-core hours |
|---|---:|---:|---:|---:|---:|
| RBF | 1680 | 13.1311873320 | 6.1278874216 | 16.6 | 7.7466666667 |
| Ordinary Kriging | 3420 | 43.3298028430 | 41.1633127009 | 48.8 | 46.3600000000 |
| Universal Kriging | 3420 | 47.5708624184 | 45.1923192975 | 53.2 | 50.5400000000 |
| Total | 8520 | | **92.4835194199** | | **104.6466666667** |

The report derives run counts and both projections automatically:

`core_hours = sum_method(evaluations_method * observed_seconds_method / 3600)`.

For the complete campaign the formula is
`0.4666666667*t_RBF + 0.95*t_OK + 0.95*t_UK`, with t in seconds. Apply it once
to worker times and separately to allocated Slurm elapsed times. A **25% planning
contingency on allocation** gives **130.8083333333 core-hours**. Relative to the
approximately 500-core-hour allocation, this leaves about 369.19 core-hours of
planning headroom, subject to actual charging policy and available quota.

Worker time measures scientific execution. Slurm elapsed includes allocated
startup and overhead. Queue waiting time is neither and is excluded from both
projections. Elapsed multiplied by one CPU is the quota-oriented planning
estimate, not a guarantee about site-specific billing or future failure rates.
Expanded factor extremes, initialization, retries and scheduling can differ
from the pilot; the contingency is a planning assumption, not a confidence
interval. An optional completed pilot CSV remains supported for a new projection
with per-case descriptive statistics; it must never overwrite an older freeze.

Preparation verifies unchanged scientific implementations against the validated
Git revision and records current raw/canonical source hashes, current Git
revision, packages and frozen input hashes. Configuration dispatch and the
selection adapter are explicitly new source, hashed as such; no historical
check is disabled. Uncommitted new design work is captured by content hashes.
Committing/changing code or moving to Linux requires a fresh native preparation
with the same design coordinates; do not edit manifests to bypass differences.
No historical configs/results/source manifests are overwritten.

## Commands (repository root, existing environment)

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
$env:MPLBACKEND='Agg'; $env:PYVISTA_OFF_SCREEN='true'

.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider tests/thesis_AHS/test_morris_campaign.py -q

# Checks joint-box safety before generating either SALib design.
# Analytical observations only; never fits a geological reconstruction.
.venv/Scripts/python.exe -B -m thesis_AHS.execution.prepare_morris_campaign prepare --config configs/morris_expanded_schema_v2_v1.json --campaign results/design_validation/morris_calibration_submission_v1/frozen_user_01

# Independent read-only audit: hashes, native source/environment, lattice,
# trajectories, transforms, counts, conditions, replicates and resources.
.venv/Scripts/python.exe -B -m thesis_AHS.execution.prepare_morris_campaign dry-run --campaign results/design_validation/morris_calibration_submission_v1/frozen_user_01

# When the completed pilot CSV is available, either pass --pilot-results at
# preparation or create a NEW projection report; frozen campaign stays intact.
.venv/Scripts/python.exe -B -m thesis_AHS.execution.prepare_morris_campaign project-runtime --campaign results/design_validation/morris_calibration_submission_v1/frozen_user_01 --pilot-results <completed-pilot-results.csv> --output results/design_validation/morris_calibration_submission_v1/optional_runtime_projection.json
```

Use a new directory for every preparation. Failure leaves an explicitly
incomplete directory without a final campaign manifest; it cannot be reused as
a completed campaign. Do not drop invalid rows, rewrite frozen designs or
silently recycle past result files. The normal schema-v2 production execution
guard remains. The separately bound, explicitly authorized campaign execution
path reuses the exact scientific composition validated in the CLAIX pilot;
its scheduling and incident-recovery policy is documented in
[the CLAIX production preparation guide](../../hpc/CLAIX_EXPANDED_MORRIS.md).
This stage creates no execution authorization and calls no scheduler submission.

Frozen outputs comprise campaign configuration, joint geometry proof, automated
run counts/runtime report, a campaign manifest linking 24 experiments, and for
each experiment: configuration, design.csv, physical_parameters.csv,
observation_preflight.csv, factor metadata and a provenance manifest. There are
no numerical response results.

The reviewed `expanded_morris_v1/frozen_campaign_verified` and earlier
`frozen_campaign` remain byte-for-byte intact. Recalibration and the subsequent
source commit require new native preparations under
`morris_calibration_submission_v1/`; the committed preparation is
`frozen_submission_verified`. Scientific inputs, design coordinates, factor order and the
geometry certificate must match the reviewed freeze exactly. Only provenance,
timestamps and calibrated workload metadata change. Linux similarly requires a
fresh native preparation from the committed revision, never edited hash files.

## Remaining scientific cautions

* Angular factors are bounded intervals in the existing conventions, not wrapped
  circular Morris distances. The fold profile has a fixed phase and signed
  normal; do not treat 0°/180° as duplicate full geometries without examining
  phase. PyKrige's rotations are sequential coordinate-system rotations. Uniform
  lattice spacing in Euler angles is not a uniform distribution of spatial
  orientations. Rotation/scaling symmetries can give equivalent covariance
  structures at different input combinations; these are not missing/invalid rows
  and must not be deduplicated out of a Morris trajectory.
* Scale/angle combinations can be weakly identifiable, particularly near
  isotropy. With six even grid levels, log2=0 is not itself a lattice level;
  isotropy was checked in the pilot but is not an optimized grid vertex here.
* Arrangement and support-window coverage are nominal controls; realized hull
  coverage remains an outcome. Completeness/count introduce deliberate integer
  acquisition discontinuities. These are no longer hidden delta-grid transitions.
* At extreme clustering, small counts and high noise, interpolation conditioning
  can still fail despite geometric/polynomial preflight. Such failures must be
  recorded and investigated, never silently removed before Morris analysis.
* Polynomial degree, anisotropy and expanded geology/sampling may change the
  smoothing response. The historical TPS range evidence is not a universal
  quality guarantee for this enlarged factor space.
* Three realizations and twenty selected trajectories support screening, not
  universal stability claims. The four response units remain separate; interface
  match (`quality_mean_percent`) is primary.
