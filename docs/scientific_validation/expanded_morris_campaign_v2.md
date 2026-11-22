# Expanded Morris v2: supervisor review, November 2026

Scientific revision: `supervisor_review_november_2026_v2`. This is an opt-in
schema-v2 campaign, not a correction applied retroactively to v1 numbers.
`expanded_morris_v1`, its two design hashes, all earlier commits, source modules,
results and manifests stay intact. The new configuration is
`configs/morris_expanded_schema_v2_v2.json`. No production fits or CLAIX jobs are
authorized. Preparation and validation produce only design/diagnostic artifacts.

The six explicit supersession reasons are sub-cell interface evaluation,
randomized coverage-window realization, randomized fold phase, spacing-relative
Kriging range, paired reference/relative responses, and the supervisor review
dated November 2026. The original grid, tolerance, WBGeo interpolation backends,
analytical fold family, sampling selection algorithm, metrics and SALib
estimators are reused. New numerical responses must identify this extraction
version; they must not be pooled with nearest-grid historical responses.

## Versioned interface evaluation

`nearest_grid_v1` calls the unchanged historical nearest-scalar-value extractor.
`linear_crossing_v2` is mandatory for this new campaign. At each physical XY:

1. Form `f(z)=scalar_field(z)-target`. Each exactly zero sample is a root at its
   exact grid Z. A zero plateau contributes each of its sample depths.
2. For each adjacent pair with strict opposite signs, compute
   `z*=z0-f0*(z1-z0)/(f1-f0)`. The implementation scales f0/f1 together to avoid
   unnecessary overflow; the interpolation is algebraically identical.
3. If multiple roots exist, choose the one closest in Z to the historical
   nearest-grid candidate. Break an equal-distance tie towards lower Z. Record
   all multiple-crossing columns. This deterministic rule is not a geological
   proof that the chosen branch is correct.
4. If no root can be bracketed, record the interface, target and XY indices.
   Production **fails closed** and publishes no partial metrics. Both interfaces
   are inspected. Failed rows cannot be discarded or imputed before Morris.
   The explicitly requested `nearest_flagged` fallback is diagnostic only, never
   the frozen production policy. Nonfinite profiles and non-increasing Z axes
   fail rather than inventing a crossing.

Interface RMSE/MAE/match use the resulting continuous depths. Lithology match
continues to compare the original volumetric voxel classifications; it is not
silently redefined from the new surfaces.

Read-only replay uses three saved Phase C scalar fields (9x7x11 grid, original
20-unit interface tolerance). There are **zero backend fits**, and all columns
are bracketed in these examples. Nearest-grid values reproduce their saved
metrics to absolute tolerance 1e-12, relative tolerance zero.

| Saved case | Mean RMSE nearest -> linear | Mean MAE nearest -> linear | Interface match nearest -> linear (%) |
|---|---|---|---|
| RBF | 36.762774639362 -> 23.073947210505 | 30.284895206449 -> 15.487259741305 | 36.507936507937 -> 73.809523809524 |
| OK | 53.167729332656 -> 47.947528922332 | 39.221603296086 -> 29.498286555258 | 34.920634920635 -> 56.349206349206 |
| UK | 36.282777321261 -> 23.790451217753 | 29.913372390193 -> 17.256537011560 | 37.301587301587 -> 70.634920634921 |

Lithology differences are exactly zero (98.845598845599%, 94.516594516595%,
98.556998556999%, respectively). These coarse-grid illustrations demonstrate
quantization effects; they are neither production method rankings nor evidence
that every reconstruction will improve. Linear scalar-field unit tests recover
off-grid true depths within 3e-15 Z units in the tested unit-scale examples.
V2 production retains its 50x50x50 grid and 10-unit interface tolerance.

## Persistent replicate realizations

Existing arrangement/completeness/noise stream IDs 101/211/307 are untouched.
New streams use independent PCG64 generators seeded by
`SeedSequence([master_seed,replicate_id,stream_id])`: coverage position 401 and
fold phase 503. No seed or phase is a scalar Morris factor. Draws depend on
replicate identity only, never on row order, method, or factor values.

| Replicate, master seed 0 | coverage u_x | coverage u_y | phase fraction |
|---|---:|---:|---:|
| 0 | 0.8973149012906633 | 0.6507855963651349 | 0.7447591526283225 |
| 1 | 0.08772684802377384 | 0.6125081158588945 | 0.7822031660706934 |
| 2 | 0.14869044367715756 | 0.8476011964711423 | 0.06639949362024655 |

For domain width W and area coverage c, window width is `w=W*sqrt(c)` and its
left edge is `xmin+(W-w)*u_x`; use the equivalent Y expression. Physical offsets
are measured from domain minimum. Coverage=1 gives zero translation and the
whole domain for every u. Resizing retains u, not a fixed physical translation.
Normalized arrangement sites are the unchanged Phase A sequence. They are
translated/scaled into this window, preserving exact count and uniqueness.
Nominal coverage remains an input; realized hull coverage is an outcome.

The realized fold is
`L=B+A*sin(2*pi*q/lambda+2*pi*phase_fraction)+tilt_x*(x-ox)+tilt_y*(y-oy)`,
`U=L+H`, `A=fold_steepness*lambda/(2*pi)`.
Only the sinusoidal coordinate is shifted. The regional plane, physical origin,
wavelength, steepness and azimuth conventions retain their meanings. The new
subclass reuses the existing analytical extrema/gradient implementation with
the phase-shifted normal coordinate; historical scenario functions are untouched.

Every frozen experiment manifest records its replicate realization and K=64;
every resolved row and eventual case result records latent placement, physical
window offsets, support window, phase, observation counts and data fingerprints.
The full-domain joint certificate holds for **every phase**, because |sin|<=1
and the derivative bound is unchanged: interfaces lie within
`[70.81688194767071,979.1831180523293]`, separation >=120, slope <=1.2707106781186548,
and upward unit-normal Z >=0.6184272234914184. Including arbitrary phase raises
the numerical phase bound only to 21.092795101040807. No invalid rows are filtered.
Gaussian measurement noise is unbounded; the certificate concerns truth.
Actual declared noisy observations are checked separately for order and domain.

## Arrangement and count

`arrangement_beta` remains the internally defined sequential weighted-candidate
continuum, with bounds [-8,8]. K is **globally fixed to exactly 64** and cannot
be overridden per condition. Positive beta favors space filling; negative beta
favors clustering. This is not a Thomas/Matérn process, a Poisson-disk sampler,
or a generator of a perfectly regular lattice. Standard point-process families
are possible extensions outside the submitted experiment.

The existing explicit six-state ordinal count mapping is unchanged:
latent `[0,.2,.4,.6,.8,1]` -> physical `[12,19,27,34,42,49]`.
Completeness controls the nested-priority complete subset, and actual structural
observations remain `n+floor(n*c)`. Noise is applied after true intersections.

## Spacing calibration and Kriging range

Calibration reads the reviewed v1 freeze without changing it. It uses its saved
design coordinates to generate the new coverage-position and phase realizations,
without fitting models. All 6,840 Kriging rows receive equal weight, including
their intentional design multiplicities across matched conditions/replicates.
There are 720 unique data states. Caching saves computation, not statistical
deduplication of the calibration population.

The chosen spacing is the **mean nearest-neighbour Euclidean distance among the
actual physical XYZ structural observations, before interpolation anisotropy**.
This respects the 3D Kriging input and includes completeness and observed Z.
Applying XY distance to the duplicated complete-borehole interface observations
would produce misleading zero spacings. Unique-location XY spacing is therefore
reported separately, not substituted silently. The 3D choice means geometry,
completeness and noise can affect the resolved range; this is an explicit part
of the revised sensitivity question. Candidate anisotropy never enters spacing.

| Statistic | V2 physical XYZ mean spacing | Unique-site XY mean spacing |
|---|---:|---:|
| Minimum | 16.816935075120885 | 15.584564032721712 |
| 5th percentile | 23.07299814252037 | 21.541973320818684 |
| Median | 69.08472045344027 | 62.92540076330097 |
| 95th percentile | 187.65801545809876 | 182.5942598055283 |
| Maximum | 229.32615116055302 | 265.5559281576673 |

For comparison, retaining v1 centered coverage and phase zero gives XYZ median
68.99175958959313. The calibration CSV retains each row and its data fingerprint.
Its source manifest/design hashes, population, statistic and exact binary-float
bounds are embedded in the new campaign configuration and manifest.

`range_spacing_ratio in [300/69.08472045344027,1200/69.08472045344027]`
`= [4.342494230720458,17.369976922881833]`.
The fixed reference ratio is `1000/69.08472045344027=14.474980769068194`.
No rounding or clipping is applied. Physical range is ratio times the current
row's realized spacing, not the calibration median.

| Spacing quantile | Induced physical range interval |
|---|---|
| Minimum | [73.02744354211296,292.10977416845185] |
| 5th | [100.19436131931855,400.7774452772742] |
| Median | [300,1200] |
| 95th | [814.9038494752444,3259.6153979009778] |
| Maximum | [995.8474883680292,3983.3899534721168] |

These positive finite lengths span localized to long-domain correlation, rather
than an invalid physical scale. Range beyond domain width is meaningful but
can be weakly identifiable and poorly conditioned, especially with zero nugget
and anisotropy. This judgement is recorded explicitly; positivity and minimum
observation spacing are checked numerically, but no design-only audit proves
that every future Kriging matrix will be well conditioned. No models were fitted
to manufacture such a guarantee. Any later failure must be audited, not clipped.

An additional design-only check assembled **360 augmented systems using the
installed PyKrige matrix assemblers**, without constructing/fitting a Kriging
model or predicting fields. It covered five spacing-quantile data states,
both ratio endpoints, nugget fractions 0/.2, three variograms, both methods,
and isotropic/two rotated anisotropic profiles. All conditions were finite,
but five **raw UK/Gaussian/zero-nugget systems** failed the usual machine-precision
numerical-rank test. The raw condition-number distribution was minimum
35.77973426393315, median 18857.291370962324, 95th percentile
48468174990.29259, maximum **2828237484253120**. Four of the five had raw condition
above 1e14; all used the upper ratio. Three used the minimum-spacing data state
(physical range 292.10977416845185), and two a nearest-to-median state (physical
range 1202.9385944109401). The longest induced physical ranges were not the
trigger in these probes.

**This is an unresolved production gate.** A raw UK augmented-system rank test
depends on coordinate/drift units and does not prove exact mathematical
singularity or predict a specific reconstruction error. Nevertheless it cannot
be reported as an all-clear conditioning certificate. No nugget floor, solver,
range clipping or row removal was introduced to hide it. Before new production
numbers, review scaled-system conditioning/residual diagnostics and then a tiny
explicit numerical validation, with any scientific change approved separately.
The frozen artifacts are a complete reproducible **design for review**, not
production authorization or a numerical-stability guarantee. See the external
`scientific_readiness.json` alongside the final dry-run report.

Keep full sill=1 fixed, nugget_fraction in [0,.20], and
`nugget=nugget_fraction*sill`. The fraction is **nugget/full sill**, not partial
sill. In sill-minus-nugget terminology, partial sill is `sill-nugget`. The earlier
proportional-scaling mean-prediction invariance motivates fixing absolute sill.
Measurement Z noise and nugget still describe different quantities.

## Factors, conditions and paired reference responses

Common factor order and bounds are unchanged: n_locations [12,49] via its ordinal
mapping; arrangement_beta [-8,8]; coverage [.6,1]; completeness [.6,1]; noise_z_std
[0,5]; wavelength [600,1200]; fold_steepness [.3,1.2]; fold_axis_azimuth [0,150]
degrees; tilt_x and tilt_y [-.05,.05]; stack_thickness [120,250].

RBF appends log10_smoothing [2,4] and log2_a_z [-1,1] (physical [100,10000] and
[.5,2]). OK/UK append range_spacing_ratio as calibrated above, nugget_fraction
[0,.2], log2 anisotropy Y/Z [-1,1] (physical [.5,2]), angles X/Y [-30,30] and
Z [-90,90] degrees. There are still 13 and 18 factors. Angular conventions and
interval rather than circular Morris treatment remain the v1 documented policy.

Conditions remain separate: TPS degrees 1 and 2; OK gaussian/spherical/exponential;
UK the same three variograms with regional_linear drift. Kernel, degree, drift,
variogram and realization are not fake continuous factors. Morris still uses
SALib N=100 candidates, 20 optimal trajectories, six levels, local optimization,
design seed 123; analysis uses seed 123, 1000 bootstrap resamples, 95% confidence,
scaled=false. Designs match across replicates/compatible conditions. All eight
responses are routed through the unchanged shared SALib analysis call.

Reference settings:

* RBF: same TPS degree condition, log10_smoothing=3, a_z=1, epsilon/neighbors=None.
* OK: same variogram, reference_range_ratio as calibrated, nugget_fraction=.05,
  sill=1, Y/Z scales=1, all three angles=0, neighbors=None.
* UK: same as OK and the same fixed regional_linear drift.

Candidate and reference receive the **same in-memory physical observations and
geometry**. Data hashes are checked before and after evaluations; backend-frame
tests additionally compare raw XYZ bytes. Cache identity includes method and
condition, all shared sampling/geometry inputs, persistent realizations, actual
data fingerprint, fixed reference settings, grid and extraction policy. Candidate
interpolation factors and experiment ID are excluded. Native source provenance
provides a separate cache namespace. Changing data, phase, noise, coverage,
condition or source prevents inappropriate reuse.

Each reference is independently atomically stored under an exclusive key lock.
Failed attempts remain auditable and require explicit retry. A busy or stale
lock never triggers a duplicate fit or an age-based lock deletion. Future HPC
scheduling should precompute reference catalog entries (or add verified owner
recovery) before candidates to avoid allocation spent on cache contention.
The v1 Slurm controller intentionally does not dispatch v2 envelopes.

Record absolute quality_mean_percent, lithology_match_percent, mean_rmse and
mean_mae, plus relative_rmse/mae and log_relative_rmse/mae. Ordinary raw ratios
are exactly candidate/reference. For errors >epsilon, log ratios are calculated
as log(candidate)-log(reference) for numerical stability. Epsilon is explicitly
1e-12 model-Z units. If reference<=epsilon, raw ratio is **null with a diagnostic**;
it is not silently fabricated. If either error<=epsilon, the log response is
explicitly marked regularized and uses `log(candidate+epsilon)-log(reference+epsilon)`.
The default eight-response analyzer refuses undefined raw responses and missing
or failed rows. A later decision to analyze only defined log/absolute responses
must be explicit; no row removal, score, hidden clipping or imputation is allowed.
Quality percentages are not divided by reference quality.

Relative responses isolate performance relative to a declared data-conditioned
reference; shared factors can remain influential through interpolation/data
interactions. They do not remove all geological effects or prove causal variance
shares. Preserve absolute responses and do not average different response units.
Analyze replicates separately; trajectory bootstrap is not realization uncertainty.

## Automated workload and execution boundary

| Method | Candidate evaluations | Unique references | Combined | Worker core-h | Allocated single-core h | Memory |
|---|---:|---:|---:|---:|---:|---:|
| RBF | 1680 | 1440 | 3120 | 11.3803623544 | 14.3866666667 | 900 MiB |
| OK | 3420 | 2160 | 5580 | 67.1611944067 | 75.6400000000 | 2048 MiB |
| UK | 3420 | 2160 | 5580 | 73.7348367485 | 82.4600000000 | 2048 MiB |
| Total | 8520 | 5760 | 14280 | **152.2763935096** | **172.4866666667** | |

Counts come from the frozen reference-key catalog, not this table. Each condition
and replicate has 240 unique shared data states. No candidate/reference fit
coalescing is assumed. Estimated allocation with 25% contingency is
**215.6083333333 core-hours**, using the completed CLAIX pilot means. Scientific
worker time, Slurm allocation and queue waiting remain distinct. Queue waiting
is excluded; site-specific billing, cache synchronization, new metric extraction,
changed factor extremes and retries can change actual allocation cost.

Final new artifacts are under `results/design_validation/expanded_morris_v2/`:
calibration, read-only extraction replay, test reports, and the final
`frozen_v2_final` campaign plus `dry_run_final.json`. Earlier v2 preparation
artifacts are retained if source/report bookkeeping changed; never edit hashes
to make them executable. The final manifest records all supersession reasons,
K, exact calibration, source hashes and an all-phase certificate. It and every
child manifest keep production_authorized=false and no model result JSONs.

Archival parent verification is deliberately distinct from native execution:
the exact parent manifest SHA recorded in calibration anchors every old child
identity, file hash and retained provenance, so it can be read after a commit or
OS transfer without pretending that the archived environment is current.
V2 execution independently pins the current source/environment. No historical
execution check is disabled and no old manifest is rewritten. Transfer the
complete reviewed parent archive along with the source/configuration before a
fresh native v2 preparation on another machine.

```powershell
.venv/Scripts/python.exe -B -m validation.validate_morris_v2 calibrate --parent results/design_validation/morris_calibration_submission_v1/frozen_submission_verified --output <new-calibration-directory>
.venv/Scripts/python.exe -B -m validation.validate_morris_v2 replay --output <new-replay-directory>
.venv/Scripts/python.exe -B -m thesis_AHS.execution.prepare_morris_campaign_v2 prepare --config configs/morris_expanded_schema_v2_v2.json --parent results/design_validation/morris_calibration_submission_v1/frozen_submission_verified --campaign <new-v2-freeze>
.venv/Scripts/python.exe -B -m thesis_AHS.execution.prepare_morris_campaign_v2 dry-run --campaign <new-v2-freeze> --report <new-audit.json>
.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider tests/thesis_AHS
```

The independent v2 run-by-ID command exists but requires a separately bound state
and explicit authorization. It preserves atomic per-run files, immutable attempt
journals, failed-run recording and successful-run resume. No such production
authorization or state is created here. The shared scientific adapter is used
locally and would be used remotely; no second interpolation implementation exists.

## Deferred layer-count/unequal-thickness comparison: planning only

Keep the validated analytical two-interface, cylindrical, non-overturned height
field in the main campaign. It gives independently testable parameter meanings.
Layer count changes observation/scalar/evaluation dimensionality, not just one
scalar input. With two interfaces there is only **one inter-interface gap**;
varying that gap cannot honestly be called unequal adjacent layer thickness.

After primary screening, a separate controlled comparison can consider:

| Future condition | Interface Z values for flat controls | Scalar values | Purpose/support |
|---|---|---|---|
| A | [350,550] | [1,2] | Current two-interface/equal-scalar-step baseline; supported |
| B | [250,450,650] | [1,2,3] | Three-interface equal-thickness control; evaluator extension required |
| C | [250,350,650] | [1,2,3] | Three-interface unequal gaps 100/300, same outer extent as B; extension required |

Compare B versus C to isolate unequal thickness at fixed interface count. A
versus B changes count and geometry and is not a pure count-effect estimate.
The current evaluator is explicitly hardcoded to two surfaces; neither B nor C
is an executable configuration in this revision. Only if a small generic
per-interface evaluator is later approved should this proceed. An indicative
small comparison is 3 geometry controls x RBF/OK/UK (one declared kernel,
variogram and drift condition per method) x 2 sampling counts =18 evaluations,
with up to six matched repeat checks (24 total). Bounds and controls remain
provisional until the post-screening comparison is designed. No job/configuration
for this future study is generated now. Domes, basins, hinge shape, asymmetry,
non-cylindricity and additional layers are excluded from the main v2 campaign.

## Remaining gates before production

The unit tests, source-integrity audit and design-only freeze do not replace a
new tiny compute-node numerical validation of sub-cell and paired execution.
Long-range Kriging conditioning, unbracketed scalar profiles and rare near-zero
reference errors remain explicit failure/interpretation risks. Coverage/phase
replication has only three realizations. The 3D spacing convention should be
stated in the thesis, particularly because it includes geometry/noise effects.
V2 cache-owner recovery/reference-first scheduling and selection-report envelope
integration need a separate reviewed execution step before adapting production
submission. No production authorization, source commit, push or sbatch occurs here.
