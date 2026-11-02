# Phase A: exact-count sampling for schema-v2

The historical schema-v1 pipeline remains unchanged. Its `delta` controls both
spacing and the number of grid sites, and `sampling_sigma * delta` controls XY
displacement. Grid-count transitions are an intrinsic part of that historical
sensitivity question. Its Morris, Sobol and optimization results remain valid
for those definitions and ranges; they do not isolate data amount from layout.

The new question requires separating amount, arrangement, spatial support,
borehole depth completeness and measurement error. New sampling definitions use
schema version 2. **Phase A implements sampling validation only**, not a new
geological worker, sensitivity experiment or interpolation adapter. The existing
`prepare` command explicitly refuses these definitions before creating files.
Existing schema-v1 commands and source-hash checks retain their behavior.

## Inputs and units

| Input | Type | Exact meaning |
|---|---|---|
| `n_locations` | Integer, at least 3 | Number of unique XY borehole locations, independent of support and arrangement. |
| `arrangement_beta` | Continuous, dimensionless | Signed distance-selection bias in the sequential generator below. Zero is uniform random, positive favors gaps, negative favors clusters. |
| `coverage` | Continuous, `(0,1]` | Area of a centered rectangular support window divided by domain area. This is the input, not the sample hull. |
| `completeness` | Continuous, `[0,1]` | Target fraction of boreholes observing both interfaces. The actual count is discrete. |
| `noise_z_std` | Continuous, nonnegative, model Z units | Standard deviation of independent zero-mean Gaussian vertical observation errors. |
| `master_seed` | Nonnegative integer, replication metadata | Root entropy for the named random streams. |
| `replicate_id` | Nonnegative integer, replication metadata | Reproducible stochastic realization; never a continuous SA factor. |
| `domain` | Fixed `[xmin,xmax,ymin,ymax]`, model XY units | The model rectangle, with strictly positive finite widths. |
| `candidate_count` | Fixed integer at least 2 | Uniform candidates generated at each sequential placement; an algorithm setting, not a physical factor. |
| `generator` | Fixed condition | `fixed_count_sequential_v1`, identifying this specific mathematical mapping. |
| `scenario` | Fixed condition | One of the existing `flat`, `gentle_fold`, `tight_fold` functions; none is modified. |

The diagnostic uses beta = -8, 0, 8 and candidate count 64 to exercise the
mapping. These are **illustrative validation settings, not approved scientific
factor bounds**. Sampling anisotropy, horizontal error and configurable geology
are unsupported and rejected rather than silently ignored.

## Arrangement mapping

Work in normalized support coordinates `[0,1]^2`. Choose the first site uniformly.
With `i` sites already placed, generate `K` uniform candidate positions. For each
candidate `j`, calculate distance `d_j` to its nearest existing site and the
reference spacing `ell_i = 1/sqrt(i)`. Select one candidate with probability

`p_j = exp(beta * d_j / ell_i) / sum_k exp(beta * d_k / ell_i)`.

The implementation centers log weights before exponentiation for numerical
stability. Exact coincident candidates have zero weight; if none are unique it
redraws the candidate batch, up to 100 attempts before explicit failure. There
is no deduplication that changes the requested count. Floating-point collapse
when mapping to an extremely small physical window also raises an error.

At beta = 0 the uniform candidate index is independent of distance, producing
uniform random sites (apart from the zero-probability coincidence exclusion).
Positive beta favors large gaps; negative beta favors nearby sites. Neither
sign specifies a lattice or a cluster count, and positive beta does **not**
produce a regular rectangular grid. Very large magnitudes approach selection
of the most extreme available candidate; beta effects therefore depend on K.

This is a controlled finite-candidate spatial design, not a claim to reproduce
a geological acquisition process or a particular point-process family. Its
ensemble nearest-neighbor and fill-distance trends must be checked before
selecting production ranges. Increasing beta need not improve every diagnostic
monotonically in a single realization. Candidate-count diagnostics are included
to expose algorithm dependence. Distances are isotropic in normalized support
coordinates; a nonsquare model rectangle changes the corresponding physical
distance metric. No extra sampling-anisotropy factor is introduced in Phase A.

Random draws per step do not depend on the final requested count. Holding all
other inputs fixed, the first n sites of an extended sequence are exactly the
original n sites. Changing beta or replicate may relocate sites; changing
coverage affinely maps the same normalized sequence into a different window.

## Coverage and diagnostics

For domain width W, height H and input coverage a, the centered support rectangle
has width `W*sqrt(a)` and height `H*sqrt(a)`. Sites are generated inside it, with
no reflection, rejection against the outer boundary or hidden count change.
Coverage controls support, not a prescribed convex hull or uniform observation
density. A clustered realization can have much smaller realized hull coverage.

Outputs include nominal support bounds and coverage, convex-hull area divided by
domain area, hull fraction of the support window, nearest-neighbor mean/minimum
in model units, normalized nearest-neighbor mean/minimum/sample SD, and an
approximate fill distance. Fill distance is the maximum nearest-site distance
over a 51-by-51 normalized support grid, including boundaries. It is a finite-grid
lower approximation to the true supremum, not an exact continuous fill distance
or a domain-wide extrapolation measure. The support/domain distinction must
remain visible when interpreting it. Degenerate hulls are reported as zero.

## Completeness and observation counts

For n locations and target c, let `k = floor(n*c)`. Multiplication uses the
recorded decimal representation to avoid floating-point artifacts such as
`floor(50*0.58)` becoming 28 rather than 29. Assign independent uniform random
priorities to all sites; the k lowest priorities are complete boreholes.
For fixed n, increasing c gives nested complete-site sets.

Every borehole observes the upper interface. Only complete boreholes observe
the lower interface. Counts are therefore upper = n, lower = k, total = n+k,
incomplete = n-k. Target and realized completeness k/n are both retained.
When n changes, site positions and random priorities are prefix-stable, but
previous completeness labels need not remain unchanged: exact quotas and
priority selection can promote or demote sites. No nesting claim is made for
completeness across n.

Configurations are rejected if the minimum n and c over the declared factor
space leave fewer than three complete boreholes. Observation generation also
requires at least three non-collinear normalized XY sites per interface, tested
with NumPy's default SVD rank tolerance on `[1,x,y]`. This is a necessary spatial
support screen, **not a guarantee of well-conditioned interpolation for every
future method**. Small pairwise distances remain reported rather than silently
moving or dropping sites. Broader interpolator-specific conditioning checks
belong with the future adapter integration.

## Truth, error and random streams

At the final XY locations, evaluate the unchanged analytical lower and upper
interfaces first. Require finite ordered truth. Then add
`Z_observed = Z_true + noise_z_std * standard_normal_error`.
Do not reevaluate/project noisy Z onto truth, sort interfaces or repair noise
silently. Retain true Z, error and observed Z separately. Extreme errors may
invert the observed ordering; those occurrences are explicitly counted, while
truth remains unchanged. A later model-execution policy must decide whether to
reject such observations; Phase A does not invent an unapproved noise bound.

Use independent `Generator(PCG64(SeedSequence([master_seed, replicate_id, id])))`
streams with literal IDs: arrangement 101, completeness 211, vertical noise 307.
No global generator or Python string hash is used. At each site always draw
lower and upper standard errors, including an unused lower error at incomplete
boreholes. Changing completeness cannot change errors on retained observations.
Changing noise SD scales the same errors and cannot change locations or
completeness. Changing beta does not change the priority or noise streams.
Reproduction is conditional on the recorded algorithm and dependency versions;
the diagnostic manifest records both. Noise is physical measurement error, not
an interpolation smoothing setting or Kriging nugget.

## Schema and integer design coordinates

The new stdlib-only registry distinguishes continuous/integer sampling inputs,
fixed conditions/settings, and replication metadata. Scalar `factors` are an
ordered list of `{name, bounds}` with physical bounds; `fixed` supplies every
remaining sampling input exactly once. No conceptual groups become SALib groups.
The problem builder preserves factor order and supplies a latent `[0,1]` design
coordinate for integer n with physical bounds L,U:

`n(u) = min(U, L + floor(u*(U-L+1)))`.

Each integer has equal probability for uniform latent u; u=1 maps to U. Record
both latent and physical values. Fixed n and integer bounds must be actual
integers: a value such as 25.0 is rejected. Never round then deduplicate a
Morris/Sobol design: repeated physical rows must remain in exact design order.
Integer count changes and completeness quotas create expected, explicit steps.
Future Morris designs must check physically zero integer steps; future Sobol
indices would refer to this declared discrete-uniform distribution. No v2 SA
sampler or analysis integration is implemented in this phase.

Example sampling-only definition (illustrative settings):

```json
{
  "schema_version": 2,
  "purpose": "sampling_validation",
  "experiment_id": "sampling_example",
  "conditions": {"scenario": "gentle_fold"},
  "sampling": {
    "generator": "fixed_count_sequential_v1",
    "domain": [0, 1000, 0, 1000],
    "candidate_count": 64
  },
  "replication": {"master_seed": 0, "replicate_id": 0},
  "factors": [{"name": "n_locations", "bounds": [10, 60]}],
  "fixed": {
    "arrangement_beta": 0, "coverage": 1,
    "completeness": 0.5, "noise_z_std": 0
  }
}
```

Resolve this example with `resolve_sampling_configuration(config,
{"n_locations": 0.5})`; it yields 35 locations while retaining u=0.5.
With no factors, all five controls belong in `fixed` and no design values are
needed. Interpolation settings and production sensitivity settings are outside
this sampling-only definition; the existing model worker remains schema-v1.

## Validation and compatibility

Run `python -B -m validation.validate_sampling_redesign`. It creates 18
representative cases (10/25/60 sites; beta -8/0/8; coverage 0.25/0.64/1;
completeness 0.4/0.8/1; noise SD 0/5/20; replicates 0/1/2), including a mixed
tight-fold case. Each has exact configuration JSON, site and observation CSVs,
and a headless 2D plot. `summary.csv` retains diagnostics, all counts, noise
statistics and sampling runtime. Additional sampling-only checks use 12
replicates per arrangement (36 layouts) and K=32/64/128 with four replicates
(36 layouts). **No WBGeo models or Morris/Sobol designs are run.** Existing
outputs are never overwritten; choose a fresh `--output` path for another run.

The tests exercise exact count/uniqueness, deterministic replay, nested site
sequences and completeness, independent streams, coverage containment,
ensemble arrangement effects, explicit integer mappings, rejection of invalid
inputs, truth-before-noise behavior and v1 compatibility. Existing historical
Morris/Sobol regressions remain the numerical acceptance tests. Historical
sampling, ground truth, metrics, worker, interpolation and baseline manifests
must remain byte-identical to their pre-Phase-A state.

Scientific ranges, arrangements representative of real acquisition, acceptable
noise/order inversion policy, sparse-interface conditioning and any future
anisotropy mapping remain to be justified before production experiments.

## Recorded Phase A sampling diagnostic

The representative validation completed without observation-ordering violations.
For n=25, beta=0, replicate=0, the realized domain hull fraction was 0.5160
at nominal coverage 1, 0.1290 at nominal coverage 0.25, and 0.3303 at nominal
coverage 0.64. All three retained exactly 25 sites and the same normalized layout.
For completeness 0.4 and 0.8, the same 25 sites produced respectively 10/20
lower observations and 35/45 total observations, while upper observations
remained 25. No locations were removed to represent incomplete boreholes.

Ensemble means for 40 sites and 12 replicate IDs, K=64, full nominal coverage:

| beta | Mean normalized nearest-neighbor distance | Approximate normalized fill distance | Realized hull/domain area |
|---:|---:|---:|---:|
| -8 | 0.02500 | 0.79200 | 0.12736 |
| 0 | 0.08371 | 0.29285 | 0.74692 |
| 8 | 0.12632 | 0.18281 | 0.87450 |

These validate the intended ensemble direction of the mapping, not physical
representativeness or final beta bounds. The four-replicate K check retained
the same arrangement ordering for K=32,64,128; positive-beta mean nearest-neighbor
distance was 0.12624/0.12586/0.13318 and mean fill distance was
0.17001/0.19454/0.16581. This is a small algorithm check, not evidence that
candidate-count effects have vanished. K must remain frozen and recorded in
future experiments. Full precision and individual-realization values are in
`results/scientific_validation/sampling_redesign_phase_a_v1/`.
