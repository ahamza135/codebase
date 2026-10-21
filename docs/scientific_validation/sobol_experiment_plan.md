# Sobol experiment plan and Phase 7A validation

Phase 7A implements and validates generic support. The two proposed production
configurations are inputs only: this phase does not prepare or execute the
4,096 geological evaluations. Morris remains the screening evidence; Sobol
quantifies variance contributions within the revised admissible factor space.

## Scientific question and distributions

The ordered, independent factors are:

| Design-space factor | Distribution | Physical meaning |
| --- | --- | --- |
| delta | Uniform [150, 300] | XY regular-grid spacing; also changes observation count |
| sampling_sigma | Uniform [0, 0.40] | Displacement standard deviation divided by delta |
| log10_smoothing | Uniform [2, 3.5] | Physical smoothing = 10 ** log10_smoothing |

Thus smoothing is log-uniform on [100, 3162.2776601683795], not uniform in physical
space. Uniformity is a stated experimental weighting, not an empirical prior
estimated from field data. Primitive design factors are independent even though
the derived displacement standard deviation is sampling_sigma * delta.

Both gentle_fold and tight_fold will receive the same full design, analyzed
separately. Interface match remains the primary geometric response; lithology
match, mean RMSE and mean MAE remain supporting responses. RBF,
thin_plate_spline, epsilon=None, neighbors=None, sampling seed=0, grid,
tolerance, ground truth, structural ordering and metric definitions are fixed.
Smoothing remains included to quantify possible interactions despite its weak
revised Morris screening result. Historical Morris configurations, fixtures and
results are retained unchanged.

## Sampling, estimators and cost

The installed reference environment has SALib 1.5.1. The pipeline uses
`SALib.sample.sobol.sample` with scramble=true, skip_values=0 and seed=123,
then `SALib.analyze.sobol.analyze`, serial numerical analysis, 1,000 bootstrap
resamples, confidence level=0.95 and analysis seed=123. It does not use the
deprecated Saltelli sampler or implement another estimator. Inspectable
references are the SALib 1.5.1 [sampler source](https://github.com/SALib/SALib/blob/v1.5.1/src/SALib/sample/sobol.py)
and [analyzer source](https://github.com/SALib/SALib/blob/v1.5.1/src/SALib/analyze/sobol.py).

S1 measures first-order variance contributions; ST includes every interaction
containing the factor; S2 isolates a pair's interaction contribution. ST-S1
describes aggregate interaction participation, not exclusively pairwise effects.
Second-order sampling is enabled because there are only three factors and the
tight-fold Morris results motivate investigating sign-changing/interaction
behavior. Morris sigma alone did not prove interactions.

For D factors, first/total-only cost is N(D+2); with second order it is
N(2D+2). For D=3 these are 5N and 8N respectively:

| Base N | First/total only, per scenario | With second order, per scenario | Second order, both scenarios |
| ---: | ---: | ---: | ---: |
| 64 | 320 | 512 | 1,024 |
| 128 | 640 | 1,024 | 2,048 |
| 256 | 1,280 | 2,048 | 4,096 |
| 512 | 2,560 | 4,096 | 8,192 |

N=256 is the initial production size, balancing thesis workload and an initial
convergence assessment. It is not a claim of adequate precision before seeing
the results. N=512 is conditional, not committed. Powers of two retain Sobol
sequence balance. Configuration rejects non-power-of-two base sizes.

Each second-order block preserves the exact order
`A, AB_delta, AB_sampling_sigma, AB_log10_smoothing,
BA_delta, BA_sampling_sigma, BA_log10_smoothing, B`.
AB_j copies A with B's j coordinate; BA_j copies B with A's j coordinate.
Validation checks every hybrid, finite coordinates, bounds, shape and ordered
run IDs, beyond checking row count. Fixed inactive registry parameters remain
fixed and do not increase design dimensionality. Grouped/dependent factors and
alternative distributions are outside this phase's configuration schema.

## Convergence and decision rule

Final analysis requires every expected successful row in design order. It first
validates the full experiment; only then does it analyze the first 8*64,
8*128 and 8*256 rows of the frozen N=256 design. These are complete base-point
prefixes, not arbitrary subsets of completed tasks. No model evaluations are
repeated for these diagnostics. SALib 1.5.1 / SciPy in the reference environment
produce exactly matching prefixes for N=64/128/256/512 with identical seeds,
bounds, ordering, scrambling and zero skips; tests enforce that property.

Evaluate all four responses, prioritizing interface match. Before production,
use these practical thesis targets, to be reviewed against the scientific
question rather than treated as a convergence theorem:

- Compare N=128 to N=256: absolute S1/ST changes should be <=0.05 for every
  factor. Stable numerical order is useful, but near-ties within uncertainty
  should not be forced into a robust ranking.
- Aim for 95% bootstrap half-width <=0.10 for important S1/ST indices and any
  S2 proposed for interpretation. S2 of apparent size >=0.05 should also change
  by <=0.05 between the last two prefixes before making a pairwise claim.
- A claim that smoothing is negligible needs stronger evidence: an ST upper
  confidence endpoint <=0.05 and stability across the last two prefixes.
  Otherwise retain uncertainty rather than declaring no effect.
- Escalate to N=512 if important effects fail these stability/precision targets,
  interpretation depends on unresolved ranks or interactions, or responses
  produce persistent materially inadmissible estimates. Tiny negative estimates
  around zero alone do not mandate escalation. Escalation may be required for
  one scenario even if the other is stable.

Bootstrap intervals are SALib confidence half-widths, not independent scramble
replicates or guarantees of quasi-Monte Carlo integration error. Nested estimates
are correlated. Inspect trend, interval widths and scientific robustness together.
If instability persists at N=512, report it; independent scrambles would require
separate approval and additional evaluations.

A future N=512 experiment must be separately frozen with unchanged settings and
a distinct experiment identity/output directory. Verify exact shared-prefix
equality and scientific/environment provenance first. This phase verifies
nesting but does not implement reuse of existing JSON records across identities:
their experiment fingerprints intentionally differ. Do not copy N=256 JSONs
unchanged into N=512, edit a frozen design, or regenerate a design in a task.
Any later reuse requires an explicit validated import with source hashes and
provenance. If safe prefix reuse is approved, extension requires 2,048 new
evaluations per extended scenario; otherwise a fresh N=512 execution requires
4,096 per scenario.

## Execution and reporting

The existing workflow is unchanged:
`prepare -> run_single_case / run_local / optional array -> merge_results -> analyze_results`.
Method-aware preparation freezes the registry-derived problem, configuration,
ordered design and existing provenance/fingerprint. `run_single_case` never
samples or analyzes a sensitivity design; it invokes the same evaluate_case
locally, remotely or under a scheduler. One task writes one independent JSON.
Many jobs must never write a shared mutable runs.csv. Missing/failed IDs are
inspected and retried through the existing commands. Merge orders by design,
and neither merge nor analysis drops/imputes missing responses.

The Sobol analysis command writes:

- analysis/sobol_indices.csv: S1, S1_conf, ST, ST_conf, ST_minus_S1, status/reason.
- analysis/sobol_interactions.csv: unique pairs, S2 and S2_conf, status/reason.
- analysis/sobol_rankings.csv: separate S1/ST ranks, primary display order by ST.
- analysis/sobol_convergence.csv: complete-prefix S1/ST/S2, confidence half-widths
  and signed changes from the preceding prefix; the first change is undefined.
- Existing response summary, best/worst configurations, execution summary and
  human-readable summary.txt, reused without modifying Morris reporting.

For each response, saved Agg figures show S1/ST grouped bars with intervals,
signed S2 heatmaps with confidence half-widths, ST-S1 participation and convergence
panels. No plotting windows open. Undefined estimates are labeled and omitted
from plotted values, not drawn as zero.

Indices and interval endpoints are never clipped or normalized by their maximum.
Finite negative S1/S2 estimates are retained. Constant response variance makes
indices undefined; CSV values are blank with an explicit reason and ranks are
undefined. Zero variance among sampled A/B base values is also flagged safely.
Numerical ranks are not statistical separation. Compare Sobol with Morris as
complementary variance attribution and elementary-effect screening under the
same revised bounds; do not compare Morris relative importance to Sobol as if
both were variance shares.

## Methodological and environment limitations

Sampling seed=0 is reset in each scientific case, retaining deterministic
perturbations. These indices are conditional on that spatial perturbation
realization. They do not integrate over random seeds or measurement noise. The
existing rule recomputes Z analytically after XY perturbation; it is unchanged.

Delta changes grid counts discretely. The response can jump when an observation
row/column appears or disappears; larger N may be needed. Uniform spacing is
not uniform observation count or acquisition cost. As counts change, the same
seed does not necessarily keep a one-to-one spatial correspondence.

Tight folds remain difficult to sample. In particular, delta=300 with zero
perturbation has a documented aliasing limitation. The exact corner has zero
probability under continuous uniforms, but nearby poorly sampled configurations
can affect the variance. Do not attribute all degradation there to smoothing
or interpret fixed-seed results as universally applicable to field geology.

Cluster preflight and representative regression are still required. Existing
local metadata/version inconsistencies are not corrected here. Preserve the
working versions; do not auto-install or upgrade. Array size limits, filesystem
locking/atomic rename behavior and BLAS/platform numerical reproducibility need
real-cluster checks. The current shell maps task IDs directly to run IDs; an
array containing run ID 2048 needs a scheduler configuration that permits that
index, otherwise split submissions into allowed explicit ID ranges.

## Analytical validation protocol

Independent U_i ~ Uniform(0,1):

| Function | S1 | ST | Nonzero S2 |
| --- | --- | --- | --- |
| U1 + 2 U2 + 3 U3 | [1,4,9]/14 | [1,4,9]/14 | none |
| U1 + 2 U2 | [1,4,0]/5 | [1,4,0]/5 | none; U3 is null |
| U1 U2 | [3/7,3/7,0] | [4/7,4/7,0] | S2_12 = 1/7 |

For the product, total variance is 7/144, each main-effect variance is 1/48
and interaction variance is 1/144. SALib estimates are tested against these
population expectations at analytical N=4096, absolute tolerance 0.02 and
relative tolerance zero. This is an uncertainty-aware numerical check, not
1e-12 agreement with a population quantity. Fixed-seed repeats and nested
design/prefix comparisons are checked exactly. Further tests cover undefined
constant responses, negative finite estimates, corrupt hybrids, missing/failed
rows, method dispatch, report generation, headless figures, and shuffled mock
execution/resume through the unchanged independent worker interface.

Only analytical data and existing regression tests are evaluated in Phase 7A.
No production geological Sobol design is prepared or executed.

### Observed analytical checks in the current environment

At N=4096 (analytical evaluations only), maximum absolute errors across factors
or pairs were:

| Function | S1 error | ST error | S2 error |
| --- | ---: | ---: | ---: |
| Additive | 0.000100780 | 0.000100780 | 0.000000818 |
| Null-factor | 0.000001259 | 0.000000115 | 0.000002289 |
| Product interaction | 0.001165627 | 0.000176274 | 0.001164526 |

All are below the predeclared 0.02 absolute tolerance. Null-factor S1/ST were
zero in these examples. Finite negative S2 estimates near zero were retained.

The separate prefix demonstration used f(U)=U1*U2+0.1*U3, the configured design
and analysis seeds 123, and 1,000 bootstrap resamples:

| Base N | S1 (U1, U2, U3) | ST (U1, U2, U3) | S2_12 |
| ---: | --- | --- | ---: |
| 64 | [0.417937, 0.249047, 0.026240] | [0.518943, 0.429425, 0.018361] | 0.135653 |
| 128 | [0.424421, 0.390202, 0.024548] | [0.531681, 0.537807, 0.016709] | 0.127001 |
| 256 | [0.422349, 0.415202, 0.018793] | [0.555071, 0.565599, 0.016826] | 0.144800 |

At N=256 the S2_12 confidence half-width was approximately 0.218223. This
demonstrates reporting and prefix reuse, not adequate interaction precision at
N=256. No geological adequacy conclusion follows from the analytical example.
Exact equality between prefix estimates and separately generated matching
smaller analytical designs is tested, including confidence half-widths.

Morris regression reanalysis using saved values (no geological reruns) differed
from the stored statistics by at most 3.552714e-15; relative-importance differences
were at most 1.110223e-16, both within the historical 1e-12 absolute tolerance.
