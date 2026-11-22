# UK Gaussian stability-boundary pilot

22 November 2026. Recommendation only; no production bounds changed.

Recommend changing the shared Kriging `nugget_fraction` interval from
`[0, 0.20]` to `[0.005, 0.20]`, retaining the original range-spacing interval.
The directly demonstrated numerical requirement is UK with a Gaussian
variogram. Applying the same lower bound to OK and the other variograms would
be a deliberate policy to preserve a common screened parameter space, not a
claim that those other conditions failed. A UK-Gaussian-only restriction is
the minimum condition-specific change if maintaining zero nugget elsewhere
is scientifically important; its sensitivity domain would differ accordingly.

`0.005` is the smallest positive value tested, not a mathematical minimum.
There is no evidence here requiring `0.01`, `0.02`, or a simultaneous range cut.

## Exact states and controls

Authoritative input: `results/design_validation/expanded_morris_v2/conditioning/flagged_states.json`.
SHA256: `94c92928d49bc81ccb31b34e95fda9a07209dbe07f7c7f7d581317858f1d7a47`.

All five states use UK Gaussian, regional-linear drift, full sill 1,
neighbors=None, master seed 0 and replicate 0. Grid: 50 x 50 x 50 on
`[0,1000]^3`; interface tolerance: 10; extraction: `linear_crossing_v2`, with
strict failure for unbracketed columns. No solver, observations, jitter,
sampling, geometry or extraction rules were changed.

| State | Source run | Spacing state | Scaling y,z | Angles x,y,z (degrees) | Locations / structural observations | Original physical range |
|---|---:|---|---|---|---|---:|
| 1 | 20 | minimum | 1,1 | 0,0,0 | 42 / 80 | 292.10977416845185 |
| 2 | 20 | minimum | 0.5,2 | -30,30,90 | 42 / 80 | 292.10977416845185 |
| 3 | 20 | minimum | 2,0.5 | 30,-30,-90 | 42 / 80 | 292.10977416845185 |
| 4 | 68 | median | 1,1 | 0,0,0 | 49 / 86 | 1202.9385944109401 |
| 5 | 68 | median | 0.5,2 | -30,30,90 | 49 / 86 | 1202.9385944109401 |

The source experiment is
`expanded_morris_schema_v2_v1_ok_gaussian_rep0`, used only as the archived
source of matched sampling/geometry coordinates. The actual pilot method is
UK, exactly as declared in each flagged record. No old prepared experiment
was executed. Current native v2 provenance was checked before execution.

| Shared data input | States 1–3 | States 4–5 |
|---|---:|---:|
| arrangement_beta | -8 | -1.5999999999999996 |
| coverage | 0.6799999999999999 | 1 |
| completeness | 0.92 | 0.76 |
| noise_z_std | 0 | 5 |
| wavelength | 600 | 1080 |
| fold_steepness | 0.48 | 0.30 |
| fold_axis_azimuth | 150 | 90 |
| tilt_x | -0.03 | -0.03 |
| tilt_y | -0.03 | 0.030000000000000013 |
| stack_thickness | 146 | 172 |

Every fit retains the exact realization metadata:
`coverage_offset_u_x=0.8973149012906633`,
`coverage_offset_u_y=0.6507855963651349`, and
`fold_phase_fraction=0.7447591526283225`. Candidate count remains 64.
The analytical base elevation, origin and domain are unchanged.

The reconstructed observation SHA256 was required to equal the saved spacing
calibration SHA256 before any fit. The same in-memory geometry and observations
were reused for all variants/repeats of each state, with an observation hash
check after every fit. States 1–3 share observation hash
`a6e87ebc05d01f9e90fccb8d788e3d7d2ae4c07b8c7dd321b57fcf671ce34435`.
The second data state's exact hash is retained in all state-4/state-5 JSONs.

## Variant definitions

The six saved range-ratio levels are:

`[4.342494230720458, 6.947990769152733, 9.553487307585009, 12.158983846017282, 14.76448038444956, 17.369976922881833]`.

The next lower value was selected directly from the frozen design, with no
invented intermediate level or silent rounding. Its physical ranges are
approximately 248.293308043184 and 1022.49780524930 in the two data states.

| Variant ID | Nugget fraction | Range ratio |
|---|---:|---:|
| original | 0 | 17.369976922881833 |
| nugget_005 | 0.005 | 17.369976922881833 |
| nugget_010 | 0.01 | 17.369976922881833 |
| nugget_020 | 0.02 | 17.369976922881833 |
| range_lower | 0 | 14.76448038444956 |
| combined_005 | 0.005 | 14.76448038444956 |

Each state/variant was fitted twice: **5 x 6 x 2 = 60 actual WBGeo fits**.
No paired reference fits were added. Additional matrix-only diagnostics are
not geological fits.

## Outcomes and numerical reliability

All 60 solves returned finite scalar fields; 58/60 strict metric evaluations
succeeded. Original state 5 failed in both repeats: 110 of 2500 upper-interface
columns had no bracketed crossing; the lower interface had none missing.
The column indices and multiple-crossing diagnostics are retained in both
failure JSONs. No nearest-grid fallback or missing-column dropping was used.
Its complete RMSE/MAE/interface-quality responses are therefore undefined.
The independent volumetric lithology metric remains defined and is recorded
separately in `supplemental_volumetric_metrics.json`.

| Variant | Full-rank states | Successful solves | Successful strict metrics | Actual execute-matrix condition range |
|---|---:|---:|---:|---:|
| original | 0/5 | 10/10 | 8/10 | 8.21222e13 – 2.82548e15 |
| nugget_005 | 5/5 | 10/10 | 10/10 | 1.62847e6 – 1.99177e6 |
| nugget_010 | 5/5 | 10/10 | 10/10 | 8.14248e5 – 9.95887e5 |
| nugget_020 | 5/5 | 10/10 | 10/10 | 4.07135e5 – 4.97948e5 |
| range_lower | 3/5 | 10/10 | 10/10 | 9.75969e12 – 4.45199e14 |
| combined_005 | 5/5 | 10/10 | 10/10 | 1.62912e6 – 1.99211e6 |

Ranks/conditions in the comparison table are measured from the **actual UK
execute matrix**, observed and returned unchanged. The standard numerical-rank
threshold is `s_max * matrix_size * machine_epsilon`, matching the earlier
conditioning probe. Raw augmented-system condition numbers depend on coordinate
and drift units. Small changes from the earlier matrix-only condition estimates
at near-singular precision do not change the rank conclusions.

Every one of the 30 repeat pairs reproduced its scalar array exactly:
maximum absolute difference **0**. All 29 pairs with complete metrics reproduced
every metric exactly, also difference **0**. The remaining pair reproduced the
same strict extraction failure. The documented tolerance is `atol=1e-8`,
`rtol=1e-8`, matching the formal CLAIX numerical comparison; observed equality
is stronger. Exact local repeats do not establish numerical accuracy or
cross-platform stability.

To distinguish replay from numerical reliability, the unperturbed probe
matrices were also reassembled and inverted using `scipy.linalg.inv`, the same
inversion function as the unchanged installed UK vectorized backend. This is
an algebraic diagnostic, with zero additional model fits. No observations,
solver inputs or returned predictions were modified. Diagnostics use the
original observation-order probe matrices, separately identified from the
actual execute-matrix diagnostics.

| State | Original ||inv(A) A - I|| infinity | Nugget 0.005 | Lower range only |
|---|---:|---:|---:|
| 1 | 0.0176005 | 2.89789e-10 | 0.00373021 |
| 2 | 0.159277 | 2.53489e-10 | 0.00772547 |
| 3 | 0.00458519 | 2.55074e-10 | 0.000411399 |
| 4 | 0.00439837 | 1.98057e-10 | 0.000588594 |
| 5 | 0.00288850 | 3.14345e-10 | 0.000913148 |

Both left/right residuals and full precision values are in
`matrix_inverse_residuals.csv/json`. These raw residuals are scale-dependent
diagnostics, not response-error bounds. Together with loss of numerical rank
and the actual extraction failure, they do not support retaining zero nugget
for UK Gaussian production merely because exact repeats agree. No test here
perturbs the observations or measures response sensitivity to such perturbation.

Recorded warnings comprise the expected ignored-orientation warning on all
60 UK calls and 13 Matplotlib/Pyparsing deprecation warnings during initial
imports. There were no solver exceptions or solver-specific warnings. Startup
messages about optional unavailable Surfe/LoopProjectFile backends are also
retained in the execution log; those backends were not used.

## Scientific decision

The upper-range, zero-nugget corner is unsuitable for production under the
current solver and strict evaluation contract. Positive nugget 0.005 alone
resolves all tested rank flags and evaluation failures. Range reduction alone
leaves states 1 and 2 rank-deficient and all five with relatively poor inverse
consistency. Both changes are therefore unnecessary; prefer the nugget change.

This is a covariance-model restriction, not numerical jitter. A nugget fraction
of 0.005 is 0.5% of fixed full sill 1; it is not partial sill and does not modify
the observational noise realization. Partial sill is `sill - nugget`.

The change does not uniformly improve geological quality. In the noise-free
states 1–3, nugget 0.005 increases RMSE relative to the originals. In noisy state
4, RMSE decreases from about 180.545 to 6.147. These differences include a real
change in regularization and must not all be attributed to floating-point
error. Selection here concerns a numerically defensible screening domain,
not maximizing quality on these five cases.

With shared Kriging bounds, the proposed six nugget levels would be
`[0.005, 0.044, 0.083, 0.122, 0.161, 0.20]`. Factor count/order remain unchanged;
the interval width changes from 0.20 to 0.195 and exact zero-nugget interpolation
is excluded. A future Morris analysis would be conditional on that revised
scientific space. Values below 0.005 were not tested.

## Campaign consequences, not executed

Approval of a bound change requires a new provenance-consistent **24-experiment
freeze**, preserving the existing freeze. For a shared OK/UK bound change,
18 Kriging physical designs change; the six RBF numerical designs need not
change. The normalized Morris coordinates, order, seed and trajectory count
can remain matched. Existing frozen manifests cannot simply be edited.

The geometry/sampling states and fixed reference settings remain the same.
Candidate interpolation values are excluded from reference keys, so changing
only this bound does not add reference states. No campaign was regenerated to
produce these counts; they follow from the unchanged design structure and
existing validated reference catalog.

| Method | Candidates | Unique references | Combined |
|---|---:|---:|---:|
| RBF | 1680 | 1440 | 3120 |
| OK | 3420 | 2160 | 5580 |
| UK | 3420 | 2160 | 5580 |
| Total | 8520 | 5760 | 14280 |

Projected campaign costs remain 152.27639350957 worker core-hours,
172.486666666667 allocated single-core hours, and 215.608333333333 allocated
core-hours with 25% contingency. These retain the earlier CLAIX pilot calibration;
the local boundary pilot does not replace it. Queue waiting is excluded.
Kriging memory remains 2048 MiB with one CPU; RBF remains 900 MiB with one CPU.

The 60 local fits consumed a summed 124.733605599 seconds and elapsed
128.641898 seconds from the first fit start to the last fit finish. First-fit
runtime includes lazy backend imports. Threads were fixed at one and plotting
was headless. Validation fits are separate from planned campaign evaluations.

## Files, tests, limitations and integrity

New source: `validation/validate_uk_stability_v2.py`,
`tests/thesis_AHS/test_uk_stability_v2.py`, and this report. No pre-existing
source/configuration files were modified. New generated outputs are isolated
under `results/design_validation/expanded_morris_v2/targeted_stability_pilot/`:

- `pilot_plan.json`: exact flags, variants, grid, tolerance and provenance;
- `fits/*.json`: 60 independent fit records, including two extraction failures;
- `arrays/*.npz`: 60 scalar/lithology artifacts;
- `comparison.csv`: exact original-versus-variant differences;
- `comparison_complete.csv`: comparisons plus independent volumetric metrics and inverse diagnostics;
- `fit_results.json`, `summary.json`, `execution.log`;
- `matrix_inverse_residuals.csv/json`, `supplemental_volumetric_metrics.json`;
- `conditioning_decision.json`: recommendation only, no authorization;
- `focused_tests.xml`, `integrity_before.json`, `integrity_after.json`.

The 17 focused harness tests passed before execution. The combined pilot,
sub-cell and v2 campaign compatibility tests then passed: **96 passed**.
Tests use matrix-only checks or mocked failures; they add no geological fits.
The complete thesis suite was not required or rerun for this isolated harness.

The integrity inventory checks 11,859 pre-existing scientific source,
configuration and result files: zero changes. Existing baseline/hash manifests,
historical fixtures/results and both campaign freezes remain intact. No commit,
push, production-bound edit, campaign regeneration or Slurm submission occurred.

This pilot resolves the five reported flags, not every possible joint state.
Re-freezing, design validation and renewed readiness review remain necessary
after any approved bound change. The current production authorization remains
false. No new scientific study or production execution is authorized by this
report.

## Full per-state comparison

The first repeat is shown; the second is identical. Error metrics use model-Z
units. Percentage differences in `comparison_complete.csv` are percentage
points. Undefined values are explicit strict extraction failures.

| State | Variant | Rank/size | Condition | RMSE | MAE | Interface % | Lithology % | Max abs scalar |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | original | 82/84 | 4.74069e+14 | 24.352 | 16.7961 | 48.74 | 96.5968 | 5.11978 |
| 1 | nugget_005 | 84/84 | 1.88927e+06 | 34.6197 | 25.0147 | 40.52 | 95.0424 | 5.20901 |
| 1 | nugget_010 | 84/84 | 944642 | 36.432 | 26.5792 | 37.82 | 94.7176 | 5.21749 |
| 1 | nugget_020 | 84/84 | 472326 | 37.985 | 27.9997 | 34.98 | 94.4352 | 5.22578 |
| 1 | range_lower | 83/84 | 7.04201e+13 | 28.8063 | 20.392 | 44.16 | 95.936 | 5.09194 |
| 1 | combined_005 | 84/84 | 1.88965e+06 | 35.8642 | 26.6255 | 36.28 | 94.7008 | 5.15344 |
| 2 | original | 80/84 | 2.82548e+15 | 29.968 | 20.6759 | 45.74 | 95.8816 | 5.1165 |
| 2 | nugget_005 | 84/84 | 1.87798e+06 | 41.1094 | 30.4371 | 34.7 | 93.9728 | 5.08904 |
| 2 | nugget_010 | 84/84 | 938995 | 40.9849 | 30.4708 | 34.06 | 93.9352 | 5.06644 |
| 2 | nugget_020 | 84/84 | 469502 | 41.2604 | 30.8658 | 33.4 | 93.848 | 5.04877 |
| 2 | range_lower | 83/84 | 4.45199e+14 | 40.3646 | 29.2652 | 37.96 | 94.1632 | 5.14044 |
| 2 | combined_005 | 84/84 | 1.87825e+06 | 44.2431 | 33.5591 | 30.86 | 93.3704 | 5.08093 |
| 3 | original | 83/84 | 8.21222e+13 | 28.0785 | 20.5418 | 40.1 | 95.9 | 5.30101 |
| 3 | nugget_005 | 84/84 | 1.99177e+06 | 32.0258 | 24.2994 | 34.28 | 95.1696 | 5.27002 |
| 3 | nugget_010 | 84/84 | 995887 | 32.1242 | 24.5366 | 32.88 | 95.1144 | 5.26218 |
| 3 | nugget_020 | 84/84 | 497948 | 32.3246 | 24.8641 | 32.34 | 95.0768 | 5.25506 |
| 3 | range_lower | 84/84 | 9.75969e+12 | 35.4807 | 26.1612 | 37.6 | 94.8096 | 5.29885 |
| 3 | combined_005 | 84/84 | 1.99211e+06 | 34.44 | 26.3248 | 32.26 | 94.7496 | 5.25149 |
| 4 | original | 88/90 | 1.08462e+14 | 180.545 | 132.466 | 26.12 | 18.6072 | 48.9832 |
| 4 | nugget_005 | 90/90 | 1.62847e+06 | 6.14708 | 3.82427 | 91.58 | 99.2104 | 4.67871 |
| 4 | nugget_010 | 90/90 | 814248 | 6.43422 | 4.1405 | 90.02 | 99.1536 | 4.7496 |
| 4 | nugget_020 | 90/90 | 407135 | 6.55662 | 4.41288 | 88.2 | 99.0928 | 4.78303 |
| 4 | range_lower | 90/90 | 1.46619e+13 | 179.449 | 129.509 | 26.66 | 18.78 | 35.3725 |
| 4 | combined_005 | 90/90 | 1.62912e+06 | 4.70773 | 3.19123 | 93.84 | 99.3624 | 4.56016 |
| 5 | original | 89/90 | 2.04745e+14 | undefined | undefined | undefined | 21.464 | 36.9289 |
| 5 | nugget_005 | 90/90 | 1.7447e+06 | 6.86478 | 4.22373 | 88.82 | 99.1608 | 4.59995 |
| 5 | nugget_010 | 90/90 | 872357 | 6.61124 | 4.13346 | 89.34 | 99.168 | 4.61437 |
| 5 | nugget_020 | 90/90 | 436188 | 6.33364 | 4.06281 | 89.08 | 99.192 | 4.6233 |
| 5 | range_lower | 90/90 | 2.35323e+13 | 189.111 | 140.771 | 22 | 18.3336 | 28.6606 |
| 5 | combined_005 | 90/90 | 1.74523e+06 | 5.71724 | 3.74817 | 90.7 | 99.2584 | 4.50549 |
