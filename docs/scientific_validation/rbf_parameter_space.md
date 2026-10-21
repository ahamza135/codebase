# Phase 6A: RBF parameter-space validation

This diagnostic changes no pipeline architecture, historical configuration,
ground truth, grid, sampling implementation, metrics, seeds or dependencies.
The supervisor's concern is that the historical upper smoothing values suppress
fold geometry, making sensitivity estimates describe unrealistic reconstructions.
The initial candidate is log10_smoothing [2, 4], versus historical [2, 5].
No revised Morris configuration will be created before reviewing the evidence.

## RBF audit

The observed environment uses SciPy 1.13.0 and SALib 1.5.1. WBGeo calls
`scipy.interpolate.RBFInterpolator` on XYZ locations and formation scalar values,
not on XY coordinates with elevation as the response. Orientations are not used
by this RBF implementation. Coordinates retain their existing scale.

| Parameter | Type | Exposure and relevance |
| --- | --- | --- |
| kernel | categorical | Exposed by WBGeo and configuration; thin_plate_spline stays fixed. |
| smoothing | continuous; logarithmic design coordinate | Exposed as a scalar; the registry transforms log10_smoothing using 10**value. |
| epsilon | positive continuous, potentially logarithmic | Exposed; None resolves to 1 for TPS. Its effect is coupled to smoothing rather than an independent TPS shape control, so it stays fixed. |
| neighbors | integer/discrete, or None | Exposed; None uses all observations. Local fits change the formulation and need adequate 3D polynomial support. The present 32-98 constraints do not require this approximation. |
| degree | integer/discrete | Not exposed by WBGeo. SciPy's default is 1 for TPS, its minimum recommended degree. It remains unchanged. |
| per-observation smoothing | continuous vector | Supported by SciPy but not the scalar WBGeo parameter container; no weighting or measurement-noise model is introduced. |

The eight kernels in the installed SciPy version are linear, thin_plate_spline,
cubic, quintic, multiquadric, inverse_multiquadric, inverse_quadratic and gaussian.
Changing kernel is a categorical formulation comparison, not a continuous Morris
factor. Degree would require changes to WBGeo and configuration/worker contracts;
that is outside this diagnostic. Large smoothing tends toward the polynomial
component, explaining planar interfaces when degree is 1. Explicit epsilon values
are not literally ignored: for TPS they rescale the smoothing effect. The earlier
zero-effect epsilon screening does not establish invariance for arbitrary ranges.

Sources: [SciPy 1.13.0 RBFInterpolator](https://docs.scipy.org/doc/scipy-1.13.0/reference/generated/scipy.interpolate.RBFInterpolator.html),
`core/structural_modeling_components/interpolator_functions/radial_basis_function.py`,
`core/structural_modeling_components/interpolator_functions/interpolator_parameters.py`
and `thesis_AHS/interpolation.py`.

## Historical evidence

The saved `results/phase2_smoothing_diagnostic/smoothing_diagnostic_summary.csv`
holds gentle_fold, delta 200, sampling_sigma 0.2 and seed 0 fixed:

| Smoothing | Interface match (%) | Lithology match (%) | Mean RMSE | Mean MAE |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 97.36 | 99.6656 | 6.1936 | 5.4843 |
| 100 | 97.34 | 99.6608 | 6.1969 | 5.4864 |
| 1,000 | 97.58 | 99.6408 | 6.1925 | 5.4837 |
| 10,000 | 98.02 | 99.4648 | 6.2598 | 5.5260 |
| 100,000 | 71.94 | 97.9064 | 10.9656 | 9.0289 |
| 1,000,000 | 17.96 | 94.3544 | 31.1606 | 26.8835 |

This brackets strong degradation between 10,000 and 100,000 for one sampling
condition. The final Morris designs include six smoothing steps reaching 100,000;
these account for 89.61% and 92.88% of the summed absolute interface-match
smoothing elementary effects in gentle_fold and tight_fold. These percentages
are arithmetic contributions to the screening statistic, not explained variance.
Matched cases also show tighter folds deteriorating at 10,000. Marginal averages
over different delta conditions are not controlled smoothing comparisons.

The historical [2, 5] configurations and regression fixtures remain an immutable
record of that question and its refactor validation. They are not an endorsement
of that range for future science. The original diagnostic folder includes older
plots and its script header lists an older sweep; use the saved CSV/configuration
and smoothing-specific filenames when identifying the evidence.

## Controlled protocol and predeclared criteria

Run the existing `evaluate_case(..., include_artifacts=True)` for both scenarios,
with `(delta, sampling_sigma)` equal to `(150, 0)`,
`(200, 0.2666666666666667)` and `(300, 0)`. Test smoothing 1,000,
3,162.2776601683795 and 10,000: 18 WBGeo evaluations. Load the corresponding
historical configuration to retain seed 0, TPS, epsilon=None, neighbors=None,
extent [0,1000] in each dimension, 50x50x50 cells and interface tolerance 10.
The specified sigma literal differs from the historical repeating-third value
by about one floating-point unit; record it exactly rather than silently rounding.

Save every original metric, parameter value, sample count, model-call runtime,
surface arrays, observations and orientations. Save 18 noninteractive 2D figures
and 12 low/high 3D figures. Runtime covers the worker call, not plotting; the first
call includes lazy WBGeo imports. A fresh output directory prevents overwriting.

Additional diagnostics fit each extracted interface jointly to a plane plus
sine/cosine terms at the known wavelength. Report harmonic amplitude relative to
ground truth and phase error. These support inspection of flattening; they do not
replace or modify the established metrics. The existing nearest-Z extraction
quantizes surfaces to 20-unit cells, so small changes can be masked and visible
stairs alone do not establish over-smoothing.

The following thresholds are declared before execution. They are transparent
screening choices for this thesis, not externally established geological limits:

1. Compare each candidate only to smoothing 1,000 within the same scenario,
   delta, sigma and seed.
2. Reject it as a common bound if any nonaliased condition loses more than 10%
   of the fitted amplitude of either interface, loses more than 10 percentage
   points of interface match, or increases mean RMSE by more than 20%.
3. As a separate absolute shape screen, require each interface's harmonic
   amplitude to be 80-120% of ground truth and absolute phase error <=15 degrees.
   Passing this screen is not a claim of accurate recovery within tolerance.
4. Accept 10,000 as a common bound only if all five nonaliased conditions pass
   both screens, supported by visual review. If it fails, assess 3,162.28 by the
   same criteria. Do not tune thresholds after seeing the results.
5. This small diagnostic covers selected conditions and one seed, not every
   point of a continuous parameter space. Any recommendation remains conditional
   on this evidence and should not be described as a universal optimum.

For tight_fold with delta 300 and sigma 0, observations lie at sine-wave zeros
(wavelength 600, X=0,300,600,900). The fold is absent from the observations.
Flag all three cases as sampling-aliased, show their results, and exclude them
from smoothing-bound acceptance. A flat reconstruction here cannot be attributed
to smoothing alone. Other sampling limitations also remain possible.

Command from the repository root, using the existing environment:

```powershell
& .venv/Scripts/python.exe -B -m validation.validate_rbf_smoothing
```

Outputs go to `results/scientific_validation/phase6a_smoothing/`. Its manifest
records the protocol, criteria, exact source/version provenance and frozen source
configurations. JSON and NPZ files are per case; the final summary is a CSV.
This is a controlled diagnostic, not a new Morris experiment or execution engine.

## Independent analytical Morris check

SALib 1.5.1 supplies trajectories, elementary effects, mu, mu_star, sample sigma
and bootstrap mu_star_conf. The project supplies parameter mapping, geological
responses, input validation, storage, ranking, relative normalization and reports.
`scaled=False`, four levels, seed 123 and 1,000 resamples at 95% confidence remain.

For normalized design coordinates, use f=5+u1+10*u2-0.1*u3. The exact elementary
effects are [1,10,-0.1], so mu_star=[1,10,0.1], sigma=0, confidence widths=0 and
relative importance=[0.1,1,0.01]. A null-factor function drops the u3 term.
For g=u1*u2, the u1 elementary effect equals the unchanged u2, the u2 effect
equals the unchanged u1, and the u3 effect is zero. Derive expectations from
those coordinates, not SALib internals or another finite-difference estimator.
Test historical and candidate bounds in memory with atol=1e-12, rtol=0.
Also exercise the shared analysis and normalization with analytical responses.
These are independently derived mathematical expectations, not a comparison
against a second software package. They require zero WBGeo evaluations.

References: [SALib sampling source, v1.5.1](https://raw.githubusercontent.com/SALib/SALib/v1.5.1/src/SALib/sample/morris/morris.py),
[analysis source, v1.5.1](https://raw.githubusercontent.com/SALib/SALib/v1.5.1/src/SALib/analyze/morris.py).

## Results and decision

All 18 cases completed successfully using the unchanged worker. The generated
directory is `results/scientific_validation/phase6a_smoothing/`: one compact
`smoothing_summary.csv`, a protocol/provenance manifest, screening decisions and
18 case directories. Each case retains JSON, six surface arrays in NPZ, observation
and orientation CSVs, and a 2D figure; the 12 low/high cases also have 3D figures.
Summed worker-call runtime was 28.0602 seconds, excluding plots and artifact I/O.
Six overlapping historical cases (4, 6, 9, 13, 15, 18 in this diagnostic) reproduce
all ten saved metrics exactly when parsed as Python floats.

Conditions: A=(delta 150, sigma 0), 49 XY sites; B=(delta 200,
sigma 0.2666666666666667), 36 sites; C=(delta 300, sigma 0), 16 sites.
Changes below are relative to smoothing 1,000 in the same scenario/condition.
Displayed values are rounded; the CSV and JSON retain full precision and also
contain lower/upper RMSE and MAE, metric changes, amplitude/phase, and runtime.

| Scenario | Condition | Smoothing | Interface (%) | Lithology (%) | Mean RMSE | Mean MAE | Change interface (pp) | Change RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gentle_fold | A | 1000.00 | 95.34 | 99.5848 | 6.936 | 5.875 | 0.00 | 0.000 |
| gentle_fold | A | 3162.28 | 94.42 | 99.5096 | 7.372 | 6.084 | -0.92 | 0.436 |
| gentle_fold | A | 10000.00 | 93.58 | 99.3880 | 7.582 | 6.235 | -1.76 | 0.647 |
| gentle_fold | B | 1000.00 | 97.42 | 99.5952 | 6.236 | 5.511 | 0.00 | 0.000 |
| gentle_fold | B | 3162.28 | 97.84 | 99.5416 | 6.250 | 5.520 | 0.42 | 0.015 |
| gentle_fold | B | 10000.00 | 97.18 | 99.4096 | 6.382 | 5.605 | -0.24 | 0.147 |
| gentle_fold | C | 1000.00 | 72.16 | 98.2512 | 11.155 | 9.055 | 0.00 | 0.000 |
| gentle_fold | C | 3162.28 | 71.02 | 98.2072 | 11.461 | 9.268 | -1.14 | 0.306 |
| gentle_fold | C | 10000.00 | 65.32 | 98.0864 | 12.867 | 10.371 | -6.84 | 1.712 |
| tight_fold | A | 1000.00 | 81.30 | 98.5032 | 10.381 | 7.252 | 0.00 | 0.000 |
| tight_fold | A | 3162.28 | 74.82 | 98.2232 | 11.553 | 8.156 | -6.48 | 1.172 |
| tight_fold | A | 10000.00 | 48.20 | 97.3504 | 17.748 | 13.847 | -33.10 | 7.368 |
| tight_fold | B | 1000.00 | 42.52 | 96.2592 | 23.705 | 18.121 | 0.00 | 0.000 |
| tight_fold | B | 3162.28 | 36.70 | 95.8600 | 25.396 | 19.951 | -5.82 | 1.691 |
| tight_fold | B | 10000.00 | 24.64 | 94.6848 | 31.022 | 25.577 | -17.88 | 7.317 |
| tight_fold | C | 1000.00 | 7.52 | 82.2800 | 96.172 | 85.838 | 0.00 | 0.000 |
| tight_fold | C | 3162.28 | 6.76 | 82.2800 | 97.417 | 87.126 | -0.76 | 1.245 |
| tight_fold | C | 10000.00 | 7.34 | 82.2800 | 96.807 | 86.458 | -0.18 | 0.635 |

### Upper-bound decision

At 10,000, gentle-fold conditions A and B retain recognizable fold geometry
and pass both screens. Condition C fails the absolute amplitude screen: its
lower/upper amplitudes are 74.26%/79.53% of truth. Its lower amplitude was already
78.68% at smoothing 1,000, marginally below the predeclared 80% threshold.
This is a baseline geometric limitation in the sparse condition, not evidence
that the upper smoothing endpoint alone caused the whole error.

Both nonaliased tight-fold conditions retain visible folds at 10,000, but fail
the relative response screen. A loses 33.10 percentage points of interface match
and increases mean RMSE by 70.97%; B loses 17.88 points and increases RMSE by
30.87%. Thus 10,000 is rejected as a common upper bound even though its fold
amplitude alone still passes the absolute shape screen. These cases are distorted
rather than completely planar; amplitude alone would miss important errors.

All three tight-fold C cases are sampling-aliased and excluded. Their interface
matches are only 6.76-7.52%, with RMSE 96.17-97.42. Flatness cannot be interpreted
as smoothing-induced loss of an observed fold.

At 3,162.2776601683795, all five nonaliased conditions pass the relative
smoothing screen. The maximum interface-match loss is 6.48 points, maximum RMSE
increase 11.29%, and maximum fitted amplitude loss relative to 1,000 about 2.12%.
The four better-supported conditions pass the absolute screen as well.

**Recommendation: log10_smoothing [2, 3.5] (smoothing 100-3,162.2776601683795)
as the conservative revised working range, retaining the same three factors.**
The lower end comes from historical near-baseline evidence; this diagnostic
tests only the upper part. Do not extrapolate validity beyond these conditions
or this fixed seed, or assume the historical sensitivity ranking will persist.

**Formal qualification:** none of the tested endpoints passes the stricter
all-five-conditions combined acceptance rule, because gentle-fold C already
fails the absolute screen at the lowest tested smoothing. The recommendation
therefore controls additional smoothing degradation; it is not certification
that every current sampling configuration is geologically adequate. The JSON
decisions retain `all_nonaliased_conditions_pass=false`; no threshold or exclusion
was changed after execution. Review that baseline limitation before treating the
entire parameter space as physically admissible.

Representative figures: [gentle A, 10,000](../../results/scientific_validation/phase6a_smoothing/cases/case_03/validation_2d.png),
[tight A, 10,000](../../results/scientific_validation/phase6a_smoothing/cases/case_12/validation_2d.png),
[tight B, 3,162.28](../../results/scientific_validation/phase6a_smoothing/cases/case_14/validation_2d.png),
[aliased tight C](../../results/scientific_validation/phase6a_smoothing/cases/case_18/validation_2d.png).

### Validation results

`test_morris_analytical_reference.py`: **21 passed** (12 analytical Morris checks
across historical/candidate bounds and 9 diagnostic checks). The analytical
functions recover the specified signed means, magnitudes, zero linear sigma,
zero linear confidence widths, null effects, interaction variability and relative
importance within atol=1e-12, rtol=0. Shared analysis is exercised for all four
responses. Interaction confidence widths are checked for determinism and finite
values, not claimed to have independently validated statistical coverage.

Full `tests/thesis_AHS` suite: **215 passed, 27 warnings in 73.68 seconds**.
Warnings concern existing Matplotlib deprecations and ignored RBF orientations.
No new Morris configurations, 40-case experiment, or dependency changes were made.
