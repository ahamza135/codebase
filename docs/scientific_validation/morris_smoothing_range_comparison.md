# Morris screening after restricting the smoothing range

## Question and controlled comparison

How does the Morris ranking change when the historical high-smoothing region is
removed? This report compares the saved historical gentle_fold and tight_fold
experiments, log10_smoothing [2, 5], with two new experiments using [2, 3.5].
Historical geological models were not rerun. The two revised experiments use
only `prepare -> run_local -> merge_results -> analyze_results` from the existing
pipeline: 40 new evaluations per scenario, 80 in total. Scientific code is unchanged.

Only the smoothing bounds, experiment IDs and output locations differ from the
historical configuration files. Fixed settings are RBF/thin_plate_spline,
epsilon=None, neighbors=None, delta [150,300], sampling_sigma [0,0.4], sampling
seed 0, 10 trajectories, four levels, design/analysis seed 123, 1,000 bootstrap
resamples, confidence 0.95 and scaled=False. Grid, tolerance, structural ordering,
ground truths and the four response definitions remain unchanged.

**Changing bounds changes the sensitivity question.** Historical and revised
mu_star values describe different domains and must not be converted into a
percentage reduction in intrinsic parameter importance. Relative importance is
mu_star divided by the maximum within its own response and experiment; it is
neither explained variance nor an absolute cross-experiment scale.

The normalized four-level Morris step is 2/3. Its smoothing step spans two log10
units historically and one in the revised design. Revised smoothing levels are
100, 316.22776601683796, 1,000 and 3,162.2776601683795. Designs should retain the
same normalized trajectory geometry, delta and sigma values in the same order;
this is checked from saved designs rather than assumed.

The [Phase 6A validation](rbf_parameter_space.md) supports restricting additional
smoothing degradation. Its qualifications remain: sparse gentle-fold sampling
already failed an absolute shape screen at the diagnostic reference, and regular
tight-fold delta 300 samples sine-wave zeros. The revised domain is not a claim
that every sampling configuration yields an accurate or physically faithful model.

## Sources and reproducibility

Historical sources are read-only:

- `results/phase2_morris_final/{morris_runs.csv,morris_relative_importance.csv}`
- `results/phase2_morris_final_tight_fold/{morris_runs.csv,morris_relative_importance.csv}`

Revised configurations and prepared experiments:

- `configs/morris_gentle_fold_smoothing_v2.json`
- `configs/morris_tight_fold_smoothing_v2.json`
- `results/pipeline/morris_gentle_fold_smoothing_v2/`
- `results/pipeline/morris_tight_fold_smoothing_v2/`

Each revised directory contains the frozen configuration, design, provenance,
40 independent run JSON files, validated merged results, standard reports and nine
Morris figures. Historical execution timings are unknown and are not invented.
Numerical comparison artifacts are stored separately under
`results/scientific_validation/phase6b_morris_comparison/`.

Response distributions are empirical descriptions of 40 Morris evaluation rows,
with sample standard deviation (ddof=1). Trajectory points are dependent and can
repeat; these are not independent random samples or predictive probabilities.

## Results

**All eight revised point-estimate rankings are delta > sampling_sigma >
log10_smoothing.** Historical order was delta > log10_smoothing > sampling_sigma
for every response in both scenarios. Delta remains first; smoothing moves from
second to third. Sampling_sigma is secondary to delta, but is no longer the
least influential factor. None of these orders was imposed as a regression target.

## Complete Morris comparison

H denotes historical [2,5]; R denotes revised [2,3.5]. Tables are rounded to six
decimal places; the linked CSV retains the full saved floating-point precision.
Sigma means Morris elementary-effect variability, not sampling_sigma.
mu_star_conf is SALib's bootstrap confidence half-width. Relative values use
the maximum mu_star in that response/setup (delta here, hence delta=1).

[Full-precision Morris comparison CSV](../../results/scientific_validation/phase6b_morris_comparison/morris_statistics_comparison.csv).

### gentle_fold

| Setup | Response | Parameter | Rank | mu | mu_star | Morris sigma | mu_star_conf | Relative mu_star |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H | interface_match | delta | 1 | -38.076000 | 38.268000 | 20.477933 | 11.950179 | 1.000000 |
| H | interface_match | log10_smoothing | 2 | -28.845000 | 28.845000 | 20.109840 | 12.074532 | 0.753763 |
| H | interface_match | sampling_sigma | 3 | -3.108000 | 3.714000 | 3.087886 | 1.316368 | 0.097052 |
| H | lithology_match | delta | 1 | -1.841160 | 1.841160 | 1.055834 | 0.621009 | 1.000000 |
| H | lithology_match | log10_smoothing | 2 | -1.804200 | 1.804200 | 1.302459 | 0.795957 | 0.979926 |
| H | lithology_match | sampling_sigma | 3 | -0.124320 | 0.139680 | 0.135650 | 0.072068 | 0.075865 |
| H | mean_rmse | delta | 1 | 9.711626 | 9.896774 | 6.786930 | 3.805700 | 1.000000 |
| H | mean_rmse | log10_smoothing | 2 | 5.745019 | 5.745019 | 3.892892 | 2.323747 | 0.580494 |
| H | mean_rmse | sampling_sigma | 3 | 0.841508 | 1.311753 | 1.616805 | 0.727946 | 0.132544 |
| H | mean_mae | delta | 1 | 7.625478 | 7.723357 | 5.782125 | 3.318119 | 1.000000 |
| H | mean_mae | log10_smoothing | 2 | 4.291460 | 4.291460 | 2.984270 | 1.778414 | 0.555647 |
| H | mean_mae | sampling_sigma | 3 | 0.599844 | 0.771002 | 0.782558 | 0.356215 | 0.099827 |
| R | interface_match | delta | 1 | -28.890000 | 29.796000 | 19.000563 | 10.283789 | 1.000000 |
| R | interface_match | sampling_sigma | 2 | -0.885000 | 2.319000 | 2.676574 | 0.838373 | 0.077829 |
| R | interface_match | log10_smoothing | 3 | 0.018000 | 0.594000 | 0.679441 | 0.160482 | 0.019936 |
| R | lithology_match | delta | 1 | -1.588080 | 1.591200 | 1.052722 | 0.617314 | 1.000000 |
| R | lithology_match | sampling_sigma | 2 | -0.163440 | 0.163440 | 0.120653 | 0.072060 | 0.102715 |
| R | lithology_match | log10_smoothing | 3 | -0.075600 | 0.075600 | 0.034507 | 0.021277 | 0.047511 |
| R | mean_rmse | delta | 1 | 6.789635 | 7.300961 | 5.390775 | 2.654861 | 1.000000 |
| R | mean_rmse | sampling_sigma | 2 | 0.405147 | 0.816785 | 1.414050 | 0.719342 | 0.111874 |
| R | mean_rmse | log10_smoothing | 3 | 0.086058 | 0.088344 | 0.078727 | 0.046009 | 0.012100 |
| R | mean_mae | delta | 1 | 4.432193 | 4.693018 | 3.370726 | 1.719362 | 1.000000 |
| R | mean_mae | sampling_sigma | 2 | 0.218637 | 0.414380 | 0.661981 | 0.329349 | 0.088297 |
| R | mean_mae | log10_smoothing | 3 | 0.059016 | 0.060423 | 0.053117 | 0.031271 | 0.012875 |
### tight_fold

| Setup | Response | Parameter | Rank | mu | mu_star | Morris sigma | mu_star_conf | Relative mu_star |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H | interface_match | delta | 1 | -36.747000 | 36.987000 | 34.238821 | 19.924530 | 1.000000 |
| H | interface_match | log10_smoothing | 2 | -26.571000 | 27.039000 | 25.333417 | 14.906227 | 0.731041 |
| H | interface_match | sampling_sigma | 3 | -1.143000 | 7.587000 | 11.023842 | 4.557499 | 0.205126 |
| H | lithology_match | delta | 1 | -10.143600 | 10.143600 | 4.496310 | 2.698118 | 1.000000 |
| H | lithology_match | log10_smoothing | 2 | -8.343600 | 8.343600 | 6.027428 | 3.723619 | 0.822548 |
| H | lithology_match | sampling_sigma | 3 | 0.902640 | 1.439280 | 2.179387 | 1.094782 | 0.141890 |
| H | mean_rmse | delta | 1 | 59.083336 | 59.083336 | 28.015685 | 16.715624 | 1.000000 |
| H | mean_rmse | log10_smoothing | 2 | 48.463901 | 49.056227 | 36.204899 | 21.731487 | 0.830289 |
| H | mean_rmse | sampling_sigma | 3 | -3.791198 | 6.841826 | 9.128042 | 4.122851 | 0.115800 |
| H | mean_mae | delta | 1 | 49.848541 | 49.848541 | 22.256848 | 13.330787 | 1.000000 |
| H | mean_mae | log10_smoothing | 2 | 41.180305 | 41.864305 | 30.351180 | 18.067200 | 0.839830 |
| H | mean_mae | sampling_sigma | 3 | -4.904267 | 6.887321 | 10.398536 | 5.437779 | 0.138165 |
| R | interface_match | delta | 1 | -55.755000 | 55.755000 | 26.631347 | 16.007039 | 1.000000 |
| R | interface_match | sampling_sigma | 2 | 0.774000 | 18.024000 | 20.351525 | 4.235582 | 0.323271 |
| R | interface_match | log10_smoothing | 3 | -6.366000 | 6.942000 | 6.109187 | 3.256127 | 0.124509 |
| R | lithology_match | delta | 1 | -13.700280 | 13.700280 | 3.181407 | 1.935348 | 1.000000 |
| R | lithology_match | sampling_sigma | 2 | 0.862800 | 1.882320 | 2.400980 | 0.968488 | 0.137393 |
| R | lithology_match | log10_smoothing | 3 | -0.533760 | 0.533760 | 0.378618 | 0.230229 | 0.038960 |
| R | mean_rmse | delta | 1 | 80.537816 | 80.537816 | 13.677382 | 8.079465 | 1.000000 |
| R | mean_rmse | sampling_sigma | 2 | -4.751711 | 10.691307 | 11.609785 | 3.327619 | 0.132749 |
| R | mean_rmse | log10_smoothing | 3 | 2.204966 | 3.178443 | 2.719578 | 0.743952 | 0.039465 |
| R | mean_mae | delta | 1 | 67.585557 | 67.585557 | 14.918985 | 9.038785 | 1.000000 |
| R | mean_mae | sampling_sigma | 2 | -5.356387 | 9.635120 | 11.744611 | 4.849353 | 0.142562 |
| R | mean_mae | log10_smoothing | 3 | 2.235918 | 3.291918 | 2.861524 | 0.770749 | 0.048707 |

### Smoothing's position relative to delta

| Scenario | Response | Historical relative mu_star | Revised relative mu_star |
| --- | --- | ---: | ---: |
| gentle_fold | interface_match | 0.753763 | 0.019936 |
| gentle_fold | lithology_match | 0.979926 | 0.047511 |
| gentle_fold | mean_rmse | 0.580494 | 0.012100 |
| gentle_fold | mean_mae | 0.555647 | 0.012875 |
| tight_fold | interface_match | 0.731041 | 0.124509 |
| tight_fold | lithology_match | 0.822548 | 0.038960 |
| tight_fold | mean_rmse | 0.830289 | 0.039465 |
| tight_fold | mean_mae | 0.839830 | 0.048707 |

Smoothing has lower raw mu_star and a lower within-experiment importance ratio
in all eight comparisons. The revised ratios are 0.0121-0.0475 in gentle_fold
and 0.0390-0.1245 in tight_fold. These support a domain-specific conclusion that
smoothing is relatively less influential after excluding the historical extreme.
They do not measure a percentage reduction in intrinsic importance or explained
variance. Delta's own effects change because its trajectory steps now occur
against a different background smoothing domain.

## Reconstruction-quality distributions

| Scenario | Setup | Response | Minimum | Mean | Maximum | Sample SD |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| gentle_fold | H | interface_match | 31.240000 | 78.222000 | 99.360000 | 18.605521 |
| gentle_fold | H | lithology_match | 95.744000 | 98.448200 | 99.737600 | 1.078532 |
| gentle_fold | H | mean_rmse | 6.075826 | 10.444922 | 24.475326 | 4.549049 |
| gentle_fold | H | mean_mae | 5.411715 | 8.618966 | 20.295661 | 3.649333 |
| gentle_fold | R | interface_match | 66.560000 | 89.989500 | 98.720000 | 11.420496 |
| gentle_fold | R | lithology_match | 97.748000 | 99.197420 | 99.753600 | 0.631784 |
| gentle_fold | R | mean_rmse | 6.069937 | 7.953848 | 14.787889 | 2.726182 |
| gentle_fold | R | mean_mae | 5.408139 | 6.639825 | 10.887302 | 1.787000 |
| tight_fold | H | interface_match | 6.460000 | 22.576000 | 83.180000 | 21.977749 |
| tight_fold | H | lithology_match | 82.129600 | 89.747580 | 98.670400 | 5.192511 |
| tight_fold | H | mean_rmse | 9.774346 | 61.339701 | 110.199178 | 29.133132 |
| tight_fold | H | mean_mae | 6.883369 | 50.408221 | 89.982243 | 25.616971 |
| tight_fold | R | interface_match | 6.560000 | 33.733000 | 83.180000 | 23.294016 |
| tight_fold | R | lithology_match | 82.280000 | 92.739280 | 98.670400 | 5.300079 |
| tight_fold | R | mean_rmse | 9.774346 | 44.054012 | 97.794101 | 29.577185 |
| tight_fold | R | mean_mae | 6.883369 | 35.619929 | 87.597627 | 26.142514 |

[Full distribution CSV, including medians and quartiles](../../results/scientific_validation/phase6b_morris_comparison/response_distribution_comparison.csv).

![Empirical response distributions](../../results/scientific_validation/phase6b_morris_comparison/response_distributions.png)

The revised evaluation sets have higher mean match scores and lower mean errors.
Gentle-fold interface mean changes from 78.2220% to 89.9895%, and mean RMSE from
10.4449 to 7.95385. Tight-fold interface mean changes from 22.5760% to 33.7330%,
and mean RMSE from 61.3397 to 44.0540. These describe the retained factor domain;
the interpolator and scientific pipeline did not improve or change.

Quality does not improve for every design row. Normalized trajectory geometry
is exactly equal between saved old/new designs; delta and sampling_sigma remain
matched (validated at absolute tolerance 1e-14), enabling the following paired
descriptive counts. Equality uses absolute response tolerance 1e-12. Only the
smoothing value differs, with ten rows per scenario retaining the same value.

| Scenario | Response | Improved rows | Unchanged rows | Worse rows |
| --- | --- | ---: | ---: | ---: |
| gentle_fold | interface_match | 25 | 11 | 4 |
| gentle_fold | lithology_match | 30 | 10 | 0 |
| gentle_fold | mean_rmse | 27 | 10 | 3 |
| gentle_fold | mean_mae | 27 | 10 | 3 |
| tight_fold | interface_match | 29 | 10 | 1 |
| tight_fold | lithology_match | 27 | 13 | 0 |
| tight_fold | mean_rmse | 29 | 10 | 1 |
| tight_fold | mean_mae | 29 | 10 | 1 |

[Paired revised-minus-historical response changes](../../results/scientific_validation/phase6b_morris_comparison/paired_response_changes.csv).

Unexpected but informative observations:

- Gentle-fold maximum interface match is slightly lower in the revised set
  (98.72% versus 99.36%), despite its higher mean and much higher minimum.
- Tight-fold sample standard deviations increase slightly for all four responses
  despite improved means. Removing high smoothing does not remove difficult
  sparse/aliased sampling, so the quality distribution does not simply contract.
- Some lower-smoothing runs have slightly worse interface/error metrics; neither
  monotonic quality improvement nor a universally optimal smoothing is claimed.

## Remaining nonlinearity and interaction evidence

Nonconstant elementary effects remain. For revised interface match, delta's
Morris sigma is 19.0006 in gentle_fold and 26.6313 in tight_fold. For
sampling_sigma it is 2.67657 and 20.3515 respectively. In tight_fold,
sampling_sigma has mu=0.774 but mu_star=18.024: large effects of opposite signs
largely cancel in the signed mean. Treating that small mu as irrelevance would
be misleading. Its error-response sigma also remains substantial (RMSE 11.6098,
MAE 11.7446). Smoothing is least influential here, not identically irrelevant;
tight-fold interface mu_star is 6.942 with sigma 6.10919.

High Morris sigma can reflect nonlinearities, interactions, or both; it cannot
separate them. Delta changes observation count, and the established thresholded
interface metric and nearest-Z extraction also introduce discontinuities. The
fixed-seed trajectories therefore do not establish a unique physical cause.
The known tight-fold delta=300, sigma=0 sampling alias persists in this design
and may contribute to sampling-perturbation effects; no cases were excluded or
retuned during this screening.

With ten trajectories and the reported bootstrap widths, point-estimate rankings
are not formal significance tests. The four responses are related measures from
the same reconstructions, not four independent replications. Conclusions apply
to these two scenarios, fixed sampling seed, TPS settings and revised bounds.
The revised result is not called better because its sensitivity values are smaller.

## Execution, validation and files

| Scenario | Runs | Summed worker runtime (s) | Elapsed run window (s) | Complete pipeline wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| gentle_fold | 40 | 35.105 | 38.376 | 48.048 |
| tight_fold | 40 | 35.643 | 39.136 | 48.098 |

Worker runtime excludes report generation; the first worker call in each process
includes lazy WBGeo imports. Elapsed run windows include gaps between runs.
Complete pipeline times cover preparation through analysis, including subprocess
startup. Historical model timing was not saved and is not compared.

- Pre-run full thesis suite: **215 passed, 27 warnings in 129.24 seconds**.
- Post-run full thesis suite: **215 passed, 27 warnings in 78.45 seconds**.
- Exactly 40 successful, first-attempt result records per revised experiment;
  no failed, missing or locked runs. Merged rows are in design order 1-40.
- Saved designs regenerate exactly; their normalized geometry matches historical
  designs exactly, and both revised scenarios have byte-identical design.csv.
- All ten metrics in each merged row equal its independently stored JSON values
  exactly. Configuration/source/version identities pass existing validation.
- Both analysis commands read saved results only; nine standard figures per
  experiment were generated without interactive plotting.

Created source/documentation files are exactly the two v2 configuration files
and this report. No existing pipeline source, historical configuration, historical
result, baseline fixture or Phase 6A document was changed.
SHA-256 checks confirmed all 1,027 pre-existing files remain unchanged. The
required test suite evaluates its existing representative regression cases;
the comparison uses saved historical results and reruns no full historical experiment.

Each new experiment directory contains configuration.json, design.csv,
manifest.json, runs/run_0001.json through run_0040.json, merged/runs.csv,
analysis/{morris_rankings.csv,relative_importance.csv,response_summary.csv,
best_worst_runs.csv,execution_summary.json}, summary.txt, and figures/morris/
with mu_star_ranking.png and mu_star_vs_sigma.png for each of the four responses
plus relative_importance.png. There are 59 standard files per experiment.

The comparison directory contains morris_statistics_comparison.csv,
response_distribution_comparison.csv, paired_response_changes.csv,
response_distributions.png and comparison_provenance.json. Provenance records
commands, timings, source hashes, run/design validation and both test outcomes.
No commits, pushes, Sobol, optimization or other scientific extensions were made.
