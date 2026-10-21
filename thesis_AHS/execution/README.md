# Independent local execution

Run these commands from the repository root using the existing Python environment.
Preparation saves the complete design without running geological models:

```powershell
python -m thesis_AHS.execution.prepare --config configs/morris_gentle_fold.json --experiment results/pipeline/my_gentle_fold
```

Omit `--experiment` to use the output directory configured in the JSON file.
Relative configured output paths resolve against the configuration file directory.
Preparation requires a new directory and never overwrites an existing experiment.

Each experiment contains:

```text
configuration.json       frozen configuration
design.csv               saved design, in analysis order
manifest.json            identity, hashes, scenario constants, dependency versions
runs/run_0001.json       one independent result per evaluated run
merged/runs.csv          complete successful experiment, written only by merging
```

Execute an individual saved run without regenerating the design:

```powershell
python -m thesis_AHS.execution.run_single_case --experiment results/pipeline/my_gentle_fold --run-id 17
```

The command calls the existing `evaluate_case()` with artifacts disabled. It writes
one JSON file and never opens plotting windows or writes a shared run CSV.
Successful records contain design and physical parameters, all ten metrics,
sample count, interpolation settings, grid/tolerance metadata, timestamps, runtime,
and experiment identity. Failed records contain the same known inputs, null metrics
and sample count, and an error type, message, and traceback. A failed command exits
with status 1.

Existing successes are protected. Explicitly skip a valid completed run with:

```powershell
python -m thesis_AHS.execution.run_single_case --experiment results/pipeline/my_gentle_fold --run-id 17 --resume
```

An existing failure requires `--retry-failed` to execute again. The replacement
retains the earlier attempt's timestamps, runtime and error in `previous_attempts`.
`--resume` alone preserves the failed record and reports it as failed.

Run all missing IDs sequentially through that same implementation:

```powershell
python -m thesis_AHS.execution.run_local --experiment results/pipeline/my_gentle_fold --resume
```

Without an explicit resume flag, the local runner uses the frozen configuration's
`execution.resume`. `--no-resume` refuses to overwrite existing results. Add
`--retry-failed` to rerun existing failures. Model failures are recorded independently
and other IDs continue; invalid or inconsistent experiment/result data stops the
runner. The local command exits nonzero if any runs failed or were blocked.

Merge after execution:

```powershell
python -m thesis_AHS.execution.merge_results --experiment results/pipeline/my_gentle_fold
```

The merge validates all records before writing. Missing or failed runs prevent a
complete `merged/runs.csv`. Duplicates, foreign experiment fingerprints, unexpected
run IDs, mismatched filenames, changed parameter values, and invalid numerical
records are rejected. Completion order never determines row order.

For an explicitly incomplete inspection table:

```powershell
python -m thesis_AHS.execution.merge_results --experiment results/pipeline/my_gentle_fold --allow-incomplete
```

An incomplete merge writes `merged/partial_runs.csv`, includes only successful
validated records, and reports missing/failed IDs. It never names an incomplete
table `runs.csv`. Do not use that partial preview as a complete sensitivity design.

Configuration and design hashes are checked whenever an experiment is loaded.
Execution also requires scientific source hashes and recorded dependency versions
to match preparation. Preparation records the actual scenario constants without
changing their definitions. An override of the directory does not edit scientific
configuration. No packages are installed or updated by these commands.

Result publication uses a flushed temporary file in the destination directory and
atomic replacement, protected by an exclusive per-run lock. Different run IDs own
different files. Normal errors release the lock. A forcibly terminated process can
leave a `.locks/run_NNNN.lock`; verify that its recorded process has stopped before
manually removing that lock and rerunning the missing/failed ID. A preparation
interrupted before publishing `manifest.json` is incomplete and is not runnable.

The Phase 3 demonstration in `results/pipeline/phase3_gentle_fold_demo` evaluates
the historical gentle-fold cases in completion order 30, 7, 13. Its partial table
orders them 7, 13, 30; the other 37 runs remain unexecuted. Complete merging and
local-loop restart behavior are also covered by tests using a fake scientific
worker, so those operational tests do not conduct new geological experiments.

Run the thesis tests with:

```powershell
python -B -m pytest tests/thesis_AHS -x -q -s -p no:cacheprovider
```

The scientific regression tests compare JSON with direct worker results and merged
CSV values with JSON exactly. Historical CSV metrics retain the established
absolute tolerance of `1e-12` with zero relative tolerance. The execution commands
above are separate from analysis and include no scheduler submission scripts.

## Shared Morris analysis and reports

After a complete merge, run:

```powershell
python -m thesis_AHS.execution.analyze_results --experiment results/pipeline/my_gentle_fold
```

Analysis reads frozen configuration, saved design, and `merged/runs.csv`. It
validates completeness, identity, design/physical parameters, finite responses,
row order, and complete Morris trajectories before analyzing all configured
responses. Partial tables and failed/missing cases are refused. There is no
incomplete Morris preview. No geological model code is imported or executed.

The configured bootstrap seed, resample count, confidence level, scaling setting,
and Morris levels are preserved. The parameter registry supplies factor names and
bounds, and their order must match the saved design. The historical regression
configurations keep `log10_smoothing` bounds `[2, 5]`; these reports do not refine
that scientific range.

Outputs are:

```text
analysis/morris_rankings.csv
analysis/relative_importance.csv
analysis/response_summary.csv
analysis/best_worst_runs.csv
analysis/execution_summary.json
summary.txt
figures/morris/<response>/mu_star_ranking.png
figures/morris/<response>/mu_star_vs_sigma.png
figures/morris/relative_importance.png
```

The four responses retain their existing names and columns. Match percentages are
higher-is-better; RMSE and MAE are lower-is-better. Response standard deviations
use `ddof=1`. Best/worst ties list all tied run IDs and display the lowest run ID
as representative. Equal Morris `mu_star` values share a rank, with subsequent
ranks reflecting the tied positions (for example, 1, 1, 3).

Relative importance is `mu_star / maximum mu_star within the same response`.
Each nonzero response therefore has maximum 1 by construction; all-zero responses
remain at zero. This is normalization for comparison, not percentage of explained
variance. The cross-response figure states this explicitly. Figures use standalone
Agg canvases, without interactive plotting, and follow `output.summary_plots`.

Execution reporting separates summed model runtime from the elapsed window between
the earliest recorded start and latest finish. Gaps contribute to that window.
The merged table represents the latest successful attempt per run, so earlier
attempt runtimes are not included. Missing timings are reported as unknown,
never as zero.

The archival examples `results/pipeline/phase4_historical_gentle_fold` and
`results/pipeline/phase4_historical_tight_fold` reuse the existing saved response
values. Each includes `historical_import.json` with source hashes and explicitly
unknown original timing. Their current preparation provenance is not presented
as the original geological execution environment. Recreating those examples does
not require rerunning the 80 historical geological cases.

## Remote execution and optional scheduling

See [the HPC workflow](../../hpc/README.md) for repository-root deployment,
environment/prepared-input preflight, read-only missing/failed-ID inspection,
optional SLURM arrays, per-task logs and retries. Scheduler-specific behavior
remains in shell files. Local, manual remote and array execution all call this
same `run_single_case` implementation and scientific worker.

## Sobol support (Phase 7A; production execution pending)

Preparation and `analyze_results` dispatch using `sensitivity.method`, either
`morris` or `sobol`. Existing Morris JSON files and numerical outputs retain
their schema and behavior. Sobol uses explicit `base_sample_size`,
`calc_second_order`, `scramble`, `design_seed` and analysis
`seed`/`num_resamples`/`conf_level`. There is no Sobol `scaled` option.
Sampling uses SALib 1.5.1's `sample.sobol.sample`, with skip_values=0.

The proposed `configs/sobol_*_smoothing_v2.json` files use N=256 with second
order: 2,048 rows per scenario. They are not executed in Phase 7A. See the
[scientific plan](../../docs/scientific_validation/sobol_experiment_plan.md)
for distributions, costs, convergence rules and limitations.

No run command changes are needed. The existing run ID still selects exactly
one frozen row and writes its independent result JSON; local and HPC paths
share that implementation. Structural hybrid checks occur during preparation
and full design validation. Merge and analysis require complete ordered data.
Analysis evaluates complete N=64/128/256 prefixes from the saved responses,
without rerunning models. Sobol reports and figures have distinct filenames;
raw indices are never given Morris-style maximum normalization.

An N=512 extension needs a new frozen identity. Matching settings yield nested
designs, but result JSONs retain their original experiment fingerprint and must
not be copied between experiments without a separately validated import.
