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
absolute tolerance of `1e-12` with zero relative tolerance. This execution layer
performs no sensitivity analysis and includes no scheduler submission scripts.
