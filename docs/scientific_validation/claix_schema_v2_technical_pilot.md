# First CLAIX schema-v2 technical pilot

This is a fixed 15-case capability check, not Morris, Sobol, optimization, a
range study, or a production experiment. The previous schema-v1 Windows/CLAIX
RBF reference passed with `atol=rtol=1e-8` at scientific revision
`82af1b7f898b2409eb8ee53eebdaf80e8f404804` on `ameer_dev_ma`.
That reference measured about 20 seconds and 364 MiB on one CPU. Those numbers
do not establish the memory requirement of schema-v2 Kriging.

## Execution boundary and provenance

The normal `thesis_AHS.execution.prepare` schema-v2 production guard stays
unchanged. There is no change to `evaluate_case`, `run_single_case`, sampling,
geometry, interpolation, evaluation, or SALib. The new bounded validation CLI
composes the already-tested Phase A/B/C APIs:

`sample_configurable_geometry → observation_frame → run_interpolation_v2 → evaluate_reconstruction`.

This is necessary because the legacy worker accepts schema-v1 cases; pretending
that a schema-v2 pilot is a Morris or Sobol experiment would bypass its contracts.
The pilot accepts 12–18 explicit fixed cases, at most 64 locations, three method
conditions, two geometry conditions, and an independent repeat per method. It
cannot prepare a sensitivity design. The supplied plan contains exactly 15 cases.

Preparation checks complete analytical geometry, sampling counts, observation
ordering and RBF polynomial support. It fits **zero interpolators**. `validate`
produces a non-executable dry run; `prepare` produces a native, frozen pilot.
Actual case execution requires native preparation and verifies pinned scientific
Git content, exact native source hashes, runner hash and dependency versions.
No provenance override exists. Canonical Git content normalizes only CRLF/LF
for cross-platform comparison; raw native hashes are also recorded and checked.
This adds pilot checks without changing historical hash protections.

Each case has its own `runs/run_XXXX.json`, atomic publication and an exclusive
per-case lock. Success is immutable: `--resume` skips a valid completed result.
Failed JSONs require `--retry-failed`; their previous attempt metadata and error
remain in the replacement result. All supplied Slurm accounting rows, including
earlier failures, are retained in the collected summary. No shared mutable CSV
is written during execution.

Prepare separately on Windows and the CLAIX compute node. Do not copy a
Windows-prepared manifest into an executable Linux experiment. After execution,
the cluster directory may be copied to Windows for read-only collection.

## Fixed case table

All cases use 50×50×50 evaluation cells, domain `[0,1000]³`, interface tolerance
10, master seed 0, replicate ID 0, exact-count sequential sampling with 64
candidates per selection, arrangement beta 0, and nominal coverage 1.
Length units follow the existing model coordinates. These are validation values,
not scientifically approved production bounds.

* G1: wavelength 1000, fold steepness 0.5, fold-axis azimuth 0°, tilt_x=tilt_y=0,
  base elevation 400, vertical thickness 200, origin (0,0).
* G2: wavelength 700, steepness 0.8, axis 45°, tilt_x=0.02, tilt_y=-0.01,
  base elevation 400, vertical thickness 160, origin (0,0).
* RBF: TPS, physical smoothing 1000 (`log10_smoothing=3`), epsilon=None,
  neighbors=None. `degree=None` preserves the backend default.
* OK/UK: Gaussian variogram, range 1000, sill 1, nugget 0.05, neighbors=None.
  UK explicitly uses `regional_linear` drift.
* K0 anisotropy: scaling_y=1, scaling_z=1, angles_x/y/z=0°.
* K1 anisotropy: scaling_y=0.8, scaling_z=1.4, angles_x/y/z=10°/20°/30°,
  using the existing PyKrige convention.

| ID | Method | Geometry | Locations | Completeness | Z noise std | Interpolation variation | Upper / lower / total observations |
|---:|---|---|---:|---:|---:|---|---|
| 1 | RBF | G1 | 12 | 1 | 0 | a_z=1, default degree | 12 / 12 / 24 |
| 2 | RBF | G1 | 49 | 1 | 0 | a_z=1, default degree | 49 / 49 / 98 |
| 3 | RBF | G2 | 49 | 0.6 | 2 | a_z=2, degree=1 | 49 / 29 / 78 |
| 4 | RBF | G2 | 12 | 1 | 0 | a_z=0.5, degree=2 | 12 / 12 / 24 |
| 5 | RBF | G1 | 12 | 1 | 0 | independent repeat of 1 | 12 / 12 / 24 |
| 6 | OK | G1 | 12 | 1 | 0 | K0 | 12 / 12 / 24 |
| 7 | OK | G1 | 49 | 1 | 0 | K0 | 49 / 49 / 98 |
| 8 | OK | G2 | 49 | 0.6 | 2 | K1 | 49 / 29 / 78 |
| 9 | OK | G2 | 12 | 1 | 0 | K1 | 12 / 12 / 24 |
| 10 | OK | G1 | 12 | 1 | 0 | independent repeat of 6 | 12 / 12 / 24 |
| 11 | UK | G1 | 12 | 1 | 0 | K0 | 12 / 12 / 24 |
| 12 | UK | G1 | 49 | 1 | 0 | K0 | 49 / 49 / 98 |
| 13 | UK | G2 | 49 | 0.6 | 2 | K1 | 49 / 29 / 78 |
| 14 | UK | G2 | 12 | 1 | 0 | K1 | 12 / 12 / 24 |
| 15 | UK | G1 | 12 | 1 | 0 | independent repeat of 11 | 12 / 12 / 24 |

G2/noise/incompleteness are combined to keep the pilot small, so differences
between these cases do not isolate any one scientific effect. Both location
count and actual structural observation count are recorded. Z noise is added
after analytical intersections, using the unchanged independent random streams.

## Local commands (PowerShell, repository root)

Use the existing environment. Nothing here installs or upgrades packages.
All output directories must be new; use a fresh attempt name on subsequent preparation.

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
$env:PYVISTA_OFF_SCREEN='true'
$env:PYTHONDONTWRITEBYTECODE='1'

.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider tests/thesis_AHS/test_claix_schema_v2_pilot.py -q

# Analytical inputs only: no interpolation / model evaluation.
.venv/Scripts/python.exe -B -m validation.claix_schema_v2_pilot validate --experiment results/technical_validation/claix_schema_v2_pilot_v1/dry_run_user_01

# Freeze current native environment; still no interpolation.
.venv/Scripts/python.exe -B -m validation.claix_schema_v2_pilot prepare --experiment results/technical_validation/claix_schema_v2_pilot_v1/windows_user_01
```

Optional later Windows numerical reference (not required to prepare the pilot):

```powershell
$pilot='results/technical_validation/claix_schema_v2_pilot_v1/windows_user_01'
.venv/Scripts/python.exe -B -m validation.claix_schema_v2_pilot run --experiment $pilot --run-id 1 --resume
# To compare all methods/platforms later, explicitly run all 15 once:
foreach ($caseId in 1..15) {
  .venv/Scripts/python.exe -B -m validation.claix_schema_v2_pilot run --experiment $pilot --run-id $caseId --resume
  if ($LASTEXITCODE -ne 0) { throw "Pilot case $caseId failed; inspect its JSON" }
}
```

## Transfer and manual Slurm submission

Keep the scientific checkout at the pinned commit. Copy these new workflow
files to the **same relative paths** on CLAIX without overwriting scientific
sources or results:

```
configs/validation/claix_schema_v2_pilot_v1.json
validation/claix_schema_v2_pilot.py
validation/summarize_claix_pilot.py
hpc/claix_schema_v2_pilot.sh
```

The guide and tests may also be transferred. The new files are uncommitted
workflow additions; the runner verifies scientific files against the pinned Git
revision and freezes its own hash. Do not modify the runner after native
preparation. Preserve Bash LF line endings. No package installation is required.

The current [RWTH partition limits](https://help.itc.rwth-aachen.de/service/rhr4fjjutttf/article/9108f4a6f43c40a3a168919afd36839d/)
list devel at **975 MiB per core**, maximum one hour. This script requests
**900M per CPU, one CPU, 10 minutes**; it does not repeat the older reference
script's 4G request. Array concurrency is **one**, suitable for a small development
pilot. Confirm the live partition constraints with the cluster before submission.

Run these commands yourself on CLAIX; preparation does not submit jobs:

```bash
cd "$HOME/thesis_hpc/codebase"
git rev-parse HEAD  # must be 82af1b7f898b2409eb8ee53eebdaf80e8f404804
bash -n hpc/claix_schema_v2_pilot.sh
mkdir -p logs "$HOME/thesis_hpc/technical_validation/schema_v2_pilot_v1"
pilot="$HOME/thesis_hpc/technical_validation/schema_v2_pilot_v1/attempt_01"

prep=$(sbatch --parsable --time=00:05:00 \
  --output=logs/claix-v2-prepare-%j.out --error=logs/claix-v2-prepare-%j.err \
  hpc/claix_schema_v2_pilot.sh prepare "$pilot")
prep=${prep%%;*}

array=$(sbatch --parsable --dependency="afterok:$prep" --array=1-15%1 \
  hpc/claix_schema_v2_pilot.sh run "$pilot")
array=${array%%;*}
printf 'Preparation JobID=%s\nArray JobID=%s\nDirectory=%s\n' "$prep" "$array" "$pilot"
# Retain these IDs and the terminal output for the validation record.
```

No account/project, username or hostname is embedded. Initial devel use requires
no project in the currently documented policy. Other partitions may require a
user-supplied eligible project/account; do not guess it.

Each array task executes exactly:

```bash
python -B -m validation.claix_schema_v2_pilot run \
  --experiment "$pilot" --run-id "$SLURM_ARRAY_TASK_ID" --resume
```

The wrapper purges modules, loads `GCCcore/13.3.0` and `Python/3.11.5`, activates
`$HOME/thesis_hpc/.venv`, sets all four numerical thread limits to one,
`MPLBACKEND=Agg`, `PYVISTA_OFF_SCREEN=true`, and changes to
`$HOME/thesis_hpc/codebase`. Any model exception produces a failed JSON and
nonzero exit. Shell/setup failures also exit nonzero and are visible in Slurm
logs/accounting. No plotting is invoked.

## Collection, memory and retry

After all tasks have stopped, collect **allocation and step rows**. Do not use
`sacct -X`: MaxRSS is often available only on `.batch`. See the official
[sacct field definitions](https://slurm.schedmd.com/sacct.html).

```bash
mkdir -p "$pilot/accounting"
sacct -j "$prep,$array" --parsable2 \
  --format=JobID%40,JobIDRaw,State%30,Elapsed,ElapsedRaw,MaxRSS,ExitCode,AllocCPUS,ReqMem \
  > "$pilot/accounting/initial.psv"

# Activate the same existing venv if this is a new shell; summary fits no models.
python -B -m validation.summarize_claix_pilot --experiment "$pilot" \
  --accounting "$pilot/accounting/initial.psv" --output "$pilot/summary_initial"
```

Do not run collection while tasks are still active. Empty/zero RSS means
**unknown**, not zero memory use. The summary records JobID, State, Elapsed,
MaxRSS, ExitCode and AllocCPUS for every supplied allocation/step. Its per-case
table joins current-attempt accounting in saved case order, using the array
parent/task ID, not completion order. Earlier jobs remain in `slurm_jobs.csv`.
It also records complete resolved parameters, replicate, counts, all ten
reconstruction metrics, runtime, status and errors. A process killed by Slurm
cannot always publish a failure JSON; missing JSON + OOM/TIMEOUT accounting is
explicit failure evidence, never an inferred successful numerical result.

Memory is measured, not assumed. The existing surface padding makes a 50³ grid
use 54³ query coordinates. A single query-by-observation float64 matrix for 98
observations occupies about 117.7 MiB. Vectorized Kriging holds several such
arrays plus other state. This is a lower bound, **not peak RSS**. Do not change
grid, neighbors, backends, or observation count to conceal a resource failure.

If measured RSS approaches the limit, the summary proposes a request with 25%
headroom, rounded upward to 100M, mapped to one-CPU tiers. Current documented
limits are c23ms 2540 MiB/core, c23mm 5210, c23ml 10560; use conservative requests
up to 2400M / 5200M / 10500M respectively. An OOM at 900M is censored evidence;
it suggests a **separate technical retry** on c23ms with 2400M, not a claim that
2400M has been demonstrated sufficient. No retry/escalation is submitted by
either Python command or shell script.

Example only, after identifying the actual failed/missing IDs:

```bash
# Example IDs, NOT an instruction to rerun completed successes.
retry=$(sbatch --parsable --partition=c23ms --mem-per-cpu=2400M \
  --cpus-per-task=1 --time=00:20:00 --array=7,12%1 \
  --export=ALL,THESIS_PILOT_RETRY_FAILED=1 \
  hpc/claix_schema_v2_pilot.sh run "$pilot")
retry=${retry%%;*}
sacct -j "$retry" --parsable2 \
  --format=JobID%40,JobIDRaw,State%30,Elapsed,ElapsedRaw,MaxRSS,ExitCode,AllocCPUS,ReqMem \
  > "$pilot/accounting/retry_${retry}.psv"
python -B -m validation.summarize_claix_pilot --experiment "$pilot" \
  --accounting "$pilot/accounting/initial.psv" \
  --accounting "$pilot/accounting/retry_${retry}.psv" --output "$pilot/summary_after_retry"
```

If a terminated process left `run_XXXX.lock`, first verify that its allocation
and all steps are no longer running and no other process owns the case. Inspect
that exact lock and remove only that pilot lock manually before retrying. Never
delete result JSONs or other manifests to bypass checks. Successful records are
skipped even if included in a retry array. Supply the original accounting too:
the preserved successful result still references its original job.

For optional schema-v2 Windows/CLAIX comparison, copy the entire completed
cluster pilot directory to a new local directory and run:

```powershell
.venv/Scripts/python.exe -B -m validation.summarize_claix_pilot --experiment results/technical_validation/claix_schema_v2_pilot_v1/claix_download_01 --local-experiment results/technical_validation/claix_schema_v2_pilot_v1/windows_user_01 --accounting results/technical_validation/claix_schema_v2_pilot_v1/claix_download_01/accounting/initial.psv --output results/technical_validation/claix_schema_v2_pilot_v1/platform_summary_01
```

All compared inputs, counts and ten metrics must agree within `atol=rtol=1e-8`;
discrete IDs/counts match exactly. Runtime is reported separately, never required
equal. A discrepancy is investigated, not fixed by silently widening tolerance.
Package/platform differences are retained. Optional cross-platform comparison
does not replace native provenance validation or the already-passed legacy test.

## PASS / FAIL / PENDING gate

**PASS** requires all 15 valid successful independent results; no missing/failed
cases or active/stale locks; all three repeat pairs agree on sampling inputs
and all metrics at `atol=rtol=1e-8`; all final jobs have State=COMPLETED,
ExitCode=0:0 and AllocCPUS=1; elapsed and positive step MaxRSS are known and RSS
does not exceed the recorded request; all jobs request one CPU and task IDs
match run IDs. Native provenance is checked before every model execution and
collection checks frozen input hashes and result identity. If local references
are supplied, all 15 cross-platform comparisons must pass as well.

**FAIL** includes a recorded model error, terminal failed allocation without a
JSON, inconsistent identities/inputs, wrong CPU/task mapping, nonfinite/invalid
metrics or repeat/cross-platform discrepancy. Invalid/tampered input can refuse
summary generation outright. **PENDING** means work/accounting/repeats are not
yet complete; unknown RSS cannot pass the memory gate. CLI exit codes are
0=PASS, 1=FAIL, 2=PENDING.

No arbitrary minimum reconstruction quality is imposed: a finite poor result
is scientifically possible. The gate checks technical capability, not approved
factor bounds, geologic adequacy or identifiability. Memory/walltime headroom
advice must be considered when designing a larger run. Even PASS leaves
`production_authorized=false`: expanded Morris design and resource approval are
separate tasks. No scheduler submission happens during workflow preparation.

## Isolated output layout

```
technical_validation/schema_v2_pilot_v1/attempt_01/
  manifest.json               # native source/environment/workflow fingerprint
  plan.json
  pilot_cases.csv             # immutable input case table
  dry_run.json               # geometry/sampling diagnostics and actual inputs
  cases/case_0001.json ... case_0015.json
  runs/run_0001.json ... run_0015.json
  accounting/initial.psv
  summary_initial/
    pilot_results.csv        # params, counts, metrics, runtime, Slurm resources
    slurm_jobs.csv           # includes allocation and step rows, all attempts
    repeat_checks.csv
    readiness.json
    summary.txt
    platform_comparison.csv  # only when local reference supplied
```

Historical configs/results/manifests, the earlier reference, production
execution and dependency versions remain unchanged.
