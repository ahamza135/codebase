# Remote and optional SLURM execution

The scientific implementation is unchanged. Every run uses:

```bash
python -m thesis_AHS.execution.run_single_case --experiment "$EXPERIMENT" --run-id 17 --resume
```

The pipeline remains preparation -> independent runs -> merge -> analysis.
There is no second HPC worker, and no scheduler library is needed by Python.
SLURM is an optional integration template, not an assumption about your cluster.

## Environment and imports

`reference_environment.json` records the observed working local environment and
all installed distribution versions. It is a reference snapshot, not an
installation lockfile. The snapshot records, rather than corrects:

- working Python 3.11.9 versus project metadata requiring Python >=3.12;
- installed py_api_wbgeo 0.8.7 versus requirements declaring >=0.8.8;
- installed SALib 1.5.1 missing from requirements.txt;
- wheel configuration containing `core` but omitting `thesis_AHS`.

Run from a complete repository checkout/copy, with its root as the working
directory. Tests verify imports from a relocated source tree without installing
WBGeo or relying on the original repository path. The current remote workflow
therefore requires no pyproject.toml change. Installing only the currently
configured wheel is insufficient to supply thesis_AHS.

Activate an already-provisioned environment and choose its interpreter explicitly.
The scripts never install or upgrade packages, load modules, or activate a
cluster-specific environment. Have the cluster administrator's environment setup
ready before submitting. WBGeo imports several backends through `general.py`, so
successful import of an empty `core` package alone is insufficient. Preflight also
checks the real structural-model module, which can require native libraries and
packages such as VTK/PyVista, PyKrige, GemPy, LoopStructural and Torch even for RBF.
Optional missing Surfe/LoopProjectFile warnings are captured as diagnostics when
the main structural-model import still succeeds.

```bash
export THESIS_REPO_ROOT=/path/to/repository
export THESIS_PYTHON=/path/to/existing/environment/bin/python
export EXPERIMENT=/path/to/prepared-experiment
cd "$THESIS_REPO_ROOT"
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true QT_QPA_PLATFORM=offscreen
"$THESIS_PYTHON" -m thesis_AHS.execution.preflight --experiment "$EXPERIMENT"
```

Preflight reports Python/package versions, metadata inconsistencies, real imports,
design readability, source/version compatibility, and a temporary write/atomic
rename probe in `runs/`. It removes its probe files and executes no geological
models. Exit status is nonzero for failed import, compatibility, or writability
checks. Known metadata inconsistencies are reported as warnings even when the
tested source-tree environment is ready.

Preparation already records exact Python/package versions and raw scientific
source-byte hashes. Execution enforces these checks without a bypass flag.
Transferring a Windows-prepared experiment to a fresh Git checkout can change
CRLF/LF bytes and fail source verification even when the code text looks identical.
For that experiment, transfer a byte-preserving copy/archive of the validated
source tree (excluding `.venv`, caches and `.git`) alongside the prepared directory.
Python source with CRLF is importable on Linux; shell scripts must remain LF and
are configured accordingly in `.gitattributes`. Git alone is sufficient only if
preflight confirms the recorded scientific bytes match. Do not edit a manifest to
hide mismatches. A changed Python/package version or platform-specific package
version requires separate environment/regression validation before execution;
this phase does not claim that the Windows reference is already validated on Linux.

## Workflow

On the local machine, prepare without running models:

```bash
python -m thesis_AHS.execution.prepare --config configs/morris_gentle_fold.json --experiment /path/to/new-experiment
```

Transfer the source and the complete prepared directory, including configuration,
design and manifest. The original configuration-source path recorded in the
manifest is provenance only; it is not used as the remote execution location.
Use `--experiment` to point at the transferred directory. Both repository and
experiment must be visible from the allocated compute nodes, with writable
`runs/` and log directories. Do not transfer a Windows virtual environment as a
Linux environment. Do not change scientific settings while transferring.

On the cluster, run preflight on the intended compute-node environment, not only
on a login node. For manual remote execution, invoke the same run-ID command shown
above. For SLURM, optionally submit the missing IDs:

```bash
export THESIS_REPO_ROOT=/path/to/repository
export THESIS_PYTHON=/path/to/existing/environment/bin/python
export THESIS_CPUS=1 THESIS_MEMORY=4G THESIS_WALLTIME=00:20:00
export THESIS_MAX_CONCURRENT=4
bash "$THESIS_REPO_ROOT/hpc/submit_slurm.sh" "$EXPERIMENT"
```

These CPU, memory, time and concurrency values are configurable examples, not
measured cluster sizing. The script leaves the existing numerical-library thread
environment unchanged; align CPU requests with that environment and validate
native BLAS behavior on the target system. If required by the cluster, set
`THESIS_PARTITION` and/or `THESIS_ACCOUNT` yourself. Neither has a hardcoded default.
No host, username, account, partition or module path is embedded in the template.

`submit_slurm.sh` runs preflight, obtains validated missing IDs, creates the log
directory before submission, and calls sbatch. Its job-array indexes are actual
saved run IDs. Each task runs `slurm_array.sh`, which maps SLURM_ARRAY_TASK_ID
directly to `--run-id`, sets headless rendering, and uses `exec` so worker failure
status reaches the scheduler. `%A_%a` in log filenames separates the array job
and task IDs. Tasks never generate another design, merge data or analyze results.

For explicit manual submission of selected IDs:

```bash
mkdir -p "$EXPERIMENT/logs"
sbatch --array=7,13,30%3 --cpus-per-task=1 --mem=4G --time=00:20:00 \
  --export=ALL --output="$EXPERIMENT/logs/%A_%a.out" \
  --error="$EXPERIMENT/logs/%A_%a.err" \
  "$THESIS_REPO_ROOT/hpc/slurm_array.sh" "$EXPERIMENT"
```

The repository and Python environment variables must be exported before that
command. Direct `sbatch hpc/slurm_array.sh` uses its `logs/` defaults, so create
`logs/` before submission. Shell variables are not expanded in `#SBATCH` directives;
resource overrides belong on the submission command or in the wrapper variables.

After tasks finish, inspect results without writing a CSV:

```bash
"$THESIS_PYTHON" -m thesis_AHS.execution.inspect_results --experiment "$EXPERIMENT"
"$THESIS_PYTHON" -m thesis_AHS.execution.inspect_results --experiment "$EXPERIMENT" --ids missing
"$THESIS_PYTHON" -m thesis_AHS.execution.inspect_results --experiment "$EXPERIMENT" --ids failed
```

The helper reuses the merger's validation, so foreign, duplicate or corrupt
results are not silently classified as completed. ID lists exclude locked runs;
the full JSON report includes locked IDs. A lock does not prove a task is still
alive. After forced termination, check the scheduler/process and follow the lock
recovery instructions in `thesis_AHS/execution/README.md` before removing a stale
lock. Normal errors release their own lock.

Successful valid runs are skipped with `--resume`, never silently overwritten.
Missing IDs can be submitted again. To resubmit failed and missing IDs explicitly:

```bash
export THESIS_RETRY_FAILED=1
bash "$THESIS_REPO_ROOT/hpc/submit_slurm.sh" "$EXPERIMENT"
```

Earlier failure information is retained by the existing worker. Without this
flag, existing failures remain recorded and are not rerun. Once all tasks have
completed, run the existing commands once, outside the array:

```bash
"$THESIS_PYTHON" -m thesis_AHS.execution.merge_results --experiment "$EXPERIMENT"
"$THESIS_PYTHON" -m thesis_AHS.execution.analyze_results --experiment "$EXPERIMENT"
```

Many jobs must never append to or overwrite one shared `runs.csv`. Each array
task owns `runs/run_XXXX.json`, using the existing exclusive run lock and atomic
publication. Only the post-execution merge writes `merged/runs.csv`, in design
order. Complete analysis refuses missing or failed cases. Neither scheduler task
order nor job ID determines scientific design order.

## Local scheduler simulation and remaining validation

No SLURM installation is required to test the task script. With Bash and a matching
prepared environment, set a task ID manually:

```bash
SLURM_ARRAY_TASK_ID=30 bash hpc/slurm_array.sh "$EXPERIMENT"
SLURM_ARRAY_TASK_ID=7 bash hpc/slurm_array.sh "$EXPERIMENT"
SLURM_ARRAY_TASK_ID=13 bash hpc/slurm_array.sh "$EXPERIMENT"
```

The Phase 5 example uses the unchanged historical gentle-fold 40-run design.
Those three IDs are executed independently in the order 30, 7, 13; the existing
local runner completes the remaining IDs using the exact same run implementation,
then merge and analysis complete normally. It is a regression repetition, not a
new geological experiment or a rerun of both historical scenarios. Automated
tests also simulate complete shuffled execution with a fake worker to test
scheduler-independent orchestration without extra model evaluations.

The local simulation validates commands, identity checks and numerical behavior;
it does not validate a real scheduler, shared-filesystem locking/rename semantics,
compute-node native libraries, platform BLAS results, account permissions, resource
limits or network-filesystem performance. Perform preflight and representative
numeric regression on the target cluster before distributing a full study.

SLURM behavior follows its official [job-array documentation](https://slurm.schedmd.com/job_array.html)
and [sbatch documentation](https://slurm.schedmd.com/sbatch.html).

## Sobol designs

The same scripts and run-ID command also support a prepared Sobol experiment;
no scheduler-specific scientific worker is added. Phase 7A provides proposed
N=256 configurations only and does not submit or execute them. Consult the
[Sobol scientific plan](../docs/scientific_validation/sobol_experiment_plan.md)
before production. For three factors with second order, each scenario has
2,048 independent run IDs. The direct task-ID mapping requires the cluster to
permit task index 2048 (SLURM MaxArraySize must exceed the largest index).
If necessary, submit allowed explicit ID subsets; do not renumber design rows.
Account/partition, concurrency and array limits remain cluster-specific.

Merge only after all runs succeed, then analyze using the same command as
Morris. Analysis chooses the method from the frozen configuration, validates
complete Saltelli/Sobol blocks and produces Sobol reports and saved-prefix
convergence diagnostics. Successful results retain existing resume protection;
missing/failed-ID inspection and retries are unchanged. No array task should
write a shared runs.csv or regenerate the design.
