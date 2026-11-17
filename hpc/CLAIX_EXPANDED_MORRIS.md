# Expanded Morris: CLAIX preparation and bounded submission

This guide prepares production execution. **No production jobs have been
authorized or submitted.** The frozen campaign remains `production_authorized=false`.
The initial source-only commit includes the design and execution-preparation
tools; generated campaigns, operational state, results and logs are not Git inputs.

The campaign manifest and its linked child manifests are the source of truth
for conditions, run IDs, designs, resources and provenance. There are 24
experiments and 8,520 planned evaluations. Each array element maps to exactly
one saved design row. The case runner resolves existing Phase A/B/C definitions
and calls the **same scientific composition used in the validated CLAIX pilot**
(`validation.claix_schema_v2_pilot._evaluate`). It does not regenerate designs
or implement interpolation, metrics or sensitivity estimators separately.
The historical schema-v1 `evaluate_case` and `run_single_case` are unchanged.

## Workload calibration

The completed CLAIX schema-v2 pilot, with five cases per method, supplies the
means recorded in `configs/validation/claix_schema_v2_pilot_calibration.json`.
The researcher supplied aggregated measurements; no individual measurements
or extrema have been reconstructed. Each freshly frozen `workload_report.json`
records the evidence hash and automatically computes:

| Method | Evaluations | Worker mean (s) | Worker core-h | Slurm elapsed mean (s) | Allocated single-core h | Memory per case |
|---|---:|---:|---:|---:|---:|---:|
| RBF TPS | 1680 | 13.1311873320 | 6.1278874216 | 16.6 | 7.7466666667 | 900 MiB |
| Ordinary Kriging | 3420 | 43.3298028430 | 41.1633127009 | 48.8 | 46.3600000000 | 2048 MiB |
| Universal Kriging | 3420 | 47.5708624184 | 45.1923192975 | 53.2 | 50.5400000000 | 2048 MiB |
| Total | 8520 | | **92.4835194199** | | **104.6466666667** | |

Planning allocation with 25% contingency: **130.8083333333 core-hours**.
Scientific worker time, allocated Slurm elapsed time and queue waiting time
are distinct. Queue waiting is excluded. Elapsed times one CPU is a planning
estimate; actual billing may also depend on memory/resource policy. Inspect
`sacct -X -j JOB_ID -o AllocTRES%100` after an authorized job before assuming
the billed allocation matches requested CPUs. Pilot means are not walltime
guarantees or confidence limits for the expanded parameter space.

## Cluster preparation commands: no submissions

Publish the approved source commit to the remote separately before pulling;
this workflow does not push it. Run from the existing CLAIX checkout. Stop
if checkout status contains changes that would interfere; do not reset/clean
the checkout or overwrite older campaigns.

```bash
cd "$HOME/thesis_hpc/codebase"
git status --short
git switch ameer_dev_ma
git pull --ff-only origin ameer_dev_ma
git log -1 --format='%H %s'
# Verify this is the source commit reported with this preparation.

module purge
module load GCCcore/13.3.0
module load Python/3.11.5
source "$HOME/thesis_hpc/.venv/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

revision=$(git rev-parse HEAD)
# New attempt name, never an existing experiment/state directory.
attempt="${revision:0:12}_$(date -u +%Y%m%dT%H%M%SZ)"
campaign="$HOME/thesis_hpc/campaigns/expanded_morris_v1/$attempt"
state="$HOME/thesis_hpc/runs/expanded_morris_v1/$attempt"

# Analytical observation preflight and SALib design generation only: no fits.
python -B -m thesis_AHS.execution.prepare_morris_campaign prepare \
  --config configs/morris_expanded_schema_v2_v1.json --campaign "$campaign"
python -B -m thesis_AHS.execution.prepare_morris_campaign dry-run --campaign "$campaign"
# Native provenance may differ; reviewed scientific design coordinates must not.
python - "$campaign/campaign_manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
assert len(m["experiments"]) == 24 and m["total_runs"] == 8520
assert m["production_authorized"] is False
assert {e["design_sha256"] for e in m["experiments"]} == {
    "06f6ece2f7466ee63226c7cc98f97983a8952c3f86e8a829dc0daf25e8eb0c55",
    "8ac942edd65f3e51107c85c68c0e4333ef0b46c8605e90e1dacb3b694a24fe43",
}
print("Reviewed design hashes/counts verified; production remains unauthorized")
PY
python -B -m hpc.claix_campaign init --campaign "$campaign" --state "$state"
python -B -m hpc.claix_campaign preflight --campaign "$campaign" --state "$state"

r_wlm_usage
r_wlm_usage -q
# For a separately assigned project, use its real ID (do not invent one):
# r_wlm_usage -q -p "$PROJECT_ID"
squeue --user "$USER" --array --format='%.30i %.12T %.60j'

# Read-only plan using the live expanded queue; never calls sbatch.
python -B -m hpc.claix_campaign plan --campaign "$campaign" --state "$state" \
  --chunk-size 20 --max-running 10 --submit-limit 100 --reserve 10 --walltime 00:10:00
```

**Stop here before the first production `sbatch`.** Keep `campaign` and `state`
paths for later sessions. Fresh native preparation is required on Linux,
because package/native source provenance differs from Windows. All scientific
configuration, design coordinates and the geometry certificate should still
match the reviewed freeze. Do not edit manifests or copy Windows provenance
over Linux differences. Source changes or a new Git revision require a new
native freeze and state binding.

The preflight verifies every frozen input/hash and local source/environment,
the execution-workflow source hashes and state write access. It performs no
model fits. It is not a scheduler permission/quota or compute-node smoke test;
quota and allowed partitions must be checked on CLAIX. If preparation exceeds
current login-node policy, use an already approved interactive allocation,
without initiating production here.

## Bounded execution policy (for later explicit authorization)

Current documented default-project limits are 100 pending/submitted jobs and
80 concurrently running jobs. The controller uses **expanded array-task rows**
from `squeue --array`; compressed arrays are refused instead of being counted
as one job. It conservatively counts all the user's queued tasks, including
other projects, and reserves 10 slots. Submit-limit may be lowered but cannot
exceed 100 in this default-project policy. It does not query or infer new QOS
entitlements automatically. Confirm site limits before later submission.

The default is a chunk of at most 20 tasks, up to 10 concurrently running.
Only one campaign chunk may be active; after that chunk leaves the queue,
the next explicit invocation may submit the next chunk. Chunk boundaries
respect experiment/resource conditions. This is approximately 426 chunks
for a pristine campaign at size 20, not one 8,520-task array. Lower live
headroom can create smaller chunks. There is no unattended submission loop.
Other simultaneous submitters can still consume slots between the queue
check and submission; any rejection/uncertainty stops this controller rather
than retrying blindly.

`plan` and `submit-next` both default to read-only. Actual later submission
requires **both** `submit-next --execute` and a separately approved
`state/authorization.json`, matching the binding hash, with an identified
approver and reason. Preparation creates only
`authorization_template.json` with `authorized=false`; it never creates or
approves the execution authorization. The immutable campaign stays design-only.
The template is a future review mechanism, not authorization supplied by this
documentation. Before authorizing, review quota, resources and the exact plan.

The generated command requests `--partition=c23ms --nodes=1 --ntasks=1
--cpus-per-task=1`, method-specific `--mem-per-cpu=900M` or `2048M`, per-task
stdout/stderr, a configurable walltime and `--array=1-K%10`. It sets no account,
QOS or personal identity. An alternative production partition requires a new
reviewed resource policy/configuration rather than a hidden script override.
The shell wrapper purges modules, loads GCCcore/13.3.0 and Python/3.11.5,
activates the existing environment, forces four thread limits to one and
headless plotting, then invokes `hpc.claix_campaign task`. Do not submit the
wrapper by hand: its mapping and resources come from the journaled controller.

## Storage, resume and audit

```text
campaign/                          # immutable design/provenance; not in Git
  campaign_manifest.json
  workload_report.json
  geometry_domain_proof.json
  experiments/<experiment_id>/...
state/                             # separate operational directory; not in Git
  binding.json
  authorization_template.json     # false; no authorization.json is created
  runs/<experiment_id>/run_0001.json
  attempts/<experiment_id>/run_0001/<attempt_id>.started.json
  attempts/<experiment_id>/run_0001/<attempt_id>.finished.json
  submissions/<token>.chunk.json
  submissions/<token>.intent.json
  submissions/<token>.receipt.json
  logs/<array_job_id>_<task_id>.out / .err
  recovery/<audit_id>.json
```

Results use independent atomic JSON writes and exclusive per-case locks.
Many jobs never append to a shared `runs.csv`. Existing successful validated
results are skipped and never overwritten; failed results are selected only
with explicit `--retry-failed`. Prior attempt journals stay immutable even
when a new attempt replaces the latest failed result. Parameter values,
transforms, counts and source binding must match the frozen design.

A submission intent containing the exact command and mapping is durably written
**before** calling `sbatch`. Accepted receipts map Slurm array-task IDs to model
run IDs. If the response is lost or ambiguous, the intent blocks further
submission. Reconcile using its unique job name and terminal accounting rather
than guessing submission failed. A previously allocated task without a result
is not selected again until its allocation is audited. The durable controller
lock also prevents two controller invocations from submitting concurrently.
This also applies to a retry killed before the worker starts: an older failed
JSON does not count as evidence for that new allocation. Each accepted
allocation must acquire its own finished attempt journal. If a finished journal
exists but its latest-result publication and lock are both missing, recovery
refuses to manufacture a failure; inspect/restore the recorded publication
explicitly instead of rerunning a potentially completed case.

For later incident inspection, these commands default to read-only and submit
nothing:

```bash
# A per-case lock left after OOM/SIGKILL, or an allocated case never started:
python -B -m hpc.claix_campaign recover-run --campaign "$campaign" --state "$state" \
  --experiment-id EXPERIMENT_ID --run-id RUN_ID

# Lost sbatch response: token is the 32-character filename prefix in submissions/.
python -B -m hpc.claix_campaign reconcile --campaign "$campaign" --state "$state" \
  --token INTENT_TOKEN

# Controller process died: check on the same Linux host as the recorded owner.
python -B -m hpc.claix_campaign recover-controller --campaign "$campaign" --state "$state"
```

Recovery with a separately requested `--execute` records a recovery audit and
then releases only the unchanged owned lock. Per-case recovery requires the
exact allocation/task to be absent from the live queue and conclusively
terminal in `sacct`; unknown accounting, an active job or foreign/partial lock
fails closed. No age/mtime timeout removes a lock. If the model died before
publishing, recovery writes an explicit failed attempt with scheduler evidence;
unmeasured worker runtime is **null**, never fabricated as zero. OOM must be
investigated, not hidden by automatic memory escalation. Controller recovery
requires the original Linux host and a provably absent owner PID in `/proc`;
alive/reused/unknown owners require manual investigation. Reconciliation can
record exact terminal task mappings, but absent accounting is not proof of
rejection: ask the cluster administrator to establish the outcome. Do not
manually erase intents/receipts to bypass the hold.

After a later authorized chunk, collect accounting separately from scientific
runtime. Keep batch-step rows because MaxRSS may be blank on the allocation:

```bash
sacct --jobs ARRAY_JOB_ID --parsable2 \
  --format=JobID%60,State%40,Elapsed,MaxRSS,ExitCode,AllocCPUS
sacct -X --jobs ARRAY_JOB_ID --format=JobID,AllocTRES%100
```

The receipts provide the model-ID join. Recovery preserves these accounting
fields for failed allocations; normal accounting should be saved alongside
receipts/logs after each authorized chunk. No sensitivity analysis is performed
by these scheduling commands. Future campaign merging/analysis must retain
design order and all replicates; failed or missing rows cannot be dropped.

## Local validation without a scheduler

```powershell
.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider tests/thesis_AHS/test_morris_campaign.py tests/thesis_AHS/test_claix_campaign.py -q

# Only for a local read-only preview where squeue is unavailable:
.venv/Scripts/python.exe -B -m hpc.claix_campaign plan --campaign <fresh-native-freeze> --state <bound-state> --empty-queue-for-local-preview
```

The assumed-empty-queue option is forbidden for `submit-next`, even in its
preview mode. Tests use temporary directories, mocked evaluators and mocked
scheduler calls; they do not submit jobs or evaluate the production models.
Real limits, filesystem locking, module availability, accounting latency and
resource billing still require observation on CLAIX after separate approval.

Official references (checked 2026-11-17):
[RWTH job restrictions](https://help.itc.rwth-aachen.de/en/service/rhr4fjjutttf/article/d99e9f242bdb48eaa1c63c45e84fc32f/),
[RWTH computing time accounting](https://help.itc.rwth-aachen.de/en/service/rhr4fjjutttf/article/f37ad962ddce4790925ffc45d8a5a90f/).
