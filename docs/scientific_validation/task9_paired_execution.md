# Task9 paired native execution: provisional development

Production remains unauthorized. These commands do not submit jobs. No live
scheduler backend exists on this versioned route. The historical controller,
worker, freeze, scientific responses and source pins keep their own meaning.

## Interfaces and catalog

`thesis_AHS.native_response_catalog.Catalog` validates
`native_response_catalog_v1_development` against the proposed Task8 specification,
exact source/environment manifest and existing approved experiment definitions.
`make_development_catalog` binds explicitly supplied small fixture rows using
`morris_campaign_v2.resolve_state`, `reference_binding` and `task_binding`.
It generates no Morris samples and accepts at most three experiments, each with
two complete six-level Morris trajectories. The development trajectory count is
explicit and separate from the unchanged scientific configuration. This route
cannot become a production catalog by changing authorization flags.

Experiment order, method/condition/variogram/replicate, contiguous per-experiment
run IDs, trajectory/step indices, ordered normalized and physical values,
actual observations/geometry, requested/effective settings, grid, tolerance,
response and source identities are checked. Candidate settings do not enter the
shared reference identity. Repeated vertices are allowed, repeated IDs are not.

`Controller` uses `native_response_task_v1`, `native_response_reference_v1`,
`native_response_worker_v1` and `native_response_morris_v1`. References run first.
`run_development_case(reference_mode="controller_verified", supplied_reference=...)`
uses the supplied verified margin and never fits a missing reference. The
standalone Task8 development behavior remains available under its original mode.
The Task9 controller requires an explicitly injected synthetic evaluator.

## Ownership, publication and recovery

Each item directory is named by a hash of the declared reference/run binding.
Atomic creation of `attempts/0001`, `0002`, etc. provides process-level ownership.
Each generation has a unique claim with catalog/source/task, PID, host and UTC
timestamp, plus immutable start, completion/failure and recovery journals.
Only a reviewed `retry_infrastructure` disposition permits the next generation.
A terminal geological or nongeological result never automatically retries.

The owner writes JSON and NPZ into its private `stage` directory. Validators
check complete response contracts, null reasons, source/task identities and
sidecar checksums. `prepared.json` lists all bundle hashes. `accepted.json` is a
single atomic exclusive hard-link publication of the complete commit marker.
Readers accept only bundles referenced by a validated marker. No accepted
result or previous attempt is overwritten. No shared CSV is appended.

Recovery requires the exact last attempt, an identified reviewer/reason and
verified termination on the recorded local host. Windows uses OpenProcess /
GetExitCodeProcess; a live/reused PID is refused. Unknown ownership, foreign
hosts, partial claims and corrupt accepted bundles require further investigation
and cannot be cleared by age. Recovery preserves all prior bytes:

* `retry_infrastructure`: only an uncommitted attempt without prepared/completed evidence;
* `publish_staged`: validate and publish prepared evidence without evaluation;
* `acknowledge_commit`: retain a valid committed result after owner death.

Remote/Slurm ownership recovery is deliberately disabled in this version. The
mock scheduler tests reuse the legacy expanded-queue parser and terminal-state
set, and adapt its intent-before-acceptance and exact accounting principles.
Unknown/lost status stays blocked, including a task cancelled before worker start.
No absence of a queue row is treated as proof of termination.

Reference extraction incompleteness is a terminal finite-field result. Terminal
reference solver/execution failures are retained once by actual key; candidates
can still provide absolute responses. Unresolved/corrupt references do not refit.
An explicit synthetic `allow_unavailable_reference=True` action can evaluate an
absolute candidate with null paired responses; ordinary resume respects the
reference barrier. Later reference publication cannot silently re-pair that
accepted candidate. Later corruption blocks affected pairs, preserving absolute
candidate evidence and the original margins for audit.

## Inspection and merge

Use the explicit new paths, never a historical freeze:

```powershell
& D:/Thesis/WBGeo_Integration_venv/Scripts/python.exe -B -m hpc.native_response_campaign status --catalog <development-catalog.json> --manifest <new-dirty-development-manifest.json> --specification configs/native_response_v1_proposed.json --output-root <isolated-native-state>
& D:/Thesis/WBGeo_Integration_venv/Scripts/python.exe -B -m hpc.native_response_campaign plan --catalog <development-catalog.json> --manifest <new-dirty-development-manifest.json> --specification configs/native_response_v1_proposed.json --output-root <isolated-native-state> --report <new-plan.json>
& D:/Thesis/WBGeo_Integration_venv/Scripts/python.exe -B -m hpc.native_response_campaign merge --catalog <development-catalog.json> --manifest <new-dirty-development-manifest.json> --specification configs/native_response_v1_proposed.json --output-root <isolated-native-state> --report <new-merged.json>
```

Status and plan are read-only unless an explicit report file is requested.
`task --synthetic --chunk <file> --chunk-sha256 <hash> --task-id <index>` dispatches
only the built-in synthetic field evaluator and validates all identities again.
Without `--synthetic`, dispatch refuses. `submit` always refuses.

Merge validates every committed bundle, restores deterministic catalog/run order
and retains every declared row, missing/corrupt/uncertain rows and both margins.
It calls `worker_analysis_row`, `validate_worker_record`, `analyze_responses` and
`replicate_summary`. Eligibility reports valid/required rows, complete/required
trajectories, null-reason counts and constant flags per response/replicate.
Unavailable strict/relative responses never produce surviving-subset Morris.
Reference groups, dependent candidates and attempt counts have separate denominators.

## CLAIX boundary

`hpc/native_response_chunk_v1.sh` is an inspection template that exits with
production disabled. It specifies Python >=3.12.4, one thread and headless controls;
it loads no historical Python/3.11.5 module. Memory, walltime and partition are
unset placeholders requiring Task10 measurements and site-policy review. The
new chunk plan binds explicit Python/worker/catalog/manifest paths and output
root, with at most 20 tasks. The legacy queue budget is provisional only.

Windows tests cannot certify Linux/Slurm/shared-filesystem behavior. On CLAIX,
verify atomic mkdir/exclusive hard links, visibility across nodes, process-death
recovery, lock contention, NPZ-before-JSON interruption, directory fsync/durability
under node/storage failure and accounting latency. This implementation fsyncs
files but does not claim portable directory-metadata durability after power loss.
Build a separate environment/source manifest there; Windows cache identities
cannot be copied or relaxed. A separately reviewed authorization implementation
and certified actual catalog are required before any production entry point.
