# Native Morris pilot execution

The primary pilot selects original trajectories 0 and 1 from each of the seven
replicate-0 conditions in the existing full Morris design. No new two-trajectory
sampling or optimization is performed. Verified counts are 256 candidates
(28 TPS RBF, 114 OK, 114 UK) and 168 unique matched references (24/72/72): at most
424 one-use fits. There are no duplicate candidate or cross-role-equivalent fit
keys in this subset. The one-trajectory review option is 128+84=212 fits.

The existing full preview is reused: 21 condition/replicate experiments, 7680
candidate rows and 5040 reference groups. Reporting metadata changes only; bounds,
settings, grid, seeds, observations, extraction and response formulas are preserved.
The primary absolute responses are mean within-tolerance interface coverage and
all-voxel lithology match. Their candidate-minus-reference differences are the
primary paired responses. Finite incomplete fields can supply both absolute
primaries. Nongeological failures remain null; a failed reference blocks paired
responses while preserving available candidate absolute values. Completeness is
a diagnostic. Strict RMSE/MAE are complete-case descriptive results. A surviving
row/trajectory subset must never become a full-domain ranking.

`prepare_morris_pilot.py` verifies existing serialized design artifacts and selects
complete trajectories. `native_campaign_worker.py` reuses the established paired
controller, evaluator and immutable transactions. `hpc/native_slurm.py` executes
bounded sequential chunks, one process/core and one active job at a time. Every
reference must be terminal before candidates begin. Tasks, declarations, source,
environment, runtime/lock and job identities are bound before fitting. Accepted
results and fit slots prevent duplicate fits. Missing/failed/ambiguous scheduler
or owner evidence blocks automatic retry. Merge keeps all declared IDs with
explicit missing reasons. The pilot report gives diagnostic distributions and
response-specific eligibility, not final Morris rankings.

Workers set and verify Torch intraop and interop threads to one alongside the
BLAS/OpenMP controls. Installed-library validation is shared once per worker
startup; source checks remain at execution boundaries. Startup wall/CPU time and
process high-water RSS are recorded separately from per-fit timing. High-water
RSS is not a per-fit allocation or a production estimate.

The completed D4 deployment is retained; no reinstall is needed. A newly reviewed
checkpoint must use a separate pinned checkout and correct Linux source/runtime
binding. The resume review package contains bounded manual prepare/launch/status/
merge commands and a lightweight shared-filesystem smoke. The earlier elaborate
cross-node and seven-pair Windows/Linux comparison work is preserved as optional
diagnostics and is not a prerequisite for the real Morris pilot.

No local instruction authorizes remote access, scheduler commands, new fits,
commit/push or production. CLAIX availability after reported 16 December
maintenance and actual account/partition/limits must be checked before live work.
Review actual pilot outcomes/resources, then obtain explicit full-campaign launch
authority. Further blanket supervisor approval is not an implementation blocker.
Reduced Sobol and optimization remain later work, assessed against results and
the thesis deadline. Historical tests/results remain intact; no broad suite pass
is claimed.
