# Final Morris v2: approved positive nugget boundary

This revision applies the researcher's November 2026 approval of the targeted
UK Gaussian stability pilot. The approved common production interval for both
Ordinary Kriging and Universal Kriging is `nugget_fraction=[0.005, 0.20]`.
The reviewed precursor configuration and every preceding freeze/result remain
unchanged. The new configuration is
`configs/morris_expanded_schema_v2_v2_final.json`; campaign identity is
`expanded_morris_schema_v2_v2_stability_final`.

## Scientific rationale and limits

At zero nugget and maximum range ratio, five UK Gaussian matrices failed the
standard numerical-rank test; maximum condition was approximately 2.83e15.
One state also failed strict sub-cell evaluation in both repeats, with 110
unbracketed upper-interface columns. Nugget fraction 0.005 made all five
tested matrices full rank, gave finite fields and valid strict evaluations,
and reduced conditions to approximately 1.63e6–1.99e6. The independent matrix
inverse-consistency residual improved from up to 0.159 to at most 3.15e-10.
Range reduction alone did not resolve all flags.

The lower bound is the **smallest positive value tested that consistently
passed**, not an optimum for reconstruction quality or a theorem about all
possible configurations. Zero nugget is not universally invalid. Applying the
restriction to both methods deliberately retains a common screened covariance
parameter space; direct numerical necessity was demonstrated for UK Gaussian.
See `uk_stability_boundary_v2.md` for all 60 pilot fits and quality tradeoffs.

Full sill remains 1.0 and `nugget=nugget_fraction*sill`. The nugget fraction is
not partial sill; partial sill is `sill-nugget`. Observational noise remains
unchanged. No solver, observation jitter, clipping or row removal is introduced.

## Exactly what changes

Only the common Kriging nugget interval and explicit campaign revision/approval
metadata change. At six Morris levels the conceptual new physical nugget
levels are `[0.005, 0.044, 0.083, 0.122, 0.161, 0.20]`, with ordinary floating
representations retained in saved tables. The latent lattice, selected
trajectories and factor order remain unchanged. Inverse affine normalization
can differ by a few floating-point ulps; equality is checked by exact six-level
integer lattice coordinates and absolute floating tolerance 2e-12. No design
coordinates are silently rounded or rows deduplicated.

Unchanged settings include:

- range ratio `[4.342494230720458, 17.369976922881833]`;
- reference range ratio `14.474980769068194`, reference nugget fraction 0.05;
- RBF ranges, degree conditions, and all sampling/geometry ranges;
- SALib Morris N=100 candidates, 20 selected trajectories, six levels, seed 123;
- three replicates and the eight method/condition combinations;
- sub-cell extraction, fold phase, coverage offsets and independent RNG streams;
- arrangement_beta with globally fixed K=64;
- paired absolute/relative responses and the existing interpolation solver;
- one CPU, 900 MiB RBF and 2048 MiB Kriging memory policy.

Reference identities retain the same underlying v2 evaluation revision and
fixed settings. A changed candidate nugget is excluded from the reference key.
The reference catalog is required to remain byte-identical to the precursor;
the source-bound cache namespace still changes with source provenance. This
preserves logical pairing without reusing caches from different source states.

## Automated preparation and scientific gates

The existing preparation command accepts the new configuration:

```powershell
.venv/Scripts/python.exe -B -m thesis_AHS.execution.prepare_morris_campaign_v2 prepare `
  --config configs/morris_expanded_schema_v2_v2_final.json `
  --parent results/design_validation/morris_calibration_submission_v1/frozen_submission_verified `
  --campaign <NEW_EMPTY_FREEZE_PATH>
```

The new freeze starts with `scientific_ready_for_production=false` and
`production_authorized=false`. Preparation refuses to overwrite any directory.

`validation.finalize_morris_v2 audit` performs the native campaign dry-run,
read-only precursor integrity comparison, and design-only conditioning:

```text
python -B -m validation.finalize_morris_v2 audit
  --campaign <NEW_FREEZE_PATH>
  --precursor results/design_validation/expanded_morris_v2/frozen_v2_final
  --output <NEW_GATE_DIRECTORY>
  --snapshot results/design_validation/expanded_morris_v2_stability_final/integrity_initial.json
```

The comparison checks every physical design row and resolved metadata row.
All non-nugget fields, stochastic realizations and reference keys must match.
The six RBF design CSVs and geometry certificate must remain byte-identical.
The precursor's identity and every manifest-listed file hash are checked as
archived evidence; its old native provenance is retained, never impersonated.
The newly prepared campaign still requires the current exact native source,
Git and package provenance.

The 360-probe protocol uses five final-design spacing-quantile observation
states, both range endpoints, both **new production** nugget endpoints,
three anisotropy controls, both methods and three variograms. Matrix assembly
uses installed PyKrige; no constructors/fits/predictions are run. Every rank
failure is retained. The report also identifies conditions exceeding 1e14,
the severe-condition indicator discussed in the precursor review. Raw rank,
condition and residual diagnostics depend on coordinate/drift units; none
changes the solver or constitutes an exhaustive joint-domain certificate.

Any rank failure, nonfinite condition or severe-condition flag blocks readiness.
No new flag may be silently ignored.

After all required focused and full-thesis tests pass, the one-time
`validation.finalize_morris_v2 certify` command checks the test XMLs, conditioning,
compatibility, historical integrity and native source bindings. It copies
the evidence into the **new** freeze, hashes it in the manifest, and sets
`scientific_ready_for_production=true`. It refuses an already-certified freeze.
The test evidence includes realization streams, paired reference/cache logic,
sub-cell/historical extraction compatibility, stability-pilot replay,
preparation, provenance refusal and resume/failure recording.

Scientific readiness remains separate from permission to launch jobs:
`production_authorized` stays false. The existing run-by-ID implementation,
authorization gate, independent atomic results, locks and audit history remain
in use. This task launches no production evaluations or Slurm jobs.

## Commit and native provenance

Native provenance includes Git HEAD. Therefore the working revision is first
prepared/tested/audited in a separate precommit freeze. After the approved source
commit, a **fresh** freeze is prepared and checked against that commit. Neither
the earlier v2 freezes nor the precommit evidence is retroactively relabelled
or rewritten to claim a different source revision.

Generated freezes, pilot fits, result directories and HPC logs are excluded
from the commit. Pre-existing unrelated working-tree changes are also excluded.
Their local source hashes remain honestly recorded where the existing native
provenance includes them; source equality checks are not weakened to make the
checkout appear clean. A remote checkout must prepare and validate its own
native freeze from the committed sources and required archived design inputs.

## Counts and cost

Counts are recomputed from factor dimensions, selected trajectories, condition
experiments and the actual unique reference catalog, then reconciled by dry-run.
The approved bound change does not change the data states or reference settings.

| Method | Factors | Experiments | Candidate evaluations | Unique references | Combined |
|---|---:|---:|---:|---:|---:|
| RBF | 13 | 6 | 1680 | 1440 | 3120 |
| OK | 18 | 9 | 3420 | 2160 | 5580 |
| UK | 18 | 9 | 3420 | 2160 | 5580 |
| Total | — | 24 | 8520 | 5760 | 14280 |

The measured CLAIX pilot calibration yields approximately 152.2764 worker
core-hours, 172.4867 allocated single-core hours and 215.6083 allocated
core-hours with 25% contingency. Queue waiting is not computational runtime.
These remain estimates; representative prechecks do not guarantee every later
run will succeed. Any future execution failure must remain auditable and
cannot be dropped from a Morris design.

Exact conditioning distributions, per-method/variogram breakdowns, test counts,
integrity checks and the final commit-bound path are recorded in the newly
generated readiness evidence and reported at completion.

The complete precommit validation passed: 180 focused tests; 840 thesis tests
passed, two skipped, with 42 existing dependency/ignored-orientation warnings.
All 360 conditioning probes were full numerical rank and finite, with zero
conditions above the reviewed 1e14 severity indicator. Overall condition
minimum/median/maximum: 35.77973426393315 / 14262.014607670211 /
1991765.3905895145. Each method/variogram group contains 60 probes:

| Method | Variogram | Rank failures | Condition minimum | Median | Maximum |
|---|---|---:|---:|---:|---:|
| OK | gaussian | 0 | 35.7797 | 731.606 | 17488.2 |
| OK | spherical | 0 | 37.6468 | 334.987 | 7559.64 |
| OK | exponential | 0 | 36.1975 | 300.521 | 5291.49 |
| UK | gaussian | 0 | 21080.3 | 327279 | 1991765 |
| UK | spherical | 0 | 13192.9 | 41767.0 | 1030716 |
| UK | exponential | 0 | 9841.87 | 38328.9 | 710354 |

The actual regenerated normalized coordinates matched with maximum arithmetic
difference zero. All six RBF CSVs, the geometry certificate and the complete
reference catalog were byte-identical to the reviewed precursor. The historical
integrity check found zero unexpected changes across 11,996 pre-existing files;
the one explicitly permitted source update was `morris_campaign_v2.py`.
