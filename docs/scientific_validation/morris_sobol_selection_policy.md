# Morris screening to reviewed Sobol selection

Phase D adds evidence, decisions and reduced-design previews. It does not run
geological experiments, approve production bounds, change SALib mathematics,
or enable schema-v2 production execution. The historical three-factor studies
remain pilot evidence for their original questions, not the final expanded
screening study.

## Thesis methodology

Screen the scientifically admissible larger scalar factor set with Morris,
separately for each interpolation method and declared kernel/variogram/drift
condition. Inspect `mu`, `mu_star`, `sigma` and the bootstrap confidence
half-width `mu_star_conf`. Document the retained, uncertain and excluded factors;
then generate a fresh Sobol design for the reviewed subset. Sobol quantifies
first-order, total-order and (if enabled) pairwise variance contributions.
Morris still supplies useful direction information and screening diagnostics.

Sobol on every 15--20 factor candidate set can consume the allocation before
convergence is assessed. With D factors and base size N, first/total-order
sampling costs N(D+2) evaluations, or N(2D+2) with second order. Morris without
groups costs r(D+1) for r trajectories. For D=20, r=10 costs 210 evaluations;
second-order Sobol at N=256 costs 10,752. A hypothetical reviewed D=5 subset
costs 3,072. These are workload illustrations, not approved experiment sizes.
Repeatedly running both methods on the same small three-factor set cannot
demonstrate that the broader candidate space was screened and reduced.

## Inputs and evidence

`thesis_AHS.screening_selection.screening_source` accepts a validated schema-v1
or schema-v2 model configuration and complete Morris response-by-factor tables.
Schema-v2 currently describes sampling/geometry/interpolation validation; its
Morris settings and response list are therefore separate source metadata.
Integer factors retain their Phase A latent-uniform quantile mapping. Repeated
physical integer designs are never silently dropped or deduplicated.

`source_from_experiment` validates a completed prepared experiment through the
existing saved-input validator and calls the unchanged Morris analysis wrapper.
Where a saved ranking file exists, all four statistics must agree with it at
atol=1e-12, rtol=0. This is read-only reanalysis: no geological worker, plotter,
original report writer or provenance override is called.

The evidence CSV records identity, method, geometry, realization, registry
category/type, screened bounds, transformation, units, applicability, scientific
notes, all four statistics, numerical minimum-tie rank and within-response
relative importance. `sigma` in this CSV is the existing `morris_sigma`, merely
a reporting column name. `mu_star_conf` retains its exact half-width meaning.
Neither statistic is a hypothesis-test p-value. Relative importance is
normalized within a response with maximum=1; it is not variance explained.

Effects with different response units are never averaged. Interface match is
primary, while lithology match, mean RMSE and mean MAE remain independently
visible. The report includes best/median/worst ranks, per-response effect and
half-width ranges, top-rank response counts and response disagreement within
matched geometry/realization contexts. An "influential response count" stays
undefined until an explicit scientific influence definition is approved; rank 1
counts are supplied separately rather than pretending that definition exists.

## Replication and matching

Pooling requires matching factor names/order/bounds, fixed non-geological
settings, methods/conditions, sampling domains, responses, grid/evaluation
settings, Morris levels, trajectory count, design seed, scaled setting and
confidence level. Different methods or bounds must produce separate reports.
Method applicability never creates SALib groups or combines scalar dimensions.
Geometry conditions and replicate IDs may differ. Duplicate copies of the same
method/geometry/realization cannot count as independent realizations.

Within each geometry and response, report rank ranges, mu_star ranges and sample
standard deviation, signed-mu sign variation, and observed rank/sign stability.
One realization is explicitly insufficient to assess realization stability.
Rank/sign changes are descriptive flags, not significance tests. Magnitude
variation is reported numerically without inventing a stability cutoff. Cross-
condition rank profiles are separate from realization summaries. Bootstrap
uncertainty within one Morris design does not capture realization uncertainty.

Conditions (method, kernel, degree, variogram, drift), fixed scalar inputs and
replication controls are listed as `NOT SCREENED / CONDITION`, with their values.
No categorical condition becomes a fake continuous input dimension.

## Explicit decision policy

All screened factors initially receive `REVIEW`. This conservative provisional
policy deliberately refuses to turn a rank or arbitrary magnitude cutoff into
scientific approval. Exact-zero statistics are flagged as a possible null factor
within the supplied designs, but even they are not automatically excluded.
Small signed mu can coexist with large absolute effects. Sigma can reflect
nonlinearity or interaction; it cannot distinguish the two. Low rank in one
response, wide bootstrap uncertainty or an unresolved identifiability concern
must remain visible rather than triggering a hidden exclusion.

A decision manifest has exactly these fields:

```json
{
  "evidence_sha256": "copy from provisional selection report",
  "sources_sha256": "copy from provisional selection report",
  "approved_by": "reviewer identifier",
  "reason": "overall scientific justification",
  "decisions": {
    "coverage": {
      "final_status": "RETAIN",
      "reason": "Scientifically relevant to extrapolation; supported by the screening evidence."
    },
    "a_z": {
      "final_status": "REVIEW",
      "reason": "Interaction/identifiability question remains unresolved."
    }
  }
}
```

Every screened factor needs a decision. Supported final statuses are RETAIN,
REVIEW and EXCLUDE. EXCLUDE additionally requires `fixed_value`, within the
screened bounds and valid under the registry. Integer exclusions require an
actual physical integer count, not a rounded latent coordinate. A
`log10_smoothing` fixed value is still the declared logarithmic input, not
physical smoothing. Conditions and previously fixed settings remain unchanged.

The example above is illustrative and incomplete; it is not production approval.
Decisions should address response importance/disagreement, confidence and
realization uncertainty, sigma, direction cancellation, scientific relevance,
validity and identifiability. Bounds or context changes require renewed review.
The report preserves provisional status/reason, final status/reason, override
flag, reviewer and manifest hash. Edited/stale evidence cannot reuse approval.
REVIEW is allowed as a final review outcome but blocks reduced-design generation.

Evidence, source and selection/decision hashes use canonical JSON (sorted keys,
compact separators, nonfinite values forbidden), via `content_hash`. They bind
the parsed scientific content rather than indentation/whitespace. Preview
configuration/design/resolved-design file hashes use their actual stored bytes.
For example, verify a saved selection reference with
`content_hash(read_json("selection.json"))`, rather than hashing pretty JSON bytes.

## Reduced Sobol configuration and fresh design

`reduced_sobol_configuration` requires resolved approved decisions and at least
one retained factor. It preserves parent order and bounds/distributions,
explicitly fixes excluded inputs, assigns a new ID, and records the parent
Morris reference, source/evidence lineage and selection/decision hashes.
Independent factors remain uniform in design space; power10 smoothing therefore
retains its log-uniform physical interpretation. No columns are deleted from an
existing design. `generate_reduced_design` calls the unchanged
`generate_sobol_samples` helper, which uses SALib and checks complete A/AB/BA/B
blocks. Physical mapped values are saved separately, with every row retained.

The portable JSON envelope contains `model_configuration`, `sensitivity`,
`problem`, distributions, explicit excluded fixed values and lineage. The v1
inner model is an ordinary validated Sobol config. The v2 inner model retains
its validated capability definition with SA metadata outside it. This avoids
pretending the current v2 production runner exists; production preparation
continues to refuse v2. Preview `manifest.json` files have a distinct artifact
type and cannot be passed as prepared experiments to the worker.

**Reduced-factor Sobol results are conditional on the fixed values chosen for excluded factors.**

That sentence appears in selection JSON/Markdown, reduced configuration and
preview manifest. It must be carried into any future production report during
production integration. Existing historical Sobol reports are untouched. Fixing
an excluded factor changes the sensitivity question and can suppress interactions
with retained factors. Future justification may require fixed-value robustness
checks; a reduced design is not evidence those interactions vanish everywhere.

## Commands and example validation

Reports always go into a NEW directory, never an existing parent:

```text
python -B -m thesis_AHS.execution.select_sobol_parameters \
  --experiment <completed-morris-directory> --output <new-review-directory>

python -B -m thesis_AHS.execution.select_sobol_parameters \
  --source <source.json> --decisions <decision_manifest.json> \
  --output <new-reviewed-directory> --reduced-parent <parent-id> \
  --reduced-id <new-id> --sobol-settings <sobol-settings.json>

python -B -m validation.validate_screening_selection --output <new-validation-root>
```

Repeat `--experiment` or `--source` for matched realizations/conditions. No command
executes models or submits jobs. Existing files are not overwritten.

Validation uses normalized-coordinate additive/null, centered interaction,
response-disagreement and varying-realization analytical functions through the
existing SALib wrappers. Parameter/response names are metadata carriers only;
these synthetic outputs are not geological percentages or error measurements.
The demonstrated null-factor exclusion is explicitly labeled analytical-only,
not a decision to exclude vertical anisotropy in the geological study. Its
fresh D=2, N=16, second-order design contains 96 rows and executes no models.
Saved gentle/tight revised Morris results are read only to validate parsing,
ranks and report generation; they do not approve the final expanded factor set.

Completed examples for this phase are under
`results/scientific_validation/screening_selection_phase_d_v1/final/`.
Development examples in the parent directory are retained; the `final` directory
contains the final parent-bound reduced configuration format. A separate
integrity reference checks every pre-existing protected file without rewriting
historical manifests.

Remaining scientific decisions include candidate bounds, validity domains,
replicate allocation, response-specific influence evidence, identifiability,
reviewer approval, acceptable exclusion risks/fixed reference values and later
production integration. No universal selection threshold has been chosen.
