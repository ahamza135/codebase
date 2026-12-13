# Provisional native response contract

Task 8 is development work pending supervisor approval. Both
`production_authorized` and `scientific_ready_for_production` remain false. The
production gate always refuses. No historical campaign is redirected to this
implementation, and no catalog or production freeze is generated.

`configs/native_response_v1_proposed.json` records the proposed settings. It
preserves the reviewed common factors, bounds, realizations, grid, tolerance,
references and Morris controls. Native TPS degree 1 is proposed; degree 2 remains
in historical configurations and is explicitly rejected at the native boundary.
The specification has 7,680 candidate evaluations across 21 experiments, but
these are arithmetic counts, not a generated catalog. Reference counts require
the later actual approved catalog.

## Responses and evidence

`response_contract.classify_field(..., version=VERSION)` accepts an XYZ scalar
field, three increasing cell-centre axes in model length units, and analytical
lower/upper XY surfaces. It checks finite values, shapes, truth ordering and the
native one-group classifier. If supplied, native lithology must match the
classifier exactly: below scalar 1 is label 0, [1,2) label 1, and >=2 label 2.

Root selection delegates to `interface_extraction.selected_crossings`, which
uses the unchanged strict extractor for every genuine selected root. Missing
depths are NaN in compact internal evidence, with explicit masks. No nearest-grid
fallback, extrapolation or missing-depth error penalty is introduced.

For each horizon, N is all nx*ny intended columns. Completeness is selected/N,
and within-tolerance coverage is 100*count(selected AND abs(error)<=10)/N. The
means give equal weight to lower and upper. The strict indicator is 1 iff both
horizons have selected crossings in every column. It establishes extraction
completeness, not geological correctness, branch uniqueness or layer ordering.
The existing strict metric bundle is wholly null on incomplete extraction, with
reason `incomplete_geological_extraction`. Separately named all-voxel lithology
match remains available on finite valid fields. Nongeological errors are null,
never geological zero. JSON is serialized with `allow_nan=False`.

Results retain field, grid and truth hashes; all-column counts; missing and
multiple-root indices; joint-column and layer-order diagnostics. Worker evidence
contains axes, selected depths, truth, validity/match masks, and the sampled
scalar profiles for the union of missing XY columns (once per column). Both candidate
and newly calculated reference evidence use independent compressed sidecars.
Normal worker JSON/cache records do not embed full scalar grid arrays. Complete
cases contain zero scalar profiles. An entirely unbracketed case retains every
column profile, so its failure evidence can approach full-field size. An audit can
verify response counts, selected depths and missing-column scalar ranges/crossings
from the sidecar; proving crossing geometry for every successful column requires
the original field or exact source-bound rerun. Full-field retention for representative/audited cases is a later
storage policy decision, not a deletion instruction.

## Pairing and analysis

`response_pairing.reference_binding` verifies actual observations and realized
geometry against the existing shared-input invariants. Cache identities bind
requested/effective native reference settings, reference data, evaluator version,
grid/tolerance, source manifest and environment. Candidate interpolation knobs
do not enter the reference binding. The new namespace cannot hit old caches.

Bounded paired responses are candidate minus reference, in fractions or
percentage points. Finite incomplete references support these differences.
Both margins and outcomes are retained, since difference zero can hide both
failures. Missing/corrupt/nonfinite/execution-error references withhold paired
responses while retaining the candidate. A corrupt cache is preserved; failed
references are not automatically retried or replaced. Continuous paired errors
reuse the exact historical 1e-12 raw/log policy and require both strict bundles.

`response_analysis.analyze_responses` validates the complete normalized design,
ordered unique run IDs, experiment/replicate binding and response-specific finite
vectors. It calls the existing unscaled SALib estimator. It retains all rows and
reports eligibility, denominators, complete trajectory counts and null reasons
for each response. Unavailable strict or paired responses do not discard valid
absolute evidence. No subset estimator is implemented. Constant finite responses
have zero effects and no meaningful rank. Effects retain response units; raw
mu_star across different scales is not directly comparable or explained variance.
`replicate_summary` gives descriptive magnitude/rank agreement and valid-analysis
coverage for the three separately analyzed realizations, not a population CI.

## Draft provenance and development worker

`scientific_provenance.build_manifest(specification)` binds all core/thesis_AHS
Python sources, imported local helper modules and configurations, plus dependency
versions, relevant numerical library source/binary hashes and process environment.
This conservative closure includes backend core, minimum_data, fitted_field,
structural ordering, sampling/realization, parameter resolution, extraction,
responses, pairing, registry, design, analysis and execution. It records the
actual Git HEAD and dirty draft state; it does not certify uncommitted code.

Exact same-platform identity is required for cache reuse. Structural AST identity
is separately recorded for cross-platform inspection, not authorization or cache
interchange. The derived-roundoff whitelist is empty. Historical platform
tolerances are not inherited by the new route.

`execution.run_response_case.run_development_case` requires the explicit response
version, `development=True`, a matching draft manifest/specification, and an
immutable `task_binding` with run ID, observations, reference and candidate state.
It publishes one result and compact sidecar, with runtime/status/warnings and
content hashes. It refuses existing result paths before fitting. Its normal
evaluator uses the existing native interpolation adapter. The tests exercise this
result/cache path with synthetic fields; Task 8 performs no new backend fits.
`validate_worker_record` and `worker_analysis_row` provide the result-to-analysis
interface. There is deliberately no command interpreting old frozen campaigns.

## Task 9 interfaces and later certification

Task 9 needs an approved catalog-to-task mapping: experiment/condition/replicate,
run ID, ordered normalized and physical coordinates, resolved observation and
geometry identities, candidate settings, reference key and source manifest.
Bind `native_response_task_v1`, `native_response_worker_v1`,
`native_response_reference_v1` and `native_response_morris_v1` before dispatch.
Results, compact sidecars and attempt ledgers must be validated and atomically
published; merging must preserve all declared rows and distinguish shared
reference failures from candidate failures.

Reference coordination still needs explicit ownership/locking or precomputation,
contention behavior, crash/orphan recovery and approved same-run retries. Current
cache publication is immutable but is not a multi-job transaction; an orphan
sidecar is preserved and blocks automatic replacement. Task 9 must coordinate
owners before any fits and validate sidecar digests on recovery. No controller,
SLURM submission, lock eviction, automatic retry or production merge is added here.

Later freeze/certification requires documented supervisor scientific decisions,
explicit researcher authorization, a committed reviewed source identity, a newly
computed reference catalog, exact configuration/design/result schemas, verified
Windows/CLAIX/HPC environments and numerical comparisons, and measured native
runtime/memory checks. These gates need a later reviewed certification writer;
the draft manifest is not a production freeze, even if its hashes all match.
Sobol and optimization remain deferred.
