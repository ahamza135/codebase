# Phase C: method-specific interpolation capabilities

Phase C exposes backend capabilities and validates tiny deterministic cases.
It does not approve production factor bounds, run screening, add selection
rules, optimize parameters or integrate schema-v2 with production/HPC execution.
Historical schema-v1 configurations, results, fixtures, workers, sampling,
geometry, evaluation and source-hash checks remain unchanged.

Installed reference versions: Python 3.11.9, SciPy 1.13.0, PyKrige 1.7.3,
NumPy 1.26.4. No dependency installation or upgrade was performed.

## RBF thin-plate spline

WBGeo previously omitted `degree` when constructing SciPy's `RBFInterpolator`.
SciPy 1.13.0 resolves this to degree 1 for TPS. The new WBGeo model adds
`degree=None`, still omitting the keyword when unspecified. Explicit TPS degrees
must be integers >=1; booleans, floating values and lower degrees are rejected.
SciPy's below-minimum options can remove the usual well-posedness guarantees;
the stricter explicit TPS policy here does not change the historical default.
The added polynomial contributes `P(x)b` to the implicit scalar field. At large
smoothing, fitting approaches polynomial least squares. Degree 1 therefore tends
toward a planar scalar field, whose level sets are planes. This need not mean
horizontal surfaces. Higher degree permits different polynomial behavior but
does not automatically produce geologically credible reconstructions.
See the [SciPy 1.13 documentation](https://docs.scipy.org/doc/scipy-1.13.0/reference/generated/scipy.interpolate.RBFInterpolator.html).

Degree is initially an experimental/discrete **condition**, not a continuous
physical factor or an automatically quantized Morris variable. The schema stores
the declared degree (including None), with effective TPS default 1 documented.

A polynomial through degree d in three coordinates has `choose(d+3,3)` columns:
4 for degree 1, 10 for degree 2, 20 for degree 3. Configuration validation checks
the minimum observation count over sampling-factor bounds. The WBGeo backend
also checks the actual count and global polynomial matrix rank for explicit
degree or a_z settings. The schema-v2 adapter applies that check even when degree
is unspecified. Legacy unspecified-degree/a_z=1 calls retain SciPy's validation
and control flow. Checks use centered/scaled coordinates and NumPy's rank
tolerance and respect neighborhood size where applicable. Local-neighborhood
rank is still checked by SciPy; a global test cannot guarantee every local fit.

In particular, arbitrarily many samples on two flat parallel planes do not
support a full-rank quadratic polynomial: `(z-z_lower)*(z-z_upper)` vanishes
on every sample. Curved tiny data, rather than this degenerate example, are used
to test degree-2 forwarding and numerical behavior. There is no silent fallback
to a lower degree, pseudoinverse or different observation set.

### Vertical coordinate metric

The WBGeo RBF parameter `a_z` is a positive finite scalar with default 1:

`T(x,y,z) = (x, y, a_z*z)`.

Apply T to both observation and query coordinates, including padded query points
created by WBGeo. Transformed arrays stay internal. Never change physical input
tables, the geometry, returned grid, plotted coordinates, lithology coordinates
or interface tolerance. At a_z=1, skip the multiplication entirely, preserving
the historical floating-point arithmetic. This differs from scaling the entire
coordinate system or using TPS epsilon. Large/small scales can damage numerical
conditioning; values 0.5, 1 and 2 are validation examples, not approved bounds.

`log10_smoothing` remains a design-space input; physical smoothing is `10**value`.
Overflow/underflow to an invalid physical value is rejected. It must be revisited
jointly with degree, coordinate metric, geometry, observation count and sampling
pattern. Historical [2,5] and revised [2,3.5] configurations remain evidence for
their original settings, not automatically valid future bounds.

For schema-v2 TPS, epsilon is fixed to None and excluded as an independent
factor. Its scale effect is confounded with smoothing for this kernel. Neighbors
is fixed to None for the current data sizes. The kernel is an explicit condition;
Phase C does not introduce new kernels or categorical-to-continuous encodings.

## Ordinary and Universal Kriging

The new adapter reuses WBGeo's existing `OrdinaryKriging3D` and
`UniversalKriging3D` paths. Supported schema-v2 variograms are Gaussian, spherical
and exponential, each explicitly fixed as a condition. WBGeo forwards their
parameter list as `[full_sill, range, nugget]`. Full sill differs from partial
sill by the nugget. Range is a distance in the anisotropy-adjusted frame; its
precise practical interpretation depends on the chosen variogram model.

Linear/power variograms need other parameterizations, and custom models need
functions. They are rejected by this schema rather than passed an incorrectly
shaped triplet. The 3D hole-effect option is also not exposed. PyKrige supports
more options than this deliberately limited schema. See the
[OK documentation](https://geostat-framework.readthedocs.io/projects/pykrige/en/stable/generated/pykrige.ok3d.OrdinaryKriging3D.html).

`sill` and `nugget` use **implicit structural-scalar units squared**, not Z units.
Nugget is not vertical measurement noise. Require sill>0, range>0 and
`0 <= nugget <= full_sill`. For active independent bounds the entire rectangle
must satisfy `nugget_max <= sill_min`, avoiding invalid design rows.

### Anisotropy convention and scalar dimensions

PyKrige describes its angles as CCW coordinate-system rotations in degrees, in
X, then Y, then Z order, with Y/Z stretching afterward in that rotated frame.
Values are forwarded without changing sign, sequence or convention. Its installed
implementation operates about its data center with the coordinate transform
`diag(1,scale_y,scale_z) * Rz(-angle_z) * Ry(-angle_y) * Rx(-angle_x)`.
That negative sign is part of the coordinate-frame transform, not an adapter
conversion. It must not be confused with the geometry family's clockwise
azimuth from +Y. Angles have zero defaults, preserving previous predictions.

Conceptual parameter groups do not determine SA dimension count:

| Choice | Actual scalar controls / mapping |
|---|---|
| Full scaling | Separate `anisotropy_scaling_y` and `anisotropy_scaling_z`. |
| Restricted vertical scaling | Fix scaling_y=1; vary scaling_z explicitly. |
| Full orientation | Separate angle_x, angle_y, angle_z. |
| Restricted orientation | Fix two declared angles; vary the third. |

No single scalar secretly controls multiple independent quantities. Rotation
alone is not identifiable when both scales are 1: Euclidean distances are
rotation-invariant. Restricted axis choices must be justified before screening.
WBGeo's pre-existing `anisotropy_scaling_x` field is not a PyKrige3D parameter
and was not forwarded; it remains unchanged and is not exposed as a new factor.

UK explicitly supports `drift_terms=[]` or `['regional_linear']` in schema-v2.
The former disables regional drift, the latter requests it. Specified/functional
drifts require extra arrays/callables and are not silently accepted without
them. Legacy UK drift defaults are not changed. See the
[UK documentation](https://geostat-framework.readthedocs.io/projects/pykrige/en/stable/generated/pykrige.uk3d.UniversalKriging3D.html).

Schema-v2 uses global neighborhoods (neighbors=None) for both Kriging methods.
The existing UK moving-window heuristic can request a loop backend, which the
installed UK execute API does not support. Phase C avoids that path explicitly;
it does not alter legacy heuristics or claim UK moving-window support.

### Absolute sill and nugget fraction

For fixed geometry, values, range, anisotropy and drift, multiplying every
variogram value by c>0 rescales the Kriging system's variance block. The weights
can remain unchanged while constraint multipliers rescale; predicted means
therefore need not change. Predicted variance generally does rescale. This
argument concerns proportional scaling of sill **and nugget**, not changing
sill alone while holding a nonzero nugget fixed.

Tiny actual WBGeo-backend tests used full sill 0.1/1/10 and nugget 0.01/0.1/1
(fixed fraction 0.1), with tolerance atol=1e-10, rtol=0. Maximum predicted-mean
differences were 2.220446049250313e-14 (OK) and 9.14823772291129e-14 (UK).
This confirms mean invariance within this tested setup. It does not establish
invariance of uncertainty, fitted variograms, all numerical solvers or every
future model objective. Sill remains exposed; exclusion/reparameterization is
a scientific decision for later screening design.

The conceptual representation `nugget = nugget_fraction * full_sill` was also
tested at fractions 0.05/0.1/0.4 with sill=1. Changing the fraction from 0.1
to 0.4 changed means by up to 0.190208 (OK) and 0.092040 (UK). No new
`nugget_fraction` production factor or automatic conversion was introduced.

## Schema and typed registry

Use purpose `interpolation_validation` with the unchanged Phase B geometry and
Phase A sampling/replication sections. Replace only the interpolation definition
and applicable scalar values when switching methods. Do not reuse RBF factors
with Kriging or Kriging factors with RBF.

```json
"interpolation": {
  "method": "rbf",
  "conditions": {"kernel": "thin_plate_spline", "degree": null},
  "settings": {"epsilon": null, "neighbors": null}
}
```

Its applicable scalar inputs, declared exactly once in top-level `fixed` or
ordered `factors`, are `log10_smoothing` and `a_z`.

```json
"interpolation": {
  "method": "universal_kriging",
  "conditions": {"variogram_model": "gaussian", "drift_terms": ["regional_linear"]},
  "settings": {"neighbors": null}
}
```

OK uses the same structure without drift_terms. Both require range, sill,
nugget, two scaling values and three angles as fixed values or scalar factors.
Thus a fully expanded Kriging interpolation block has eight numeric dimensions,
not five conceptual groups. Kernel/variogram/drift/degree remain conditions.

Each new registry entry records canonical ID, methods, kind, units, transform,
intended usage, default/fixed behavior and constraints. Method applicability is
enforced by configuration. Resolved interpolation metadata retains input values
separately from the physical settings, including transformed smoothing and a_z.
Declared scalar inputs remain explicit; there is no inherited production bound.
Complete example configurations are generated by `example_configuration(method)`
in the validation script, not added to the production configs directory.

The adapter checks resolved settings against their inputs before calling WBGeo.
WBGeo assembly requires orientation rows even though all three backends ignore
them. The existing helper supplies placeholder upward gradients at actual
observed coordinates; no orientation constraints are used by these fits.
Surface tables are copied before assembly because WBGeo categorizes formation
labels in place. This protects caller data and physical coordinates.

## Exact core changes and compatibility policy

Only four core files change:

1. `interpolator_parameters.py`: optional RBF degree, positive a_z, and zero-default
   Kriging angles. UK inherits the angles. Existing heuristic values are preserved.
2. `radial_basis_function.py`: polynomial-support preflight, optional degree keyword,
   internal observation/query metric transform; old degree-None/a_z=1 path retains
   coordinate arithmetic and kernel/smoothing/epsilon/neighbors behavior.
3. `ordinary_kriging.py`: forward the three supported PyKrige angles.
4. `universal_kriging.py`: forward the same angles; drift handling is unchanged.

No UI, WBGeo general assembly, phantom logic, historical adapter, scientific
worker, metrics, sample generation or geological formulas were rewritten.

These approved edits change scientific source hashes. Existing frozen historical
experiments must still reject execution with source verification enabled under
this new code. Reading/analyzing their saved results is distinct from rerunning
them. Their manifests are not updated to the new hashes, and checks are not
disabled. Reproduce their execution environment/source revision when needed.
Numerical backward compatibility is verified with saved worker regressions and
an independent SciPy/default backend comparison, not by pretending source bytes
are unchanged. Fresh temporary experiments in tests capture current provenance.

## Small validation and limits

Run `python -B -m validation.validate_interpolation_capabilities --output <fresh-directory>`.
It uses 24 curved, deterministic structural constraints and a 5x4x3 backend grid,
25 tiny backend fits plus one 9x7x11 geological evaluation per method. No designs,
parameter searches or full smoothing sweeps are generated. No plots open.
Core constructor spies prove degree, smoothing, both scales and all angles reach
the backends, and tests check transformed query coordinates and input immutability.

RBF tiny-case maximum field differences from the default were 0 for explicit
degree 1 and a_z=1, 0.313019 for degree 2, 0.063798 for a_z=0.5, 0.198649 for
a_z=2, and 0.059805 for changing smoothing 0.02 to 0.2. These are scalar-field
diagnostics, not percentages or reconstruction improvements. A separately saved
pre-change default backend array reproduced exactly (maximum difference 0).

The three small geological cases use identical geometry and 12 locations/24
observations. Their coarse-grid interface-match percentages were 36.507937 (RBF),
34.920635 (OK) and 37.301587 (UK); mean RMSE values were 36.762775, 53.167729 and
36.282777. With only 11 Z levels and tolerance 20, grid quantization strongly
affects these values. Settings are unoptimized examples. This is not evidence
of comparative superiority, final bounds or production reconstruction quality.

Completed reports are in
`results/scientific_validation/interpolation_phase_c_v1/final/`.
Earlier incomplete development attempts are retained in the parent/validated/
completed directories, with no successful geological outputs. They exposed the
orientation-table requirement; final adapter tests also caught and fixed caller
formation-dtype mutation. Those partial directories are not final results.
No historical files were deleted or overwritten. Final-source replay is recorded
separately when adapter-only corrections follow the initial capability report.

Remaining decisions: degree/geometry rank admissibility, smoothing revalidation
for each metric/degree combination, scientifically defensible anisotropy/range/
nugget bounds, variogram and UK drift conditions, sill identifiability for the
chosen responses, and a justified restricted/full anisotropy design. None of
these capabilities is automatically an approved Morris factor. Phases D–G,
production execution and new scientific studies remain deferred.
