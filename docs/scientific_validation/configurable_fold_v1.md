# Phase B: configurable analytical cylindrical fold

This is a new schema-v2 family, `configurable_sinusoidal_fold`. It coexists with
the historical `flat`, `gentle_fold` and `tight_fold` scenarios, whose constants,
analytical functions, workers and source-hash checks are unchanged. It initially
supports geometry/sampling validation only. There is no production Morris,
Sobol, optimization, HPC or interpolation-adapter integration in this phase.

## Definition and coordinate convention

Use a Cartesian model coordinate system with +X east, +Y north and +Z upward.
Horizontal and vertical coordinates must use consistent physical length units;
the code records model units and does not silently convert coordinate systems.
Let the fixed origin be `(ox,oy)` and azimuth theta be in **degrees clockwise
from +Y**. Its canonical interval is `0 <= theta < 180` degrees. Define

`a = (sin(theta), cos(theta))` — horizontal fold-axis direction,

`n = (cos(theta), -sin(theta))` — signed perpendicular direction,

`u = n_x*(x-ox) + n_y*(y-oy)` — fold-normal coordinate.

Trigonometric functions use radians internally after the explicit degree
conversion. At 0 degrees the axis is +Y and variation is +X, reproducing the
historical orientation. At 90 degrees the axis is +X and variation is -Y.
At 45 degrees the axis runs northeast/southwest and variation runs
southeast/northwest. Grids are never rotated or resampled.

Let lambda be wavelength, s be the maximum slope of the **folded component**,
and B the fixed base elevation. The only amplitude representation exposed as
an input is **fold_steepness s**, with

`A = s*lambda/(2*pi)` and `max_fold_slope = 2*pi*A/lambda = s`.

The interfaces are

`lower(x,y) = B + A*sin(2*pi*u/lambda) + tilt_x*(x-ox) + tilt_y*(y-oy)`

`upper(x,y) = lower(x,y) + stack_thickness`.

Wavelength and steepness can be separate scalar factors. Amplitude is derived
and cannot also be fixed/active as an independent parameter. Holding steepness
constant while increasing wavelength increases amplitude. That is the declared
scientific parameterization, not an assertion that wavelength changes only
spatial frequency. A future amplitude-based experiment would answer a different
question and must be defined separately.

The origin anchors the sinusoid's zero crossing and the regional plane's base
elevation. Origin, phase and B are fixed settings, not additional factors here.
An undirected geological axis is equivalent under 180-degree reversal, but a
signed sine also has phase polarity. The canonical interval plus the stated
normal fixes that polarity explicitly. Do not wrap or average angles across the
0/180-degree cut as though the anchored surfaces were continuous there.
Future orientation-factor bounds should avoid that cut or justify another
phase convention. No production azimuth bounds are approved by this document.

## Inputs, derived values and tilt

| Scalar geometry input | Units | Constraint / interpretation |
|---|---|---|
| `wavelength` | Horizontal model length | Strictly positive, normal-direction period. |
| `fold_steepness` | Z length / horizontal length | Nonnegative maximum sinusoidal slope, not degrees. |
| `fold_axis_azimuth` | Degrees clockwise from +Y | Canonical interval `[0,180)`; not the variation direction. |
| `tilt_x` | Z length / X length | Signed plane gradient in X. |
| `tilt_y` | Z length / Y length | Signed plane gradient in Y. |
| `stack_thickness` | Vertical model length | Strictly positive vertical separation of the interfaces. |

There are six scalar dimensions here: regional tilt is a two-component concept,
not one hidden SALib dimension. No automatic SALib parameter groups are created.
Tilt components are gradients, never angles. For example, tilt_x=0.1 raises the
plane by 100 model Z units over 1000 X units. The plane slope magnitude is
`hypot(tilt_x,tilt_y)`; no arbitrary fixed tilt direction is implied.

The folded component is invariant under `(x,y) -> (x,y)+t*a`. Without tilt,
the entire interface is invariant as well. With an arbitrary regional plane,
the full height changes by `t*(tilt_x*a_x+tilt_y*a_y)`. Shape still remains
cylindrical: its straight parallel generators have 3D direction
`(a_x,a_y,tilt dot a)`. Azimuth describes their horizontal projection; the
derived `axis_inclination_degrees = atan(tilt dot a)` records their upward
inclination in the +a direction (negative means downward). It is not another
input factor and does not use the geological convention of positive downward plunge.
Subtracting the regional plane recovers exact horizontal-axis invariance.
If tilt is perpendicular to a, total Z is invariant along the horizontal axis.
Claiming unchanged Z along that axis for arbitrary tilt would be incorrect.

The total gradient is `tilt + s*cos(2*pi*u/lambda)*n`. Reporting distinguishes
input/global folded-component steepness from the maximum **total** slope on
the declared domain. No arbitrary slope cutoff such as s<1 is imposed: finite
steep graphs can still be non-overturned.

Thickness is vertical, not normal stratigraphic thickness. The two graphs have
the same gradients and never cross when T>0. Their local normal projection of
vertical separation would depend on slope; Phase B neither models nor optimizes
normal thickness or laterally varying thickness.

## Full-domain validity before sampling or model execution

Declare the full geometry rectangle and vertical interval as
`[xmin,xmax,ymin,ymax,zmin,zmax]`. Its XY part must exactly match the Phase A
sampling domain. The validity test covers the **full XY domain**, even when
sampling coverage is small. Validity is not inferred from observation locations
or a visualization grid. Interfaces may touch the declared bounds, but may not
extend outside them. There is no clipping or alteration of the analytical model.

For a resolved geometry, extrema are calculated analytically on all four
rectangle edges. On an edge with parameter t, normal increment du and plane
increment dp, stationary points satisfy

`cos(k*(u0+du*t)) = -dp/(s*du)`, where `k=2*pi/lambda`.

Evaluate endpoints and the first/last admissible stationary point from each
cosine branch. Their sine value is constant within a branch and the plane is
linear in cycle number, so intermediate cycles cannot exceed these extrema.
At most six candidates per edge are needed even for many wavelengths.
Why do edges suffice? If `tilt dot a != 0`, no interior stationary point is
possible. If it is zero, the entire height depends only on u; every constant-u
line through the rectangle reaches its boundary with the same height. Therefore
interior extrema are also represented on edges. This argument is specific to
this cylindrical family and must not be reused uncritically for future geology.

The maximum total gradient is calculated from the attained cosine interval over
the full domain. The squared gradient norm is convex in cosine, so its maximum
is at an interval endpoint. Report the resulting positive minimum upward normal
component `1/sqrt(1+max_slope^2)`. The graph construction and this finite positive
normal enforce the non-overturned height-field restriction.

Reject nonfinite inputs/derived values, nonpositive wavelength/thickness,
invalid domains, out-of-domain interfaces and thickness lost to floating-point
rounding. A numerical guard limits absolute phase to 1e6 radians on the domain
to avoid resolving an unreasonable number of cycles in floating-point phase.
This is a numerical safety limit, not a scientifically chosen wavelength range.
Evaluation coordinates must also lie inside the declared XY domain.
Analytical extrema are evaluated in double precision; these are not interval-
arithmetic certificates. Numerical tests compare against independent dense-grid
values, analytical spot checks and historical surfaces.

When any geometry input has active bounds, configuration preflight checks a
**sufficient conservative envelope for the entire rectangular factor space**:
maximum amplitude uses `s_max*lambda_max/(2*pi)`; plane extrema use all relevant
gradient/coordinate endpoints; maximum thickness bounds the upper surface.
Numerical phase and resolved-thickness constraints are checked too. A box that
cannot be certified is rejected before producing observations or a design.
This can reject a physically feasible box because amplitude and plane extrema
need not coincide. The error means "not certified by this envelope," not proof
that every point is invalid. Tighten bounds/revise fixed settings or justify a
stronger bound in a later phase. Never generate invalid rows and drop/impute
them after execution. With fixed geometry, exact spatial extrema are used and
this conservative factor envelope is unnecessary.

## Schema-v2 and Phase A integration

Phase A sampling-only definitions retain their original shape and behavior.
For the new family use `purpose: geometry_validation`, empty `conditions: {}`
and an explicit geometry object; do not label it as a historical scenario.

```json
{
  "schema_version": 2,
  "purpose": "geometry_validation",
  "experiment_id": "fold_validation_example",
  "conditions": {},
  "geometry": {
    "family": "configurable_sinusoidal_fold",
    "settings": {"base_elevation": 400, "origin": [0, 0]},
    "domain": [0, 1000, 0, 1000, 0, 1000]
  },
  "sampling": {
    "generator": "fixed_count_sequential_v1",
    "domain": [0, 1000, 0, 1000], "candidate_count": 64
  },
  "replication": {"master_seed": 0, "replicate_id": 0},
  "factors": [],
  "fixed": {
    "n_locations": 25, "arrangement_beta": 0, "coverage": 1,
    "completeness": 0.4, "noise_z_std": 5,
    "wavelength": 1000, "fold_steepness": 0.5,
    "fold_axis_azimuth": 45, "tilt_x": 0, "tilt_y": 0,
    "stack_thickness": 200
  }
}
```

These are example values, not production bounds. To declare a future scalar
factor, move its value from `fixed` to an ordered `{name,bounds}` entry in
`factors`. Sampling and geometry factors share the typed registry and preserve
that list's order; derived amplitude and replication metadata remain ineligible.
Integer sampling mappings and random streams are unchanged. The resolver retains
design coordinates, physical input values, derived geometry values with units,
fixed settings and full-domain validation diagnostics separately.

`sample_configurable_geometry(config, design_values)` first validates geometry,
then calls the existing Phase A XY generator and observation builder. Truth is
evaluated at the actual sites; completeness selects lower-interface observations;
independent vertical error is then added. The same XY/priority/noise realization
can be reused across geometries. No sampling logic is reimplemented here.
The truth interfaces' domain validity does not guarantee that unbounded Gaussian
measurement errors stay inside the domain or preserve observed ordering; those
observation policies remain separate and existing Phase A flags are retained.
The callable `.interfaces(x,y)` returns the same lower/upper array convention
used by the current evaluation framework, but the production worker is not
modified and schema-v2 production preparation remains disabled.

## Validation artifacts and compatibility

Run `python -B -m validation.validate_configurable_fold`. It creates 12 compact
cases covering wavelength 600/1000/1400, steepness 0.2/0.5/1.2, azimuth 0/45/90,
tilt_x or tilt_y 0.1, thickness 100/200/300, and a combined rotated/tilted case
with incomplete/noisy sampling. Eleven cases reuse exactly the same 25 sites;
the combined case uses 40 sites, coverage 0.64, completeness 0.5, noise SD 5,
replicate 1. Each case saves configuration/resolved JSON, sites/observations CSV,
2D X-Z and normal sections with a sampling map, and a 3D interface plot.
Axis limits and color limits are shared for comparable figures. Summary CSV
contains analytical extrema, minimum separation, maximum total slope, validity,
all input/resolved values, sampling diagnostics/counts and runtime. Two invalid
controls demonstrate domain and positive-thickness rejection. No WBGeo model
evaluations or sensitivity designs are generated. Existing outputs are refused.

Reference tests recover historical flat/gentle/tight interfaces with azimuth 0,
origin (0,0), zero tilt, their historical wavelength/thickness/base, and
`s=2*pi*A/lambda`, within absolute tolerance 1e-12 and relative tolerance zero.
Historical implementations are not redirected through this family. Existing
schema-v1 regressions remain the scientific acceptance tests; protected files
and Phase A validation artifacts are checked for unchanged SHA-256 values.

Recorded example diagnostics (model length units; slopes are ratios):

| Case | Derived amplitude | Lower Z min/max | Upper Z min/max | Maximum total slope |
|---|---:|---|---|---:|
| reference | 79.577472 | 320.422528 / 479.577472 | 520.422528 / 679.577472 | 0.500000 |
| long wavelength | 111.408460 | 291.384783 / 511.408460 | 491.384783 / 711.408460 | 0.500000 |
| short wavelength | 47.746483 | 352.253517 / 447.746483 | 552.253517 / 647.746483 | 0.500000 |
| gentle | 31.830989 | 368.169011 / 431.830989 | 568.169011 / 631.830989 | 0.200000 |
| steep | 190.985932 | 209.014068 / 590.985932 | 409.014068 / 790.985932 | 1.200000 |
| azimuth 45 | 79.577472 | 320.422528 / 479.577472 | 520.422528 / 679.577472 | 0.500000 |
| azimuth 90 | 79.577472 | 320.422528 / 479.577472 | 520.422528 / 679.577472 | 0.500000 |
| tilt_x | 79.577472 | 393.825609 / 506.174391 | 593.825609 / 706.174391 | 0.600000 |
| tilt_y | 79.577472 | 320.422528 / 579.577472 | 520.422528 / 779.577472 | 0.509902 |
| thin stack | 79.577472 | 320.422528 / 479.577472 | 420.422528 / 579.577472 | 0.500000 |
| thick stack | 79.577472 | 320.422528 / 479.577472 | 620.422528 / 779.577472 | 0.500000 |
| combined | 127.323954 | 261.158564 / 578.841436 | 441.158564 / 758.841436 | 1.085221 |

All twelve passed domain validity and interface ordering. Minimum vertical
separations were their declared thicknesses (100, 180, 200 or 300). The combined
case retained 40 locations, 20 complete boreholes, 40 upper observations and
20 lower observations: 60 observations in total. Two deliberately invalid
controls were rejected rather than repaired. There were zero WBGeo evaluations.

Full precision, inputs, counts and resolved metadata are under
`results/scientific_validation/configurable_fold_phase_b_v1/`. Its 26 figures
comprise two per case plus orientation and cross-section comparison figures.
Replaying all twelve saved observation tables gave zero numerical difference.
Replaying all eighteen saved Phase A sampling cases also gave zero difference
in XY, truth, errors and observations. On the reference 67-by-71 grid, maximum
new-family versus historical-surface differences were 0 (flat),
1.1368683772161603e-13 (gentle fold), and 3.410605131648481e-13 (tight fold),
all below the predeclared absolute tolerance 1e-12, with relative tolerance zero.
These comparisons validate compatibility; the historical functions remain
the functions used for historical experiments.

An additional existing-evaluator API check used analytical scalar fields on a
small synthetic grid containing the true interface levels, without fitting an
interpolator or changing production grids. All twelve cases gave 100 percent
interface/lithology matches. Nearest-scalar extraction encountered round-off
ties at adjacent floating-point Z levels: maximum surface difference was
1.1368683772161603e-13 and maximum mean RMSE was 2.1484792853768067e-14.
The initial exact-zero assertion was too strict; the check uses the existing
absolute tolerance 1e-12, relative tolerance zero. No metric or extraction
formula was altered. This is an API compatibility check, not evidence of actual
interpolation quality or a new reconstruction experiment.

## Deferred scientific choices

No production geometry-factor bounds have been approved. Useful ranges depend
on domain size, acquisition, target fold complexity and the fixed phase anchor.
The conservative factor envelope, phase convention, noise acceptance and
interpolation conditioning deserve review before expanded screening.

Explicitly deferred: hinge shape, asymmetry, non-cylindricity, layer count,
lateral thickness variation, amplitude decay, fold class and stochastic geometry
realization. Overturned folds cannot be represented by this height-field family.
Normal thickness and changes to interpolation, RBF degree/anisotropy, Kriging,
Morris-to-Sobol selection and HPC pilots are outside Phase B.
