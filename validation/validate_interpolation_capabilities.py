"""Tiny Phase C backend checks plus one small geological case per method.

    python -B -m validation.validate_interpolation_capabilities

No sensitivity designs, optimization, HPC submission or production runner.
Existing outputs are never overwritten. This is capability validation, not a
new smoothing-range diagnostic or a comparison of optimized methods.
"""

from dataclasses import asdict
import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from thesis_AHS.configuration_v2 import resolve_sampling_configuration
from thesis_AHS.geometry import sample_configurable_geometry
from thesis_AHS.interpolation_v2 import observation_frame, run_interpolation_v2
from thesis_AHS.evaluation import evaluate_reconstruction
from core.structural_modeling_components.interpolator_functions.interpolator_parameters import RBFParams, OKParams, UKParams
from core.structural_modeling_components.interpolator_functions.radial_basis_function import interpolate_group_radial_basis_function
from core.structural_modeling_components.interpolator_functions.ordinary_kriging import interpolate_group_ordinary_kriging
from core.structural_modeling_components.interpolator_functions.universal_kriging import interpolate_group_universal_kriging
from validation.validate_configurable_fold import example_configuration as geometry_example
from validation.validate_sampling_redesign import write_csv, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/scientific_validation/interpolation_phase_c_v1"
BACKENDS = {"rbf": (RBFParams, interpolate_group_radial_basis_function),
            "ordinary_kriging": (OKParams, interpolate_group_ordinary_kriging),
            "universal_kriging": (UKParams, interpolate_group_universal_kriging)}


def tiny_inputs():
    rng = np.random.default_rng(43)
    xy = rng.random((12, 2))
    lower = .3+.06*np.sin(6*xy[:, 0])
    frame = pd.DataFrame(np.concatenate((np.column_stack((xy, lower)), np.column_stack((xy, lower+.3)))), columns=["X", "Y", "Z"])
    frame["formation"] = ["rock1"]*12+["rock2"]*12
    grid = SimpleNamespace(resolution=(5, 4, 3), gridx=np.linspace(0, 1, 5),
                           gridy=np.linspace(0, 1, 4), gridz=np.linspace(0, 1, 3))
    return frame, grid


def backend_field(method, parameters, frame=None, grid=None):
    if frame is None:
        frame, default_grid = tiny_inputs()
        if grid is None:
            grid = default_grid
    cls, backend = BACKENDS[method]
    params = cls(**parameters)
    group = SimpleNamespace(name="capability", structural_elements=[SimpleNamespace(name="rock2"), SimpleNamespace(name="rock1")],
                            get_interpolation_params=lambda: params)
    return backend(group=group, grid=grid, group_surface_points_df=frame)[0]


def kriging_parameters(**updates):
    values = dict(variogram_model="gaussian", range=1.2, sill=1., nugget=.1,
                  anisotropy_scaling_y=.8, anisotropy_scaling_z=1.4,
                  anisotropy_angle_x=10., anisotropy_angle_y=20., anisotropy_angle_z=30., neighbors=None)
    values.update(updates)
    return values


def example_configuration(method):
    config = geometry_example(n_locations=12)
    config["purpose"] = "interpolation_validation"
    if method == "rbf":
        config["interpolation"] = {"method": method, "conditions": {"kernel": "thin_plate_spline", "degree": None},
                                   "settings": {"epsilon": None, "neighbors": None}}
        config["fixed"].update(log10_smoothing=2., a_z=1.)
    else:
        if method not in BACKENDS:
            raise ValueError("Unknown capability method.")
        conditions = {"variogram_model": "gaussian"}
        if method == "universal_kriging":
            conditions["drift_terms"] = ["regional_linear"]
        config["interpolation"] = {"method": method, "conditions": conditions, "settings": {"neighbors": None}}
        params = kriging_parameters(range=1000., nugget=.05, anisotropy_scaling_y=1., anisotropy_scaling_z=1.,
                                    anisotropy_angle_x=0., anisotropy_angle_y=0., anisotropy_angle_z=0.)
        config["fixed"].update({key: value for key, value in params.items() if key not in {"variogram_model", "neighbors"}})
    return config


def run_validation(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output/name).exists() for name in ("capability_manifest.json", "backend_diagnostics.csv", "geological",
                                             "rbf_fields.npz", "sill_nugget_invariance.csv", "nugget_fraction_checks.csv")):
        raise ValueError("Capability outputs already exist; select a fresh directory.")
    started = perf_counter()
    rows = []
    rbf_fields = {}
    for label, settings in (
        ("default", {}), ("degree_1", {"degree": 1}), ("degree_2", {"degree": 2}),
        ("a_z_1", {"a_z": 1.}), ("a_z_0.5", {"a_z": .5}), ("a_z_2", {"a_z": 2.}),
        ("smoothing_0.2", {"smoothing": .2}),
    ):
        field = backend_field("rbf", {"smoothing": .02, **settings})
        rbf_fields[label] = field
        difference = float(np.max(np.abs(field-rbf_fields["default"])))
        rows.append({"method": "rbf", "case": label, "minimum": float(field.min()), "maximum": float(field.max()),
                     "maximum_difference_from_reference": difference, "finite": bool(np.isfinite(field).all())})
    np.testing.assert_array_equal(rbf_fields["default"], rbf_fields["degree_1"])
    np.testing.assert_array_equal(rbf_fields["default"], rbf_fields["a_z_1"])
    np.savez(output / "rbf_fields.npz", **rbf_fields)
    before = output / "legacy_rbf_reference.npz"
    legacy_difference = None
    if before.exists():
        np.testing.assert_array_equal(np.load(before)["field"], rbf_fields["default"])
        legacy_difference = 0.
    invariance = []
    fraction_checks = []
    for method in ("ordinary_kriging", "universal_kriging"):
        baseline = backend_field(method, kriging_parameters())
        for scale in (.1, 1., 10.):
            field = backend_field(method, kriging_parameters(sill=scale, nugget=.1*scale))
            difference = float(np.max(np.abs(field-baseline)))
            np.testing.assert_allclose(field, baseline, atol=1e-10, rtol=0)
            invariance.append({"method": method, "full_sill": scale, "nugget": .1*scale,
                               "nugget_fraction": .1, "maximum_mean_prediction_difference": difference})
        for fraction in (.05, .1, .4):
            field = backend_field(method, kriging_parameters(nugget=fraction))
            fraction_checks.append({"method": method, "full_sill": 1., "nugget_fraction": fraction,
                                    "physical_nugget": fraction, "maximum_prediction_difference_from_fraction_0_1": float(np.max(np.abs(field-baseline)))})
        for label, settings in (("rotated_anisotropic", kriging_parameters()),
                                ("unrotated_anisotropic", kriging_parameters(anisotropy_angle_x=0., anisotropy_angle_y=0., anisotropy_angle_z=0.))):
            field = backend_field(method, settings)
            rows.append({"method": method, "case": label, "minimum": float(field.min()), "maximum": float(field.max()),
                         "maximum_difference_from_reference": float(np.max(np.abs(field-baseline))), "finite": bool(np.isfinite(field).all())})
    write_csv(output / "backend_diagnostics.csv", rows)
    write_csv(output / "sill_nugget_invariance.csv", invariance)
    write_csv(output / "nugget_fraction_checks.csv", fraction_checks)
    geological = output / "geological"
    geological.mkdir()
    geological_rows = []
    for method in BACKENDS:
        config = example_configuration(method)
        geometry, design, observations = sample_configurable_geometry(config)
        resolved = resolve_sampling_configuration(config)["interpolation"]
        reconstruction = run_interpolation_v2(resolved, observation_frame(observations),
            grid_extent=config["geometry"]["domain"], grid_resolution=(9, 7, 11))
        metrics, surfaces = evaluate_reconstruction(reconstruction, geometry.interfaces, tolerance=20.)
        assert reconstruction.scalar_field.shape == (9, 7, 11)
        assert np.isfinite(reconstruction.scalar_field).all()
        write_json(geological / f"{method}_configuration.json", config)
        write_json(geological / f"{method}_resolved.json", resolved)
        np.savez(geological / f"{method}_arrays.npz", **surfaces, scalar_field=reconstruction.scalar_field, lithology=reconstruction.lithology)
        geological_rows.append({"method": method, **observations.counts, **asdict(metrics)})
    write_csv(output / "geological_metrics.csv", geological_rows)
    sources = ["thesis_AHS/configuration_v2.py", "thesis_AHS/parameter_registry.py", "thesis_AHS/interpolation_v2.py",
               "validation/validate_interpolation_capabilities.py"]
    sources += [f"core/structural_modeling_components/interpolator_functions/{name}.py" for name in
                ("interpolator_parameters", "radial_basis_function", "ordinary_kriging", "universal_kriging")]
    manifest = {"purpose": "Phase C capability checks, not a sensitivity study or smoothing diagnostic",
                "small_geological_evaluations": 3, "grid_resolution": [9, 7, 11],
                "backend_fit_count": 25, "sill_invariance_absolute_tolerance": 1e-10,
                "legacy_rbf_maximum_difference": legacy_difference, "production_bounds_approved": False,
                "versions": {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "scipy", "pykrige", "pydantic")}},
                "source_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},
                "wall_seconds": perf_counter()-started}
    write_json(output / "capability_manifest.json", manifest)
    return rows, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        rows, manifest = run_validation(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Capability validation failed: {error}\n")
    print(f"Saved {len(rows)} backend diagnostic rows and three small geological cases to {args.output}")
    print(f"Wall time: {manifest['wall_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
