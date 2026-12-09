"""Standalone Task 4 diagnostics, never a frozen-campaign/provenance bypass.

Run from the integration root with an explicit fresh --output directory on D:.
Only five small geological fits and six tiny analytical RBF fits are performed.
Native snapping is observed without changing its behaviour. No source guard,
experimental bound, registry entry, or historical result is rewritten.
"""

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.interpolate import RBFInterpolator

from thesis_AHS.configuration_v2 import resolve_sampling_configuration
from thesis_AHS.interface_extraction import evaluate_versioned, extract_interface
from thesis_AHS.interpolation_v2 import native_backend_configuration, observation_frame, run_interpolation_v2
from thesis_AHS.realizations_v2 import observation_identity, sample_realized
from validation.validate_interpolation_capabilities import backend_field, example_configuration, tiny_inputs


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save(figure, path):
    FigureCanvasAgg(figure)
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=170)
    figure.clear()


def run_validation(output):
    from core.structural_modeling_components import general
    from core.structural_modeling_components.interpolator_functions.fitted_field import snap_to_isovalues
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"
    figures.mkdir()
    rows, scaling = [], []
    points, grid = tiny_inputs()
    queries = np.stack(np.meshgrid(grid.gridx, grid.gridy, grid.gridz, indexing="ij"), axis=-1).reshape(-1, 3)
    for scale in (.5, 1., 2.):
        r = resolve_sampling_configuration(example_configuration("rbf"))["interpolation"]
        r["input_values"]["a_z"] = r["physical_values"]["a_z"] = scale
        native = native_backend_configuration(r)["backend_parameters"]
        native["smoothing"] = .02
        actual = backend_field("rbf", native, points, grid)
        metric = np.array([1., 1., scale])
        independent = RBFInterpolator(points[["X", "Y", "Z"]].to_numpy()*metric,
            points.formation.map({"rock1": 1., "rock2": 2.}).to_numpy(), kernel="thin_plate_spline", smoothing=.02, degree=1)(queries*metric).reshape(grid.resolution).T
        np.testing.assert_array_equal(actual, independent)
        scaling.append({"a_z": scale, "maximum_absolute_difference": float(np.max(np.abs(actual-independent))), "exactly_equal": True})
    base_observation_hash = None
    for label, method, scale in (("rbf_az_0_5", "rbf", .5), ("rbf_az_1", "rbf", 1.), ("rbf_az_2", "rbf", 2.),
                                  ("ordinary_kriging", "ordinary_kriging", None), ("universal_kriging", "universal_kriging", None)):
        config = example_configuration(method)
        config["experiment_id"] = "task4_native_diagnostic_"+label
        config["fixed"].update(n_locations=49, coverage=1., completeness=1., noise_z_std=0.)
        if scale is not None:
            config["fixed"]["a_z"] = scale
            config["interpolation"]["conditions"]["degree"] = 1
        geometry, design, obs = sample_realized(config)
        before_hash = observation_identity(obs)
        if base_observation_hash is None:
            base_observation_hash = before_hash
        assert before_hash == base_observation_hash
        points = observation_frame(obs)
        preserved = points.copy(deep=True)
        resolved = resolve_sampling_configuration(config)["interpolation"]
        native = native_backend_configuration(resolved)
        captured = []
        def observe_snap(values, isovalues):
            snapped = snap_to_isovalues(values, isovalues)
            captured.append((np.array(values, copy=True), snapped.copy()))
            return snapped
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch.object(general, "snap_to_isovalues", side_effect=observe_snap):
                model = run_interpolation_v2(resolved, points, grid_extent=config["geometry"]["domain"], grid_resolution=(13,11,21))
        runtime = perf_counter()-start
        pd.testing.assert_frame_equal(points, preserved)
        assert observation_identity(obs) == before_hash
        metrics, surfaces, extraction = evaluate_versioned(model, geometry.interfaces, 20.)
        assert len(captured) == 1
        raw, snapped = captured[0]
        slices = tuple(slice((n-m)//2, (n-m)//2+m) for n,m in zip(raw.shape, model.scalar_field.shape))
        raw_center = raw[slices]
        np.testing.assert_array_equal(snapped[slices], model.scalar_field)
        # Same lithology block isolates extraction-only differences; classification
        # differences are counted separately from the native >= isovalue rules.
        raw_metrics, _, _ = evaluate_versioned(replace(model, scalar_field=raw_center), geometry.interfaces, 20.)
        raw_lith = np.where(raw_center >= 2., model.element_ids["rock2"], np.where(raw_center >= 1., model.element_ids["rock1"], 0))
        row = dict(case=label, method=method, runtime_seconds=runtime, n_locations=len(design.xy),
                   n_observations=len(obs.z_observed), observations_sha256=before_hash,
                   data_byte_identical_across_cases=True, success=True, **metrics,
                   maximum_scalar_snapping_difference=float(np.max(np.abs(model.scalar_field-raw_center))),
                   snapped_voxel_count=int(np.count_nonzero(model.scalar_field != raw_center)),
                   changed_lithology_voxel_count=int(np.count_nonzero(model.lithology != raw_lith)),
                   snapping_rmse_difference=metrics["mean_rmse"]-raw_metrics["mean_rmse"],
                   snapping_mae_difference=metrics["mean_mae"]-raw_metrics["mean_mae"],
                   snapping_quality_difference=metrics["quality_mean_percent"]-raw_metrics["quality_mean_percent"])
        rows.append(row)
        write_json(output / (label+".json"), {"configuration": config, "resolved": resolved,
            "native": native, "metrics": row, "realization": design.resolved["realization"],
            "resolved_geometry": geometry.physical_values, "extraction": extraction,
            "warnings": [str(w.message) for w in caught], "production_authorized": False})
        np.savez_compressed(output / (label+".npz"), **surfaces, scalar_field=model.scalar_field, lithology=model.lithology,
                            observation_xy=obs.xy, observation_z=obs.z_observed)
        fig = Figure(figsize=(7,4.5)); ax = fig.subplots()
        iy = len(model.grid.gridy)//2
        for which, color in (("lower", "tab:blue"), ("upper", "tab:orange")):
            ax.plot(surfaces["X"][:,iy], surfaces["true_"+which][:,iy], color=color, linestyle="--", label="true "+which)
            ax.plot(surfaces["X"][:,iy], surfaces["pred_"+which][:,iy], color=color, label="reconstructed "+which)
        ax.set(xlim=(0,1000), ylim=(0,1000), xlabel="X (model units)", ylabel="Z (model units)", title=label+"; middle-Y section")
        ax.legend(fontsize=8); fig.tight_layout(); save(fig, figures / (label+"_2d.png"))
        fig = Figure(figsize=(7,6)); ax = fig.add_subplot(projection="3d")
        for which, color in (("lower", "tab:blue"), ("upper", "tab:orange")):
            ax.plot_surface(surfaces["X"], surfaces["Y"], surfaces["pred_"+which], color=color, alpha=.5)
            ax.plot_wireframe(surfaces["X"], surfaces["Y"], surfaces["true_"+which], color="black", linewidth=.4)
        ax.scatter(obs.xy[:,0], obs.xy[:,1], obs.z_observed, s=6, c="black")
        ax.set(xlim=(0,1000), ylim=(0,1000), zlim=(0,1000), xlabel="X", ylabel="Y", zlabel="Z", title=label+"; wireframe = truth")
        ax.set_box_aspect((1,1,1)); ax.view_init(elev=25, azim=-55)
        fig.tight_layout(); save(fig, figures / (label+"_3d.png"))
    pd.DataFrame(rows).to_csv(output / "geological_diagnostics.csv", index=False, mode="x")
    synthetic = np.array([[[0., 1.+1e-10, 2.]]])
    synthetic_grid = type("Grid", (), {"gridz": np.array([0.,1.,2.])})()
    raw_z, _ = extract_interface(synthetic, 1., synthetic_grid)
    snap_z, _ = extract_interface(snap_to_isovalues(synthetic, [1.]), 1., synthetic_grid)
    manifest = {"diagnostic_identity": "task4_native_interpolation_v1", "production_authorized": False,
        "integration_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "pinned_upstream": "b4ab364938a9e9167c502d53bad1fb767e8ea9e8", "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "PyKrige", "SALib")},
        "rbf_metric_equivalence": scaling, "geological_fits": 5, "tiny_native_rbf_fits": 3,
        "tiny_independent_scipy_fits": 3, "models_from_production_campaigns": 0, "sbatch_calls": 0,
        "observation_sha256_shared_by_all_cases": base_observation_hash,
        "synthetic_snap_crossing_maximum_depth_difference": float(np.max(np.abs(snap_z-raw_z))),
        "files_sha256": {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.rglob("*")) if p.is_file()}}
    write_json(output / "diagnostic_manifest.json", manifest)
    print(json.dumps({"rows": rows, "scaling": scaling, "synthetic_snap_depth_difference": manifest["synthetic_snap_crossing_maximum_depth_difference"]}, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run_validation(parser.parse_args().output)
