"""Small analytical geometry diagnostic; no WBGeo, SA, optimization or scheduler.

    python -B -m validation.validate_configurable_fold

Outputs are created exclusively in a new directory. An integrity reference
may already be present; existing validation artifacts are never overwritten.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from thesis_AHS.configuration_v2 import validate_configuration_v2
from thesis_AHS.geometry import sample_configurable_geometry
from thesis_AHS.parameter_registry import GEOMETRY_PARAMETERS
from thesis_AHS.sampling_diagnostics import sampling_diagnostics
from validation.validate_sampling_redesign import example_configuration as sampling_example, write_csv, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/scientific_validation/configurable_fold_phase_b_v1"


def example_configuration(**updates):
    config = sampling_example()
    config.update(purpose="geometry_validation", conditions={})
    config["geometry"] = {
        "family": "configurable_sinusoidal_fold",
        "settings": {"base_elevation": 400., "origin": [0., 0.]},
        "domain": [0., 1000., 0., 1000., 0., 1000.],
    }
    config["fixed"].update(wavelength=1000., fold_steepness=.5, fold_axis_azimuth=0.,
                           tilt_x=0., tilt_y=0., stack_thickness=200.)
    for name, value in updates.items():
        if name == "replicate_id":
            config["replication"][name] = value
        else:
            config["fixed"][name] = value
    return config


def validation_configurations():
    return [
        ("reference", example_configuration()),
        ("long_wavelength", example_configuration(wavelength=1400.)),
        ("short_wavelength", example_configuration(wavelength=600.)),
        ("gentle", example_configuration(fold_steepness=.2)),
        ("steep", example_configuration(fold_steepness=1.2)),
        ("azimuth_45", example_configuration(fold_axis_azimuth=45.)),
        ("azimuth_90", example_configuration(fold_axis_azimuth=90.)),
        ("tilt_x", example_configuration(tilt_x=.1)),
        ("tilt_y", example_configuration(tilt_y=.1)),
        ("thin_stack", example_configuration(stack_thickness=100.)),
        ("thick_stack", example_configuration(stack_thickness=300.)),
        ("combined", example_configuration(wavelength=800., fold_steepness=1., fold_axis_azimuth=45.,
                                           tilt_x=.08, tilt_y=-.04, stack_thickness=180.,
                                           n_locations=40, coverage=.64, completeness=.5,
                                           noise_z_std=5., replicate_id=1)),
    ]


def _save(figure, path):
    figure.tight_layout()
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=150)
    figure.clear()


def _normal_section(geometry):
    xmin, xmax, ymin, ymax = geometry.domain[:4]
    cx, cy = (xmin+xmax)/2, (ymin+ymax)/2
    nx, ny = geometry.normal
    reach = min(limit for limit in (
        (xmax-xmin)/(2*abs(nx)) if nx else float("inf"),
        (ymax-ymin)/(2*abs(ny)) if ny else float("inf"),
    ))
    # Stay within the declared rectangle despite endpoint float arithmetic.
    distance = np.linspace(-reach*(1-1e-12), reach*(1-1e-12), 301)
    lower, upper = geometry.interfaces(cx+distance*nx, cy+distance*ny)
    return distance, lower, upper


def case_figures(directory, name, geometry, design, observations, color_limits):
    xmin, xmax, ymin, ymax, zmin, zmax = geometry.domain
    xaxis, yaxis = np.linspace(xmin, xmax, 81), np.linspace(ymin, ymax, 81)
    xx, yy = np.meshgrid(xaxis, yaxis)
    lower, upper = geometry.interfaces(xx, yy)
    figure = Figure(figsize=(15, 4.8))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    for z, label in zip(geometry.interfaces(xaxis, np.full_like(xaxis, (ymin+ymax)/2)), ("Lower", "Upper")):
        axes[0].plot(xaxis, z, label=label)
    axes[0].set(xlim=(xmin, xmax), ylim=(zmin, zmax), xlabel="X (model units)", ylabel="Z (model units)", title="X-Z section at domain midpoint Y")
    axes[0].legend()
    distance, low, high = _normal_section(geometry)
    axes[1].plot(distance, low)
    axes[1].plot(distance, high)
    axes[1].set(xlim=(-750, 750), ylim=(zmin, zmax), xlabel="Signed fold-normal distance from domain center", ylabel="Z (model units)", title="Normal-direction section")
    image = axes[2].contourf(xx, yy, lower, levels=np.linspace(*color_limits, 22), cmap="viridis")
    figure.colorbar(image, ax=axes[2], label="Lower interface Z; common color scale")
    for mask, marker, label in ((observations.complete_mask, "o", "Both interfaces"), (~observations.complete_mask, "x", "Upper only")):
        if np.any(mask):
            axes[2].scatter(*design.xy[mask].T, marker=marker, color="black", s=13, label=label)
    cx, cy = (xmin+xmax)/2, (ymin+ymax)/2
    axes[2].quiver(cx, cy, *geometry.axis, angles="xy", scale_units="xy", scale=.005, color="red")
    axes[2].set(xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel="X", ylabel="Y", title=f"Axis azimuth {geometry.fold_axis_azimuth:g}° (red); sampling sites")
    axes[2].set_aspect("equal")
    axes[2].legend(fontsize=7, loc="lower left")
    figure.suptitle(f"{name}: wavelength={geometry.wavelength:g}, fold slope={geometry.fold_steepness:g}, vertical thickness={geometry.stack_thickness:g}")
    _save(figure, directory / f"{name}_2d.png")
    figure = Figure(figsize=(8, 6.5))
    FigureCanvasAgg(figure)
    ax = figure.add_subplot(111, projection="3d")
    for zz in (lower, upper):
        ax.plot_surface(xx, yy, zz, cmap="viridis", vmin=zmin, vmax=zmax, alpha=.65, linewidth=0, rcount=41, ccount=41)
    ax.scatter(*observations.xy.T, observations.z_observed, color="black", s=7, depthshade=False, label="Observed Z (may include error)")
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), zlim=(zmin, zmax), xlabel="X", ylabel="Y", zlabel="Z", title=f"{name}: analytical interfaces and observations")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=-125)
    ax.legend(fontsize=8)
    _save(figure, directory / f"{name}_3d.png")


def comparison_figures(output, cases, color_limits):
    selected = [cases[name][0] for name in ("reference", "azimuth_45", "azimuth_90") if name in cases]
    figure = Figure(figsize=(5*len(selected), 4.7))
    FigureCanvasAgg(figure)
    axes = np.atleast_1d(figure.subplots(1, len(selected)))
    xx, yy = np.meshgrid(np.linspace(0, 1000, 101), np.linspace(0, 1000, 101))
    for ax, geometry in zip(axes, selected):
        image = ax.contourf(xx, yy, geometry.interfaces(xx, yy)[0], levels=np.linspace(*color_limits, 22), cmap="viridis")
        ax.quiver(500, 500, *geometry.axis, angles="xy", scale_units="xy", scale=.005, color="red")
        ax.set(title=f"Axis {geometry.fold_axis_azimuth:g}° clockwise from +Y", xlabel="X", ylabel="Y", xlim=(0, 1000), ylim=(0, 1000))
        ax.set_aspect("equal")
        figure.colorbar(image, ax=ax, label="Lower interface Z")
    _save(figure, output / "orientation_comparison.png")
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2).ravel()
    groups = [("Wavelength (steepness fixed)", ("short_wavelength", "reference", "long_wavelength")),
              ("Fold steepness", ("gentle", "reference", "steep")),
              ("Vertical stack thickness", ("thin_stack", "reference", "thick_stack")),
              ("Regional plane slopes", ("reference", "tilt_x", "tilt_y"))]
    x = np.linspace(0, 1000, 301)
    for ax, (title, names) in zip(axes, groups):
        for name in names:
            if name in cases:
                geometry = cases[name][0]
                lower, upper = geometry.interfaces(x, np.full_like(x, 500))
                line, = ax.plot(x, lower, label=name)
                ax.plot(x, upper, linestyle="--", color=line.get_color())
        ax.set(xlim=(0, 1000), ylim=(0, 1000), xlabel="X", ylabel="Z", title=title+"; solid lower, dashed upper")
        ax.legend(fontsize=7)
    _save(figure, output / "geometry_comparison_sections.png")


def run_validation(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output/name).exists() for name in ("cases", "summary.csv", "validation_manifest.json")):
        raise ValueError("Geometry validation outputs already exist; choose a fresh output directory.")
    start = perf_counter()
    cases = {}
    rows = []
    configurations = {}
    for name, config in validation_configurations():
        config = validate_configuration_v2(config)
        configurations[name] = config
        sample_start = perf_counter()
        geometry, design, observations = sample_configurable_geometry(config)
        cases[name] = (geometry, design, observations)
        rows.append({
            "case": name, **geometry.input_values, **geometry.physical_values,
            **geometry.domain_diagnostics(),
            **{key: value for key, value in config["fixed"].items() if key not in GEOMETRY_PARAMETERS},
            **config["replication"], **observations.counts,
            **sampling_diagnostics(design),
            "observed_ordering_violations": observations.observed_ordering_violations,
            "geometry_sampling_seconds": perf_counter()-sample_start,
        })
    color_limits = (min(r["lower_min"] for r in rows), max(r["lower_max"] for r in rows))
    directory = output / "cases"
    directory.mkdir()
    for name, (geometry, design, observations) in cases.items():
        write_json(directory / f"{name}.json", configurations[name])
        write_json(directory / f"{name}_resolved.json", design.resolved["geometry"])
        write_csv(directory / f"{name}_sites.csv", [
            {"site_id": i, "x": float(x), "y": float(y), "complete": bool(observations.complete_mask[i])}
            for i, (x, y) in enumerate(design.xy)
        ])
        write_csv(directory / f"{name}_observations.csv", [
            {"site_id": int(i), "interface": str(interface), "x": float(xy[0]), "y": float(xy[1]),
             "z_true": float(truth), "z_error": float(error), "z_observed": float(observed)}
            for i, interface, xy, truth, error, observed in zip(observations.site_ids, observations.interface,
                observations.xy, observations.z_true, observations.z_error, observations.z_observed)
        ])
        case_figures(directory, name, geometry, design, observations, color_limits)
    write_csv(output / "summary.csv", rows)
    comparison_figures(output, cases, color_limits)
    rejected = []
    for name, config in (("outside_domain", example_configuration(stack_thickness=600.)),
                         ("nonpositive_thickness", example_configuration(stack_thickness=0.))):
        try:
            validate_configuration_v2(config)
        except ValueError as error:
            rejected.append({"case": name, "domain_valid": False, "configuration": config, "reason": str(error)})
        else:
            raise AssertionError(f"Invalid control {name} was accepted.")
    write_json(output / "rejected_controls.json", rejected)
    sources = ["thesis_AHS/configuration_v2.py", "thesis_AHS/parameter_registry.py", "thesis_AHS/geometry.py",
               "thesis_AHS/ground_truth/configurable_fold.py", "thesis_AHS/sampling_design.py",
               "thesis_AHS/sampling_observations.py", "thesis_AHS/sampling_diagnostics.py",
               "validation/validate_sampling_redesign.py", "validation/validate_configurable_fold.py"]
    manifest = {
        "purpose": "Phase B analytical geometry and sampling validation only",
        "valid_cases": len(rows), "rejected_controls": len(rejected), "wbgeo_evaluations": 0,
        "production_bounds_approved": False, "lower_color_limits": color_limits,
        "domain": [0, 1000, 0, 1000, 0, 1000],
        "versions": {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "scipy", "matplotlib")}},
        "source_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},
        "wall_seconds": perf_counter()-start,
    }
    write_json(output / "validation_manifest.json", manifest)
    return rows, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args(argv)
    try:
        rows, manifest = run_validation(arguments.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Geometry validation failed: {error}\n")
    print(f"Saved {len(rows)} geometry cases and 2D/3D plots to {arguments.output}")
    print(f"WBGeo evaluations: 0; wall time: {manifest['wall_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
