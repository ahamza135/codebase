"""Small schema-v2 sampling diagnostic; never runs WBGeo or sensitivity designs.

    python -B -m validation.validate_sampling_redesign

All files are created exclusively. Existing historical results are never read
or written. The default output directory may contain an integrity reference
created before validation, but existing validation outputs are not overwritten.
"""

import argparse
import csv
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
from thesis_AHS.sampling_design import STREAM_IDS, generate_sampling_design
from thesis_AHS.sampling_diagnostics import sampling_diagnostics
from thesis_AHS.sampling_observations import generate_observations
from thesis_AHS.scenarios import resolve_scenario


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/scientific_validation/sampling_redesign_phase_a_v1"


def example_configuration(**updates):
    configuration = {
        "schema_version": 2, "purpose": "sampling_validation",
        "experiment_id": "phase_a_sampling_diagnostic",
        "conditions": {"scenario": "gentle_fold"},
        "sampling": {"generator": "fixed_count_sequential_v1", "domain": [0., 1000., 0., 1000.], "candidate_count": 64},
        "replication": {"master_seed": 0, "replicate_id": 0},
        "factors": [],
        "fixed": {"n_locations": 25, "arrangement_beta": 0., "coverage": 1., "completeness": 1., "noise_z_std": 0.},
    }
    for name, value in updates.items():
        if name in configuration["replication"]:
            configuration["replication"][name] = value
        elif name == "scenario":
            configuration["conditions"][name] = value
        elif name == "candidate_count":
            configuration["sampling"][name] = value
        else:
            configuration["fixed"][name] = value
    return validate_configuration_v2(configuration)


def validation_configurations():
    configurations = [example_configuration(n_locations=n, arrangement_beta=beta)
                      for n in (10, 25, 60) for beta in (-8., 0., 8.)]
    for name, values in (("coverage", (.25, .64)), ("completeness", (.4, .8)),
                         ("noise_z_std", (5., 20.)), ("replicate_id", (1, 2))):
        configurations.extend(example_configuration(**{name: value}) for value in values)
    configurations.append(example_configuration(
        n_locations=40, arrangement_beta=8., coverage=.36, completeness=.5,
        noise_z_std=5., replicate_id=1, scenario="tight_fold",
    ))
    return configurations


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_sampling_figure(path, design, observations, diagnostics):
    figure = Figure(figsize=(6, 6))
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    full = observations.complete_mask
    for mask, marker, label in ((full, "o", "Both interfaces"), (~full, "x", "Upper interface only")):
        if np.any(mask):
            ax.scatter(*design.xy[mask].T, marker=marker, s=25, label=label)
    left, right, bottom, top = design.support_window
    ax.plot([left, right, right, left, left], [bottom, bottom, top, top, bottom], "--", color="grey", label="Nominal support window")
    inputs = design.resolved["physical_values"]
    ax.set(xlim=(0, 1000), ylim=(0, 1000), xlabel="X (model units)", ylabel="Y (model units)",
           title=(f"n={len(design.xy)}, beta={inputs['arrangement_beta']:g}, replicate={design.resolved['replication']['replicate_id']}\n"
                  f"Coverage: nominal {inputs['coverage']:.2f}, hull {diagnostics['realized_hull_coverage']:.2f}\n"
                  f"Completeness={inputs['completeness']:g}, vertical error SD={inputs['noise_z_std']:g}"))
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)
    figure.tight_layout()
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=160)
    figure.clear()


def run_validation(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("summary.csv", "cases", "validation_manifest.json", "arrangement_ensemble.csv", "candidate_count_check.csv")):
        raise ValueError("Validation outputs already exist; select a fresh output directory.")
    cases = output / "cases"
    cases.mkdir()
    start = perf_counter()
    rows = []
    for index, configuration in enumerate(validation_configurations(), 1):
        case_start = perf_counter()
        name = f"case_{index:02d}"
        design = generate_sampling_design(configuration)
        observations = generate_observations(design, resolve_scenario(configuration["conditions"]["scenario"]).interfaces)
        diagnostics = sampling_diagnostics(design)
        row = {
            "case": name, "scenario": configuration["conditions"]["scenario"],
            **configuration["fixed"], **configuration["replication"],
            **diagnostics, **observations.counts,
            "realized_completeness": observations.counts["n_complete"] / len(design.xy),
            "noise_error_mean": float(observations.z_error.mean()),
            "noise_error_sample_std": float(observations.z_error.std(ddof=1)),
            "observed_ordering_violations": observations.observed_ordering_violations,
            "sampling_runtime_seconds": perf_counter()-case_start,
        }
        rows.append(row)
        write_json(cases / f"{name}.json", configuration)
        write_csv(cases / f"{name}_sites.csv", [
            {"site_id": i, "x": float(x), "y": float(y), "complete": bool(observations.complete_mask[i])}
            for i, (x, y) in enumerate(design.xy)
        ])
        write_csv(cases / f"{name}_observations.csv", [
            {"site_id": int(site), "interface": str(interface), "x": float(xy[0]), "y": float(xy[1]),
             "z_true": float(truth), "z_error": float(error), "z_observed": float(observed)}
            for site, interface, xy, truth, error, observed in zip(
                observations.site_ids, observations.interface, observations.xy,
                observations.z_true, observations.z_error, observations.z_observed)
        ])
        save_sampling_figure(cases / f"{name}.png", design, observations, diagnostics)
    write_csv(output / "summary.csv", rows)
    # Ensemble trends, because individual realizations need not vary monotonically.
    ensemble = []
    for beta in (-8., 0., 8.):
        for replicate in range(12):
            design = generate_sampling_design(example_configuration(n_locations=40, arrangement_beta=beta, replicate_id=replicate))
            ensemble.append({"arrangement_beta": beta, "replicate_id": replicate, **sampling_diagnostics(design)})
    write_csv(output / "arrangement_ensemble.csv", ensemble)
    algorithm_check = []
    for candidate_count in (32, 64, 128):
        for beta in (-8., 0., 8.):
            for replicate in range(4):
                design = generate_sampling_design(example_configuration(
                    n_locations=40, arrangement_beta=beta, candidate_count=candidate_count, replicate_id=replicate))
                algorithm_check.append({"candidate_count": candidate_count, "arrangement_beta": beta,
                                        "replicate_id": replicate, **sampling_diagnostics(design)})
    write_csv(output / "candidate_count_check.csv", algorithm_check)
    sources = ["thesis_AHS/configuration.py", "thesis_AHS/execution/prepare.py", "thesis_AHS/configuration_v2.py",
               "thesis_AHS/parameter_registry.py", "thesis_AHS/parameter_transforms.py", "thesis_AHS/sampling_design.py",
               "thesis_AHS/sampling_observations.py", "thesis_AHS/sampling_diagnostics.py", "validation/validate_sampling_redesign.py"]
    manifest = {
        "purpose": "Phase A sampling-only validation; no WBGeo model evaluations",
        "schema_version": 2, "generator": "fixed_count_sequential_v1",
        "illustrative_settings_not_production_bounds": True,
        "representative_configurations": len(rows), "ensemble_layouts": len(ensemble),
        "candidate_count_layouts": len(algorithm_check), "wbgeo_evaluations": 0,
        "candidate_count_reference": 64, "stream_ids": STREAM_IDS, "bit_generator": "PCG64",
        "versions": {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "scipy", "matplotlib")}},
        "source_sha256": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
        "wall_seconds": perf_counter()-start,
    }
    write_json(output / "validation_manifest.json", manifest)
    return rows, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        rows, manifest = run_validation(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Sampling validation failed: {error}\n")
    print(f"Saved {len(rows)} representative sampling cases to {args.output}")
    print(f"WBGeo evaluations: {manifest['wbgeo_evaluations']}; wall time: {manifest['wall_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
