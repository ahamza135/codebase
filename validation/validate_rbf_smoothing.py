"""Controlled 18-case diagnostic through the unchanged scientific worker.

Run from the repository root with the existing environment:
    python -m validation.validate_rbf_smoothing

This is a scientific validation protocol, not a sensitivity design or new runner.
It refuses an existing output directory and never updates historical results.
"""

import argparse
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from thesis_AHS.configuration import load_configuration
from thesis_AHS.model import CaseConfig, evaluate_case
from thesis_AHS.scenarios import resolve_scenario
from thesis_AHS.storage import atomic_write, csv_bytes, json_bytes, scientific_provenance, sha256, utc_now


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("gentle_fold", "tight_fold")
CONDITIONS = ((150.0, 0.0), (200.0, 0.2666666666666667), (300.0, 0.0))
SMOOTHING = (1000.0, 3162.2776601683795, 10000.0)
CRITERIA = {
    "maximum_amplitude_loss_from_lowest": 0.10,
    "maximum_interface_match_loss_pp": 10.0,
    "maximum_mean_rmse_increase_fraction": 0.20,
    "absolute_amplitude_ratio_minimum": 0.80,
    "absolute_amplitude_ratio_maximum": 1.20,
    "maximum_absolute_phase_error_degrees": 15.0,
    "interpretation": "Predeclared thesis screening choices, not universal geological limits.",
}


def shape_diagnostics(surfaces, scenario):
    """Fit plane + known-wavelength harmonics; leave existing metrics intact."""
    X, Y = surfaces["X"], surfaces["Y"]
    angle = 2 * np.pi * X.ravel() / scenario.wavelength
    matrix = np.column_stack((
        np.ones(X.size), (X.ravel() - X.mean()) / np.ptp(X),
        (Y.ravel() - Y.mean()) / np.ptp(Y), np.sin(angle), np.cos(angle),
    ))
    output = {}
    for interface in ("lower", "upper"):
        z = surfaces[f"pred_{interface}"].ravel()
        coefficients = np.linalg.lstsq(matrix, z, rcond=None)[0]
        amplitude = float(np.hypot(coefficients[3], coefficients[4]))
        output[f"{interface}_harmonic_amplitude"] = amplitude
        output[f"{interface}_amplitude_ratio_truth"] = amplitude / scenario.amplitude
        output[f"{interface}_phase_error_degrees"] = (
            float(np.degrees(np.arctan2(coefficients[4], coefficients[3])))
            if amplitude > 1e-10 else None
        )
        output[f"{interface}_harmonic_residual_rmse"] = float(np.sqrt(np.mean((z - matrix @ coefficients) ** 2)))
        output[f"{interface}_plane_x_slope"] = float(coefficients[1] / np.ptp(X))
    return output


def add_comparisons(rows):
    """Compare only identical scenario, delta and sigma at the fixed seed."""
    baselines = {}
    for row in rows:
        key = row["scenario"], row["delta"], row["sampling_sigma"], row["sampling_seed"]
        if key not in baselines or row["smoothing"] < baselines[key]["smoothing"]:
            baselines[key] = row
    for row in rows:
        key = row["scenario"], row["delta"], row["sampling_sigma"], row["sampling_seed"]
        baseline = baselines[key]
        row["reference_smoothing"] = baseline["smoothing"]
        for metric in ("interface_match", "lithology_match", "mean_rmse", "mean_mae"):
            row[f"change_{metric}"] = row[metric] - baseline[metric]
        row["mean_rmse_increase_fraction"] = row["mean_rmse"] / baseline["mean_rmse"] - 1
        retained = []
        shape_pass = True
        for interface in ("lower", "upper"):
            base_amplitude = baseline[f"{interface}_harmonic_amplitude"]
            ratio = row[f"{interface}_harmonic_amplitude"] / base_amplitude if base_amplitude > 1e-10 else None
            row[f"{interface}_amplitude_ratio_lowest"] = ratio
            retained.append(ratio)
            absolute = row[f"{interface}_amplitude_ratio_truth"]
            phase = row[f"{interface}_phase_error_degrees"]
            shape_pass = shape_pass and (
                CRITERIA["absolute_amplitude_ratio_minimum"] <= absolute <= CRITERIA["absolute_amplitude_ratio_maximum"]
                and phase is not None and abs(phase) <= CRITERIA["maximum_absolute_phase_error_degrees"]
            )
        row["absolute_shape_screen_pass"] = bool(shape_pass)
        relative_pass = (
            all(value is not None and value >= 1 - CRITERIA["maximum_amplitude_loss_from_lowest"] for value in retained)
            and row["change_interface_match"] >= -CRITERIA["maximum_interface_match_loss_pp"]
            and row["mean_rmse_increase_fraction"] <= CRITERIA["maximum_mean_rmse_increase_fraction"]
        )
        row["relative_smoothing_screen_pass"] = None if row["sampling_aliasing"] else bool(relative_pass)
        row["candidate_bound_screen_pass"] = None if row["sampling_aliasing"] else bool(relative_pass and shape_pass)
    return rows


def _save_figure(figure, path):
    stream = io.BytesIO()
    figure.savefig(stream, format="png", dpi=160)
    atomic_write(path, stream.getvalue())
    figure.clear()


def plot_case(row, surfaces, points, directory, *, three_dimensional=False):
    figure = Figure(figsize=(10, 6), layout="constrained")
    FigureCanvasAgg(figure)
    if three_dimensional:
        axis = figure.add_subplot(projection="3d")
        selection = np.s_[::2, ::2]
        X, Y = surfaces["X"][selection], surfaces["Y"][selection]
        for interface, color in (("lower", "#2878a5"), ("upper", "#e1812c")):
            axis.plot_surface(X, Y, surfaces[f"true_{interface}"][selection], color="gray", alpha=0.22)
            axis.plot_wireframe(X, Y, surfaces[f"pred_{interface}"][selection], color=color, linewidth=0.6)
        axis.scatter(points.X, points.Y, points.Z, color="green", s=9, alpha=0.4)
        axis.set(xlim=(0, 1000), ylim=(0, 1000), zlim=(0, 1000), xlabel="X", ylabel="Y", zlabel="Z")
        axis.view_init(elev=25, azim=-130)
        axis.set_box_aspect((1, 1, 0.65))
    else:
        axis = figure.subplots()
        mid = surfaces["X"].shape[1] // 2
        x = surfaces["X"][:, mid]
        for interface, color in (("lower", "#2878a5"), ("upper", "#e1812c")):
            axis.plot(x, surfaces[f"true_{interface}"][:, mid], color=color, label=f"True {interface}")
            axis.plot(x, surfaces[f"pred_{interface}"][:, mid], "--", color=color, label=f"Predicted {interface}")
        axis.scatter(points.X, points.Z, color="green", s=12, alpha=0.35, label="Observations (all Y)")
        axis.set(xlim=(0, 1000), ylim=(200, 800), xlabel="X", ylabel="Z")
        axis.grid(alpha=0.25)
        axis.legend(loc="lower left", fontsize=8, ncols=3)
    alias = "\nSAMPLING ALIASING: fold absent from observations" if row["sampling_aliasing"] else ""
    figure.suptitle(
        f"{row['scenario']} | delta={row['delta']:g}, sigma={row['sampling_sigma']:.6g} | smoothing={row['smoothing']:.6g}\n"
        f"Interface {row['interface_match']:.2f}% | lithology {row['lithology_match']:.4f}% | mean RMSE {row['mean_rmse']:.3f}{alias}", fontsize=11,
    )
    _save_figure(figure, directory / f"validation_{'3d' if three_dimensional else '2d'}.png")


def run_validation(output_directory):
    directory = Path(output_directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    configurations = {name: load_configuration(ROOT / "configs" / f"morris_{name}.json") for name in SCENARIOS}
    manifest = {
        "purpose": "Phase 6A controlled smoothing validation; not a Morris experiment",
        "status": "running", "started_at": utc_now(), "expected_cases": 18,
        "scenarios": SCENARIOS, "sampling_conditions": CONDITIONS, "smoothing_values": SMOOTHING,
        "criteria": CRITERIA, "reference_configurations": configurations,
        "reference_configuration_sha256": {
            name: sha256((ROOT / "configs" / f"morris_{name}.json").read_bytes()) for name in SCENARIOS
        },
        "provenance": scientific_provenance(),
        "validation_script_sha256": sha256(Path(__file__).read_bytes()),
        "runtime_definition": "Worker call only; first call includes lazy WBGeo imports; figures/artifact storage excluded.",
    }
    atomic_write(directory / "manifest.json", json_bytes(manifest))
    rows = []
    for scenario_name in SCENARIOS:
        case_config = CaseConfig.from_configuration(configurations[scenario_name])
        scenario = resolve_scenario(scenario_name)
        for delta, sigma in CONDITIONS:
            for smoothing in SMOOTHING:
                case_id = len(rows) + 1
                destination = directory / "cases" / f"case_{case_id:02d}"
                parameters = {"log10_smoothing": math.log10(smoothing), "delta": delta, "sampling_sigma": sigma}
                started_at = utc_now()
                start = perf_counter()
                try:
                    result = evaluate_case(case_config, parameters, include_artifacts=True)
                except Exception as error:
                    atomic_write(destination / "result.json", json_bytes({
                        "case_id": case_id, "status": "failed", "scenario": scenario_name,
                        "design_parameters": parameters, "started_at": started_at,
                        "finished_at": utc_now(), "runtime_seconds": perf_counter() - start,
                        "error": {"type": type(error).__name__, "message": str(error)},
                    }))
                    raise
                runtime = perf_counter() - start
                finished_at = utc_now()
                row = {
                    "case_id": case_id, "status": "success", "scenario": result.scenario,
                    "interpolation_method": result.interpolation_method, "kernel": result.kernel,
                    **result.design_parameters, **result.physical_parameters,
                    "epsilon": result.interpolation_settings["epsilon"], "neighbors": result.interpolation_settings["neighbors"],
                    "sampling_seed": result.sampling_seed, "n_xy_points": result.n_xy_points,
                    "sampling_aliasing": scenario_name == "tight_fold" and delta == 300 and sigma == 0,
                    "interface_match": result.metrics.interface_match,
                    "lithology_match": result.metrics.lithology_match, **asdict(result.metrics),
                    **shape_diagnostics(result.artifacts.surfaces, scenario),
                    "runtime_seconds": runtime, "started_at": started_at, "finished_at": finished_at,
                }
                record = {"summary": row, "case_configuration": asdict(case_config), "error": None}
                atomic_write(destination / "result.json", json_bytes(record))
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **result.artifacts.surfaces)
                atomic_write(destination / "surfaces.npz", buffer.getvalue())
                atomic_write(destination / "surface_points.csv", result.artifacts.surface_points.to_csv(index=False).encode("utf-8"))
                atomic_write(destination / "orientations.csv", result.artifacts.orientations.to_csv(index=False).encode("utf-8"))
                plot_case(row, result.artifacts.surfaces, result.artifacts.surface_points, destination)
                if smoothing in (SMOOTHING[0], SMOOTHING[-1]):
                    plot_case(row, result.artifacts.surfaces, result.artifacts.surface_points, destination, three_dimensional=True)
                rows.append(row)
                print(f"[{case_id}/18] {scenario_name}, delta={delta:g}, sigma={sigma:.16g}, smoothing={smoothing:g}: "
                      f"interface={row['interface_match']:.2f}%, RMSE={row['mean_rmse']:.6f}, XY={row['n_xy_points']}", flush=True)
    add_comparisons(rows)
    for row in rows:
        path = directory / "cases" / f"case_{row['case_id']:02d}" / "result.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["summary"] = row
        atomic_write(path, json_bytes(record), replace=True)
    atomic_write(directory / "smoothing_summary.csv", csv_bytes(rows))
    decisions = {
        str(smoothing): {
            "all_nonaliased_conditions_pass": all(row["candidate_bound_screen_pass"] for row in rows if row["smoothing"] == smoothing and not row["sampling_aliasing"]),
            "rejected_case_ids": [row["case_id"] for row in rows if row["smoothing"] == smoothing and row["candidate_bound_screen_pass"] is False],
            "excluded_aliased_case_ids": [row["case_id"] for row in rows if row["smoothing"] == smoothing and row["sampling_aliasing"]],
        } for smoothing in SMOOTHING
    }
    atomic_write(directory / "screening_decisions.json", json_bytes(decisions))
    manifest.update(status="complete", finished_at=utc_now(), completed_cases=len(rows),
                    summed_worker_runtime_seconds=sum(row["runtime_seconds"] for row in rows))
    atomic_write(directory / "manifest.json", json_bytes(manifest), replace=True)
    print(json.dumps(decisions, indent=2), flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/scientific_validation/phase6a_smoothing")
    arguments = parser.parse_args(argv)
    run_validation(arguments.output)


if __name__ == "__main__":
    main()
