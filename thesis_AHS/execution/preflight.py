"""Report environment and prepared-experiment readiness without running models."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import importlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import tempfile
import tomllib

from thesis_AHS.storage import PROJECT_ROOT, load_experiment, read_design, scientific_provenance


IMPORTANT_PACKAGES = (
    "numpy", "scipy", "pandas", "SALib", "matplotlib", "pydantic", "pydantic_numpy",
    "py_api_wbgeo", "pyvista", "vtk", "meshio", "scikit-image", "pykrige", "gempy",
    "gempy_engine", "LoopStructural", "torch", "gmsh", "mpi4py",
)


def package_versions():
    packages = {}
    for name in IMPORTANT_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return packages


def metadata_report(root=PROJECT_ROOT):
    """Record declared-versus-working inconsistencies without changing anything."""
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    root = Path(root)
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    required_python = project["project"]["requires-python"]
    wheel_packages = project["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    requirements = []
    mismatches = []
    for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "--")):
            continue
        requirement = Requirement(line)
        requirements.append(requirement.name.lower())
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        try:
            installed = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            installed = None
        if installed is None or (requirement.specifier and installed not in requirement.specifier):
            mismatches.append({"package": requirement.name, "declared": str(requirement.specifier), "installed": installed})
    issues = []
    python_matches = platform.python_version() in SpecifierSet(required_python)
    if not python_matches:
        issues.append(f"Working Python {platform.python_version()} does not satisfy project metadata {required_python}.")
    if "salib" not in requirements:
        issues.append("SALib is installed separately and absent from requirements.txt.")
    if "thesis_AHS" not in wheel_packages:
        issues.append("Wheel packaging omits thesis_AHS; current deployment uses repository-root imports.")
    for mismatch in mismatches:
        issues.append(f"{mismatch['package']}: installed {mismatch['installed']}, declared {mismatch['declared']}.")
    return {
        "requires_python": required_python, "python_satisfies_metadata": python_matches,
        "wheel_packages": wheel_packages, "requirements_mismatches": mismatches, "issues": issues,
    }


def capture_reference_environment():
    installed = {distribution.metadata["Name"]: distribution.version for distribution in metadata.distributions() if distribution.metadata.get("Name")}
    return {
        "schema_version": 1, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Observed working local reference, not an installation lockfile or a claim of Linux compatibility.",
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "operating_system": platform.system(), "machine_architecture": platform.machine(),
        "important_packages": package_versions(), "installed_distributions": dict(sorted(installed.items(), key=lambda item: item[0].lower())),
        "project_metadata": metadata_report(),
    }


def _import_check(name):
    output = io.StringIO()
    try:
        with redirect_stdout(output), redirect_stderr(output):
            importlib.import_module(name)
        return {"ok": True, "diagnostics": output.getvalue().strip()}
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}", "diagnostics": output.getvalue().strip()}


def _writable_check(directory):
    """Probe actual creation and same-directory atomic rename; leave no files."""
    source = None
    destination = None
    try:
        if not directory.is_dir():
            raise OSError("Prepared runs directory is absent.")
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".preflight.", delete=False) as stream:
            source = Path(stream.name)
            stream.write(b"preflight\n")
            stream.flush()
            os.fsync(stream.fileno())
        destination = source.with_name(source.name + ".renamed")
        os.replace(source, destination)
        return {"ok": True, "atomic_rename_probe": True}
    except OSError as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    finally:
        for path in (source, destination):
            if path is not None and path.exists():
                path.unlink()


def preflight(experiment_directory=None):
    packages = package_versions()
    imports = {name: _import_check(name) for name in (
        "thesis_AHS", "core", "thesis_AHS.execution.run_single_case",
        "core.structural_modeling_components.general", "numpy", "scipy", "pandas", "SALib", "matplotlib",
    )}
    report = {
        "python": platform.python_version(), "operating_system": platform.system(),
        "packages": packages, "imports": imports, "project_metadata": metadata_report(),
        "headless_environment": {name: os.environ.get(name) for name in ("MPLBACKEND", "PYVISTA_OFF_SCREEN", "QT_QPA_PLATFORM")},
        "experiment": None, "result_directory": None,
    }
    if experiment_directory is not None:
        try:
            experiment = load_experiment(experiment_directory)
            rows = read_design(experiment)
            current = scientific_provenance()
            expected = experiment.manifest["provenance"]
            differences = []
            if current["python"] != expected["python"]:
                differences.append(f"Python: current {current['python']}, prepared {expected['python']}")
            for category in ("packages", "source_sha256"):
                for name in sorted(set(current[category]) | set(expected[category])):
                    if current[category].get(name) != expected[category].get(name):
                        differences.append(f"{category}: {name} differs from preparation")
            report["experiment"] = {
                "readable": True, "experiment_id": experiment.configuration["experiment_id"],
                "run_count": len(rows), "provenance_compatible": not differences,
                "provenance_differences": differences,
            }
            report["result_directory"] = _writable_check(experiment.directory / "runs")
        except (OSError, ValueError) as error:
            report["experiment"] = {"readable": False, "error": str(error)}
    ready = all(check["ok"] for check in imports.values())
    if experiment_directory is not None:
        ready = ready and report["experiment"].get("provenance_compatible", False) and bool(report["result_directory"] and report["result_directory"]["ok"])
    report["ready"] = ready
    report["readiness_note"] = "Readiness checks passed; metadata issues remain recorded, not corrected." if ready else "Resolve failed checks before execution; no packages were installed or upgraded."
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment")
    arguments = parser.parse_args(argv)
    try:
        report = preflight(arguments.experiment)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Preflight failed: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
