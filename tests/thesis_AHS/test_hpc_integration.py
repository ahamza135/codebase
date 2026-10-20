"""Exercise shell integration without a scheduler or extra geological studies."""

from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from test_execution import fake_worker
from thesis_AHS.execution.inspect_results import inspect_results
from thesis_AHS.execution.prepare import prepare_experiment
from thesis_AHS.execution.preflight import package_versions, preflight
from thesis_AHS.execution.run_single_case import run_single_case
from thesis_AHS.storage import load_experiment, run_lock


ROOT = Path(__file__).resolve().parents[2]


def bash_executable():
    if os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", "")) / "Git/bin/bash.exe"
        if candidate.is_file():
            return str(candidate)
    executable = shutil.which("bash")
    if executable is None:
        pytest.skip("Bash is required to execute the optional scheduler templates.")
    return executable


def shell_path(path):
    path = Path(path).resolve()
    value = path.as_posix()
    return f"/{path.drive[0].lower()}{value[2:]}" if os.name == "nt" else value


@pytest.fixture
def prepared(tmp_path):
    return prepare_experiment(ROOT / "configs/morris_gentle_fold.json", tmp_path / "experiment")


@pytest.fixture
def fake_repository(tmp_path):
    root = tmp_path / "repository with spaces"
    package = root / "thesis_AHS/execution"
    package.mkdir(parents=True)
    (root / "thesis_AHS/__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "run_single_case.py").write_text(
        "import json,os,sys\nfrom pathlib import Path\n"
        "Path(os.environ['TASK_CAPTURE']).write_text(json.dumps({'argv':sys.argv[1:],'environment':{name:os.environ.get(name) for name in ['MPLBACKEND','QT_QPA_PLATFORM','PYVISTA_OFF_SCREEN']}}))\n"
        "raise SystemExit(int(os.environ.get('CAPTURE_EXIT','0')))\n", encoding="utf-8",
    )
    (package / "preflight.py").write_text("print('{\"ready\":true}')\n")
    (package / "inspect_results.py").write_text("import os\nprint(os.environ.get('SIM_PENDING_IDS','7,13,30'))\n")
    environment = dict(os.environ)
    environment.update(
        THESIS_REPO_ROOT=root.as_posix(), THESIS_PYTHON=Path(sys.executable).as_posix(),
        TASK_CAPTURE=(tmp_path / "task.json").as_posix(),
    )
    return root, environment


@pytest.mark.parametrize("run_id", ["7", "13", "30"])
def test_array_id_mapping_command_arguments_and_headless_environment(fake_repository, run_id):
    root, environment = fake_repository
    environment.update(SLURM_ARRAY_TASK_ID=run_id, MPLBACKEND="TkAgg")
    experiment = (root / "experiment with spaces").as_posix()
    completed = subprocess.run([bash_executable(), str(ROOT / "hpc/slurm_array.sh"), experiment], env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    captured = json.loads(Path(environment["TASK_CAPTURE"]).read_text())
    assert captured["argv"] == ["--experiment", experiment, "--run-id", run_id, "--resume"]
    assert captured["environment"] == {"MPLBACKEND": "Agg", "QT_QPA_PLATFORM": "offscreen", "PYVISTA_OFF_SCREEN": "true"}
    assert "thesis_AHS.execution.run_single_case" in completed.stdout


@pytest.mark.parametrize("run_id", [None, "0", "-1", "abc", "1;echo bad"])
def test_invalid_or_missing_array_id_does_not_invoke_python(fake_repository, run_id):
    root, environment = fake_repository
    environment.pop("SLURM_ARRAY_TASK_ID", None)
    if run_id is not None:
        environment["SLURM_ARRAY_TASK_ID"] = run_id
    completed = subprocess.run([bash_executable(), str(ROOT / "hpc/slurm_array.sh"), str(root / "experiment")], env=environment, capture_output=True, text=True)
    assert completed.returncode != 0
    assert not Path(environment["TASK_CAPTURE"]).exists()


def test_task_preserves_failure_status_and_explicit_retry_flag(fake_repository):
    root, environment = fake_repository
    environment.update(SLURM_ARRAY_TASK_ID="17", THESIS_RETRY_FAILED="1", CAPTURE_EXIT="7")
    completed = subprocess.run([bash_executable(), str(ROOT / "hpc/slurm_array.sh"), str(root / "experiment")], env=environment, capture_output=True, text=True)
    assert completed.returncode == 7
    assert json.loads(Path(environment["TASK_CAPTURE"]).read_text())["argv"][-2:] == ["--resume", "--retry-failed"]


def test_submission_builds_resources_logs_and_pending_array(fake_repository, tmp_path):
    root, environment = fake_repository
    (root / "hpc").mkdir()
    shutil.copyfile(ROOT / "hpc/slurm_array.sh", root / "hpc/slurm_array.sh")
    binary = tmp_path / "bin"
    binary.mkdir()
    stub = binary / "sbatch"
    stub.write_text(
        '#!/usr/bin/env bash\nexec "$THESIS_PYTHON" -c \'import json,os,sys; from pathlib import Path; Path(os.environ["TASK_CAPTURE"]).write_text(json.dumps(sys.argv[1:]))\' "$@"\n',
        encoding="utf-8", newline="\n",
    )
    stub.chmod(0o755)
    environment.update(
        TEST_BIN=shell_path(binary), SCRIPT=(ROOT / "hpc/submit_slurm.sh").as_posix(),
        EXPERIMENT=(root / "experiment").as_posix(), THESIS_CPUS="2", THESIS_MEMORY="6G",
        THESIS_WALLTIME="00:15:00", THESIS_MAX_CONCURRENT="3",
    )
    completed = subprocess.run([bash_executable(), "-c", 'export PATH="$TEST_BIN:$PATH"; exec bash "$SCRIPT" "$EXPERIMENT"'], env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    arguments = json.loads(Path(environment["TASK_CAPTURE"]).read_text())
    assert "--array=7,13,30%3" in arguments
    assert "--cpus-per-task=2" in arguments and "--mem=6G" in arguments
    assert "--time=00:15:00" in arguments
    assert any(argument.endswith("logs/%A_%a.out") for argument in arguments)
    assert any(argument.endswith("logs/%A_%a.err") for argument in arguments)
    assert not any(argument.startswith(("--account", "--partition")) for argument in arguments)
    assert arguments[-2:] == [(root / "hpc/slurm_array.sh").as_posix(), environment["EXPERIMENT"]]


def test_real_task_rejects_unknown_design_id(prepared):
    environment = dict(os.environ, THESIS_REPO_ROOT=ROOT.as_posix(), THESIS_PYTHON=Path(sys.executable).as_posix(), SLURM_ARRAY_TASK_ID="41")
    completed = subprocess.run([bash_executable(), str(ROOT / "hpc/slurm_array.sh"), prepared.as_posix()], env=environment, capture_output=True, text=True)
    assert completed.returncode != 0 and "Unknown run ID" in completed.stderr
    assert not list((prepared / "runs").glob("*.json"))


def test_task_resume_preserves_success_and_independent_paths(prepared, monkeypatch):
    module = importlib.import_module("thesis_AHS.execution.run_single_case")
    monkeypatch.setattr(module, "_evaluate_case", fake_worker)
    run_single_case(prepared, 7)
    run_single_case(prepared, 13)
    path = prepared / "runs/run_0007.json"
    before = path.read_bytes()
    environment = dict(os.environ, THESIS_REPO_ROOT=ROOT.as_posix(), THESIS_PYTHON=Path(sys.executable).as_posix(), SLURM_ARRAY_TASK_ID="7")
    completed = subprocess.run([bash_executable(), str(ROOT / "hpc/slurm_array.sh"), prepared.as_posix()], env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "skipped, status=success" in completed.stdout and path.read_bytes() == before
    assert sorted(path.name for path in (prepared / "runs").glob("*.json")) == ["run_0007.json", "run_0013.json"]


def test_inspection_reuses_validation_without_publishing_csv(prepared, monkeypatch):
    module = importlib.import_module("thesis_AHS.execution.run_single_case")
    monkeypatch.setattr(module, "_evaluate_case", fake_worker)
    run_single_case(prepared, 7)
    def failure(*args):
        raise RuntimeError("deliberate diagnostic test failure")
    monkeypatch.setattr(module, "_evaluate_case", failure)
    run_single_case(prepared, 13)
    with run_lock(load_experiment(prepared), 30):
        report = inspect_results(prepared)
    assert report["successful_run_ids"] == [7] and report["failed_run_ids"] == [13]
    assert report["locked_run_ids"] == [30]
    assert 30 not in report["pending_run_ids"] and 13 in report["pending_run_ids"]
    assert not (prepared / "merged").exists()


def test_preflight_reports_working_environment_metadata_and_writability(prepared):
    report = preflight(prepared)
    assert report["ready"], report
    assert report["packages"] == package_versions()
    assert report["imports"]["thesis_AHS"]["ok"] and report["imports"]["core"]["ok"]
    assert report["imports"]["core.structural_modeling_components.general"]["ok"]
    assert report["experiment"]["run_count"] == 40 and report["experiment"]["provenance_compatible"]
    assert report["result_directory"] == {"ok": True, "atomic_rename_probe": True}
    assert report["project_metadata"]["issues"]
    assert not list((prepared / "runs").iterdir())


def test_preflight_rejects_missing_experiment_and_incompatible_versions(prepared, tmp_path, monkeypatch):
    module = importlib.import_module("thesis_AHS.execution.preflight")
    assert not preflight(tmp_path / "absent")["ready"]
    original = module.scientific_provenance()
    incompatible = deepcopy(original)
    incompatible["packages"]["numpy"] = "different-test-version"
    monkeypatch.setattr(module, "scientific_provenance", lambda: incompatible)
    report = preflight(prepared)
    assert not report["ready"] and "packages: numpy" in " ".join(report["experiment"]["provenance_differences"])


def test_preflight_reports_nonwritable_result_directory(prepared, monkeypatch):
    module = importlib.import_module("thesis_AHS.execution.preflight")
    def denied(*args, **kwargs):
        raise PermissionError("deliberate write-permission failure")
    monkeypatch.setattr(module.tempfile, "NamedTemporaryFile", denied)
    report = preflight(prepared)
    assert not report["ready"] and not report["result_directory"]["ok"]


def test_relocated_repository_root_imports_and_reads_transferred_experiment(prepared, tmp_path):
    relocated = tmp_path / "relocated_source"
    relocated.mkdir()
    for directory in ("thesis_AHS", "core"):
        shutil.copytree(ROOT / directory, relocated / directory, ignore=shutil.ignore_patterns("__pycache__", "results"))
    for filename in ("pyproject.toml", "requirements.txt"):
        shutil.copyfile(ROOT / filename, relocated / filename)
    transferred = tmp_path / "transferred_experiment"
    shutil.copytree(prepared, transferred)
    code = '''
import json,sys
from pathlib import Path
import thesis_AHS,core
assert Path(thesis_AHS.__file__).resolve().is_relative_to(Path.cwd())
assert Path(core.__file__).resolve().is_relative_to(Path.cwd())
from thesis_AHS.execution.preflight import preflight
report=preflight(sys.argv[1])
assert report['ready'], report
print('RELOCATED_IMPORTS_AND_PROVENANCE_OK')
'''
    environment = dict(os.environ, MPLBACKEND="Agg", PYVISTA_OFF_SCREEN="true", QT_QPA_PLATFORM="offscreen")
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run([sys.executable, "-B", "-c", code, str(transferred)], cwd=relocated, env=environment, check=True, capture_output=True, text=True)
    assert "RELOCATED_IMPORTS_AND_PROVENANCE_OK" in completed.stdout


def test_scheduler_dependency_stays_outside_scientific_worker_and_scripts_use_lf():
    for filename in ("thesis_AHS/model.py", "thesis_AHS/execution/run_single_case.py"):
        text = (ROOT / filename).read_text(encoding="utf-8")
        assert "SLURM_ARRAY_TASK_ID" not in text and "sbatch" not in text
    for filename in ("slurm_array.sh", "submit_slurm.sh"):
        path = ROOT / "hpc" / filename
        assert b"\r\n" not in path.read_bytes()
        completed = subprocess.run([bash_executable(), "-n", str(path)], capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr


def test_reference_snapshot_records_observed_inconsistencies():
    reference = json.loads((ROOT / "hpc/reference_environment.json").read_text())
    # The observed Windows snapshot remains historical on another machine.
    assert set(reference["important_packages"]) == set(package_versions())
    assert reference["python"] == "3.11.9"
    assert reference["important_packages"]["py_api_wbgeo"] == "0.8.7"
    assert len(reference["installed_distributions"]) > len(reference["important_packages"])
    assert "thesis_AHS" not in reference["project_metadata"]["wheel_packages"]
    assert reference["project_metadata"]["issues"]
