"""Draft, source-bound native response provenance; never a production certificate.

This route does not redirect historical pins. The conservative dependency closure
uses every Python source under core and thesis_AHS, and all configuration files.
It therefore includes dynamic dispatch, fitted fields, minimum-data checks and
structural ordering rather than guessing only the imports used in one example.
"""

import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from thesis_AHS.response_contract import VERSION, content_hash, definitions


SCHEMA = "native_scientific_provenance_v1_draft"
UPSTREAM = "b4ab364938a9e9167c502d53bad1fb767e8ea9e8"
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_paths(root=ROOT):
    root = Path(root)
    paths = {p.relative_to(root).as_posix() for directory in ("core", "thesis_AHS")
             for p in (root/directory).rglob("*.py")}
    paths.update(p.relative_to(root).as_posix() for p in (root/"configs").rglob("*.json"))
    # Task9 dispatch is part of the execution identity. Include wrappers as well
    # as Python; output catalogs/manifests remain outside this source closure.
    paths.update(p.relative_to(root).as_posix() for p in (root/"hpc").rglob("*")
                 if p.is_file() and p.suffix in (".py", ".sh"))
    paths.update(p for p in ("requirements.txt", "pyproject.toml", "validation/validate_response_contract.py")
                 if (root/p).is_file())
    # Include helper modules imported by the scientific packages from elsewhere
    # in the checkout (for example decorator simulation code in examples).
    pending = list(paths)
    while pending:
        rel = pending.pop()
        if not rel.endswith(".py"):
            continue
        tree = ast.parse((root/rel).read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
                       else [])
            for module in modules:
                parts = module.split(".")
                for end in range(1, len(parts)+1):
                    base = Path(*parts[:end])
                    for target in (base.with_suffix(".py"), base/"__init__.py"):
                        name = target.as_posix()
                        if name not in paths and (root/target).is_file():
                            paths.add(name); pending.append(name)
    return sorted(paths)


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def environment():
    import numpy as np
    from io import StringIO
    from contextlib import redirect_stdout
    stream = StringIO()
    with redirect_stdout(stream):
        np.show_config()
    packages = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}
    third_party = {}
    # Source bytes for mathematical libraries supplement installed version IDs.
    for package in ("numpy", "scipy", "pandas", "SALib", "pykrige", "py_api_wbgeo"):
        spec = importlib.util.find_spec(package)
        if spec is not None and spec.origin:
            base = Path(spec.origin).parent
            files = [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in
                     (".py", ".pyd", ".dll", ".so")]
            third_party[package] = {p.relative_to(base).as_posix(): sha(p) for p in sorted(files)}
            for libs in base.parent.glob(package+".libs"):
                third_party[package+".libs"] = {p.relative_to(libs).as_posix():sha(p)
                    for p in sorted(libs.rglob("*")) if p.is_file()}
    return {"python": sys.version, "executable_sha256": sha(sys.executable), "platform": platform.platform(),
            "machine": platform.machine(), "byteorder": sys.byteorder,
            "scientific_environment": {key:os.environ.get(key) for key in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "MPLBACKEND", "PYVISTA_OFF_SCREEN")},
            "packages": dict(sorted(packages.items())),
            "numpy_configuration": stream.getvalue(), "scientific_dependency_files": third_party}


def build_manifest(configuration, *, root=ROOT, environment_record=None):
    root = Path(root)
    files = {path: sha(root/path) for path in source_paths(root)}
    structural = {path: (hashlib.sha256(ast.dump(ast.parse((root/path).read_text(encoding="utf-8-sig")),
                         include_attributes=False).encode()).hexdigest() if path.endswith(".py") else digest)
                  for path, digest in files.items()}
    head = _git(root, "rev-parse", "HEAD")
    # Verify the claimed upstream is an actual ancestor; never fetch or merge.
    subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", UPSTREAM, head], check=True,
                   capture_output=True)
    record = {"schema": SCHEMA, "response_version": VERSION, "pinned_upstream": UPSTREAM,
              "source_state": "draft_uncommitted_not_certified", "head": head,
              "git_status": _git(root, "status", "--porcelain=v1", "--untracked-files=all").splitlines(),
              "dirty": bool(_git(root, "status", "--porcelain=v1", "--untracked-files=all")),
              "production_authorized": False, "scientific_ready_for_production": False,
              "approval_status": "supervisor_approval_not_documented", "files_sha256": files,
              "structural_source_sha256": structural,
              "environment": environment() if environment_record is None else environment_record,
              "definition_sha256": content_hash(definitions()), "configuration_sha256": content_hash(configuration),
              "closure_policy": "conservative all core/thesis_AHS Python + hpc Python/shell + local imported modules + configs",
              "identity_policy": {"exact_same_platform": "exact source, config, dependency and environment identity",
                                  "cross_platform_structural": "AST identity diagnostic only; not cache interchange",
                                  "derived_roundoff_whitelist": [],
                                  "production_certification": "not implemented or authorized in Task8"}}
    record["manifest_sha256"] = content_hash(record)
    return record


def check_manifest(manifest, configuration, *, root=ROOT, environment_record=None):
    if not isinstance(manifest, dict):
        raise ValueError("Missing manifest")
    body = {k:v for k,v in manifest.items() if k != "manifest_sha256"}
    if manifest.get("manifest_sha256") != content_hash(body):
        raise ValueError("Manifest integrity mismatch")
    current = build_manifest(configuration, root=root, environment_record=environment_record)
    if manifest != current:
        raise ValueError("Scientific source/configuration/environment/definition identity changed")
    return current["manifest_sha256"]


def production_gate(*args, **kwargs):
    raise PermissionError("Production blocked: supervisor/user approval, committed reviewed source identity and later Windows/CLAIX/HPC checks required")
