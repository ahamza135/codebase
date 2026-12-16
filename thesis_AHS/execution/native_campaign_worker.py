"""Explicit native launch gate using the existing paired evaluator and transactions.

This module does not submit jobs. Declarations default to no fit authority. The
legacy development controller, Task10A exception and production gate stay intact.
"""

from copy import deepcopy
from pathlib import Path, PurePosixPath, PureWindowsPath
import argparse
import importlib
import os
import re
import sys
import time

SCHEMA = "task10b_native_launch_v1"
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
_TORCH_CONFIGURED = False
_STARTUP = time.perf_counter()


def configure_process(torch_module=None):
    """Set numerical/headless controls once before native parallel work starts."""
    global _TORCH_CONFIGURED
    for name in THREAD_ENV:
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYVISTA_OFF_SCREEN"] = "true"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    torch = torch_module if torch_module is not None else importlib.import_module("torch")
    if not _TORCH_CONFIGURED:
        torch.set_num_threads(1)
        # Failure is fatal: silently retaining D4's interop=96 is unacceptable.
        torch.set_num_interop_threads(1)
        _TORCH_CONFIGURED = True
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Torch numerical thread controls did not take effect")
    return {"environment": {k: os.environ[k] for k in THREAD_ENV},
            "torch_intraop": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads()}


def _absolute(value):
    return isinstance(value, str) and bool(value) and (PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute())


def validate_declaration(declaration, *, require_authorized=False):
    """Validate immutable scope before any controller, dependency import or fit."""
    from thesis_AHS.native_response_catalog import check_seal
    from thesis_AHS.response_contract import content_hash
    check_seal(declaration)
    if declaration.get("schema") != SCHEMA or declaration.get("scope") not in ("native_pilot", "native_morris_pilot", "native_production"):
        raise ValueError("Unknown native declaration scope")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", declaration.get("campaign_id", "")):
        raise ValueError("Invalid campaign ID")
    hashes = declaration.get("catalog_sha256")
    if not isinstance(hashes, list) or not hashes or len(set(hashes)) != len(hashes):
        raise ValueError("Ordered distinct catalog identities required")
    for value in hashes + [declaration.get("source_manifest_sha256"), declaration.get("environment_sha256"),
                            declaration.get("dependency_lock_sha256"), declaration.get("installed_runtime_sha256")]:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("Exact source/environment/catalog/lock/runtime identity required")
    if not re.fullmatch(r"[0-9a-f]{40}", declaration.get("source_commit", "")):
        raise ValueError("Reviewed successor source commit required")
    paths = declaration["paths"]
    for key in ("source_root", "python", "manifest", "specification", "output_root", "declaration", "chunk_root", "logs", "dependency_lock", "installed_runtime", "cache_root"):
        if not _absolute(paths.get(key)) or any(c in paths[key] for c in "\r\n\x00"):
            raise ValueError("Exact absolute declaration path required: " + key)
    if not isinstance(paths.get("catalog"), list) or len(paths["catalog"]) != len(hashes) or not all(_absolute(p) for p in paths["catalog"]):
        raise ValueError("Ordered absolute catalog paths required")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", declaration.get("scheduler_user", "")):
        raise ValueError("Exact scheduler owner login required")
    expected_cache = content_hash({k: declaration[k] for k in ("source_manifest_sha256", "environment_sha256", "dependency_lock_sha256", "installed_runtime_sha256")})
    if declaration.get("cache_namespace") != expected_cache or expected_cache not in paths["cache_root"]:
        raise ValueError("Fresh source/environment/lock/runtime-bound cache namespace required")
    resources, limits = declaration["resources"], declaration["limits"]
    for key in ("partition", "account"):
        if not isinstance(resources.get(key), str) or not re.fullmatch(r"[A-Za-z0-9_-]+", resources[key]):
            raise ValueError("Reviewed partition and account required")
    for key in ("cpus_per_task", "memory_mib", "walltime_seconds"):
        if type(resources.get(key)) is not int or resources[key] < 1:
            raise ValueError("Positive integer resource ceiling required")
    if resources["memory_mib"] > 65536 or resources["walltime_seconds"] > 86400:
        raise ValueError("Reviewed resource ceilings exceeded")
    if resources["cpus_per_task"] != 1:
        raise ValueError("One numerical worker/core per sequential chunk required")
    for key in ("max_jobs", "max_fits", "max_tasks_per_chunk", "max_running_jobs"):
        if type(limits.get(key)) is not int or limits[key] < 1:
            raise ValueError("Explicit positive integer job/fit ceilings required")
    if limits["max_running_jobs"] != 1:
        raise ValueError("Only one live chunk at a time is reviewed")
    tasks = declaration["tasks"]
    if not tasks or len({content_hash(t) for t in tasks}) != len(tasks) or limits["max_fits"] != len(tasks):
        raise ValueError("Exactly one nonretryable fit slot per declared task required")
    for task in tasks:
        if type(task.get("catalog_index")) is not int or not 0 <= task["catalog_index"] < len(hashes):
            raise ValueError("Undeclared catalog index")
        expected = ({"catalog_index", "kind", "reference_key", "reference_binding_sha256"} if task.get("kind") == "reference"
                    else {"catalog_index", "kind", "experiment_id", "run_id", "task_sha256"})
        if set(task) != expected or task.get("kind") not in ("reference", "candidate"):
            raise ValueError("Full controller task binding required")
    if declaration.get("retry_policy") != "none" or declaration.get("reference_policy") != "all_declared_references_terminal_first":
        raise ValueError("No-retry reference-first policy required")
    auth = declaration.get("authorization", {})
    if set(auth) != {"fits", "scheduler", "production"} or any(type(v) is not bool for v in auth.values()):
        raise ValueError("Separate explicit authority booleans required")
    if declaration["scope"] == "native_pilot":
        if len(hashes) != 3 or len(tasks) != 14 or limits["max_fits"] != 14 or auth["production"]:
            raise ValueError("Pilot is the fixed seven pairs / fourteen fits only")
        if [t["kind"] for t in tasks] != ["reference"] * 7 + ["candidate"] * 7:
            raise ValueError("Seven references followed by seven candidates required")
        if limits["max_jobs"] > 14 or limits["max_tasks_per_chunk"] > 7:
            raise ValueError("Pilot job/chunk ceiling exceeded")
        if not re.fullmatch(r"[0-9a-f]{64}", declaration.get("pilot_input_binding_sha256", "")) or not _absolute(paths.get("pilot_inputs")) or not re.fullmatch(r"[0-9a-f]{64}", declaration.get("pilot_inputs_file_sha256", "")):
            raise ValueError("Exact Task10A physical input binding required")
    if declaration["scope"] == "native_morris_pilot":
        references = [t for t in tasks if t["kind"] == "reference"]
        candidates = [t for t in tasks if t["kind"] == "candidate"]
        if (len(hashes) != 3 or len(candidates) != 256 or not 1 <= len(references) <= 256
                or tasks != references+candidates or limits["max_fits"] > 512
                or limits["max_jobs"] > 512 or limits["max_tasks_per_chunk"] > 20 or auth["production"]):
            raise ValueError("Real Morris pilot requires 256 candidates, bounded references and reference-first order")
        if not _absolute(paths.get("morris_selection")) or any(not re.fullmatch(r"[0-9a-f]{64}", declaration.get(k, ""))
                for k in ("morris_selection_sha256", "morris_selection_file_sha256")):
            raise ValueError("Exact existing-design Morris selection required")
    if require_authorized and (not auth["fits"] or (declaration["scope"] == "native_production" and not auth["production"])):
        raise PermissionError("Native fits require separate explicit reviewed scope authorization")
    return deepcopy(declaration)


class BoundManifestVerifier:
    """Expensive installed-library checks once; source checks at each boundary.

    This is an actual checker, never an injected scientific identity bypass.
    Catalog resolution, workers and transactions still call their normal checks.
    """
    def __init__(self, declaration):
        self.declaration = deepcopy(declaration)
        self.environment_checked = False

    def __call__(self, manifest, specification):
        from thesis_AHS.response_contract import content_hash, definitions
        from thesis_AHS.scientific_provenance import environment, sha, source_paths, _git
        from thesis_AHS.execution.response_transactions import digest
        d = self.declaration; root = Path(d["paths"]["source_root"]).resolve()
        if Path(__file__).resolve().parents[2] != root:
            raise ValueError("Worker imported from unintended checkout")
        if (manifest.get("manifest_sha256") != content_hash({k: v for k, v in manifest.items() if k != "manifest_sha256"})
                or manifest["manifest_sha256"] != d["source_manifest_sha256"]
                or manifest["configuration_sha256"] != content_hash(specification)
                or manifest["definition_sha256"] != content_hash(definitions())
                or content_hash(manifest["environment"]) != d["environment_sha256"]
                or manifest["head"] != d["source_commit"] or manifest["dirty"]):
            raise ValueError("Manifest/source/configuration/environment declaration mismatch")
        files = {p: sha(root / p) for p in source_paths(root)}
        if files != manifest["files_sha256"] or _git(root, "rev-parse", "HEAD") != d["source_commit"]:
            raise ValueError("Reviewed scientific/execution source bytes changed")
        if (digest(d["paths"]["dependency_lock"]) != d["dependency_lock_sha256"]
                or digest(d["paths"]["installed_runtime"]) != d["installed_runtime_sha256"]):
            raise ValueError("Dependency lock/installed runtime evidence changed")
        if not self.environment_checked:
            if _git(root, "status", "--porcelain=v1", "--untracked-files=all"):
                raise ValueError("Reviewed successor worktree must be clean")
            if manifest["environment"] != environment() or Path(sys.executable).resolve() != Path(d["paths"]["python"]).resolve():
                raise ValueError("Installed process environment/interpreter identity changed")
            from thesis_AHS.storage import read_json
            runtime = read_json(d["paths"]["installed_runtime"])
            if runtime.get("schema") != "task10b_installed_runtime_binding_v1" or runtime.get("actual_environment_sha256") != d["environment_sha256"]:
                raise ValueError("Installed-runtime combined evidence/environment mismatch")
            for group in ("native_files_sha256", "retained_runtime_files_sha256"):
                entries = runtime.get(group)
                if not isinstance(entries, dict) or not entries:
                    raise ValueError("Missing actual native/runtime evidence closure: "+group)
                for name, expected in entries.items():
                    if digest(name) != expected:
                        raise ValueError("Bound native/runtime evidence file changed: "+name)
            venv = Path(sys.prefix).resolve()
            if venv != Path(d["paths"]["python"]).parent.parent.resolve():
                raise ValueError("Process prefix differs from isolated reviewed venv")
            import importlib.util
            for name in ("numpy", "scipy", "pandas", "pykrige", "SALib", "torch", "py_api_wbgeo"):
                origin = importlib.util.find_spec(name)
                if origin is None or not origin.origin or not Path(origin.origin).resolve().is_relative_to(venv):
                    raise ValueError("Scientific dependency imported outside reviewed venv: "+name)
            self.environment_checked = True
        return manifest["manifest_sha256"]


class FitBudget:
    """A deterministic exclusive slot per task prevents every automatic refit."""
    def __init__(self, root, declaration):
        self.root = Path(root) / "fit_ledger"
        self.declaration = deepcopy(declaration)

    def begin(self, task, backend):
        from thesis_AHS.execution.response_transactions import publish
        from thesis_AHS.storage import utc_now
        tasks = self.declaration["tasks"]
        if task not in tasks or len(tasks) != self.declaration["limits"]["max_fits"]:
            raise PermissionError("Undeclared fit or exhausted declaration budget")
        slot = self.root / f"fit_{tasks.index(task)+1:06d}"
        slot.parent.mkdir(parents=True, exist_ok=True)
        slot.mkdir()  # A crash before entered.json still consumes this slot.
        publish(slot / "entered.json", {"task": task, "backend": backend,
            "declaration_sha256": self.declaration["identity_sha256"], "pid": os.getpid(),
            "entered_at": utc_now(), "counts_against_budget": True})
        return slot


def peak_rss_bytes():
    if os.name == "nt":
        from thesis_AHS.execution.local_native_smoke import peak_working_set_bytes
        return peak_working_set_bytes()
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))


def _native_controller_class():
    # Keep module entry light: numerical/headless controls precede heavy imports.
    from thesis_AHS.execution.paired_response_controller import Controller
    from thesis_AHS.execution.response_transactions import digest
    from thesis_AHS.storage import read_json

    class NativeCampaignController(Controller):
        def __init__(self, catalogs, index, declaration, verifier):
            self.catalogs, self.index = catalogs, index
            self.declaration = deepcopy(declaration)
            self.verifier = verifier
            self.output_root = Path(declaration["paths"]["output_root"])
            self.budget = FitBudget(self.output_root, declaration)
            self.active = None
            self.peers = []
            super().__init__(catalogs[index], self.output_root / f"transactions_{index}")
            self.evaluator = self._evaluate_native_retained

        def _allowed(self):
            validate_declaration(self.declaration, require_authorized=True)
            path = Path(self.declaration["paths"]["declaration"])
            if read_json(path) != self.declaration:
                raise ValueError("Immutable launch declaration changed")
            self.verifier(self.catalog.manifest, self.catalog.specification)

        def _task(self, item):
            value = {"catalog_index": self.index, **item}
            if value not in self.declaration["tasks"]:
                raise PermissionError("Undeclared native task")
            return value

        def run_reference(self, key, *, fault=None):
            if fault is not None:
                raise PermissionError("Native fault injection refused")
            task = self._task(self.reference_item(key))
            identity = self.catalog.dependents[key][0]
            self.active = (task, identity)
            try:
                return super().run_reference(key)
            finally:
                self.active = None

        def run_candidate(self, experiment_id, run_id, *, allow_unavailable_reference=False, fault=None):
            if fault is not None or allow_unavailable_reference:
                raise PermissionError("Native retry/reference override refused")
            task = self._task(self.candidate_item(experiment_id, run_id))
            terminal = {"finite_complete", "finite_incomplete", "nongeological_failure"}
            for reference in (t for t in self.declaration["tasks"] if t["kind"] == "reference"):
                if self.peers[reference["catalog_index"]].reference_state(reference["reference_key"])[0] not in terminal:
                    raise ValueError("All-declared-references-first barrier unresolved")
            self.active = (task, (experiment_id, run_id))
            try:
                # Chunks are sequential in isolated processes. Route the existing
                # worker's two checks through the SAME real verifier so installed
                # native-library hashing happens once, not once per candidate.
                from unittest.mock import patch
                from thesis_AHS.execution import run_response_case
                with patch.object(run_response_case, "check_manifest", self.verifier):
                    return super().run_candidate(experiment_id, run_id)
            finally:
                self.active = None

        def resume_synthetic(self):
            raise PermissionError("Use immutable declared chunks, never automatic native resume")

        def _evaluate_native_retained(self, state, settings):
            return retain_native_evaluation(self, state, settings)

    return NativeCampaignController


def retain_native_evaluation(controller, state, settings):
    """Capture the real evaluator output; no alternative interpolation/math."""
    from contextlib import ExitStack
    from io import BytesIO
    from unittest.mock import patch
    import numpy as np
    from scipy.interpolate import RBFInterpolator
    from pykrige.ok3d import OrdinaryKriging3D
    from pykrige.uk3d import UniversalKriging3D
    from thesis_AHS import interpolation_v2
    from thesis_AHS.execution import run_response_case
    from thesis_AHS.execution.response_transactions import publish
    from thesis_AHS.response_contract import array_hash, content_hash
    task, identity = controller.active
    expected = controller.catalog.state(*identity)
    if settings != expected[task["kind"]] or state["metadata"] != expected["metadata"]:
        raise ValueError("Native inputs/settings differ from immutable task")
    item = {k: v for k, v in task.items() if k != "catalog_index"}
    attempts = controller.ledger.attempts(item)
    if len(attempts) != 1:
        raise PermissionError("No automatic native attempt retry permitted")
    stage = attempts[0] / "stage"
    metrics = {"constructor_seconds": 0., "prediction_seconds": 0., "constructor_attempts": 0,
               "seconds_since_worker_entry_at_evaluator": time.perf_counter()-_STARTUP}
    started, cpu_started = time.perf_counter(), time.process_time()
    original_interpolate = interpolation_v2.run_interpolation_v2

    def retained(*args, **kwargs):
        reconstruction = original_interpolate(*args, **kwargs)
        axes = [np.asarray(getattr(reconstruction.grid, "grid"+axis)) for axis in "xyz"]
        lower, upper = state["geometry"].interfaces(*np.meshgrid(*axes[:2], indexing="ij"))
        arrays = {"scalar_field": reconstruction.scalar_field, "model_lithology": reconstruction.lithology,
                  "x": axes[0], "y": axes[1], "z": axes[2], "true_lower": lower, "true_upper": upper}
        arrays.update({"observation_"+k: getattr(state["observations"], k) for k in
                       ("site_ids", "interface", "xy", "z_true", "z_error", "z_observed", "complete_mask")})
        stream = BytesIO(); np.savez_compressed(stream, **arrays)
        publish(stage / "full_field.npz", stream.getvalue())
        return reconstruction

    def constructor(cls, backend):
        original = cls.__init__
        def call(obj, *args, **kwargs):
            if backend != settings["method"] or metrics["constructor_attempts"]:
                raise PermissionError("Unexpected or repeated native constructor refused")
            slot = controller.budget.begin(task, backend)
            metrics["constructor_attempts"] += 1
            publish(slot / "backend_arguments.json", {"kwargs": kwargs,
                "positional_arrays": [{"shape": list(np.asarray(a).shape), "sha256": array_hash(a)} for a in args]})
            start = time.perf_counter()
            try:
                original(obj, *args, **kwargs)
            except BaseException as error:
                publish(slot / "finished.json", {"status": "constructor_error", "error": repr(error),
                                                   "seconds": time.perf_counter()-start})
                raise
            else:
                publish(slot / "finished.json", {"status": "constructor_returned", "seconds": time.perf_counter()-start})
            finally:
                metrics["constructor_seconds"] += time.perf_counter()-start
        return call

    def prediction(cls, name):
        original = getattr(cls, name)
        def call(obj, *args, **kwargs):
            start = time.perf_counter()
            try:
                return original(obj, *args, **kwargs)
            finally:
                metrics["prediction_seconds"] += time.perf_counter()-start
        return call

    error = None
    try:
        with ExitStack() as stack:
            for cls, backend, predict in ((RBFInterpolator, "rbf", "__call__"),
                    (OrdinaryKriging3D, "ordinary_kriging", "execute"),
                    (UniversalKriging3D, "universal_kriging", "execute")):
                stack.enter_context(patch.object(cls, "__init__", constructor(cls, backend)))
                stack.enter_context(patch.object(cls, predict, prediction(cls, predict)))
            stack.enter_context(patch.object(interpolation_v2, "run_interpolation_v2", retained))
            result, evidence = run_response_case.evaluate_native(state, settings)
        publish(stage / "native_margin.json", result)
        if evidence is not None:
            stream = BytesIO(); np.savez_compressed(stream, **evidence)
            publish(stage / "all_extraction_evidence.npz", stream.getvalue())
        return result, evidence
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        metrics.update(total_native_evaluation_seconds=time.perf_counter()-started,
            evaluation_cpu_seconds=time.process_time()-cpu_started, peak_process_rss_bytes=peak_rss_bytes(),
            memory_scope="process lifetime high-water RSS; not per-fit delta or scheduler task allocation",
            error=error, task=task, requested_settings=settings,
            effective_settings=interpolation_v2.native_backend_configuration(settings),
            observations_sha256=state["metadata"]["data_identity"]["observations_sha256"],
            geometry_sha256=content_hash(state["geometry"].physical_values),
            declaration_sha256=controller.declaration["identity_sha256"],
            environment_sha256=controller.declaration["environment_sha256"],
            source_manifest_sha256=controller.catalog.source,
            dependency_lock_sha256=controller.declaration["dependency_lock_sha256"],
            installed_runtime_sha256=controller.declaration["installed_runtime_sha256"])
        metrics["assembly_classification_io_seconds"] = max(0., metrics["total_native_evaluation_seconds"]-
            metrics["constructor_seconds"]-metrics["prediction_seconds"])
        publish(stage / "native_execution.json", metrics)


EXECUTION_CATALOG_SCHEMA = "native_execution_catalog_v1"


def make_execution_catalog(manifest, specification, *, production_approval_id=None):
    """Later approved full catalogue preparation; no preview conversion or fits.

    This is not called in Task10B. Scientific production authority is a separate
    declaration gate; a preview record can never be passed as its manifest.
    """
    if not production_approval_id:
        raise PermissionError("Full execution catalogue preparation requires explicit production approval ID")
    from thesis_AHS.native_response_catalog import approved_configurations, sealed
    from thesis_AHS.morris_campaign import generate_morris
    from thesis_AHS.morris_campaign_v2 import problem_for, resolve_state
    from thesis_AHS.execution.run_response_case import task_binding
    from thesis_AHS.response_pairing import reference_binding
    from thesis_AHS.response_contract import content_hash, VERSION
    from thesis_AHS.scientific_provenance import check_manifest
    check_manifest(manifest, specification)
    entries = []; generated = {}; cache = {}
    for experiment_id, config in approved_configurations().items():
        problem = problem_for(config["factors"])
        design_id = content_hash({"problem": problem, "settings": config["sensitivity"]})
        if design_id not in generated:
            generated[design_id] = generate_morris(problem, config["sensitivity"])
        design = generated[design_id]
        task_hashes = []
        for run_id, values in enumerate(design, 1):
            state = resolve_state(config, dict(zip(problem["names"], map(float, values))), unit_cache=cache)
            task_hashes.append(content_hash(task_binding(state, run_id, reference_binding(state, manifest))))
        entries.append({"experiment_id": experiment_id, "configuration": config,
            "design_sha256": content_hash(design.tolist()), "task_sha256": task_hashes})
    return sealed({"schema": EXECUTION_CATALOG_SCHEMA, "response_version": VERSION,
        "production_approval_id": production_approval_id, "source_manifest_sha256": manifest["manifest_sha256"],
        "specification_sha256": content_hash(specification), "experiments": entries})


def _execution_catalog(value, manifest, specification, verifier):
    """Full exact deterministic-design loader, separate from legacy fixtures."""
    import numpy as np
    from thesis_AHS.native_response_catalog import Catalog, approved_configurations, catalog_row, check_seal
    from thesis_AHS.candidate_design import validate_specification
    from thesis_AHS.morris_campaign import generate_morris, validate_design
    from thesis_AHS.morris_campaign_v2 import problem_for, resolve_state
    from thesis_AHS.response_analysis import experiment_binding
    from thesis_AHS.response_contract import VERSION, content_hash
    check_seal(value)
    if (value.get("schema") != EXECUTION_CATALOG_SCHEMA or not value.get("production_approval_id")
            or set(value) != {"schema", "response_version", "production_approval_id", "source_manifest_sha256",
                              "specification_sha256", "experiments", "identity_sha256"}):
        raise PermissionError("Separately approved execution catalogue required; previews cannot execute")
    validate_specification(specification); verifier(manifest, specification)
    if (value["response_version"] != VERSION or value["source_manifest_sha256"] != manifest["manifest_sha256"]
            or value["specification_sha256"] != content_hash(specification)):
        raise ValueError("Execution catalogue scientific/source binding changed")
    approved = approved_configurations()
    if [e["experiment_id"] for e in value["experiments"]] != list(approved):
        raise ValueError("Full ordered 21-experiment execution catalogue required")
    catalog = Catalog.__new__(Catalog)
    catalog.manifest, catalog.specification, catalog._checker = deepcopy(manifest), deepcopy(specification), verifier
    catalog._states = {}; catalog._tasks = {}; catalog.references = {}; catalog.dependents = {}; catalog.experiments = []
    generated = {}; cache = {}
    for declared in value["experiments"]:
        config = approved[declared["experiment_id"]]
        if declared["configuration"] != config:
            raise ValueError("Full execution configuration changed")
        problem = problem_for(config["factors"])
        design_id = content_hash({"problem": problem, "settings": config["sensitivity"]})
        if design_id not in generated:
            generated[design_id] = generate_morris(problem, config["sensitivity"])
        design = generated[design_id]; validate_design(design, problem, config["sensitivity"])
        if declared["design_sha256"] != content_hash(design.tolist()) or len(declared["task_sha256"]) != len(design):
            raise ValueError("Exact full Morris design/trajectory/factor order differs")
        condition = next(c for c in specification["scientific_specification"]["conditions"]
                         if all(config["interpolation"][k] == c[k] for k in ("method", "conditions", "settings")))
        rows = []
        for run_id, values in enumerate(design, 1):
            state = resolve_state(config, dict(zip(problem["names"], map(float, values))), unit_cache=cache)
            row = catalog_row(state, run_id, manifest); task = row["task"]
            if declared["task_sha256"][run_id-1] != content_hash(task):
                raise ValueError("Exact full task/observations/reference binding differs")
            identity = declared["experiment_id"], run_id
            catalog._states[identity] = state; catalog._tasks[identity] = task; rows.append(row)
            key = task["reference_key"]; binding = task["reference_binding"]
            if key in catalog.references and catalog.references[key] != binding:
                raise ValueError("Shared production reference identity differs")
            catalog.references[key] = binding; catalog.dependents.setdefault(key, []).append(identity)
        bounds = np.asarray(problem["bounds"])
        normalized = (design-bounds[:, 0]) / np.ptp(bounds, axis=1)
        unit_problem = {"num_vars": problem["num_vars"], "names": problem["names"], "bounds": [[0., 1.]]*problem["num_vars"]}
        entry = {"experiment_id": declared["experiment_id"], "condition_id": condition["id"],
            "method": condition["method"], "variogram": condition["conditions"].get("variogram_model"),
            "replicate_id": config["replication"]["replicate_id"], "configuration": config,
            "analysis_settings": deepcopy(config["sensitivity"]), "rows": rows}
        binding = experiment_binding(unit_problem, normalized, experiment_id=declared["experiment_id"],
            method=entry["method"], condition_id=entry["condition_id"], variogram=entry["variogram"],
            replicate_id=entry["replicate_id"], source_manifest_sha256=manifest["manifest_sha256"])
        catalog.experiments.append({"entry": entry, "problem": unit_problem, "design": normalized, "binding": binding})
    catalog.record = deepcopy(value); catalog.identity = value["identity_sha256"]; catalog.source = manifest["manifest_sha256"]
    if catalog.counts()["candidate_evaluations"] != 7680 or len(catalog.experiments) != 21:
        raise ValueError("Full production candidate/experiment counts differ")
    return catalog


def controllers_for_declaration(declaration, *, native=False):
    from thesis_AHS.native_response_catalog import Catalog
    from thesis_AHS.execution.paired_response_controller import Controller
    from thesis_AHS.storage import read_json
    from thesis_AHS.response_contract import content_hash
    validate_declaration(declaration, require_authorized=native)
    verifier = BoundManifestVerifier(declaration)
    manifest = read_json(declaration["paths"]["manifest"])
    spec = read_json(declaration["paths"]["specification"])
    records = [read_json(p) for p in declaration["paths"]["catalog"]]
    if declaration["scope"] == "native_production":
        catalogs = [_execution_catalog(r, manifest, spec, verifier) for r in records]
    else:
        catalogs = [Catalog(r, manifest, spec, manifest_checker=verifier) for r in records]
    if declaration["scope"] == "native_production":
        expected = []
        for kind in ("reference", "candidate"):
            for i, catalog in enumerate(catalogs):
                c = Controller(catalog, Path(declaration["paths"]["output_root"])/f"transactions_{i}")
                items = [c.reference_item(k) for k in catalog.references] if kind == "reference" else [c.candidate_item(*identity) for identity in catalog.identities()]
                expected.extend({"catalog_index": i, **item} for item in items)
        if declaration["tasks"] != expected:
            raise ValueError("Full production declaration must retain every declared reference/candidate")
    if [c.identity for c in catalogs] != declaration["catalog_sha256"]:
        raise ValueError("Catalog identities differ from launch declaration")
    for task in declaration["tasks"]:
        c = Controller(catalogs[task["catalog_index"]], Path(declaration["paths"]["output_root"]) / f"transactions_{task['catalog_index']}")
        item = c.reference_item(task["reference_key"]) if task["kind"] == "reference" else c.candidate_item(task["experiment_id"], task["run_id"])
        if item != {k: v for k, v in task.items() if k != "catalog_index"}:
            raise ValueError("Declared task/controller binding differs")
    if declaration["scope"] == "native_pilot":
        from thesis_AHS.execution.local_native_smoke import make_plan, validate_plan
        from thesis_AHS.native_pilot_comparison import physical_input_binding
        plan = make_plan(catalogs); validate_plan(plan, catalogs)
        from thesis_AHS.execution.response_transactions import digest
        from thesis_AHS.native_response_catalog import check_seal
        frozen = read_json(declaration["paths"]["pilot_inputs"]); check_seal(frozen)
        if digest(declaration["paths"]["pilot_inputs"]) != declaration["pilot_inputs_file_sha256"] or frozen["physical_input_binding_sha256"] != declaration["pilot_input_binding_sha256"]:
            raise ValueError("Immutable Task10A input evidence file changed")
        if content_hash(physical_input_binding(plan)) != declaration["pilot_input_binding_sha256"]:
            raise ValueError("Pilot differs from exact seven Task10A physical pairs")
        expected_tasks = []
        for kind in ("reference", "candidate"):
            for p in plan["pairs"]:
                c = Controller(catalogs[p["catalog_index"]], Path(declaration["paths"]["output_root"]) / f"transactions_{p['catalog_index']}")
                item = c.reference_item(p["reference_key"]) if kind == "reference" else c.candidate_item(p["experiment_id"], p["run_id"])
                expected_tasks.append({"catalog_index": p["catalog_index"], **item})
        if declaration["tasks"] != expected_tasks:
            raise ValueError("Pilot task order/selection changed")
    if declaration["scope"] == "native_morris_pilot":
        from thesis_AHS.execution.response_transactions import digest
        selection = read_json(declaration["paths"]["morris_selection"])
        if (digest(declaration["paths"]["morris_selection"]) != declaration["morris_selection_file_sha256"]
                or selection["identity_sha256"] != declaration["morris_selection_sha256"]):
            raise ValueError("Existing-design pilot selection changed")
        mapping = verify_morris_catalogs(selection, catalogs)
        expected = declared_catalog_tasks(catalogs, declaration["paths"]["output_root"])
        if declaration["tasks"] != expected or len(expected) != selection["counts"]["declared_task_fit_cap"]:
            raise ValueError("Real Morris pilot task/reference IDs differ from original selected trajectories")
    cls = _native_controller_class() if native else None
    controllers = [cls(catalogs, i, declaration, verifier) if native else Controller(c, Path(declaration["paths"]["output_root"]) / f"transactions_{i}")
                   for i, c in enumerate(catalogs)]
    if native:
        for controller in controllers:
            controller.peers = controllers
    return controllers


def declared_catalog_tasks(catalogs, output_root):
    """All unique references, then every declared candidate in catalog order."""
    from thesis_AHS.execution.paired_response_controller import Controller
    tasks=[]
    for kind in ("reference", "candidate"):
        for index,catalog in enumerate(catalogs):
            controller=Controller(catalog, Path(output_root)/f"transactions_{index}")
            items=([controller.reference_item(k) for k in catalog.references] if kind=="reference" else
                   [controller.candidate_item(*identity) for identity in catalog.identities()])
            tasks.extend({"catalog_index":index, **item} for item in items)
    return tasks


def verify_morris_catalogs(selection, catalogs):
    """Bind original full-design row IDs to actual source/environment catalog IDs.

    Linux provenance and derived array identities are recorded by its real
    Catalog. They are not relabelled as Windows identities or a cross-platform
    equivalence certificate. Reference grouping and original coordinates stay
    exact; both margins use the same actual observations and geometry.
    """
    from thesis_AHS.native_response_catalog import check_seal
    from thesis_AHS.response_contract import content_hash
    from thesis_AHS.execution.prepare_morris_pilot import SCHEMA
    from thesis_AHS.candidate_design import proposed_specification
    check_seal(selection)
    if (selection.get("schema") != SCHEMA or selection.get("execution_authorized") is not False
            or selection.get("replicate_id") != 0 or selection.get("trajectory_indices") != [0,1]
            or selection["counts"]["candidate_evaluations"] != 256
            or selection["current_scientific_specification_sha256"] != content_hash(proposed_specification()["scientific_specification"])):
        raise ValueError("Wrong original Morris selection or changed scientific configuration")
    actual=[e["entry"] for c in catalogs for e in c.experiments]
    if [e["experiment_id"] for e in actual] != [e["experiment_id"] for e in selection["experiments"]]:
        raise ValueError("Pilot experiment/condition order differs")
    reference_mapping={}; reverse={}
    for chosen,entry in zip(selection["experiments"],actual):
        if chosen["configuration"] != entry["configuration"] or len(chosen["rows"]) != len(entry["rows"]):
            raise ValueError("Pilot configuration or complete trajectory size differs")
        for source,row in zip(chosen["rows"],entry["rows"]):
            if (source["run_id"] != row["task"]["run_id"] or source["ordered_design_values"] != row["ordered_design_values"]
                    or source["trajectory_index"] != row["trajectory_index"] or source["step_index"] != row["step_index"]):
                raise ValueError("Pilot row/factor/trajectory order differs; never reoptimize subset")
            old,new=source["reference_key"],row["task"]["reference_key"]
            if (old in reference_mapping and reference_mapping[old]!=new) or (new in reverse and reverse[new]!=old):
                raise ValueError("Matched reference grouping differs from original design")
            reference_mapping[old]=new;reverse[new]=old
    if len(reference_mapping)!=selection["counts"]["unique_reference_evaluations"]:
        raise ValueError("Pilot unique reference count differs")
    return reference_mapping


def verify_scheduler_allocation(declaration, chunk):
    """Bind this Linux worker to the durable exact scheduler allocation."""
    import getpass
    import socket
    from hpc.native_slurm import submission_command, validate_chunk
    from thesis_AHS.execution.response_transactions import publish
    from thesis_AHS.native_response_catalog import check_seal, sealed
    from thesis_AHS.response_contract import content_hash
    from thesis_AHS.storage import read_json
    if sys.platform != "linux":
        raise PermissionError("Native campaign worker requires the reviewed Linux scheduler allocation")
    job_id, name = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("SLURM_JOB_NAME", "")
    if not re.fullmatch(r"[0-9]+", job_id) or getpass.getuser() != declaration["scheduler_user"]:
        raise PermissionError("Exact scheduler job ID and owner required")
    validate_chunk(chunk, declaration)
    root = Path(declaration["paths"]["output_root"])/"scheduler"
    if read_json(root/"binding.json") != {"schema": "task10b_scheduler_ledger_v1", "declaration_sha256": declaration["identity_sha256"]}:
        raise ValueError("Foreign scheduler ledger")
    path = root/"intents"/f"{chunk['chunk_index']:06d}"
    intent = read_json(path/"intent.json"); check_seal(intent)
    if (intent.get("schema") != "task10b_scheduler_intent_v1" or intent["declaration_sha256"] != declaration["identity_sha256"]
            or intent["chunk"] != chunk or intent["job_name"] != name
            or not re.fullmatch(r"[0-9a-f]{32}", intent["intent_id"])
            or name != "n10b-"+declaration["campaign_id"]+"-"+intent["intent_id"][:16]):
        raise ValueError("Worker job/intent/chunk identity mismatch")
    script = str(Path(declaration["paths"]["chunk_root"])/f"chunk_{chunk['chunk_index']:06d}.sh")
    if intent["command"] != submission_command(declaration, chunk, job_name=name, script_path=script):
        raise ValueError("Intent resource/command identity mismatch")
    for task in chunk["tasks"]:
        if read_json(root/"allocations"/(content_hash(task)+".json")) != {"intent_sha256": intent["identity_sha256"], "task": task}:
            raise ValueError("Worker task was not allocated by this exact intent")
    receipt_path = path/"receipt.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path); check_seal(receipt)
        if (receipt["intent_sha256"] != intent["identity_sha256"] or receipt["job_name"] != name or receipt["job_id"] != job_id):
            raise ValueError("Worker job differs from immutable submission receipt")
    receipt = sealed({"intent_sha256": intent["identity_sha256"], "job_name": name, "job_id": job_id,
        "chunk_sha256": chunk["identity_sha256"], "pid": os.getpid(), "hostname": socket.gethostname()})
    publish(path/"worker_receipt.json", receipt)
    return receipt


def verify_launch_identity(declaration):
    """No-fit boundary check for a separately authorized scheduler submit."""
    configure_process()
    return controllers_for_declaration(declaration, native=False)


def execute_chunk(declaration, chunk, *, execute_authorized=False):
    from hpc.native_slurm import validate_chunk
    validate_declaration(declaration)
    validate_chunk(chunk, declaration)
    if not execute_authorized:
        return {"schema": "task10b_native_worker_dry_run_v1", "would_execute": deepcopy(chunk["tasks"]),
                "fits": 0, "submitted": False}
    validate_declaration(declaration, require_authorized=True)
    allocation = verify_scheduler_allocation(declaration, chunk)
    controls = configure_process()
    controllers = controllers_for_declaration(declaration, native=True)
    from threadpoolctl import threadpool_info
    pools = threadpool_info()
    if any(p.get("num_threads") != 1 for p in pools):
        raise RuntimeError("Loaded BLAS/OpenMP numerical thread pool exceeds one")
    controls["threadpools"] = pools
    from thesis_AHS.execution.response_transactions import publish
    from thesis_AHS.storage import utc_now
    evidence = {"declared_at": utc_now(), "controls": controls, "startup_wall_seconds": time.perf_counter()-_STARTUP,
                "startup_cpu_seconds": time.process_time(), "startup_process_highwater_rss_bytes": peak_rss_bytes(),
                "declaration_sha256": declaration["identity_sha256"], "chunk_sha256": chunk["identity_sha256"], "scheduler_allocation": allocation}
    # Exclusive publication also refuses running the same chunk process twice.
    publish(Path(declaration["paths"]["output_root"]) / "worker_processes" / (chunk["identity_sha256"]+".json"), evidence)
    records = []
    for task in chunk["tasks"]:
        controller = controllers[task["catalog_index"]]
        if task["kind"] == "reference":
            records.append(controller.run_reference(task["reference_key"]))
        else:
            records.append(controller.run_candidate(task["experiment_id"], task["run_id"]))
    return {"schema": "task10b_native_worker_completed_v1", "tasks": len(records), "controls": controls,
            "declaration_sha256": declaration["identity_sha256"], "chunk_sha256": chunk["identity_sha256"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", required=True); parser.add_argument("--declaration-sha256", required=True)
    parser.add_argument("--chunk", required=True); parser.add_argument("--chunk-sha256", required=True)
    parser.add_argument("--execute-authorized", action="store_true")
    args = parser.parse_args(argv)
    # Environment before importing scientific modules (including numpy).
    for name in THREAD_ENV:
        os.environ[name] = "1"
    os.environ.update(MPLBACKEND="Agg", PYVISTA_OFF_SCREEN="true", QT_QPA_PLATFORM="offscreen")
    from thesis_AHS.execution.response_transactions import digest
    from thesis_AHS.storage import read_json
    if digest(args.declaration) != args.declaration_sha256 or digest(args.chunk) != args.chunk_sha256:
        raise ValueError("Immutable launch/chunk file hash differs")
    declaration = read_json(args.declaration)
    if Path(args.declaration).resolve() != Path(declaration["paths"]["declaration"]).resolve():
        raise ValueError("Different declaration path")
    result = execute_chunk(declaration, read_json(args.chunk), execute_authorized=args.execute_authorized)
    import json
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
