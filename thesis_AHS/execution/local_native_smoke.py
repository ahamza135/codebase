"""Bounded LOCAL native diagnostic; no campaign or scheduler authorization.

Only the fixed seven Task10A pairs are dispatchable. Existing development
catalog validation, native evaluation and transaction publication are reused.
"""

from contextlib import ExitStack
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import ctypes
import os
import time
from unittest.mock import patch

import numpy as np

from thesis_AHS.candidate_design import proposed_specification
from thesis_AHS.execution import run_response_case as worker
from thesis_AHS.execution.paired_response_controller import Controller
from thesis_AHS.execution.response_transactions import publish, digest
from thesis_AHS.interpolation_v2 import native_backend_configuration
from thesis_AHS.morris_campaign_v2 import problem_for
from thesis_AHS.native_response_catalog import (
    Catalog, approved_configurations, make_development_catalog, sealed, check_seal,
)
from thesis_AHS.response_contract import content_hash, array_hash
from thesis_AHS.scientific_provenance import build_manifest, check_manifest
from thesis_AHS.storage import read_json, utc_now

SCHEMA = "task10a_local_native_smoke_v1"
NAMESPACE = "task10a_local_native_diagnostic"
MAX_FITS = 14


def supplied_inputs():
    """Two explicit lattice trajectories per condition, never a sampled design.

    Row 1 alone is dispatched. All other rows are retained as unavailable.
    n_locations uses the existing ordinal coordinate (0.8 maps to 42 sites).
    """
    common = dict(n_locations=.8, arrangement_beta=.8, coverage=1., completeness=1.,
                  noise_z_std=0., wavelength=.8, fold_steepness=.2,
                  fold_axis_azimuth=.2, tilt_x=.4, tilt_y=.6, stack_thickness=.6,
                  log10_smoothing=.4)
    groups = {}
    for config in approved_configurations().values():
        if config["replication"]["replicate_id"] != 0:
            continue
        problem = problem_for(config["factors"])
        u = np.array([common.get(n, .8) for n in problem["names"]])
        trajectory = [u.copy()]
        for i in range(len(u)):
            u[i] += -.6 if u[i] >= .6 else .6
            trajectory.append(u.copy())
        coordinates = trajectory + trajectory[::-1]
        rows = [{n: float(b[0] + v * (b[1]-b[0]))
                 for n, b, v in zip(problem["names"], problem["bounds"], values)}
                for values in coordinates]
        groups.setdefault(config["interpolation"]["method"], []).append((config["experiment_id"], rows))
    return list(groups.values())


def make_plan(catalogs):
    pairs = []
    for i, catalog in enumerate(catalogs):
        for experiment in catalog.experiments:
            row = experiment["entry"]["rows"][0]
            task = row["task"]
            state = catalog.state(task["experiment_id"], 1)
            if state["candidate"] == state["reference"]:
                raise ValueError("Smoke candidate must differ from reference")
            pairs.append({"catalog_index": i, "catalog_sha256": catalog.identity,
                "experiment_id": task["experiment_id"], "condition_id": experiment["entry"]["condition_id"],
                "replicate_id": 0, "run_id": 1, "reference_key": task["reference_key"],
                "row": row, "effective_reference": native_backend_configuration(state["reference"]),
                "geometry_sha256": content_hash(state["geometry"].physical_values),
                "geometry_physical_values": state["geometry"].physical_values})
    return sealed({"schema": SCHEMA, "namespace": NAMESPACE, "local_only": True,
        "production_authorized": False, "maximum_backend_fits": MAX_FITS,
        "source_manifest_sha256": catalogs[0].source,
        "catalog_sha256": [c.identity for c in catalogs], "pairs": pairs,
        "dispatch_order": "all seven references first, then all seven candidates",
        "retry_policy": "none; every entered constructor consumes one fit slot",
        "interpretation": "selected local diagnostics; no failure-rate or sensitivity inference"})


def validate_plan(plan, catalogs):
    check_seal(plan)
    if len(catalogs) != 3 or plan != make_plan(catalogs) or len(plan["pairs"]) != 7:
        raise ValueError("Only the fixed seven-pair diagnostic is allowed")
    for catalog, inputs in zip(catalogs, supplied_inputs()):
        expected = make_development_catalog(inputs, catalog.manifest, catalog.specification)
        if catalog.record != expected:
            raise ValueError("Different diagnostic coordinates/catalog")


def prepare(output):
    """Publish the complete declaration before ANY backend constructor is entered."""
    root = Path(output).resolve()
    root.mkdir(exist_ok=False)
    spec = proposed_specification()
    manifest = build_manifest(spec)
    publish(root / "Diagnostic_Manifest.json", manifest)
    catalogs = []
    for i, inputs in enumerate(supplied_inputs()):
        raw = make_development_catalog(inputs, manifest, spec)
        publish(root / f"Catalog_{i}.json", raw)
        catalogs.append(Catalog(raw, manifest, spec))
    plan = make_plan(catalogs)
    validate_plan(plan, catalogs)
    publish(root / "Smoke_Plan.json", plan)
    publish(root / "Declaration.json", {"plan_sha256": digest(root / "Smoke_Plan.json"),
        "declared_at": utc_now(), "backend_fits_before_declaration": 0})
    return plan


def load(output):
    root = Path(output).resolve()
    plan = read_json(root / "Smoke_Plan.json")
    declaration = read_json(root / "Declaration.json")
    if declaration["plan_sha256"] != digest(root / "Smoke_Plan.json"):
        raise ValueError("Predeclared plan changed")
    manifest = read_json(root / "Diagnostic_Manifest.json")
    catalogs = [Catalog(read_json(root / f"Catalog_{i}.json"), manifest, proposed_specification()) for i in range(3)]
    validate_plan(plan, catalogs)
    return plan, catalogs


class FitBudget:
    """Exclusive persisted slots; an interrupted constructor is still consumed."""
    def __init__(self, root, plan):
        self.root = Path(root) / "fit_ledger"
        self.plan = deepcopy(plan)
        self.allowed = [(p["catalog_index"], p["experiment_id"], kind) for kind in ("reference", "candidate")
                        for p in plan["pairs"]]

    def begin(self, identity, backend):
        if identity not in self.allowed or len(self.allowed) != MAX_FITS:
            raise PermissionError("Undeclared diagnostic backend fit")
        if len(list(self.root.glob("fit_*"))) >= MAX_FITS:
            raise PermissionError("Task10A fit ceiling exhausted")
        slot = self.root / f"fit_{self.allowed.index(identity)+1:02d}"
        slot.parent.mkdir(parents=True, exist_ok=True)
        slot.mkdir()  # No retries, including aborted/exceptional attempts.
        publish(slot / "entered.json", {"identity": list(identity), "backend": backend,
            "plan_sha256": self.plan["identity_sha256"], "entered_at": utc_now(),
            "pid": os.getpid(), "counts_against_budget": True})
        return slot


def peak_working_set_bytes():
    """Windows process lifetime high-water RSS, not a per-fit allocation estimate."""
    if os.name != "nt":
        raise RuntimeError("This local diagnostic records Windows memory only")
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    api = ctypes.WinDLL("psapi", use_last_error=True)
    api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)

class LocalNativeSmokeController(Controller):
    """Explicit diagnostic dispatch, separate from synthetic and scheduler paths."""
    def __init__(self, catalogs, index, root, plan):
        validate_plan(plan, catalogs)
        self.root = Path(root).resolve()
        if self.root.name != NAMESPACE:
            raise ValueError("Dedicated diagnostic output namespace required")
        if read_json(self.root / "Smoke_Plan.json") != plan:
            raise ValueError("Missing immutable on-disk diagnostic declaration")
        self.plan_record = deepcopy(plan)
        self.catalogs = catalogs
        self.index = index
        self.budget = FitBudget(self.root, plan)
        super().__init__(catalogs[index], self.root / f"transactions_{index}")
        self.evaluator = self._evaluate_native_retained
        self.active = None

    def _allowed(self):
        if (os.name != "nt" or any(os.environ.get(k) for k in
                ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "PBS_JOBID"))):
            raise PermissionError("Windows LOCAL diagnostic only; scheduler environment refused")
        if (read_json(self.root / "Smoke_Plan.json") != self.plan_record or
                digest(self.root / "Smoke_Plan.json") != read_json(self.root / "Declaration.json")["plan_sha256"]):
            raise ValueError("Diagnostic declaration changed")
        check_manifest(self.catalog.manifest, self.catalog.specification)

    def _pair(self, experiment_id=None, key=None):
        for p in self.plan_record["pairs"]:
            if p["catalog_index"] == self.index and (
                    p["experiment_id"] == experiment_id if experiment_id is not None else p["reference_key"] == key):
                return p
        raise PermissionError("Undeclared diagnostic item")

    def run_reference(self, key, *, fault=None):
        if fault is not None:
            raise PermissionError("Live diagnostic fault injection is not allowed")
        pair = self._pair(key=key)
        self.active = (pair, "reference", self.reference_item(key))
        try:
            return super().run_reference(key)
        finally:
            self.active = None

    def run_candidate(self, experiment_id, run_id, *, allow_unavailable_reference=False, fault=None):
        pair = self._pair(experiment_id=experiment_id)
        if type(run_id) is not int or run_id != 1 or fault is not None or allow_unavailable_reference:
            raise PermissionError("Only the declared candidate after terminal reference is allowed")
        terminal = {"finite_complete", "finite_incomplete", "nongeological_failure"}
        if any(self.reference_state(p["reference_key"])[0] not in terminal
               for p in self.plan_record["pairs"] if p["catalog_index"] == self.index):
            raise ValueError("Declared reference-first barrier unresolved")
        self.active = (pair, "candidate", self.candidate_item(experiment_id, run_id))
        try:
            return super().run_candidate(experiment_id, run_id)
        finally:
            self.active = None

    def resume_synthetic(self):
        raise PermissionError("Synthetic/full-catalog resume is unavailable in the native diagnostic")

    def resume_accepted(self):
        """Re-dispatch only accepted items; never enter an evaluator for missing work."""
        records = []
        for p in self.plan_record["pairs"]:
            if p["catalog_index"] != self.index:
                continue
            for kind in ("reference", "candidate"):
                item = self.reference_item(p["reference_key"]) if kind == "reference" else self.candidate_item(p["experiment_id"], 1)
                if not (self.ledger.item(item) / "accepted.json").is_file():
                    raise ValueError("Accepted-only resume refuses missing work")
            records.append(self.run_reference(p["reference_key"]))
            records.append(self.run_candidate(p["experiment_id"], 1))
        return records

    def _evaluate_native_retained(self, state, settings):
        """Instrument the real evaluator without replacing its interpolation/math."""
        from scipy.interpolate import RBFInterpolator
        from pykrige.ok3d import OrdinaryKriging3D
        from pykrige.uk3d import UniversalKriging3D
        from thesis_AHS import interpolation_v2
        pair, kind, item = self.active
        expected_state = self.catalog.state(pair["experiment_id"], 1)
        if settings != expected_state[kind] or state["metadata"] != expected_state["metadata"]:
            raise ValueError("Diagnostic settings/state differ from declaration")
        stage = self.ledger.item(item) / "attempts" / "0001" / "stage"
        identity = (self.index, pair["experiment_id"], kind)
        method = settings["method"]
        metrics = {"constructor_seconds": 0., "prediction_seconds": 0., "constructor_attempts": 0}
        started = time.perf_counter()
        original_interpolate = interpolation_v2.run_interpolation_v2

        def retain_interpolate(*args, **kwargs):
            reconstruction = original_interpolate(*args, **kwargs)
            axes = [np.asarray(getattr(reconstruction.grid, "grid"+axis)) for axis in "xyz"]
            lower, upper = state["geometry"].interfaces(*np.meshgrid(*axes[:2], indexing="ij"))
            arrays = {"scalar_field": reconstruction.scalar_field, "model_lithology": reconstruction.lithology,
                      "x": axes[0], "y": axes[1], "z": axes[2], "true_lower": lower, "true_upper": upper}
            arrays.update({"observation_"+k: getattr(state["observations"], k) for k in
                           ("site_ids", "interface", "xy", "z_true", "z_error", "z_observed", "complete_mask")})
            buffer = BytesIO(); np.savez_compressed(buffer, **arrays)
            publish(stage / "full_field.npz", buffer.getvalue())
            return reconstruction

        def constructor(cls, backend):
            original = cls.__init__
            def call(obj, *args, **kwargs):
                if backend != method or metrics["constructor_attempts"]:
                    raise PermissionError("Unexpected or repeated backend fit refused")
                slot = self.budget.begin(identity, backend)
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
                stack.enter_context(patch.object(interpolation_v2, "run_interpolation_v2", retain_interpolate))
                result, evidence = worker.evaluate_native(state, settings)
            publish(stage / "native_margin.json", result)
            if evidence is not None:
                buffer = BytesIO(); np.savez_compressed(buffer, **evidence)
                publish(stage / "all_extraction_evidence.npz", buffer.getvalue())
            return result, evidence
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            metrics.update(total_native_evaluation_seconds=time.perf_counter()-started,
                peak_process_working_set_bytes=peak_working_set_bytes(),
                memory_scope="Windows process lifetime peak RSS; not CLAIX allocation or per-fit delta",
                error=error, identity=list(identity), requested_settings=settings,
                effective_settings=native_backend_configuration(settings),
                observations_sha256=state["metadata"]["data_identity"]["observations_sha256"],
                geometry_sha256=pair["geometry_sha256"])
            metrics["assembly_classification_io_seconds"] = max(0., metrics["total_native_evaluation_seconds"]-
                metrics["constructor_seconds"]-metrics["prediction_seconds"])
            publish(stage / "native_execution.json", metrics)


def execute_declared(root):
    """One fixed diagnostic pass. Existing/uncertain attempts are never retried."""
    root = Path(root).resolve()
    plan, catalogs = load(root)
    controllers = [LocalNativeSmokeController(catalogs, i, root, plan) for i in range(3)]
    for p in plan["pairs"]:
        controllers[p["catalog_index"]].run_reference(p["reference_key"])
    for p in plan["pairs"]:
        controllers[p["catalog_index"]].run_candidate(p["experiment_id"], 1)
    return controllers
