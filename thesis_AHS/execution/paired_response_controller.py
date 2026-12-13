"""Scheduler-independent Task9 native paired-response development controller."""

from collections import Counter
from copy import deepcopy
import time
import warnings

import numpy as np

from thesis_AHS.execution import run_response_case as worker
from thesis_AHS.execution.response_transactions import Ledger, digest, publish
from thesis_AHS.response_analysis import analyze_responses, replicate_summary, worker_analysis_row
from thesis_AHS.response_contract import REGISTRY, VERSION, content_hash, error_result, validate_result
from thesis_AHS.response_pairing import cache_path, publish_reference, read_reference, reference_binding, paired_responses
from thesis_AHS.scientific_provenance import production_gate
from thesis_AHS.storage import read_json, utc_now


class Controller:
    def __init__(self, catalog, output_root, *, synthetic_evaluator=None):
        self.catalog = catalog
        self.ledger = Ledger(output_root, catalog.identity, catalog.source)
        self.evaluator = synthetic_evaluator

    def reference_item(self, key):
        if key not in self.catalog.references:
            raise ValueError("Undeclared reference")
        return {"kind": "reference", "reference_key": key,
                "reference_binding_sha256": content_hash(self.catalog.references[key])}

    def candidate_item(self, experiment_id, run_id):
        task = self.catalog.task(experiment_id, run_id)
        return {"kind": "candidate", "experiment_id": experiment_id, "run_id": run_id,
                "task_sha256": content_hash(task)}

    def reference_validator(self, key):
        binding = self.catalog.references[key]
        def validate(stage):
            record = read_json(cache_path(stage / "cache", binding))
            result = read_reference(stage / "cache", binding)
            if result is None:
                raise ValueError("Missing committed reference record")
            if result["field_status"] == "finite_valid_field" and not record.get("evidence"):
                raise ValueError("Finite reference requires retained compact evidence")
            execution = read_json(stage / "execution.json")
            if (execution["reference_key"] != key or execution["source_manifest_sha256"] != self.catalog.source
                    or execution["catalog_sha256"] != self.catalog.identity
                    or execution["runtime_seconds"] < 0 or not np.isfinite(execution["runtime_seconds"])):
                raise ValueError("Reference execution binding differs")
            return record
        return validate

    def candidate_validator(self, experiment_id, run_id):
        task = self.catalog.task(experiment_id, run_id)
        def validate(stage):
            record = read_json(stage / "result.json")
            worker.validate_worker_record(record, task, self.catalog.source)
            evidence = record.get("evidence")
            if evidence:
                path = stage / "result.columns.npz"
                if (evidence["path"] != path.name or digest(path) != evidence["sha256"]
                        or path.stat().st_size != evidence["bytes"]):
                    raise ValueError("Candidate sidecar hash/path/length mismatch")
            elif record["field_status"] == "finite_valid_field":
                raise ValueError("Finite field requires retained compact evidence")
            return record
        return validate

    def _allowed(self):
        if not callable(self.evaluator):
            production_gate()
        self.catalog.verify_source()

    @staticmethod
    def _fault(callback, stage):
        if callback:
            callback(stage)

    def run_reference(self, key, *, fault=None):
        self._allowed()
        item = self.reference_item(key); validator = self.reference_validator(key)
        existing = self.ledger.read(item, validator)
        if existing is not None:
            return existing
        path, claim = self.ledger.claim(item)
        try:
            self._fault(fault, "after_claim")
            experiment_id, run_id = self.catalog.dependents[key][0]
            state = self.catalog.state(experiment_id, run_id)
            binding = reference_binding(state, self.catalog.manifest)
            before = content_hash(binding); start = time.perf_counter()
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result, evidence = self.evaluator(state, state["reference"])
                validate_result(result)
            except np.linalg.LinAlgError as error:
                result, evidence = error_result("solver_error", str(error)), None
                caught = []
            except Exception as error:
                result, evidence = error_result("execution_error", type(error).__name__ + ": " + str(error)), None
                caught = []
            if before != content_hash(reference_binding(state, self.catalog.manifest)):
                raise ValueError("Evaluator mutated reference input")
            publish_reference(path / "stage" / "cache", binding, result, evidence)
            self._fault(fault, "after_sidecar")
            publish(path / "stage" / "execution.json", {"reference_key": key,
                "source_manifest_sha256": self.catalog.source, "catalog_sha256": self.catalog.identity,
                "runtime_seconds": time.perf_counter() - start,
                "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught]})
            self.catalog.verify_source()
            marker = self.ledger.prepare(path, claim, validator)
            self._fault(fault, "before_commit")
            self.ledger.commit(path, marker, validator)
            self._fault(fault, "after_commit")
            self.ledger.finish(path, marker)
            return self.ledger.read(item, validator)
        except Exception as error:
            publish(path / "failure.json", {"failed_at": utc_now(), "attempt_id": claim["attempt_id"],
                "type": type(error).__name__, "message": str(error), "disposition": "uncertain_requires_review"})
            raise

    def reference_state(self, key):
        item = self.reference_item(key)
        try:
            record = self.ledger.read(item, self.reference_validator(key))
        except (ValueError, KeyError, TypeError, OSError):
            return "corrupt", None
        if record is None:
            return self.ledger.phase(item), None
        result = record["result"]
        return self.outcome(result), result

    @staticmethod
    def outcome(result):
        if result["field_status"] != "finite_valid_field":
            return "nongeological_failure"
        return "finite_complete" if result["responses"]["strict_reconstruction_indicator"] else "finite_incomplete"

    def run_candidate(self, experiment_id, run_id, *, allow_unavailable_reference=False, fault=None):
        self._allowed()
        item = self.candidate_item(experiment_id, run_id)
        validator = self.candidate_validator(experiment_id, run_id)
        existing = self.ledger.read(item, validator)
        if existing is not None:
            return existing
        task = self.catalog.task(experiment_id, run_id)
        key = task["reference_key"]
        status, reference = self.reference_state(key)
        if reference is None:
            if not allow_unavailable_reference:
                raise ValueError("Reference barrier unresolved: " + status)
            reference = error_result("corrupt_output" if status == "corrupt" else "missing_data",
                                     "controller_reference_" + status)
        # Explicit unavailable mode is a reviewed development action, never a refit.
        path, claim = self.ledger.claim(item)
        try:
            self._fault(fault, "after_claim")
            state = self.catalog.state(experiment_id, run_id)
            worker.run_development_case(state, task, self.catalog.manifest, self.catalog.specification,
                path / "stage" / "result.json", path / "stage" / "unused_cache", version=VERSION,
                development=True, evaluator=self.evaluator, reference_mode="controller_verified", supplied_reference=reference)
            self._fault(fault, "after_sidecar")
            self.catalog.verify_source()
            marker = self.ledger.prepare(path, claim, validator)
            self._fault(fault, "before_commit")
            self.ledger.commit(path, marker, validator)
            self._fault(fault, "after_commit")
            self.ledger.finish(path, marker)
            return self.ledger.read(item, validator)
        except Exception as error:
            publish(path / "failure.json", {"failed_at": utc_now(), "attempt_id": claim["attempt_id"],
                "type": type(error).__name__, "message": str(error), "disposition": "uncertain_requires_review"})
            raise

    def status(self):
        self.catalog.verify_source()
        references = [{"reference_key": key, "status": self.reference_state(key)[0],
                       "dependent_candidates": len(self.catalog.dependents[key]),
                       "attempts": len(self.ledger.attempts(self.reference_item(key)))} for key in self.catalog.references]
        candidates = []
        for experiment_id, run_id in self.catalog.identities():
            item = self.candidate_item(experiment_id, run_id)
            try:
                record = self.ledger.read(item, self.candidate_validator(experiment_id, run_id))
                status = self.outcome(record["pair"]["candidate"]) if record else self.ledger.phase(item)
            except (ValueError, KeyError, TypeError, OSError):
                status = "corrupt"
            candidates.append({"experiment_id": experiment_id, "run_id": run_id, "status": status,
                "attempts": len(self.ledger.attempts(item)),
                "reference_status": self.reference_state(self.catalog.task(experiment_id, run_id)["reference_key"])[0]})
        terminal = {"finite_complete", "finite_incomplete", "nongeological_failure"}
        return {"schema": "native_response_progress_v1", **self.catalog.counts(),
                "reference_groups": references, "candidates": candidates,
                "reference_status_counts": dict(Counter(r["status"] for r in references)),
                "candidate_status_counts": dict(Counter(r["status"] for r in candidates)),
                "completed_reference_evaluations": sum(r["status"] in terminal for r in references),
                "completed_candidate_evaluations": sum(r["status"] in terminal for r in candidates),
                "reference_attempts": sum(r["attempts"] for r in references),
                "candidate_attempts": sum(r["attempts"] for r in candidates), "production_authorized": False}

    def plan(self):
        progress = self.status()
        ready = {"unstarted", "unstarted_reviewed"}
        refs = [r["reference_key"] for r in progress["reference_groups"] if r["status"] in ready]
        terminal = {"finite_complete", "finite_incomplete", "nongeological_failure"}
        barrier = all(r["status"] in terminal for r in progress["reference_groups"])
        candidates = [{"experiment_id": r["experiment_id"], "run_id": r["run_id"]}
                      for r in progress["candidates"] if r["status"] in ready] if barrier else []
        return {"schema": "native_response_dispatch_plan_v1", "catalog_sha256": self.catalog.identity,
                "source_manifest_sha256": self.catalog.source, "reference_barrier_complete": barrier,
                "references": refs, "candidates": candidates, "production_authorized": False}

    def resume_synthetic(self):
        self._allowed()
        for key in self.plan()["references"]:
            self.run_reference(key)
        for task in self.plan()["candidates"]:
            self.run_candidate(**task)
        return self.status()

    def merge(self, responses=None, *, result_inputs=None):
        """All declared rows in deterministic order; corrupt references only block pairs."""
        self.catalog.verify_source()
        responses = list(REGISTRY) if responses is None else list(responses)
        if result_inputs is not None:
            identities = []
            for record in result_inputs:
                task = record["task"]; identity = (task["experiment_id"], task["run_id"])
                if identity in identities:
                    raise ValueError("Duplicate result input")
                validator_task = self.catalog.task(*identity)
                worker.validate_worker_record(record, validator_task, self.catalog.source)
                committed = self.ledger.read(self.candidate_item(*identity), self.candidate_validator(*identity))
                if record != committed:
                    raise ValueError("Uncommitted/foreign result input")
                identities.append(identity)
            # Ordering is canonical; a supplied partial/absent list never drops declared rows.
        analyses = []; merged = []
        for experiment in self.catalog.experiments:
            binding = experiment["binding"]; rows = []
            for row, normalized in zip(experiment["entry"]["rows"], experiment["design"]):
                task = row["task"]; experiment_id = task["experiment_id"]; run_id = task["run_id"]
                error = None; record = None
                try:
                    record = self.ledger.read(self.candidate_item(experiment_id, run_id),
                                              self.candidate_validator(experiment_id, run_id))
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    error = "corrupt_candidate: " + str(exc)
                reference_status, reference = self.reference_state(task["reference_key"])
                if record:
                    analysis_row = worker_analysis_row(record, task, binding, normalized)
                    if reference is None:
                        # Keep accepted original margins for audit, but do not analyze
                        # pairs whose shared reference bundle is now missing/corrupt.
                        pair = paired_responses(record["pair"]["candidate"],
                            error_result("corrupt_output" if reference_status == "corrupt" else "missing_data"),
                            candidate_binding=task["reference_binding"], reference_binding_record=task["reference_binding"])
                        analysis_row["responses"].update(pair["responses"])
                        analysis_row["response_reasons"].update(pair["response_reasons"])
                    elif record["pair"]["reference"] != reference:
                        # A candidate explicitly evaluated before reference resolution
                        # remains unpaired; later data cannot silently rewrite it.
                        pass
                else:
                    state = "corrupt" if error else self.ledger.phase(self.candidate_item(experiment_id, run_id))
                    reason = "candidate_infrastructure_" + state
                    analysis_row = {"run_id": run_id, "experiment_binding_sha256": content_hash(binding),
                        "design_values": list(normalized), "field_status": "missing_data",
                        "responses": dict.fromkeys(REGISTRY), "response_reasons": dict.fromkeys(REGISTRY, reason)}
                rows.append(analysis_row)
                merged.append({"experiment_id": experiment_id, "run_id": run_id, "catalog_row": deepcopy(row),
                    "record": record, "analysis_row": analysis_row, "infrastructure_error": error,
                    "reference_status": reference_status})
            analyses.append(analyze_responses(experiment["problem"], experiment["design"], rows, binding,
                                             responses, settings=experiment["entry"]["analysis_settings"]))
        return {"schema": "native_response_merged_v1", "catalog_sha256": self.catalog.identity,
                "source_manifest_sha256": self.catalog.source, "rows": merged, "analyses": analyses,
                "replicate_summaries": replicate_summary(analyses), "progress": self.status(),
                "production_authorized": False}
