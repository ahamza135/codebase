"""Paired scientific evaluations with independent, source-bound reference files."""

from copy import deepcopy
import math
from pathlib import Path
import time
import traceback
import uuid

from thesis_AHS import morris_campaign as v1
from thesis_AHS.campaign_execution import exclusive_lock
from thesis_AHS.interface_extraction import evaluate_versioned
from thesis_AHS.realizations_v2 import observation_identity
from thesis_AHS.storage import METRIC_NAMES, atomic_write, json_bytes, read_json, utc_now


def relative_responses(candidate,reference,epsilon=1e-12):
    if not math.isfinite(epsilon) or epsilon<=0:raise ValueError("Positive documented error floor required.")
    values={};policy={}
    for label in ("rmse","mae"):
        c,r=candidate["mean_"+label],reference["mean_"+label]
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in (c,r)):
            raise ValueError("Finite nonnegative paired errors required.")
        near_reference=r<=epsilon;regularized=near_reference or c<=epsilon
        ratio=None if near_reference else c/r
        if ratio is not None and not math.isfinite(ratio):raise ValueError("Relative error overflow; no clipping.")
        values["relative_"+label]=ratio
        values["log_relative_"+label]=(math.log(c+epsilon)-math.log(r+epsilon) if regularized else math.log(c)-math.log(r))
        policy[label]={"reference_near_zero":near_reference,"raw_ratio_defined":not near_reference,
                       "log_regularized":regularized,"epsilon_model_z_units":epsilon}
    return {**values,"relative_response_diagnostics":policy}


def _check_metrics(metrics):
    if set(metrics)!=set(METRIC_NAMES) or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in metrics.values()):
        raise ValueError("Complete finite reconstruction metrics required.")
    if any(v>100 for k,v in metrics.items() if k.endswith("percent")):raise ValueError("Invalid percentage metric.")


def evaluate_interpolation(state,settings):
    from thesis_AHS.interpolation_v2 import observation_frame,run_interpolation_v2
    reconstruction=run_interpolation_v2(settings,observation_frame(state["observations"]),
        grid_extent=state["config"]["grid"]["extent"],grid_resolution=tuple(state["config"]["grid"]["resolution"]))
    metrics,_,diagnostics=evaluate_versioned(reconstruction,state["geometry"].interfaces,
        state["config"]["evaluation"]["interface_tolerance"],
        mode=state["config"]["evaluation"]["extraction_mode"],no_crossing=state["config"]["evaluation"]["no_crossing_policy"])
    return {"metrics":metrics,"extraction":diagnostics}


def evaluate_pair(state,cache_root,source_identity,*,evaluator=None,retry_reference=False):
    """Both fits use the identical in-memory observations and geometry object.
    Cache contention fails explicitly rather than launching a duplicate reference.
    Future scheduling can precompute the reference catalog before candidates.
    A dead cache owner is never evicted by a clock/mtime heuristic.
    """
    evaluator=evaluator or evaluate_interpolation
    key=state["metadata"]["reference_key"]
    if v1.content_hash(state["reference_identity"])!=key:raise ValueError("Reference identity/key differs.")
    data_hash=observation_identity(state["observations"])
    if state["metadata"]["data_identity"]["observations_sha256"]!=data_hash:raise ValueError("Data changed before pairing.")
    namespace=v1.content_hash(source_identity);root=Path(cache_root)/namespace
    path=root/(key+".json")
    def checked(record):
        if (record["reference_key"]!=key or record["source_identity"]!=source_identity
                or record["data_sha256"]!=data_hash or record["reference_identity"]!=state["reference_identity"]):
            raise ValueError("Foreign reference cache record; no reuse.")
        if record["status"]=="success":_check_metrics(record["metrics"])
        return record
    cached=checked(read_json(path)) if path.exists() else None
    if cached and cached["status"]!="success" and not retry_reference:raise ValueError("Reference previously failed; explicit retry required.")
    reused=bool(cached and cached["status"]=="success")
    if not reused:
        token=uuid.uuid4().hex
        with exclusive_lock(path.with_suffix(".lock"),{"attempt_id":token,"reference_key":key,"source_identity":namespace,"created_at":utc_now()}):
            # Another task may have published just before this lock acquisition.
            existing=checked(read_json(path)) if path.exists() else None
            if existing and existing["status"]=="success":cached=existing;reused=True
            else:
                record={"reference_key":key,"reference_identity":state["reference_identity"],"source_identity":source_identity,
                        "data_sha256":data_hash,"attempt_id":token,"started_at":utc_now()}
                start=time.perf_counter()
                try:
                    output=evaluator(state,state["reference"])
                    if observation_identity(state["observations"])!=data_hash:raise ValueError("Reference evaluator mutated observational data.")
                    _check_metrics(output["metrics"])
                    record.update(status="success",**output,error=None)
                except Exception as error:
                    record.update(status="failed",metrics=None,error={"type":type(error).__name__,"message":str(error),
                        "diagnostics":getattr(error,"diagnostics",None),"traceback":traceback.format_exc()})
                record.update(runtime_seconds=time.perf_counter()-start,finished_at=utc_now())
                atomic_write(root/"attempts"/key/(token+".json"),json_bytes(record))
                atomic_write(path,json_bytes(record),replace=existing is not None)
                if record["status"]!="success":raise ValueError("Reference evaluation failed; retained in cache attempt history: "+record["error"]["message"])
                cached=record
    start=time.perf_counter();candidate=evaluator(state,state["candidate"]);candidate_seconds=time.perf_counter()-start
    if observation_identity(state["observations"])!=data_hash:raise ValueError("Candidate evaluator mutated observational data.")
    _check_metrics(candidate["metrics"])
    responses=relative_responses(candidate["metrics"],cached["metrics"],state["config"]["evaluation"]["reference_error_floor"])
    return {"candidate":candidate,"reference":{k:cached[k] for k in ("metrics","extraction","runtime_seconds")},
            "responses":{**{k:candidate["metrics"][k] for k in state["config"]["evaluation"]["absolute_responses"]},
                         **{k:v for k,v in responses.items() if k!="relative_response_diagnostics"}},
            "relative_response_diagnostics":responses["relative_response_diagnostics"],"reference_key":key,
            "reference_reused":reused,"candidate_runtime_seconds":candidate_seconds,
            "reference_runtime_seconds_this_attempt":0. if reused else cached["runtime_seconds"],
            "candidate_data_sha256":data_hash,"reference_data_sha256":cached["data_sha256"],
            "data_byte_identical":True,"resolved":deepcopy(state["metadata"])}
