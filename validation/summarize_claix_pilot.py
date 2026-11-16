"""Read-only collection of pilot JSONs and final Slurm accounting snapshots.

No interpolation, scheduling, retry, or source/environment override happens here.
Only a new summary directory is written. Exit 0=PASS, 1=FAIL, 2=PENDING.
"""

import argparse
import csv
import io
import math
from pathlib import Path
import re

from thesis_AHS.storage import METRIC_NAMES, atomic_write, csv_bytes, json_bytes, read_json
from validation import claix_schema_v2_pilot as pilot


ATOL = RTOL = 1e-8
ACCOUNT_FIELDS = {"JobID", "State", "Elapsed", "ElapsedRaw", "MaxRSS", "ExitCode", "AllocCPUS"}


def memory_mib(text):
    """sacct binary memory suffixes; absent/zero RSS is unknown, never measured zero."""
    if not text or text in {"0", "Unknown", "N/A"}: return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGTPE]?)(?:[cn])?", text.strip(), re.IGNORECASE)
    if not match: raise ValueError(f"Unrecognized Slurm memory: {text}")
    value = float(match[1]) * {"":1/2**20, "K":1/1024, "M":1, "G":1024, "T":1024**2, "P":1024**3, "E":1024**4}[match[2].upper()]
    return value if value > 0 else None


def accounting_rows(paths):
    rows = {}
    for path in paths:
        reader = csv.DictReader(io.StringIO(Path(path).read_text()), delimiter="|")
        if not ACCOUNT_FIELDS <= set(reader.fieldnames or []):
            raise ValueError("Accounting needs JobID, State, Elapsed, ElapsedRaw, MaxRSS, ExitCode, AllocCPUS; include step rows.")
        for raw in reader:
            row = {k:v.strip() for k,v in raw.items() if k is not None}
            job = row["JobID"]
            if not job: continue
            if job in rows and rows[job] != row:
                raise ValueError(f"Conflicting accounting snapshots for {job}; supply final snapshots only.")
            rows[job] = row
    return list(rows.values())


def job_for(record, rows):
    slurm = record.get("slurm", {})
    array, task = slurm.get("SLURM_ARRAY_JOB_ID"), slurm.get("SLURM_ARRAY_TASK_ID")
    job_id = f"{array}_{task}" if array and task else slurm.get("SLURM_JOB_ID")
    allocation = next((r for r in rows if r["JobID"] == job_id), None)
    steps = [r for r in rows if r["JobID"].startswith(f"{job_id}.")]
    rss = [memory_mib(r["MaxRSS"]) for r in ([allocation] if allocation else [])+steps]
    rss = [v for v in rss if v is not None]
    requested = slurm.get("SLURM_MEM_PER_CPU")
    requested = float(requested) if requested and requested.isdigit() else None  # environment units are MiB
    return {"JobID":job_id, "State":allocation["State"] if allocation else None,
            "Elapsed":allocation["Elapsed"] if allocation else None,
            "elapsed_seconds":int(allocation["ElapsedRaw"]) if allocation and allocation["ElapsedRaw"].isdigit() else None,
            "MaxRSS_MiB":max(rss) if rss else None, "ExitCode":allocation["ExitCode"] if allocation else None,
            "AllocCPUS":int(allocation["AllocCPUS"]) if allocation and allocation["AllocCPUS"].isdigit() else None,
            "requested_memory_mib":requested}


def compare_metrics(left, right):
    return [{"metric":key, "left":left[key], "right":right[key], "difference":right[key]-left[key],
             "passed":math.isclose(left[key],right[key],abs_tol=ATOL,rel_tol=RTOL)} for key in METRIC_NAMES]


def read_records(directory):
    plan, configs, checks, manifest = pilot.load(directory)
    records = {}
    for path in sorted((Path(directory)/"runs").glob("*.json")):
        record = read_json(path); run_id = record.get("run_id")
        if type(run_id) is not int or run_id not in manifest["run_ids"] or path.name != f"run_{run_id:04d}.json" or run_id in records:
            raise ValueError(f"Duplicate, foreign or mismatched run file: {path.name}")
        pilot.validate_record(record,configs[run_id-1],checks[str(run_id)],manifest,run_id)
        records[run_id] = record
    return plan, configs, checks, manifest, records


def resource_advice(job):
    """Planning advice only; measured RSS is not a guarantee for larger designs."""
    if job["State"] and job["State"].startswith("OUT_OF_MEMORY"):
        return "OOM is censored at the requested limit. Consider a separate one-CPU c23ms / 2400M technical retry; not guaranteed sufficient."
    rss = job["MaxRSS_MiB"]
    if rss is None: return "Memory requirement unknown: obtain step MaxRSS before planning production."
    target = math.ceil(1.25*rss/100)*100
    for limit, name in ((900,"devel"),(2400,"c23ms"),(5200,"c23mm"),(10500,"c23ml")):
        if target <= limit:
            advice = f"Measured RSS {rss:.1f} MiB; provisional 25% headroom request {target}M, one CPU, {name}."
            if job["elapsed_seconds"] is not None and job["elapsed_seconds"] > 480:
                advice += " Near/exceeds pilot 10-minute limit with headroom; use a longer permitted production walltime."
            return advice
    return "Observed RSS plus headroom exceeds the documented one-CPU tiers here; obtain cluster resource advice."


def summarize(directory, accounting=(), *, local_experiment=None):
    plan, configs, checks, manifest, records = read_records(directory)
    jobs = accounting_rows(accounting)
    failures, pending = [], []
    missing = [i for i in manifest["run_ids"] if i not in records]
    failed = [i for i,r in records.items() if r["status"] == "failed"]
    if missing: pending.append(f"Missing independent result JSONs: {missing}")
    if failed: failures.append(f"Recorded model failures: {failed}")
    locks = sorted(p.name for p in (Path(directory)/"runs").glob("*.lock"))
    if locks: pending.append(f"Active/stale locks require operator inspection: {locks}")
    table, repeats, comparisons = [], [], []
    for case, config in zip(plan["cases"], configs):
        i = case["run_id"]; record = records.get(i)
        job = job_for(record,jobs) if record else {k:None for k in ("JobID","State","Elapsed","elapsed_seconds","MaxRSS_MiB","ExitCode","AllocCPUS","requested_memory_mib")}
        # A killed process may never publish a JSON. Its final accounting still matters.
        killed = [r for r in jobs if re.fullmatch(rf"\d+_{i}",r["JobID"]) and r["State"] not in {"COMPLETED","PENDING","RUNNING"}]
        if not record and killed: failures.append(f"Run {i}: allocation ended without a result: {[(r['JobID'],r['State'],r['ExitCode']) for r in killed]}")
        if record:
            if job["State"] is None: pending.append(f"Run {i}: no final allocation accounting.")
            elif job["State"] != "COMPLETED" or job["ExitCode"] != "0:0": failures.append(f"Run {i}: Slurm {job['State']} / {job['ExitCode']}.")
            if job["State"] == "COMPLETED":
                if job["AllocCPUS"] != 1: failures.append(f"Run {i}: requires exactly one allocated CPU.")
                if job["MaxRSS_MiB"] is None or job["elapsed_seconds"] is None or job["requested_memory_mib"] is None:
                    pending.append(f"Run {i}: incomplete elapsed/step-memory/request accounting.")
                elif job["MaxRSS_MiB"] > job["requested_memory_mib"]:
                    failures.append(f"Run {i}: RSS exceeds recorded memory request.")
            if str(record["slurm"].get("SLURM_ARRAY_TASK_ID")) != str(i): failures.append(f"Run {i}: Slurm task-ID mapping differs.")
            if record["slurm"].get("SLURM_CPUS_PER_TASK") != "1": failures.append(f"Run {i}: requested CPUs per task differs from one.")
        row = pilot.case_rows(plan,[*configs],{int(k):v for k,v in checks.items()})[i-1]
        row.update(status=record["status"] if record else "missing",error=record["error"]["message"] if record and record["error"] else None,
                   runtime_seconds=record["runtime_seconds"] if record else None, **job,
                   resource_advice=resource_advice(job))
        row.update({key:record["metrics"][key] if record and record["status"] == "success" else None for key in METRIC_NAMES})
        table.append(row)
        if "repeat_of" in case:
            original = records.get(case["repeat_of"])
            if record and original and record["status"] == original["status"] == "success":
                inputs = pilot.input_differences(checks[str(i)],checks[str(case["repeat_of"])])
                for diff in compare_metrics(original["metrics"],record["metrics"]):
                    repeats.append({"reference_id":case["repeat_of"],"repeat_id":i,"inputs_passed":inputs["passed"],**diff})
                if not inputs["passed"] or not all(r["passed"] for r in repeats if r["repeat_id"] == i):
                    failures.append(f"Deterministic repeat {i} versus {case['repeat_of']} differs.")
            else: pending.append(f"Deterministic repeat {i} versus {case['repeat_of']} not assessed.")
    environments = {"claix":manifest["provenance"]}
    if local_experiment:
        lp, lc, lchecks, lm, lr = read_records(local_experiment)
        if lp != plan or lc != configs: raise ValueError("Local and cluster frozen scientific plans differ.")
        for key in ("commit","git_content_sha256","runner_content_sha256"):
            if lm["provenance"][key] != manifest["provenance"][key]: raise ValueError(f"Canonical source/workflow differs: {key}")
        environments["local"] = lm["provenance"]
        for i in manifest["run_ids"]:
            if i not in lr or i not in records or lr[i]["status"] != "success" or records[i]["status"] != "success":
                pending.append(f"Cross-platform run {i} not assessed."); continue
            inputs = pilot.input_differences(lchecks[str(i)],checks[str(i)])
            diffs = compare_metrics(lr[i]["metrics"],records[i]["metrics"])
            comparisons.extend({"run_id":i,"inputs_passed":inputs["passed"],**d} for d in diffs)
            if not inputs["passed"] or not all(d["passed"] for d in diffs): failures.append(f"Cross-platform run {i} differs.")
    status = "FAIL" if failures else "PENDING" if pending else "PASS"
    report = {"status":status,"technical_ready_for_expanded_morris_design":status=="PASS", "production_authorized":False,
        "expected_runs":len(configs),"successful_runs":sum(r["status"]=="success" for r in records.values()),
        "failed_runs":failed,"missing_runs":missing,"failures":failures,"pending":pending,
        "atol":ATOL,"rtol":RTOL,"cross_platform":"assessed" if local_experiment else "not requested; prior legacy numerical validation is separate",
        "summed_model_runtime_seconds":sum(r["runtime_seconds"] for r in records.values()),
        "runtime_scope":"Latest attempts only; previous attempts remain in each JSON and all supplied accounting rows are retained.",
        "native_environments":environments,"interpretation":"Technical readiness only. Factor bounds, identifiability and production design still require scientific approval."}
    return report, table, jobs, repeats, comparisons


def write_summary(directory, output, accounting=(), *, local_experiment=None):
    report, table, jobs, repeats, comparisons = summarize(directory,accounting,local_experiment=local_experiment)
    output = Path(output); output.mkdir(parents=True,exist_ok=False)
    for name, rows in (("pilot_results.csv",table),("slurm_jobs.csv",jobs),("repeat_checks.csv",repeats),("platform_comparison.csv",comparisons)):
        if rows: atomic_write(output/name,csv_bytes(rows))
    atomic_write(output/"readiness.json",json_bytes(report))
    text = f"Schema-v2 technical pilot: {report['status']}\nSuccessful {report['successful_runs']}/{report['expected_runs']}\n"
    text += "\n".join([*report["failures"],*report["pending"]])
    text += "\nNumerical tolerance: atol=1e-8, rtol=1e-8. Runtime is not compared for equality.\n"
    text += "No quality cutoff: this tests capabilities, not geological admissibility of production ranges.\nProduction is NOT authorized by this report.\n"
    atomic_write(output/"summary.txt",text.encode())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",required=True,type=Path)
    parser.add_argument("--accounting",action="append",default=[],type=Path)
    parser.add_argument("--local-experiment",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args(argv)
    try:
        report = write_summary(args.experiment,args.output,args.accounting,local_experiment=args.local_experiment)
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.exit(1,f"Pilot summary refused: {error}\n")
    print(f"{report['status']}: {report['successful_runs']}/{report['expected_runs']} successful; {args.output}")
    return {"PASS":0,"FAIL":1,"PENDING":2}[report["status"]]


if __name__ == "__main__": raise SystemExit(main())
