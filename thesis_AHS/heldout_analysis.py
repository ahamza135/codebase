"""Predeclared paired contrasts for the held-out cases. No fits, no rankings."""
import math
import statistics

import numpy as np

COVERAGE = "within_tolerance_mean_percent"
LITHOLOGY = "finite_field_lithology_match_percent"
RESPONSES = (COVERAGE, LITHOLOGY)
BOOTSTRAP = {"method": "percentile bootstrap over cases", "resamples": 10000, "seed": 123, "confidence": .95}
TPS, UK_EXP, UK_GAUSS, OK_GAUSS = "rbf_tps_degree1", "uk_exponential", "uk_gaussian", "ok_gaussian"
# (role, first (condition, kind), second (condition, kind)); differences are first minus second.
CONTRASTS = (
    ("main", (TPS, "tuned"), (TPS, "reference")),
    ("main", (UK_EXP, "tuned"), (UK_EXP, "reference")),
    ("main", (TPS, "tuned"), (TPS, "wbgeo_default")),
    ("main", (UK_EXP, "tuned"), (UK_GAUSS, "wbgeo_default")),
    ("main", (TPS, "reference"), (UK_EXP, "reference")),
    ("main", (TPS, "tuned"), (UK_EXP, "tuned")),
    ("descriptive", (OK_GAUSS, "wbgeo_default"), (OK_GAUSS, "reference")),
)


def exact(percent):
    """Remove float noise. Real responses and 24- or 48-case means differ by more than 1e-6 or not at all."""
    return round(percent, 9) + 0.


def paired_summary(differences):
    """differences: case -> value or None. Any undefined value makes it incomplete."""
    undefined = [c for c, d in differences.items() if d is None]
    record = {"status": "incomplete" if undefined or not differences else "complete", "cases": len(differences),
              "undefined_cases": len(undefined), "undefined_case_ids": undefined}
    if record["status"] == "incomplete":
        return {**record, **dict.fromkeys(("mean_difference", "interval_low", "interval_high", "median_difference",
                                           "cases_won", "cases_tied", "cases_lost", "worst_case_id", "worst_difference"))}
    d = np.array(list(differences.values()), dtype=float)
    index = np.random.default_rng(BOOTSTRAP["seed"]).integers(0, len(d), (BOOTSTRAP["resamples"], len(d)))
    low, high = np.percentile(d[index].mean(axis=1), [2.5, 97.5])
    worst = min(differences, key=differences.get)
    return {**record, "mean_difference": exact(math.fsum(d) / len(d)), "interval_low": float(low), "interval_high": float(high),
            "median_difference": float(np.median(d)), "cases_won": int((d > 0).sum()), "cases_tied": int((d == 0).sum()),
            "cases_lost": int((d < 0).sum()), "worst_case_id": worst, "worst_difference": differences[worst]}


def contrasts(rows, tuned_settings, cases):
    """rows: merged held-out rows. tuned_settings: condition -> decision bound in the plan."""
    table = {(r["condition_id"], r["kind"], r["case_id"]): r for r in rows}
    if len(table) != len(rows):
        raise ValueError("Duplicate held-out row")
    results = []
    for role, first, second in CONTRASTS:
        replaced = []; sides = []
        for condition, kind in (first, second):
            if kind == "tuned" and tuned_settings[condition]["decision"] == "keep_reference":
                replaced.append(condition); kind = "reference"
            sides.append((condition, kind))
        record = {"role": role, "first": " ".join(first), "second": " ".join(second),
                  "used_first": " ".join(sides[0]), "used_second": " ".join(sides[1]), "same_fits": sides[0] == sides[1],
                  "note": "; ".join(f"{c}: no improvement found in tuning, reference used instead" for c in replaced) or None,
                  "responses": {}}
        for name in RESPONSES:
            differences = {}
            for case in cases:
                a, b = (table[(*side, case)][name] for side in sides)
                differences[case] = None if a is None or b is None else exact(a - b)
            record["responses"][name] = paired_summary(differences)
        coverage, lithology = (record["responses"][n] for n in RESPONSES)
        complete = coverage["status"] == lithology["status"] == "complete"
        record["status"] = "complete" if complete else "incomplete"
        record["improvement"] = (coverage["interval_low"] > 0 and lithology["mean_difference"] >= 0) if complete else None
        results.append(record)
    return results


def describe_references(rows, conditions):
    """All conditions at reference settings, in declared order; not a ranking."""
    result = []
    for condition in conditions:
        selected = [r for r in rows if r["condition_id"] == condition and r["kind"] == "reference"]
        for name in RESPONSES:
            values = [r[name] for r in selected if r[name] is not None]; full = bool(values) and len(values) == len(selected)
            result.append({"condition_id": condition, "response": name, "cases": len(selected), "defined": len(values),
                           "status": "complete" if full else "incomplete",
                           "mean": math.fsum(values) / len(values) if full else None,
                           "median": statistics.median(values) if full else None,
                           "minimum": min(values) if full else None, "maximum": max(values) if full else None})
    return result
