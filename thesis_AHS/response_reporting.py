"""Morris response selection and descriptive reporting; evaluator is unchanged."""

from collections import Counter
from numbers import Real
import math
from statistics import mean, pstdev

PRIMARY_ABSOLUTE = ("within_tolerance_mean_percent", "finite_field_lithology_match_percent")
PRIMARY_PAIRED = ("difference_within_tolerance_mean_percent", "difference_finite_field_lithology_match_percent")
PRIMARY_RESPONSES = PRIMARY_ABSOLUTE + PRIMARY_PAIRED
DIAGNOSTICS = ("crossing_completeness_mean_fraction", "strict_reconstruction_indicator")
STRICT_DESCRIPTIVE = ("mean_rmse", "mean_mae")


def reporting_policy():
    return {"version": "morris_response_priority_20261216", "primary_absolute": list(PRIMARY_ABSOLUTE),
        "primary_paired": list(PRIMARY_PAIRED), "paired_units": "percentage_points",
        "diagnostics": list(DIAGNOSTICS), "strict_descriptive": list(STRICT_DESCRIPTIVE),
        "coverage": "100 * successful genuine crossings with inclusive absolute error <=10 / all required columns; arithmetic mean of horizons",
        "lithology": "all-voxel lithology match on a finite valid field",
        "eligibility": "every declared row must supply this response; no surviving-row or trajectory ranking",
        "reference_failure": "retain absolute candidate responses; paired responses null with exact reasons",
        "zero": "finite geological field may have zero coverage; nongeological failures remain null",
        "strict_metrics": "complete-case descriptive values with denominators and reasons; no subset ranking",
        "interpretation": "zero paired difference does not establish good absolute reconstruction"}


def summarize_response_rows(rows):
    """Keep every declared row and report response-specific availability.

    This is a diagnostic report, not a Morris ranking. Descriptive statistics
    explicitly use only defined values and retain their denominators/reasons.
    """
    rows = list(rows)
    statuses = Counter(r.get("field_status") or "missing_data" for r in rows)
    finite = [r for r in rows if r.get("field_status") == "finite_valid_field"]
    complete = sum(r.get("responses", {}).get("strict_reconstruction_indicator") == 1 for r in finite)
    report = {"schema": "morris_primary_response_summary_v1", "policy": reporting_policy(),
        "declared_rows": len(rows), "rows_removed": 0, "ranking_performed": False,
        "outcomes": {"finite_complete": complete, "finite_incomplete": len(finite)-complete,
            "nongeological_or_missing": len(rows)-len(finite), "field_status_counts": dict(statuses)},
        "responses": {}}
    for name in PRIMARY_RESPONSES + DIAGNOSTICS + STRICT_DESCRIPTIVE:
        values = []; reasons = Counter()
        for row in rows:
            value = row.get("responses", {}).get(name)
            reason = row.get("response_reasons", {}).get(name)
            if row.get("field_status") != "finite_valid_field":
                reason = reason or row.get("field_status") or "missing_data"
            if reason is None and (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)):
                reason = "missing_or_invalid_response"
            if reason is None:
                values.append(float(value))
            else:
                reasons[reason] += 1
        report["responses"][name] = {"role": ("primary_absolute" if name in PRIMARY_ABSOLUTE else
            "primary_paired" if name in PRIMARY_PAIRED else "strict_descriptive" if name in STRICT_DESCRIPTIVE else "diagnostic"),
            "defined_rows": len(values), "required_rows": len(rows),
            "all_declared_rows_defined": bool(rows) and len(values)==len(rows),
            "missing_reason_counts": dict(reasons), "statistics_population": "defined rows only; diagnostic description",
            "minimum": min(values) if values else None, "maximum": max(values) if values else None,
            "mean": mean(values) if values else None, "standard_deviation": pstdev(values) if values else None}
    return report


def analyze_primary_responses(problem, normalized_design, rows, binding, *, settings):
    """Use existing full-design eligibility and SALib maths for four primaries."""
    from thesis_AHS.response_analysis import analyze_responses
    return analyze_responses(problem, normalized_design, rows, binding, list(PRIMARY_RESPONSES), settings=settings)
