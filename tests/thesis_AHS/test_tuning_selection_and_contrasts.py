"""Selection rules and paired contrasts on small hand-made tables (no results)."""
import numpy as np
import pytest

from thesis_AHS import heldout_analysis as analysis
from thesis_AHS.execution import select_tuned_settings as selection

COVERAGE, LITHOLOGY = selection.COVERAGE, selection.LITHOLOGY
SETTINGS = [{"setting_id": i, "a": float(i), "b": float(-i % 3)} for i in range(1, 6)]
CASES = ("c1", "c2", "c3")


def row(coverage, lithology, complete=1, finite=True):
    return {"field_status": "finite_valid_field" if finite else "solver_error", COVERAGE: coverage if finite else None,
            LITHOLOGY: lithology if finite else None, "strict_reconstruction_indicator": complete if finite else None}


def choose(reference=None, **changes):
    """All settings equal the reference unless changed: s2={'c1': row(...)}."""
    references = {c: row(50., l, k) for c, l, k in zip(CASES, (80., 85., 90.), (1, 1, 0))}
    references.update(reference or {})
    candidates = {s["setting_id"]: {**references, **changes.get("s%d" % s["setting_id"], {})} for s in SETTINGS}
    return selection.select_condition(references, candidates, SETTINGS)


def table(result):
    return {r["setting_id"]: r for r in result["settings_table"]}


def test_highest_allowed_coverage_wins_and_every_setting_is_reported():
    result = choose(s2={"c1": row(60., 80.)}, s3={"c1": row(70., 80.), "c2": row(45., 85.)})
    assert (result["decision"], result["setting_id"], result["settings"]) == ("tuned", 3, {"a": 3., "b": 0.})
    assert result["parameters_at_tested_limit"] == ["b"] and len(result["settings_table"]) == 5
    assert table(result)[3]["cases_worse_coverage"] == 1 and table(result)[3]["largest_loss_coverage"] == 5.


@pytest.mark.parametrize("change,rule", [
    ({"c1": row(99., 0., finite=False)}, "nonfinite_field"),
    ({"c1": row(99., 80.), "c3": row(99., 89.9)}, "lower_mean_lithology"),
    ({"c1": row(99., 79.9), "c3": row(99., 95., 0)}, "lower_minimum_lithology"),
    ({"c1": row(99., 80., 0)}, "more_incomplete_fields")])
def test_each_rule_alone_excludes_a_setting(change, rule):
    result = choose(s4=change)
    assert table(result)[4]["excluded_by"] == [rule] and table(result)[4]["allowed"] is False
    assert result["decision"] == "keep_reference" and result["reason"].startswith("no improvement found")


def test_ties_use_lithology_then_lower_id():
    better = {"c1": row(60., 80.)}
    assert choose(s2=better, s4=better)["setting_id"] == 2
    assert choose(s2=better, s4={"c1": row(60., 81.)})["setting_id"] == 4


def test_reference_is_kept_without_strict_improvement():
    result = choose()
    assert result["decision"] == "keep_reference" and result["best_allowed_setting_id"] == 1 and result["settings"] is None


def test_nonfinite_reference_or_incomplete_table_stops():
    with pytest.raises(selection.SelectionReviewRequired, match="c2"):
        choose(reference={"c2": row(0, 0, finite=False)})
    references = {c: row(50., 80.) for c in CASES}
    with pytest.raises(ValueError, match="every case"):
        selection.select_condition(references, {1: references}, SETTINGS)


def test_known_paired_summary():
    result = analysis.paired_summary({"a": 1., "b": 0., "c": -2., "d": 5.})
    assert (result["mean_difference"], result["median_difference"]) == (1., .5)
    assert (result["cases_won"], result["cases_tied"], result["cases_lost"]) == (2, 1, 1)
    assert (result["worst_case_id"], result["worst_difference"]) == ("c", -2.)
    values = np.array([1., 0., -2., 5.]); rng = np.random.default_rng(123)
    means = [values[i].mean() for i in rng.integers(0, 4, (10000, 4))]
    assert [result["interval_low"], result["interval_high"]] == pytest.approx(np.percentile(means, [2.5, 97.5]))


def heldout_rows(shift=0., lithology=0.):
    rows = []
    for i in range(6):
        for condition, kind, extra, lith in (("rbf_tps_degree1", "reference", 0., 0.), ("rbf_tps_degree1", "tuned", shift + i, lithology),
                ("rbf_tps_degree1", "wbgeo_default", -1., 0.), ("uk_exponential", "reference", 0., 0.),
                ("uk_exponential", "tuned", 0., 0.), ("uk_gaussian", "wbgeo_default", 0., 0.),
                ("ok_gaussian", "reference", 0., 0.), ("ok_gaussian", "wbgeo_default", 0., 0.)):
            rows.append({"case_id": f"h{i}", "condition_id": condition, "kind": kind, COVERAGE: 50. + extra, LITHOLOGY: 80. + lith})
    return rows


IDS = [f"h{i}" for i in range(6)]
TUNED = {c: {"decision": "tuned"} for c in ("rbf_tps_degree1", "uk_exponential")}


def test_contrasts_direction_and_improvement_rule():
    first, uk, default, *_ = analysis.contrasts(heldout_rows(1.), TUNED, IDS)
    assert first["responses"][COVERAGE]["mean_difference"] == 3.5 and first["improvement"] is True
    assert default["responses"][COVERAGE]["mean_difference"] == 4.5
    assert uk["improvement"] is False and uk["responses"][COVERAGE]["cases_tied"] == 6
    assert analysis.contrasts(heldout_rows(1., -.1), TUNED, IDS)[0]["improvement"] is False
    assert analysis.contrasts(heldout_rows(-2.5), TUNED, IDS)[0]["improvement"] is False
    assert [c["role"] for c in analysis.contrasts(heldout_rows(), TUNED, IDS)] == ["main"] * 6 + ["descriptive"]


def test_undefined_values_make_a_contrast_incomplete():
    rows = heldout_rows(1.); next(r for r in rows if r["kind"] == "tuned")[COVERAGE] = None
    first = analysis.contrasts(rows, TUNED, IDS)[0]
    assert first["status"] == "incomplete" and first["improvement"] is None
    assert first["responses"][COVERAGE]["undefined_case_ids"] == ["h0"] and first["responses"][COVERAGE]["mean_difference"] is None
    assert first["responses"][LITHOLOGY]["status"] == "complete"
    with pytest.raises(KeyError):
        analysis.contrasts(rows[1:], TUNED, IDS)


def test_kept_reference_replaces_the_tuned_setting_and_is_named():
    rows = [r for r in heldout_rows(1.) if (r["condition_id"], r["kind"]) != ("uk_exponential", "tuned")]
    results = analysis.contrasts(rows, {**TUNED, "uk_exponential": {"decision": "keep_reference"}}, IDS)
    assert results[1]["used_first"] == "uk_exponential reference" and results[1]["same_fits"] is True
    assert "no improvement found" in results[1]["note"] and results[1]["improvement"] is False
    assert results[5]["used_second"] == "uk_exponential reference" and results[0]["note"] is None


def test_reference_table_is_descriptive_in_declared_order():
    rows = heldout_rows(); described = analysis.describe_references(rows, ["uk_exponential", "rbf_tps_degree1"])
    assert [d["condition_id"] for d in described[::2]] == ["uk_exponential", "rbf_tps_degree1"]
    assert described[0]["mean"] == 50. and not any("rank" in key for d in described for key in d)


def test_equal_totals_are_ties_even_when_rounded_means_differ():
    """Moving correct cells between cases must not count as a gain or a loss."""
    percent = lambda cells: float(100 * (cells / 125000)); rng = np.random.default_rng(0); seen = set()
    for _ in range(2000):
        cells = rng.integers(100000, 120000, 24); moved = cells.copy(); moved[0] += 7; moved[1] -= 7
        low = min(cells.min(), moved.min()); cells[2] = moved[2] = low
        cases = [f"c{i}" for i in range(24)]
        references = {c: row(50., percent(k)) for c, k in zip(cases, cells)}
        candidate = {c: row(50., percent(k)) for c, k in zip(cases, moved)}
        result = selection.select_condition(references, {1: candidate}, [{"setting_id": 1, "a": 0.}])
        seen.add(np.sign(sum(map(percent, moved)) / 24 - sum(map(percent, cells)) / 24))
        assert result["allowed_settings"] == 1 and result["decision"] == "keep_reference"
    assert seen == {-1., 0., 1.}  # Plain means do differ in both directions.
