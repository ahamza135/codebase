"""Sobol analysis on SYNTHETIC reports: known functions, missing values, halves. No fits."""
from copy import deepcopy

import numpy as np
import pytest

from thesis_AHS import native_sobol_analysis as analysis
from thesis_AHS.execution.native_sobol_blocks import DESIGN_SHA256, HALVES, declared_points, load_design, problem
from thesis_AHS.native_response_catalog import sealed

DESIGN = load_design()
COVERAGE, LITHOLOGY = analysis.PRIMARY_ABSOLUTE
TPS, UK = DESIGN["conditions"]
# The third factor is unused; the last two only act together.
INTERACTION = lambda u: 3 * u[0] + 2 * u[1] + 4 * (u[3] - .5) * (u[4] - .5)


def report(half, function, change=None):
    """SYNTHETIC merged report in the format of merge_native_case_blocks."""
    rows = []
    for condition, entry in DESIGN["conditions"].items():
        p = problem(DESIGN, condition); lower, upper = np.array(p["bounds"]).T
        for run_id, (base, label, values) in enumerate(declared_points(DESIGN, condition, half), 1):
            value = float(function((np.array(list(values.values())) - lower) / (upper - lower)))
            rows.append({"kind": "sobol", "condition_id": condition, "experiment_id": f"sobol_{half}_{condition}", "run_id": run_id,
                         "case_id": f"base_{base:04d}", "setting_id": label, "outcome": "finite_complete",
                         **{"design_" + k: v for k, v in {**entry["fixed_design_values"], **values}.items()},
                         **{n: value for n in analysis.PRIMARY_ABSOLUTE + analysis.PRIMARY_PAIRED},
                         **{n + "_reason": None for n in analysis.PRIMARY_ABSOLUTE + analysis.PRIMARY_PAIRED}})
    if change:
        change(rows)
    return sealed({"schema": "native_case_report_v1", "campaign_id": {v: k for k, v in HALVES.items()}[half], "design_sha256": DESIGN_SHA256,
                   "plan_sha256": "0" * 64, "source_manifest_sha256": "1" * 64, "preparation_mode": "validation_only", "row_counts": {},
                   "all_fits_have_native_records": False, "missing_or_corrupt": [], "rows": rows})


def table(result, condition, response=COVERAGE):
    return result["conditions"][condition]["primary"][response]


@pytest.mark.parametrize("function, weights, pair", [
    (lambda u: u @ np.array([1, 2, 3, 4, 5.]), [1, 4, 9, 16, 25], 0),
    (lambda u: 3 * u[0] + 2 * u[1] + u[3], [9, 4, 0, 1, 0], 0),
    (INTERACTION, [9, 4, 0, 0, 0], 16),
])
def test_known_functions_match_exact_indices(function, weights, pair):
    result, _ = analysis.build_analysis([report("a", function), report("b", function)])
    for condition in (TPS, UK):
        # Variance of a uniform factor is 1/12; of six equally likely levels 0..1 it is 7/60.
        levels = [isinstance(d, str) for d in DESIGN["conditions"][condition]["distributions"].values()]
        variance = np.array([7 / 60 if level else 1 / 12 for level in levels])
        main = np.array(weights) * variance; joint = pair * variance[3] * variance[4]; total = main.sum() + joint
        got = table(result, condition)["indices"]
        assert [r["factor"] for r in got] == DESIGN["conditions"][condition]["factors"]
        np.testing.assert_allclose([r["S1"] for r in got], main / total, atol=.05)
        np.testing.assert_allclose([r["ST"] for r in got], (main + np.array([0, 0, 0, joint, joint])) / total, atol=.05)
        for row in got:
            assert row["ST_minus_S1"] == row["ST"] - row["S1"] and row["stable"] is True
            assert row["half_width_target_reached"] == (max(row["S1_conf"], row["ST_conf"]) <= .10)
        if weights[2] == 0:
            assert got[2]["S1"] == got[2]["ST"] == 0  # The unused factor.


def test_convergence_sizes_changes_and_repeatability():
    a, b = report("a", INTERACTION), report("b", INTERACTION); np.random.seed(5)
    alone, _ = analysis.build_analysis([a]); np.random.seed(6); both, _ = analysis.build_analysis([a, b])
    assert alone["halves"] == ["a"] and alone["base_sizes"] == [128, 256] and both["base_sizes"] == [128, 256, 512]
    for condition in (TPS, UK):
        small, large = table(alone, condition)["convergence"], table(both, condition)["convergence"]
        assert len(small) == 20 and len(large) == 30 and large[:20] == small
        lookup = {(r["base_N"], r["index"], r["factor"]): r for r in large}
        for (n, index, factor), row in lookup.items():
            expected = None if n == 128 else row["estimate"] - lookup[n // 2, index, factor]["estimate"]
            assert row["change_from_previous_N"] == expected
        final = table(both, condition)
        assert final["base_N"] == 512 and all(r["S1_change"] == lookup[512, "S1", r["factor"]]["change_from_previous_N"] for r in final["indices"])


def test_separation_uses_overlapping_total_intervals():
    result, _ = analysis.build_analysis([report("a", INTERACTION)]); final = table(result, UK)
    ends = {r["factor"]: (r["ST"] - r["ST_conf"], r["ST"] + r["ST_conf"]) for r in final["indices"]}; names = list(ends)
    overlapping = [[a, b] for i, a in enumerate(names) for b in names[i + 1:]
                   if max(ends[a][0], ends[b][0]) <= min(ends[a][1], ends[b][1])]
    assert final["ST_pairs_not_separated"] == overlapping
    assert [names[3], names[4]] in overlapping and [names[0], names[2]] not in overlapping


def test_missing_value_blocks_only_this_response_and_prefix():
    def lose(rows):
        row = next(r for r in rows if r["condition_id"] == UK and r["case_id"] == "base_0300" and r["setting_id"] == "AB_2")
        row[COVERAGE] = None; row[COVERAGE + "_reason"] = "field_incomplete"
    result, rows = analysis.build_analysis([report("a", INTERACTION), report("b", INTERACTION, lose)])
    final = table(result, UK)
    assert final["status"] == "not_eligible" and "1 of 3584 rows" in final["reason"] and "field_incomplete" in final["reason"]
    assert all(r[k] is None for r in final["indices"] for k in ("S1", "ST", "S1_conf", "ST_conf", "ST_minus_S1", "stable"))
    assert final["ST_pairs_not_separated"] is None and len(rows[UK]) == 3584
    assert {(r["base_N"], r["status"]) for r in final["convergence"]} == {(128, "ok"), (256, "ok"), (512, "not_eligible")}
    assert table(result, UK, LITHOLOGY)["status"] == table(result, TPS)["status"] == "ok"
    assert "not_eligible" in analysis.summary_text(result)


def test_constant_response_is_undefined_not_zero(tmp_path):
    result, rows = analysis.build_analysis([report("a", lambda u: 42.)]); final = table(result, TPS)
    assert (final["status"], final["reason"]) == ("undefined", "constant_response")
    assert all(r["S1"] is None and r["ST"] is None and r["stable"] is None for r in final["indices"])
    analysis.write_analysis(tmp_path / "constant", result, rows)


def test_missing_swapped_changed_or_foreign_halves_are_refused():
    a, b = report("a", INTERACTION), report("b", INTERACTION)
    for reports in ([b], [b, a], [a, a], []):
        with pytest.raises(ValueError, match="Half a"):
            analysis.build_analysis(reports)
    for change in (lambda r: r.pop(), lambda r: r.insert(0, r.pop(1)), lambda r: r[3].update(design_coverage=.7),
                   lambda r: r[3].update(setting_id="B"), lambda r: r[3].update(run_id=99)):
        with pytest.raises(ValueError, match="stay in the merged|frozen design"):
            analysis.build_analysis([report("a", INTERACTION, change)])
    renamed = deepcopy(b); renamed["campaign_id"] = a["campaign_id"]
    with pytest.raises(ValueError, match="frozen design"):
        analysis.build_analysis([sealed(renamed)])
    edited = deepcopy(a); edited["rows"][0][COVERAGE] = 1.
    with pytest.raises(ValueError):
        analysis.build_analysis([edited])


def test_repeated_rows_must_agree():
    a, b = report("a", INTERACTION), report("b", INTERACTION); result, rows = analysis.build_analysis([a, b])
    assert result["conditions"][TPS]["consistency"] == {"repeated_rows": 89, "rows_with_different_results": []}
    assert result["conditions"][UK]["consistency"]["repeated_rows"] == 0
    factors = DESIGN["conditions"][TPS]["factors"]; seen = set()
    for row in rows[TPS]:
        key = tuple(row["design_" + f] for f in factors)
        if key in seen:
            break
        seen.add(key)
    row[LITHOLOGY] += 1e-9
    assert analysis.repeated_rows(rows[TPS], factors)["rows_with_different_results"] == [[row["case_id"], row["setting_id"]]]


def test_outputs_statements_and_labels(tmp_path):
    result, rows = analysis.build_analysis([report("a", INTERACTION)])
    analysis.write_analysis(tmp_path / "SYNTHETIC", result, rows)
    names = {p.name for p in (tmp_path / "SYNTHETIC").iterdir()}
    assert names == {"Sobol_Analysis.json", "rows.csv", "indices.csv", "convergence.csv", "indices_paired_differences.csv",
                     "convergence_paired_differences.csv", "summary.txt"} | {
        f"sobol_{kind}_{c}.{s}" for kind in ("indices", "convergence") for c in (TPS, UK) for s in ("png", "pdf")}
    text = (tmp_path / "SYNTHETIC/summary.txt").read_text(); first, second = text.split(f"[{UK}]")
    assert "NOT A COMPLETE NATIVE RESULT" in text
    for sentence in analysis.STATEMENTS:
        assert sentence in first and sentence in second
    assert "The Y scale was chosen" in second and "The Y scale was chosen" not in first
    assert len((tmp_path / "SYNTHETIC/rows.csv").read_text().splitlines()) == 3585
    with pytest.raises(FileExistsError):
        analysis.write_analysis(tmp_path / "SYNTHETIC", result, rows)
