"""Sobol indices of the reduced study from merged results only. No fits.

Input: the merge report of half a, or of both halves. Conditions are analysed
separately. Base points are never dropped and missing values are never filled.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from thesis_AHS.execution.block_campaigns import SOBOL_A_ID, SOBOL_B_ID
from thesis_AHS.execution.native_sobol_blocks import DESIGN_SHA256, HALVES, SOBOL, declared_points, load_design, problem
from thesis_AHS.native_response_catalog import check_seal, sealed
from thesis_AHS.response_reporting import PRIMARY_ABSOLUTE, PRIMARY_PAIRED
from thesis_AHS.sobol_analysis import _estimate
from thesis_AHS.storage import atomic_write, json_bytes, read_json, utc_now

SETTINGS = {"calc_second_order": False, "analysis": {"num_resamples": 1000, "conf_level": .95, "seed": 123}}
STABLE_CHANGE, HALF_WIDTH_TARGET = .05, .10
INDICES = ("S1", "ST")
STATEMENTS = (
    "Reduced-factor Sobol results are conditional on the fixed values chosen for excluded factors.",
    "All runs use replicate 0; variation between realisations is covered by the Morris study.",
    "Two of the five places were reserved for interpolation settings, so these are not simply the five highest ranked factors.",
)
CONDITION_STATEMENTS = {"uk_exponential": (
    "The Y scale was chosen over the Z rotation after the Morris rankings were seen, because the two were tied and the "
    "rotation has no effect while the Y scale is fixed at 1.",)}


def ordered_rows(reports, design):
    """condition -> merged candidate rows in exact design order; half a, then half b."""
    if [r.get("campaign_id") for r in reports] not in ([SOBOL_A_ID], [SOBOL_A_ID, SOBOL_B_ID]):
        raise ValueError("Half a, or half a followed by half b, required")
    rows = {condition: [] for condition in design["conditions"]}
    for report in reports:
        check_seal(report); half = HALVES[report["campaign_id"]]
        if report.get("schema") != "native_case_report_v1" or report.get("design_sha256") != DESIGN_SHA256:
            raise ValueError("Merged report of this frozen Sobol design required")
        for condition, entry in design["conditions"].items():
            found = [r for r in report["rows"] if r["kind"] == SOBOL and r["condition_id"] == condition]
            declared = list(declared_points(design, condition, half))
            if len(found) != len(declared):
                raise ValueError("Every declared Sobol row must stay in the merged report")
            for run_id, (row, (base, label, values)) in enumerate(zip(found, declared), 1):
                if ((row["experiment_id"], row["run_id"], row["case_id"], row["setting_id"])
                        != (f"sobol_{half}_{condition}", run_id, f"base_{base:04d}", label)
                        or any(row["design_" + k] != v for k, v in {**entry["fixed_design_values"], **values}.items())):
                    raise ValueError(f"Merged row differs from the frozen design: {condition} half {half} run {run_id}")
            rows[condition] += found
    return rows


def prefix_estimates(sobol_problem, rows, response, size):
    """Indices of the first `size` base points, or None with the reason."""
    prefix = rows[:size * (sobol_problem["num_vars"] + 2)]
    values = [r[response] for r in prefix]
    missing = [r for r, v in zip(prefix, values) if v is None or not math.isfinite(v)]
    if missing:
        reasons = dict(Counter(str(r[response + "_reason"] or r["outcome"]) for r in missing))
        return None, "not_eligible", f"{len(missing)} of {len(prefix)} rows have no value: {json.dumps(reasons, sort_keys=True)}"
    estimates, reason = _estimate(sobol_problem, np.asarray(values, dtype=float), SETTINGS)
    if estimates is None:
        return None, "undefined", reason
    if not all(np.isfinite(estimates[k]).all() for i in INDICES for k in (i, i + "_conf")):
        return None, "undefined", "nonfinite_estimate"
    return {k: [float(v) for v in estimates[k]] for i in INDICES for k in (i, i + "_conf")}, "ok", ""


def analyse_response(condition, sobol_problem, rows, response, sizes):
    """Convergence rows for every N; index rows and unseparated pairs for the largest N."""
    names = sobol_problem["names"]; previous = None; convergence = []; table = []; pairs = []
    for size in sizes:
        estimates, status, reason = prefix_estimates(sobol_problem, rows, response, size)
        for j, name in enumerate(names):
            values = {k: None if estimates is None else estimates[k][j] for k in ("S1", "S1_conf", "ST", "ST_conf")}
            change = {k: None if None in (estimates, previous) else estimates[k][j] - previous[k][j] for k in INDICES}
            common = {"condition_id": condition, "response": response, "base_N": size, "factor": name}
            for k in INDICES:
                convergence.append({**common, "index": k, "estimate": values[k], "half_width_95": values[k + "_conf"],
                                    "change_from_previous_N": change[k], "status": status, "reason": reason})
            if size == sizes[-1]:
                table.append({**common, **values, "ST_minus_S1": None if estimates is None else values["ST"] - values["S1"],
                    "S1_change": change["S1"], "ST_change": change["ST"],
                    "stable": None if change["S1"] is None else max(map(abs, change.values())) <= STABLE_CHANGE,
                    "half_width_target_reached": None if estimates is None else max(values["S1_conf"], values["ST_conf"]) <= HALF_WIDTH_TARGET,
                    "status": status, "reason": reason})
        previous = estimates
    if previous is not None:
        ends = [(t - c, t + c) for t, c in zip(previous["ST"], previous["ST_conf"])]
        pairs = [[names[i], names[j]] for i, j in combinations(range(len(names)), 2)
                 if ends[i][0] <= ends[j][1] and ends[j][0] <= ends[i][1]]
    return {"base_N": sizes[-1], "status": status, "reason": reason, "indices": table, "convergence": convergence,
            "ST_pairs_not_separated": pairs if previous is not None else None}


def repeated_rows(rows, factors):
    """A and B can hold the same level, so some rows repeat another one and must give identical results."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row["design_" + f] for f in factors), []).append(row)
    compared = ("outcome", *PRIMARY_ABSOLUTE, *PRIMARY_PAIRED)
    different = [[r["case_id"], r["setting_id"]] for g in groups.values() for r in g[1:] if any(r[k] != g[0][k] for k in compared)]
    return {"repeated_rows": len(rows) - len(groups), "rows_with_different_results": different}


def build_analysis(reports):
    design = load_design(); rows = ordered_rows(reports, design); both = len(reports) == 2
    sizes = (128, 256, 512) if both else (128, 256); conditions = {}
    for condition, condition_rows in rows.items():
        sobol_problem = problem(design, condition)
        analyse = lambda names: {n: analyse_response(condition, sobol_problem, condition_rows, n, sizes) for n in names}
        conditions[condition] = {"factors": sobol_problem["names"], "fixed_design_values": design["conditions"][condition]["fixed_design_values"],
            "rows": len(condition_rows), "primary": analyse(PRIMARY_ABSOLUTE), "paired_differences": analyse(PRIMARY_PAIRED),
            "consistency": repeated_rows(condition_rows, sobol_problem["names"]),
            "statements": [*STATEMENTS, *CONDITION_STATEMENTS.get(condition, ())]}
    result = sealed({"schema": "native_sobol_analysis_v1", "created_at": utc_now(), "design_sha256": DESIGN_SHA256,
        "halves": ["a", "b"] if both else ["a"], "base_sizes": list(sizes), "settings": SETTINGS,
        "rules": {"stable": f"change of S1 and ST from the previous N at most {STABLE_CHANGE}",
                  "half_width_target": HALF_WIDTH_TARGET, "separated": "95% ST intervals do not overlap",
                  "missing_values": "response not eligible; no base point dropped, no value filled"},
        "inputs": [{k: r[k] for k in ("campaign_id", "plan_sha256", "identity_sha256", "source_manifest_sha256", "preparation_mode",
                                      "all_fits_have_native_records", "row_counts")} | {"missing_or_corrupt": len(r["missing_or_corrupt"])}
                   for r in reports],
        "halves_use_same_source": len({r["source_manifest_sha256"] for r in reports}) == 1,
        "complete_native_result": all(r["preparation_mode"] == "runtime_bound" and r["all_fits_have_native_records"] for r in reports),
        "conditions": conditions, "fits_performed": 0})
    return result, rows


def summary_text(result):
    lines = ["Reduced Sobol study, half " + " + ".join(result["halves"]) + f"; base points {result['base_sizes'][-1]}; analysis without fits"]
    if not result["complete_native_result"]:
        lines.append("NOT A COMPLETE NATIVE RESULT: records are missing or have no native execution record (for example synthetic tests).")
    if not result["halves_use_same_source"]:
        lines.append("CHECK: the two halves were run with different source versions.")
    show = lambda v: "undefined" if v is None else f"{v:.3f}"
    for condition, c in result["conditions"].items():
        same = c["consistency"]
        lines += ["", f"[{condition}] {c['rows']} rows; repeated rows {same['repeated_rows']}, with different results {len(same['rows_with_different_results'])}"]
        for group in ("primary", "paired_differences"):
            for name, r in c[group].items():
                lines.append(f"  {group}: {name}, N={r['base_N']}: {r['status']}" + (f" ({r['reason']})" if r["reason"] else ""))
                if r["status"] != "ok":
                    continue
                for row in r["indices"]:
                    lines.append(f"    {row['factor']}: S1 {show(row['S1'])} +/- {show(row['S1_conf'])}, ST {show(row['ST'])} +/- {show(row['ST_conf'])}, "
                                 f"ST-S1 {show(row['ST_minus_S1'])}, stable={row['stable']}, half-width target reached={row['half_width_target_reached']}")
                lines.append("    ST not separated: " + ("; ".join(" / ".join(p) for p in r["ST_pairs_not_separated"]) or "none"))
        lines += ["  " + s for s in c["statements"]]
    return "\n".join(lines) + "\n"


def write_figures(output, result):
    """Per condition: S1/ST with intervals, and both indices over N."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    color = {"S1": "#257de0", "ST": "#f47230"}; marker = {"S1": "o", "ST": "D"}; ink, quiet, grid = "#191919", "#666666", "#e7e7e7"
    titles = dict(zip(PRIMARY_ABSOLUTE, ("Coverage within tolerance", "Lithology match")))
    note = "Bars: 95% bootstrap intervals. " + ("" if result["complete_native_result"] else "NOT A COMPLETE NATIVE RESULT.")
    style = {"font.size": 9, "text.color": ink, "axes.labelcolor": quiet, "xtick.color": quiet, "ytick.color": ink, "axes.edgecolor": grid}

    def clean(axis, along):
        axis.tick_params(length=0); axis.grid(axis=along, color=grid, lw=.6); axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)

    def finish(figure, handles, name, title):
        figure.suptitle(title, x=.01, ha="left", fontsize=11)
        figure.legend(handles=handles, loc="upper right", ncol=2, frameon=False)
        figure.text(.01, .01, note, color=quiet, fontsize=8)
        figure.tight_layout(rect=(0, .04, 1, .95))
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"{name}.{suffix}", dpi=300)
        plt.close(figure)

    with plt.rc_context(style):
        for condition, c in result["conditions"].items():
            factors = c["factors"]; handles = [plt.Line2D([], [], color=color[k], marker=marker[k], lw=2, label=k) for k in INDICES]
            figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
            for axis, (name, title) in zip(axes, titles.items()):
                r = c["primary"][name]; clean(axis, "x"); axis.axvline(0, color=quiet, lw=.8)
                axis.set_title(title, loc="left", fontsize=10); axis.set_xlabel(f"Sobol index (N = {r['base_N']})")
                axis.set_yticks(range(len(factors)), factors); axis.set_ylim(len(factors) - .5, -.5)
                if r["status"] != "ok":
                    axis.text(.5, .5, r["status"].replace("_", " ") + "; see the report", transform=axis.transAxes, ha="center"); continue
                for k, shift in (("S1", -.14), ("ST", .14)):
                    axis.errorbar([row[k] for row in r["indices"]], [i + shift for i in range(len(factors))],
                                  xerr=[row[k + "_conf"] for row in r["indices"]], fmt=marker[k], ms=7, mec="white", mew=.8, lw=2, color=color[k])
            finish(figure, handles, f"sobol_indices_{condition}", condition)
            figure, axes = plt.subplots(2, len(factors), figsize=(2.1 * len(factors) + .5, 5), sharex=True, sharey=True, squeeze=False)
            for line, (name, title) in zip(axes, titles.items()):
                rows = c["primary"][name]["convergence"]; line[0].set_ylabel(title)
                for axis, factor in zip(line, factors):
                    clean(axis, "y"); axis.axhline(0, color=quiet, lw=.8); axis.set_xticks(range(len(result["base_sizes"])), result["base_sizes"])
                    axis.set_xlim(-.4, len(result["base_sizes"]) - .6)
                    for k, shift in (("S1", -.06), ("ST", .06)):
                        points = [(result["base_sizes"].index(r["base_N"]) + shift, r["estimate"], r["half_width_95"]) for r in rows
                                  if r["factor"] == factor and r["index"] == k and r["status"] == "ok"]
                        if points:
                            x, y, e = zip(*points); axis.errorbar(x, y, yerr=e, marker=marker[k], ms=6, mec="white", mew=.8, lw=2, elinewidth=1.2, color=color[k])
                    if all(r["status"] != "ok" for r in rows):
                        axis.text(.5, .5, "not available", transform=axis.transAxes, ha="center", color=quiet)
            for axis, factor in zip(axes[0], factors):
                axis.set_title(factor, loc="left", fontsize=8.5)
            for axis in axes[1]:
                axis.set_xlabel("Base points N")
            finish(figure, handles, f"sobol_convergence_{condition}", condition + ": S1 and ST over N")


def write_analysis(output, result, rows):
    """Publish a new directory; never replace an earlier analysis."""
    from thesis_AHS.execution.merge_native_morris_blocks import _csv_bytes
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    atomic_write(output / "Sobol_Analysis.json", json_bytes(result))
    atomic_write(output / "rows.csv", _csv_bytes(r for condition in rows.values() for r in condition))
    for group, suffix in (("primary", ""), ("paired_differences", "_paired_differences")):
        for table in ("indices", "convergence"):
            atomic_write(output / f"{table}{suffix}.csv", _csv_bytes(
                r for c in result["conditions"].values() for response in c[group].values() for r in response[table]))
    atomic_write(output / "summary.txt", summary_text(result).encode("utf-8"))
    write_figures(output, result)
    return {"output": str(output.resolve()), "analysis_sha256": result["identity_sha256"], "halves": result["halves"], "fits": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--half-a", required=True, type=Path); p.add_argument("--half-b", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args(argv)
    result, rows = build_analysis([read_json(path) for path in (a.half_a, a.half_b) if path])
    print(json.dumps(write_analysis(a.output, result, rows), indent=2))


if __name__ == "__main__":
    main()
