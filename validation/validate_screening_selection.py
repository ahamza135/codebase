"""Small analytical and historical-read-only Phase D examples, no geological runs.

    python -B -m validation.validate_screening_selection --output <new-root>
"""

import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from thesis_AHS.design import _morris_samples
from thesis_AHS.parameter_registry import scalar_problem
from thesis_AHS.responses import RESPONSES
from thesis_AHS.screening_selection import (
    build_selection, content_hash, reduced_sobol_configuration, screening_source,
    source_from_experiment, write_reduced_design, write_selection,
)
from thesis_AHS.sensitivity import analyze_morris
from thesis_AHS.storage import atomic_write, json_bytes
from validation.validate_interpolation_capabilities import example_configuration


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT/"results/scientific_validation/screening_selection_phase_d_v1"
MORRIS_SETTINGS = dict(method="morris", trajectories=10, levels=4, design_seed=123, optimal_trajectories=None,
                       analysis=dict(seed=123, num_resamples=1000, conf_level=.95, scaled=False))
SOBOL_SETTINGS = dict(method="sobol", base_sample_size=16, calc_second_order=True, scramble=True, design_seed=123,
                      analysis=dict(seed=123, num_resamples=100, conf_level=.95))


def analytical_source(case="additive_null", replicate=0):
    """Use the unchanged SALib wrappers, with functions of normalized coordinates.

    Sampling/metric names are metadata carriers for these analytical functions;
    outputs are not geological percentages/errors. No WBGeo function is called.
    """
    config = example_configuration("rbf")
    config["experiment_id"] = f"analytical_{case}_replicate_{replicate}"
    config["replication"]["replicate_id"] = replicate
    config["factors"] = [dict(name="coverage", bounds=[.4, 1.]),
                         dict(name="arrangement_beta", bounds=[-1., 1.]),
                         dict(name="a_z", bounds=[.5, 2.])]
    for factor in config["factors"]:
        del config["fixed"][factor["name"]]
    problem = scalar_problem(config["factors"])
    X = _morris_samples(problem, MORRIS_SETTINGS)
    lo, hi = np.array(problem["bounds"]).T
    u = (X-lo)/(hi-lo)
    first, second, third = u.T
    if case == "additive_null":
        functions = [first+10*second, 2*first+20*second, first+10*second, 2*first+20*second]
    elif case == "interaction":
        y = (first-.5)*(second-.5)+.01*third
        functions = [y, 2*y, 3*y, 4*y]
    elif case == "response_disagreement":
        functions = [10*first+second+.01*third, first+10*second+.01*third,
                     first+second+10*third, 2*first+2*second+20*third]
    elif case == "unstable_realizations":
        y = (10*first+second if replicate % 2 == 0 else -first+10*second)+.01*third
        functions = [y, 2*y, 3*y, 4*y]
    else:
        raise ValueError("Unknown analytical validation case.")
    config_for_math = {**deepcopy(config), "sensitivity": deepcopy(MORRIS_SETTINGS),
                       "evaluation": {"responses": list(RESPONSES)}}
    inputs = SimpleNamespace(problem=problem, experiment=SimpleNamespace(configuration=config_for_math),
        design=pd.DataFrame(X, columns=problem["names"]),
        runs=pd.DataFrame({r.column: y for r, y in zip(RESPONSES.values(), functions)}))
    result = analyze_morris(inputs)
    return screening_source(config, result.rankings, sensitivity=MORRIS_SETTINGS, responses=list(RESPONSES),
        provenance=dict(origin="synthetic_analytical_validation_only", function=case,
                        design_sha256=content_hash(X.tolist()), coordinates="normalized to [0,1]",
                        model_evaluations_executed=0, note="Response labels carry synthetic values, not geological metric claims."),
        factor_notes={"a_z": {"scientific_relevance_note": "Synthetic analytical dimension u3; not evidence for excluding geological anisotropy."}})


def example_decisions(report):
    """A known-null analytical example, never a policy for geological data."""
    return dict(evidence_sha256=report["evidence_sha256"], sources_sha256=report["sources_sha256"],
        approved_by="Phase D analytical demonstration only", reason="Known analytical function; no production factor decision.",
        decisions={r["factor"]: ({"final_status": "EXCLUDE", "fixed_value": 1.,
                    "reason": "u3 is absent from every analytical function; this does not establish a geological null factor."}
                    if r["factor"] == "a_z" else {"final_status": "RETAIN", "reason": "Known nonzero additive term in the analytical function."})
                   for r in report["factors"]})


def run_validation(output, *, historical=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(p.name != "integrity_reference.json" for p in output.iterdir()):
        raise FileExistsError("Validation root must be new (an integrity reference is permitted).")
    summary = dict(geological_model_evaluations=0, production_experiments_prepared=0, analytical_cases={}, historical_read_only=[])
    for case in ("additive_null", "interaction", "response_disagreement", "unstable_realizations"):
        replicates = range(3) if case == "unstable_realizations" else [0]
        sources = [analytical_source(case, replicate) for replicate in replicates]
        report = write_selection(sources, output/case/"provisional")
        for source in sources:
            atomic_write(output/case/"sources"/(source["model_configuration"]["experiment_id"]+".json"), json_bytes(source))
        summary["analytical_cases"][case] = [{"factor": r["factor"], "status": r["final_status"],
            "rank_range": [r["summary"]["best_rank"], r["summary"]["worst_rank"]]} for r in report["factors"]]
        if case == "additive_null":
            decisions = example_decisions(report)
            approved = write_selection(sources, output/case/"reviewed", decisions)
            atomic_write(output/case/"decision_manifest.json", json_bytes(decisions))
            reduced = reduced_sobol_configuration(sources[0], approved, experiment_id="analytical_reduced_sobol_preview", settings=SOBOL_SETTINGS)
            write_reduced_design(reduced, approved, output/case/"reduced_sobol")
            summary["reduced_design"] = {"factors": reduced["problem"]["names"], "base_N":16,
                "expected_rows":96, "excluded_fixed_values":reduced["excluded_fixed_values"], "production_prepared":False}
        if case == "interaction":
            # A reviewer can retain a scientifically relevant interaction factor
            # while leaving the rest unresolved; this cannot generate a design.
            decisions = example_decisions(report)
            decisions["decisions"] = {r["factor"]: {"final_status": "RETAIN" if r["factor"] == "coverage" else "REVIEW",
                "reason": "Known interaction term merits retention." if r["factor"] == "coverage" else "Demonstration of explicitly unresolved scientific review."} for r in report["factors"]}
            write_selection(sources, output/case/"partially_reviewed", decisions)
    if historical:
        sources = [source_from_experiment(ROOT/"results/pipeline"/f"morris_{scenario}_smoothing_v2") for scenario in ("gentle_fold", "tight_fold")]
        write_selection(sources, output/"historical_read_only")
        summary["historical_read_only"] = [{"experiment_id":s["model_configuration"]["experiment_id"], **s["provenance"]} for s in sources]
    atomic_write(output/"validation_summary.json", json_bytes(summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args(argv)
    summary = run_validation(args.output, historical=not args.synthetic_only)
    print(json_bytes(summary).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
