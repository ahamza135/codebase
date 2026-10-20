"""Analyze a complete prepared experiment using saved results only."""

import argparse
from dataclasses import dataclass

from thesis_AHS.reporting import write_reports
from thesis_AHS.sensitivity import analyze_morris, load_analysis_inputs
from thesis_AHS.visualization import write_sensitivity_figures


@dataclass(frozen=True)
class AnalysisOutput:
    result: object
    reports: tuple
    figures: tuple


def analyze_results(experiment_directory):
    inputs = load_analysis_inputs(experiment_directory)
    result = analyze_morris(inputs)
    reports = write_reports(result)
    figures = write_sensitivity_figures(result) if inputs.experiment.configuration["output"]["summary_plots"] else []
    return AnalysisOutput(result, tuple(reports), tuple(figures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    arguments = parser.parse_args(argv)
    try:
        output = analyze_results(arguments.experiment)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Analysis refused: {error}\n")
    print(f"Analyzed {len(output.result.inputs.runs)} saved model evaluations; no geological models executed.")
    for path in [*output.reports, *output.figures]:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
