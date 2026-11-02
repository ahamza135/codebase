"""Create new Morris evidence/selection reports without executing models."""

import argparse
from pathlib import Path

from thesis_AHS.screening_selection import (
    build_selection, read_screening_source, reduced_sobol_configuration,
    source_from_experiment, write_reduced_design, write_selection,
)
from thesis_AHS.storage import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", action="append", default=[], help="Completed prepared Morris experiment (read only); repeat for matched conditions/realizations.")
    parser.add_argument("--source", action="append", default=[], help="Validated Morris screening-source JSON; repeat as needed.")
    parser.add_argument("--output", required=True, help="NEW report directory, never the parent experiment directory.")
    parser.add_argument("--decisions", help="Explicit decision manifest bound to the reported evidence/source hashes.")
    parser.add_argument("--reduced-parent", help="Parent experiment ID from these sources.")
    parser.add_argument("--reduced-id", help="Distinct ID for a reduced Sobol configuration/design preview.")
    parser.add_argument("--sobol-settings", help="JSON containing Sobol settings; requires --reduced-parent and --reduced-id.")
    args = parser.parse_args(argv)
    try:
        if not args.experiment and not args.source:
            raise ValueError("Supply --experiment or --source.")
        reduced_options = (args.reduced_parent, args.reduced_id, args.sobol_settings)
        if any(reduced_options) and not all(reduced_options):
            raise ValueError("Reduced design generation needs --reduced-parent, --reduced-id and --sobol-settings together.")
        sources = [source_from_experiment(p) for p in args.experiment]+[read_screening_source(p) for p in args.source]
        decisions = read_json(args.decisions) if args.decisions else None
        report = build_selection(sources, decisions)
        configuration = None
        if all(reduced_options):
            parents = [s for s in sources if s["model_configuration"]["experiment_id"] == args.reduced_parent]
            if len(parents) != 1:
                raise ValueError("--reduced-parent must identify exactly one input source.")
            configuration = reduced_sobol_configuration(parents[0], report,
                experiment_id=args.reduced_id, settings=read_json(args.sobol_settings))
        write_selection(sources, args.output, decisions)
        if configuration is not None:
            write_reduced_design(configuration, report, Path(args.output)/"reduced_sobol")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Selection refused: {error}\n")
    print(f"Wrote review reports for {len(sources)} Morris sources; no geological models executed.")
    print(Path(args.output)/"analysis/sobol_selection.md")
    if configuration is not None:
        print("Fresh reduced Sobol design preview written; no production experiment prepared or executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
