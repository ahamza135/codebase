"""Prepare or dry-validate expanded Morris designs, never execute models/jobs."""

import argparse
from pathlib import Path

from thesis_AHS.morris_campaign import DEFAULT_CONFIG,prepare_campaign,validate_frozen_campaign,workload_report,experiments
from thesis_AHS.storage import atomic_write,json_bytes,read_json


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare"); p.add_argument("--config",default=DEFAULT_CONFIG,type=Path); p.add_argument("--campaign",required=True,type=Path); p.add_argument("--pilot-results",type=Path)
    p=sub.add_parser("dry-run"); p.add_argument("--campaign",required=True,type=Path)
    p=sub.add_parser("project-runtime"); p.add_argument("--campaign",required=True,type=Path); p.add_argument("--pilot-results",required=True,type=Path); p.add_argument("--output",required=True,type=Path)
    args=parser.parse_args(argv)
    try:
        if args.action=="prepare":
            path=prepare_campaign(args.config,args.campaign,pilot_results=args.pilot_results)
            print(f"Prepared design-only campaign: {path}; no model fits or jobs.")
        elif args.action=="dry-run": print(validate_frozen_campaign(args.campaign))
        else:
            validate_frozen_campaign(args.campaign)
            _,configs=experiments(read_json(args.campaign/"campaign_configuration.json"))
            atomic_write(args.output,json_bytes(workload_report(configs,args.pilot_results)))
            print(f"Wrote measured-pilot runtime projection: {args.output}")
    except (OSError,ValueError,KeyError,TypeError) as error: parser.exit(1,f"Campaign preparation/validation refused: {error}\n")
    return 0


if __name__=="__main__": raise SystemExit(main())
