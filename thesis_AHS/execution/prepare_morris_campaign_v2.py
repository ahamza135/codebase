"""Versioned v2 preparation and full design-only audit; never execute models."""

import argparse
from pathlib import Path
from thesis_AHS import morris_campaign_v2 as campaign
from thesis_AHS.storage import atomic_write,json_bytes


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    prepare=sub.add_parser("prepare");prepare.add_argument("--config",type=Path,default=campaign.DEFAULT_CONFIG)
    prepare.add_argument("--parent",required=True,type=Path);prepare.add_argument("--campaign",required=True,type=Path)
    audit=sub.add_parser("dry-run");audit.add_argument("--campaign",required=True,type=Path);audit.add_argument("--report",type=Path)
    a=p.parse_args(argv)
    if a.action=="prepare":print(campaign.prepare(a.config,a.parent,a.campaign))
    else:
        result=campaign.dry_run(a.campaign)
        if a.report:atomic_write(a.report,json_bytes(result))
        print({k:v for k,v in result.items() if k not in {"factor_tables","workload"}})
        print({k:v for k,v in result["workload"].items() if k not in {"experiments","calibration"}})
    return 0


if __name__=="__main__":raise SystemExit(main())
