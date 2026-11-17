"""Run one frozen schema-v2 case, locally or from a scheduler wrapper."""

import argparse
from thesis_AHS.campaign_execution import run_case


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",required=True);p.add_argument("--state",required=True)
    p.add_argument("--experiment-id",required=True);p.add_argument("--run-id",required=True,type=int)
    p.add_argument("--retry-failed",action="store_true")
    a=p.parse_args(argv)
    r=run_case(a.campaign,a.state,a.experiment_id,a.run_id,retry_failed=a.retry_failed)
    print(f"{r['experiment_id']}/{r['run_id']}: {r['status']}")
    return 0 if r["status"]=="success" else 1


if __name__=="__main__":raise SystemExit(main())
