"""Held-out test of the short-rival reply only."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
if not __package__:
    sys.path.insert(0,str(SCRIPT.parents[1]))

from review import daily_candidate, daily_compare as runner

BASE_TEMPLATE = runner.agent_template
BASE_TRIAL = daily_candidate._trial
STRICT_RUNNER = runner.SCRIPT


def trial(req, events, scored, best, deadline, choices, profile, team_model, mode):
    if mode != "short_rival_retakes":
        return None
    return BASE_TRIAL(req,events,scored,best,deadline,choices,profile,team_model,mode)


def template(enabled):
    base, take = BASE_TEMPLATE(enabled)
    if enabled:
        daily_candidate._trial = trial
    return base,take


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot",choices=("0","1"))
    parser.add_argument("--start",type=int,default=9525000)
    parser.add_argument("--deals",type=int,default=192)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    args.mirror = False
    runner.SCRIPT = SCRIPT
    runner.SOURCE_HASHES = partial(runner.SOURCE_HASHES,STRICT_RUNNER)
    runner.agent_template = template
    if args.bot is not None:
        runner.bot(args.bot == "1")
        return
    if not args.output or args.output.exists() or not 1 <= args.workers <= min(4,args.deals):
        parser.error("Require an unused output path and 1–4 worker groups")
    result = runner.run(args)
    result["definitions"].append("B evaluates extra replies to a short rival, without changing post-bomb leads.")
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(result["summary"])


if __name__ == "__main__":
    main()
