"""Offline test of allowing one extra sweep loss on a strongly supported post-bomb lead."""
import argparse
from functools import partial
import json
from math import ceil
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
if not __package__:
    sys.path.insert(0,str(SCRIPT.parents[1]))

from review import daily_candidate as candidate, daily_compare as runner

STRICT = candidate._advantage
STRICT_RUNNER = runner.SCRIPT
BASE_TEMPLATE = runner.agent_template


def advantage(result, index, *, stress):
    keep, head, net = STRICT(result,index,stress=stress)
    probe = candidate._diagnostics
    if keep or not probe or probe["mode"] != "post_bomb":
        return keep, head, net
    n = result["samples"]
    old, new = result["outcomes"][0], result["outcomes"][index]
    allow = (new["swept"] == old["swept"]+1 and head >= ceil(.20*n)
             and net >= ceil(.35*n) and result["unique_deals"] >= ceil(.65*n)
             and new["points"] >= old["points"] and new["enemy_exit"] <= old["enemy_exit"]
             and new["single_exit"] <= old["single_exit"])
    return allow, head, net


def template(enabled):
    base, take = BASE_TEMPLATE(enabled)
    if enabled:
        candidate._advantage = advantage
    return base, take


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot",choices=("0","1"))
    parser.add_argument("--start",type=int,default=9524000)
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
    result["definitions"].append(
        "Post-bomb leads can accept at most one extra sweep loss in either comparison, "
        "with a gain of at least 20% of samples in head count and 0.35 net points per sample.")
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(result["summary"])


if __name__ == "__main__":
    main()
