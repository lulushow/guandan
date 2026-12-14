"""Generate natural V3 prefixes up to first place for the paired recovery audit."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

from review import handoff_trials as v3
from review.debug1_branches import ReplayState


def fingerprints():
    return dict(v3.fingerprints(), **{"review/recovery_deals.py":sha256(Path(__file__).read_bytes()).hexdigest()})


def play(seed):
    state = ReplayState(v3.feed.deal(seed))
    agents = v3.players()
    for agent in agents.values():
        agent.model.optimize_handoff = True
        agent.model.optimize_recovery = False
    stats, path = Counter(), []
    eligible = False
    while not state.finished:
        if not eligible and v3.feed.eligible(state):
            eligible = True
        req = dict(state.request(),game_no=seed+1_000_001)
        action,trace = v3.feed.act(agents[state.seat],req,stats)
        if "recovery_policy" in trace.get("handoff",{}):
            raise ValueError("Expected a V3 baseline")
        v3.feed.append_turn(state,path,action)
    return dict(seed=seed,stats=stats,baseline_path=path if eligible else None)


def run(args):
    checks,rows = fingerprints(),[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=v3.feed.policy.setup,initargs=(.85,)) as pool:
        for row in pool.map(play,range(args.seed,args.seed+args.deals)):
            rows.append(row)
            if len(rows)%100==0:
                print(len(rows),sum(bool(r["baseline_path"]) for r in rows),flush=True)
    if checks!=fingerprints():
        raise RuntimeError("Baseline code changed during simulation")
    return dict(source_sha256=checks,budget_seconds=.85,workers=args.workers,hash_seed=0,
                policy="V3 until first exit. Retain prefixes with a nonterminal free lead to a one-card partner.",
                summary=dict(deals=len(rows),eligible=sum(bool(r["baseline_path"]) for r in rows),
                             calls=sum(r["stats"]["calls"] for r in rows),
                             peak_ms=max(r["stats"]["peak_ms"] for r in rows)),
                results=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--deals",type=int,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if (os.getenv("PYTHONHASHSEED")!="0" or not 1<=args.workers<=6 or
            args.deals<1 or args.seed<0 or args.output.exists()):
        parser.error("Use PYTHONHASHSEED=0, 1-6 workers, positive deals, a new output and nonnegative seed")
    data=run(args)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(data,out,allow_nan=False)
    print(data["summary"])
