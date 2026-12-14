"""Replay all games on their original histories in isolated Python processes."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]


def key(action):
    return action["action"], sorted(action.get("cards", [])), action.get("wildcard")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def source(root):
    paths = [*root.glob("*.py"), *root.glob("vendor/danlm/*.py"),
             *root.glob("models/*.json"),root/"models/DanLM_v1/dansformer_v1_best_eval.pt",
             root/"review/debug1_branches.py",root/"review/replay_export.py"]
    return {p.relative_to(root).as_posix():digest(p) for p in paths}


def summary(rows):
    times = sorted(r["ms"] for r in rows)
    return dict(n=len(rows),same_as_archived=sum(key(r["action"])==key(r["actual"]) for r in rows),
                mean_ms=round(sum(times)/len(times),3),peak_ms=max(times),
                p95_ms=times[ceil(len(times)*.95)-1],p99_ms=times[ceil(len(times)*.99)-1],
                over_2s=sum(t>=2000 for t in times),over_850ms=sum(t>=850 for t in times),
                mc_timeouts=sum(r["mc"]=="timeout" for r in rows),
                errors=Counter(e for r in rows for e in r["errors"]),
                five_opponent=sum(bool(r["five"]) for r in rows))


def worker(root, archive, no_tail):
    # -P and -s keep the driver directory and user site off the import path.
    sys.path.insert(0,str(root))
    files = source(root)
    from agent import Agent
    from rules import DECK, validate
    from review.replay_export import read_export, recorded_action
    from review.debug1_branches import ReplayState
    games = read_export(archive)
    template = Agent(.85,"danlm")
    if no_tail:
        if not hasattr(template.model,"optimize_tail"):
            raise ValueError("No tail option on this tree")
        template.model.optimize_tail = False
    rows, results = [], []
    for g in games:
        if (str(g["level"])!="2" or Counter(c for h in g["initialHands"].values() for c in h)!=Counter(DECK)):
            raise ValueError("Bad initial hands")
        state = ReplayState(g["initialHands"])
        state.seat = g["firstSeat"]
        agents = {s:deepcopy(template,{id(template.model.net):template.model.net}) for s in g["mySeats"]}
        prefix = []
        for t in g["steps"]:
            seq,seat = state.seq,state.seat
            if ((seq,seat)!=(t["seq"],t["seat"]) or
                    t["handCountBefore"]!={s:len(h) for s,h in state.hands.items()}):
                raise ValueError("Invalid archived position")
            actual = recorded_action(t)
            if seat in agents:
                req = dict(state.request(),game_no=g["gameNo"],stage=g["stage"],round=g["round"])
                trace, a = {},agents[seat]
                start = perf_counter()
                action = a.act(req,trace)
                ms = round(1000*(perf_counter()-start),4)
                errors = []
                if trace.get("fallback_reason"):
                    errors.append(trace["fallback_reason"])
                if trace.get("generation_budget_reached") or trace.get("truncated"):
                    errors.append("truncated")
                err = validate(req["hand"],action,state.target)
                if err:
                    errors.append(err)
                hist = a.model.history
                if (not hist.complete or [(e.seat,key(e.response),e.finished) for e in hist.events]!=prefix):
                    errors.append("prefix")
                rows.append(dict(game=g["gameNo"],game_id=g["gameId"],seq=seq,seat=seat,
                                 before_first=not state.finished,actual=actual,action=action,ms=ms,
                                 five=[s for s in g["opponentSeats"] if len(state.hands[s])==5],
                                 reason=trace.get("override",{}).get("reason",trace.get("reason")),
                                 mc=trace.get("monte_carlo",{}).get("status"),errors=errors))
                # The action actually observed on the next turn is the recorded one.
                a._save(actual)
            state.advance(actual)
            prefix.append((seat,key(actual),seat in state.finished))
            if t["handCountAfter"]!={s:len(h) for s,h in state.hands.items()}:
                raise ValueError("Wrong remaining cards")
        ranks = [r["seat"] for r in sorted(g["ranks"],key=lambda r:r["rank"])]
        if not state.over or state.finished!=ranks[:len(state.finished)]:
            raise ValueError("Unexpected final rank order")
        points = state.score()
        if "S" not in agents:
            points = points[::-1]
        if list(points)!=[g["result"]["myPoints"],g["result"]["opponentPoints"]]:
            raise ValueError("Unexpected final score")
        hands = sorted(sorted(cards) for cards in g["initialHands"].values())
        results.append(dict(game=g["gameNo"],stage=g["stage"],side=g["mySide"],points=points,
                            steps=len(prefix),deal=sha256(json.dumps(hands).encode()).hexdigest()))
    loaded = {}
    for name,module in list(sys.modules.items()):
        file = getattr(module,"__file__",None)
        if file and name!="__main__" and (name+".py" in files or
                name.startswith(("vendor.danlm.", "review."))):
            loaded[name] = Path(file).resolve().relative_to(root).as_posix()
    for k in ("agent","rules","counter_model","danlm_policy","review.replay_export","review.debug1_branches"):
        if k not in loaded:
            raise ValueError("Missing module "+k)
    if source(root)!=files:
        raise ValueError("Files changed during replay")
    print(json.dumps(dict(pid=os.getpid(),root=str(root),loaded=loaded,files=files,
                          optimize_tail=getattr(template.model,"optimize_tail",None),
                          summary=summary(rows),games=results,rows=rows),allow_nan=False))


def diff(a,b):
    changes = []
    for x,y in zip(a["rows"],b["rows"],strict=True):
        shared = ("game","game_id","seq","seat","actual","five","before_first")
        if any(x[k]!=y[k] for k in shared):
            raise ValueError("Different replay inputs")
        if key(x["action"])!=key(y["action"]):
            fields = ("action","reason","ms","mc","errors")
            changes.append({**{k:x[k] for k in shared},
                            "left":{k:x[k] for k in fields},"right":{k:y[k] for k in fields}})
    return dict(n=len(changes),before_first=sum(x["before_first"] for x in changes),
                with_five=sum(bool(x["five"]) for x in changes),changes=changes)


def run(other,archive):
    raw = json.loads(archive.read_bytes())
    checksum = digest(archive)
    result = {}
    for label,tree in (("original",ROOT),("claude",other),("claude_without_tail",other)):
        cmd = [sys.executable,"-B","-s","-P","-X","utf8",str(HERE),"--worker",str(tree),
               "--archive",str(archive)]
        if label=="claude_without_tail":
            cmd.append("--no-tail")
        env = dict(os.environ,PYTHONHASHSEED="0",PYTHONPATH="",PYTHONDONTWRITEBYTECODE="1")
        child = subprocess.run(cmd,cwd=tree,env=env,stdout=subprocess.PIPE,check=True)
        value = json.loads(child.stdout)
        if result and value["games"]!=result["original"]["games"]:
            raise ValueError("Different scores or deals")
        if checksum!=digest(archive):
            raise ValueError("Changed replay")
        print(label,value["summary"],flush=True)
        result[label]=value
    games = result["original"]["games"]
    return dict(archive=archive.relative_to(ROOT).as_posix(),sha256=checksum,
                script_sha256=digest(HERE),generated_at=raw["generatedAt"],hash_seed=0,
                matches=len(raw["matches"]),games=len(games),unique_deals=len({g["deal"] for g in games}),
                series_sizes=Counter(len(m["games"]) for m in raw["matches"]),
                original_vs_claude=diff(result["original"],result["claude"]),
                original_vs_no_tail=diff(result["original"],result["claude_without_tail"]),
                no_tail_vs_claude=diff(result["claude_without_tail"],result["claude"]),
                note="Each worker gets recorded prefixes and an 850 ms decision budget. In-process elapsed time excludes model loading, network and replay driver. Recorded scores are checked, never reassigned to proposed actions.",
                versions=result)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--other",type=Path,default=Path("D:/code/guandan_agents"))
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--output",type=Path,default=HERE.with_suffix(".json"))
    parser.add_argument("--worker",type=Path)
    parser.add_argument("--no-tail",action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker.resolve(),args.archive.resolve(),args.no_tail)
    else:
        if args.output.exists():
            parser.error("Select an unused output filename")
        archive = args.archive or max((ROOT/"export").rglob("matches.json"),
                                     key=lambda f:json.loads(f.read_bytes())["generatedAt"])
        report = run(args.other.resolve(),archive.resolve())
        with args.output.open("x",encoding="utf8") as out:
            json.dump(report,out,allow_nan=False)
        print(report["original_vs_claude"]["n"],report["original_vs_no_tail"]["n"])
