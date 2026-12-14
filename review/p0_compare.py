"""Paired R1 ablation of joint hidden-hand and counter-bomb inference in one source tree."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
sys.path.insert(0,str(ROOT))
from review import versions_duel as duel


def sources():
    paths = [p for glob in ("*.py","vendor/**/*.py","models/*.json","models/**/*.pt") for p in ROOT.glob(glob)]
    paths.extend(SCRIPT.with_name(name+".py") for name in
                 ("versions_duel","p0_compare","debug1_branches","evaluate_head"))
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}


def bot(enabled):
    import torch
    from agent import Agent
    torch.set_num_threads(1)
    template = Agent(.85,"danlm")
    for name in ("agent","rules","danlm_policy","counter_model","mc_rollout"):
        if Path(sys.modules[name].__file__).resolve().parent!=ROOT:
            raise RuntimeError(f"Unexpected source for {name}")
    if not hasattr(template.model,"optimize_tail"):
        raise ValueError("Missing optimize_tail option")
    template.model.optimize_tail = enabled
    print(json.dumps(dict(pid=os.getpid(),tail=enabled,torch=str(torch.__version__))),flush=True)
    actor = None
    for line in sys.stdin:
        req = json.loads(line)
        if req=="reset":
            a = deepcopy(template,{id(template.model.net):template.model.net})
            actor = None
            continue
        if actor not in (None,req["seat"]) or req["stage"]!="R1" or req["round"]!=1:
            raise RuntimeError("Expected one R1 seat per interpreter per game")
        actor,trace = req["seat"],{}
        start = perf_counter()
        move = a.act(req,trace)
        elapsed = round((perf_counter()-start)*1000,4)
        fired = trace.get("five_card_samples") or 0
        if (not enabled and fired) or a.model.optimize_tail!=enabled:
            raise ValueError("Control arm used the five-card sampler")
        if not a.model.history.complete or trace.get("history_events")!=req["seq"]-1:
            raise ValueError("Incomplete observation history")
        a.callback(dict({k:req[k] for k in ("round","stage","game_no","seq","seat")},
                        success=True,reason=None))
        cuts = [k for k in ("monte_carlo","handoff","continuation","pressure","support")
                if (trace.get(k) or {}).get("status")=="timeout"
                or (trace.get(k) or {}).get("reason")=="budget"
                or (trace.get(k) or {}).get("timeout")]
        if trace.get("counter_timeout"):
            cuts.append("counter_timeout")
        report = [move,elapsed,(trace.get("override") or {}).get("reason",trace.get("reason")),
                  fired,trace.get("fallback_reason"),
                  bool(trace.get("generation_budget_reached") or trace.get("truncated")),cuts]
        print(json.dumps(report,separators=(",",":")),flush=True)


@contextmanager
def interpreter(enabled):
    env = dict(os.environ,PYTHONHASHSEED="0",PYTHONPATH="",PYTHONDONTWRITEBYTECODE="1")
    child = subprocess.Popen([sys.executable,"-B","-s","-P","-X","utf8","-u",str(SCRIPT),
                              "--bot",str(int(enabled))],cwd=ROOT,env=env,stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE,text=True,encoding="utf8")
    try:
        meta = json.loads(child.stdout.readline())
        if meta["pid"]!=child.pid or meta["tail"]!=enabled:
            raise RuntimeError("Incorrect interpreter setup")
        yield child,meta
    finally:
        child.stdin.close()
        try:
            child.wait(8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()


class SeatPipes:
    """Adapt the two processes per team to the line protocol of versions_duel.game."""
    def __init__(self,bots):
        self.bots = bots
        self.stdin = self

    def write(self,line):
        req = json.loads(line)
        if req=="reset":
            for child in self.bots:
                child.stdin.write(line)
        else:
            child = self.bots[int(req["seat"] in "NW")]
            child.stdin.write(line)
            self.stdout = child.stdout

    def flush(self):
        for child in self.bots:
            child.stdin.flush()


def batch(seeds,mirror):
    from review.evaluate_head import deal
    rows,latencies = [],{"A":[],"B":[]}
    with ExitStack() as stack:
        seats = {k:[stack.enter_context(interpreter(k=="B" and not mirror)) for _ in range(2)] for k in "AB"}
        meta = {k:[m for _,m in seats[k]] for k in seats}
        bots = {k:SeatPipes([child for child,_ in seats[k]]) for k in seats}
        if len({v["pid"] for values in meta.values() for v in values})!=4:
            raise RuntimeError("Seat processes are not independent")
        for seed in seeds:
            games,paths = [],[]
            hands = deal(seed)
            for side in ("AB" if seed%2==0 else "BA"):
                game,path,times = duel.game(hands,seed*2+(side=="B"),side,"R1",bots)
                games.append(game)
                paths.append(path)
                for k in "AB":
                    latencies[k].extend(times[k])
                    calls = game["calls"][k]
                    calls.update(five_card_models=sum(t["tail"] for t in path if t["version"]==k),
                                 over_budget=sum(x>=850 for x in times[k]))
                    calls.update("limit_"+cut for t in path if t["version"]==k for cut in t["limits"])
            diff = next(([a,b] for a,b in zip(*paths) if a["action"]!=b["action"]),None)
            if not diff and len(paths[0])!=len(paths[1]):
                raise RuntimeError("Different trajectory lengths after identical moves")
            rows.append(dict(seed=seed,games=games,first_difference=diff))
            if len(rows)%8==0 or len(rows)==len(seeds):
                print(seeds[0],len(rows),"/",len(seeds),flush=True)
    return rows,latencies,meta


def run(args):
    start = perf_counter()
    code = sources()
    seeds = list(range(args.start,args.start+args.deals))
    rows,latencies,groups = [],{"A":[],"B":[]},[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(batch,seeds[i::args.workers],args.mirror) for i in range(args.workers)]
        for job in tasks:
            part,times,meta = job.result()
            rows.extend(part)
            groups.append(meta)
            for k in "AB":
                latencies[k].extend(times[k])
    if code!=sources():
        raise RuntimeError("Source or weight changed during evaluation")
    rows.sort(key=lambda r:r["seed"])
    summary = duel.summarize(rows,latencies)
    for k in "AB":
        stat = summary["by_version"][k]
        n = len(latencies[k])
        stat.update(p99_ms=sorted(latencies[k])[ceil(.99*n)-1],illegal=0)
        if n!=stat["calls"]["decisions"]:
            raise ValueError("Mismatched number of decisions")
    summary["attribution"] = Counter(
        "limit" if any(t["limits"] for t in d) else "tail" if any(t["tail"] for t in d) else "other"
        for row in rows if (d:=row["first_difference"]))
    return dict(summary=summary,results=rows,hashes=code,groups=groups,stage="R1",
                workers=args.workers,hash_seed=0,start=args.start,mirror=args.mirror,
                elapsed_s=round(perf_counter()-start,2),budget=.85,
                definitions=[
                    "One local interpreter per seat. A disables optimize_tail, B enables joint hidden-hand and counter-bomb inference including the five-card prior unless mirror. Same hands, South leads both games.",
                    "ReplayState.advance validates every move. An illegal move aborts the report. Tail counts the sampled models per act, tail_turns counts decisions using the sampler.",
                    "Paired deltas are B minus A per game. First divergences can reflect limits or timing, not solely the sampler. Limit attribution takes precedence over a five_card_samples flag; other includes counter-bomb model changes.",
                    "Timing is agent.act only, excluding interpreter launch, model loading, IPC and network. This is a local R1 ablation, not a game against the official baseline."])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot",choices=["0","1"])
    parser.add_argument("--start",type=int,default=9460000)
    parser.add_argument("--deals",type=int,default=64)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--mirror",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.bot is not None:
        bot(args.bot=="1")
    else:
        if (not args.output or args.output.exists() or args.start<1 or
                not 1<=args.workers<=min(args.deals,4)):
            parser.error("Use a new output path, positive seeds and deals, and 1 to 4 groups")
        out = run(args)
        with args.output.open("x",encoding="utf8") as f:
            json.dump(out,f,indent=2,allow_nan=False)
        print(out["summary"])
