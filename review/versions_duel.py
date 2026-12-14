"""Offline crossover of two unmodified source trees, with one interpreter per tree."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil, comb, sqrt
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
OTHER = Path("D:/code/guandan_agents")


def hashes(root):
    files = [p for glob in ("*.py","vendor/**/*.py","models/*.json","models/**/*.pt",
                            "review/arena.py","*.pdf") for p in root.glob(glob)]
    return {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in files}


def bot(root):
    sys.path.insert(0,str(root))
    import torch
    from agent import Agent
    torch.set_num_threads(1)
    template = Agent(.85,"danlm")
    template.model.opponents.carry_debug = True
    for name in ("agent","rules","counter_model","danlm_policy","mc_rollout","handoff","recovery"):
        if Path(sys.modules[name].__file__).resolve().parent!=root:
            raise RuntimeError("Unexpected module path: "+name)
    tail = getattr(template.model,"optimize_tail",False)
    if tail:
        import tail_belief
        if Path(tail_belief.__file__).resolve().parent!=root:
            raise RuntimeError("Wrong tail sampler")
        original = tail_belief.schedule
        def count(sizes,n):
            nonlocal fired
            result = original(sizes,n)
            fired += int(result is not None)
            return result
        tail_belief.schedule = count
    print(json.dumps(dict(root=str(root),tail=tail,torch=str(torch.__version__))),flush=True)
    agents = {}
    for line in sys.stdin:
        req = json.loads(line)
        if req=="reset":
            agents.clear()
            continue
        seat = req["seat"]
        if seat not in agents:
            agents[seat] = deepcopy(template,{id(template.model.net):template.model.net})
        agent = agents[seat]
        trace,fired = {},0
        start = perf_counter()
        action = agent.act(req,trace)
        ms = (perf_counter()-start)*1000
        if (not agent.model.history.complete or trace.get("history_events")!=req["seq"]-1):
            raise RuntimeError("Incomplete seat observation")
        agent.callback(dict({k:req[k] for k in ("round","stage","game_no","seq","seat")},
                            success=True,reason=None))
        reason = trace.get("override",{}).get("reason",trace.get("reason"))
        cuts = [k for k in ("monte_carlo","handoff","continuation","pressure","support")
                if (trace.get(k) or {}).get("status")=="timeout"
                or (trace.get(k) or {}).get("reason")=="budget"
                or (trace.get(k) or {}).get("timeout")]
        print(json.dumps([action,round(ms,4),reason,fired,trace.get("fallback_reason"),
                          bool(trace.get("generation_budget_reached") or trace.get("truncated")),cuts],
                         separators=(",",":")),flush=True)


@contextmanager
def interpreter(root):
    env = dict(os.environ,PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1")
    child = subprocess.Popen([sys.executable,"-B","-P","-s","-X","utf8","-u",str(SCRIPT),
                              "--bot",str(root)],cwd=root,env=env,stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE,encoding="utf8",text=True)
    try:
        meta = json.loads(child.stdout.readline())
        if Path(meta["root"])!=root:
            raise RuntimeError("Wrong bot root")
        yield child,meta
    finally:
        child.stdin.close()
        try:
            child.wait(10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()


def game(hands,number,south,stage,bots):
    from review.debug1_branches import ReplayState
    state = ReplayState(hands)
    calls = {"A":Counter(),"B":Counter()}
    times = {"A":[],"B":[]}
    path = []
    for p in bots.values():
        p.stdin.write('"reset"\n')
        p.stdin.flush()
    while not state.over:
        if state.seq>432:
            raise RuntimeError("Excessive turns")
        seat = state.seat
        version = south if seat in "SN" else ("B" if south=="A" else "A")
        p = bots[version]
        req = dict(state.request(),stage=stage,round=int(stage!="DEBUG"),game_no=number)
        p.stdin.write(json.dumps(req,separators=(",",":"))+"\n")
        p.stdin.flush()
        action,ms,reason,active,fallback,cut,limits = json.loads(p.stdout.readline())
        record = calls[version]
        record.update(decisions=1,over2s=int(ms>=2000),fallbacks=int(bool(fallback)),
                      truncated=int(cut),tail_turns=int(active>0),internal_limits=int(bool(limits)))
        if fallback:
            record["fallback_"+fallback]+=1
        times[version].append(ms)
        path.append(dict(step=state.seq,seat=seat,version=version,action=action,reason=reason,
                         tail=active,limits=limits,before_first=not state.finished))
        state.advance(action)  # independent seat, hand, combination and beat checks
    sn,ew = state.score()
    if not (sn+ew in (1,2,3) and sn*ew==0):
        raise AssertionError("Invalid points")
    pts = dict(A=sn,B=ew) if south=="A" else dict(A=ew,B=sn)
    return dict(south=south,steps=len(path),first=state.finished[0],points=pts,calls=calls,
                path_sha256=sha256(json.dumps([t["action"] for t in path]).encode()).hexdigest()),path,times


def run_batch(task):
    from review.evaluate_head import deal
    seeds,stage,other = task
    rows,latencies = [],{"A":[],"B":[]}
    with interpreter(ROOT) as (a,left),interpreter(other) as (b,right):
        for seed in seeds:
            games,paths = [],[]
            hands = deal(seed)
            for side in ("AB" if seed%2==0 else "BA"):
                g,path,times = game(hands,seed*2+(side=="B"),side,stage,{"A":a,"B":b})
                games.append(g)
                paths.append(path)
                for k in latencies:
                    latencies[k].extend(times[k])
            diff = next(([x,y] for x,y in zip(*paths) if x["action"]!=y["action"]),None)
            if not diff and len(paths[0])!=len(paths[1]):
                raise AssertionError("Different round lengths on identical actions")
            rows.append(dict(seed=seed,games=games,first_difference=diff))
            if len(rows)%20==0:
                print("completed",len(rows),"of",len(seeds),"from",seeds[0],flush=True)
    return rows,latencies,[left,right]


def summarize(rows,latencies):
    games = [g for r in rows for g in r["games"]]
    desc = {}
    for k in "AB":
        calls = Counter()
        for g in games:
            calls.update(g["calls"][k])
        times = sorted(latencies[k])
        pts = [g["points"][k] for g in games]
        desc[k] = dict(heads=sum(x>0 for x in pts),points=sum(pts),doubles=pts.count(3),calls=calls,
                       p95_ms=times[ceil(.95*len(times))-1],peak_ms=max(times),mean_ms=statistics.mean(times))
    def paired(metric):
        dif = [sum(metric(g["points"]["B"])-metric(g["points"]["A"]) for g in r["games"]) for r in rows]
        plus,minus = sum(v>0 for v in dif),sum(v<0 for v in dif)
        n = plus+minus
        se = statistics.stdev(dif)/sqrt(len(dif))/2 if len(dif)>1 else None
        p = min(1.,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n)
        return dict(gained=plus,lost=minus,tie=len(rows)-n,mean_B_minus_A=statistics.mean(dif)/2,
                    paired_se=se,sign_test_p=p)
    diff = [r["first_difference"] for r in rows if r["first_difference"]]
    return dict(deals=len(rows),games=len(games),by_version=desc,
                points=paired(int),head=paired(bool),doubles=paired(lambda x:x==3),
                changed_deals=len(diff),changed_before_head=sum(d[0]["before_first"] for d in diff),
                tail_active_at_first_diff=sum(any(t["tail"] for t in d) for d in diff))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bot",type=Path)
    parser.add_argument("--other",type=Path,default=OTHER)
    parser.add_argument("--start",type=int,default=9210000)
    parser.add_argument("--deals",type=int,default=256)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--stage",choices=["R1","DEBUG","R2"],default="R1")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.bot:
        return bot(args.bot.resolve())
    if not args.output or args.output.exists() or not 1<=args.workers<=min(args.deals,6):
        parser.error("Choose a new output file, positive deal count and 1 to 6 workers")
    sys.path.insert(0,str(ROOT))
    from review.evaluate_head import deal
    from review.debug1_branches import ReplayState
    other=args.other.resolve()
    def checks():
        return dict(A=hashes(ROOT),B=hashes(other),script=sha256(SCRIPT.read_bytes()).hexdigest(),
                    referee={name:sha256((ROOT/"review"/name).read_bytes()).hexdigest()
                             for name in ("debug1_branches.py","evaluate_head.py")})
    start=perf_counter()
    frozen=checks()
    if frozen["A"]["rules.py"]!=frozen["B"]["rules.py"]:
        raise RuntimeError("Different rule engines")
    seeds = list(range(args.start,args.start+args.deals))
    rows,latencies=[],{"A":[],"B":[]}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for batch,times,meta in pool.map(run_batch,[(seeds[i::args.workers],args.stage,other)
                                                      for i in range(args.workers)]):
            rows.extend(batch)
            for k in latencies:
                latencies[k].extend(times[k])
    if frozen!=checks():
        raise RuntimeError("Compared files changed during run")
    data=dict(summary=summarize(rows,latencies),results=sorted(rows,key=lambda r:r["seed"]),
              stage=args.stage,budget=.85,workers=args.workers,elapsed=round(perf_counter()-start,2),
              python=platform.python_version(),trees=meta,hashes=frozen)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(data,out,ensure_ascii=False,indent=2,allow_nan=False)
    print(data["summary"])


if __name__=="__main__":
    main()
