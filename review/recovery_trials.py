"""Replay every contested single to a one-card partner from archived public prefixes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import handoff_trials as trial
from review.debug1_branches import ReplayState, observed_action
from review.replay_export import signature
from rules import PARTNER


def fingerprints():
    hashes = trial.fingerprints()
    for name in ("recovery.py", "review/recovery_trials.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def eligible(state, prefix):
    """Select by public history and counts, independently of any recorded policy trace."""
    actor = state.seat
    mate = PARTNER[actor]
    if (state.finished or len(prefix)<4 or len(state.hands[mate])!=1
            or state.owner in (None,actor,mate)):
        return False
    lead, middle, partner, last = prefix[-4:]
    return (lead["seat"]==actor and lead["lead"] and len(lead["action"].get("cards") or ())==1
            and partner["seat"]==mate and partner["action"]["action"]=="pass"
            and any(t["seat"]==state.owner and t["action"]["action"]=="play" for t in (middle,last)))


def players():
    agents = trial.players()
    for agent in agents.values():
        if not hasattr(agent.model,"optimize_recovery"):
            raise ValueError("Need the independent recovery switch")
        agent.model.optimize_handoff = True
        agent.model.optimize_recovery = False
    return agents


def probe(agent, state, number, prefix, stats, enabled):
    # Never mutate the archive observer or carry a decision into another arm.
    copy = trial.clone(agent)
    copy.model.optimize_recovery = enabled
    action, log = trial.decide(copy,state,number,prefix,[],stats,handoff=True)
    tr = log["trace"] if log else {}
    if tr and tr["mode"]!="recover":
        raise ValueError("Expected a recovery consultation")
    if tr.get("candidates") and (tr.get("recovery_policy")=="paired_head")!=enabled:
        raise ValueError("Wrong recovery policy at an evaluated decision")
    return action,log


def continuation(state, agents, number, prefix, forced, stats):
    """Only the current action varies. All four seats then use the same V3 policy."""
    sim = deepcopy(state)
    copies = {s:trial.clone(a) for s,a in agents.items()}
    actor = copies[sim.seat]
    observed_action(dict(sim.request(),game_no=number),actor,deepcopy(forced))
    trial.delivery.verify(actor,prefix,[])
    path = []
    trial.feed.append_turn(sim,path,forced)
    while not sim.finished:
        agent = copies[sim.seat]
        if agent.model.optimize_recovery:
            raise ValueError("The candidate policy leaked into the continuation")
        action,_ = trial.decide(agent,sim,number,prefix,path,stats,handoff=True)
        trial.feed.append_turn(sim,path,action)
    return path


def options(old,new,old_info,new_info):
    """Union both shortlists and actual choices. Score each physical action just once."""
    rows = []
    def index(action):
        for i,r in enumerate(rows):
            if signature(r["action"])==signature(action):
                return i
        rows.append(dict(action=action))
        return len(rows)-1
    before,after = index(old),index(new)
    for arm,tr in (("v3",old_info),("v4",new_info)):
        for candidate in tr.get("candidates",()):
            row = rows[index(candidate["action"])]
            p = candidate.get("head_rate") if arm=="v4" else None
            if p is None:
                p = candidate["head"]/tr["samples"]
            if not 0 <= p <= 1 or arm in row:
                raise ValueError("Invalid or duplicate candidate forecast")
            row[arm] = p
    return rows,before,after


def compare(seed,state,agents,prefix,stats):
    actor = state.seat
    number = seed+1_000_001
    old,a = probe(agents[actor],state,number,prefix,stats,False)
    new,b = probe(agents[actor],state,number,prefix,stats,True)
    info = [log["trace"] if log else {} for log in (a,b)]
    rows,i,j = options(old,new,*info)
    source = "same"
    if i!=j:
        source = {"v2_only":"v3_only","v3_only":"v4_only","both_different":"both",
                  "unpaired":"upstream"}[trial.attribution(old,new,a,b)]
        if any(t.get("reason")=="budget" for t in info):
            source = "budget"
    # Only the referee needs the actual partner card to distinguish a true
    # interception from an already unreachable offer. Both forecasts are frozen.
    last, = state.hands[PARTNER[actor]]
    for row in rows:
        path = continuation(state,agents,number,prefix,row["action"],stats)
        row.update(path=path,outcome=trial.delivery.metrics(prefix[-4:]+path,last))
    control = rows[i]["outcome"]
    for row in rows:
        out = row["outcome"]
        row["head_delta"] = int(out["team_first"])-int(control["team_first"])
        row["control_delta"] = int(out["trick_control"])-int(control["trick_control"])
    return dict(seed=seed,step=state.seq,seat=actor,lead_step=state.seq-4,
                prefix_sha256=sha256(json.dumps(prefix,sort_keys=True).encode()).hexdigest(),
                opening=prefix[-4:],counts={s:len(h) for s,h in state.hands.items()},
                denied=control["denied"],actual_partner=last,owner=state.owner,
                source=source,old_index=i,new_index=j,options=rows,v3=info[0],v4=info[1])


def replay(task):
    seed,path = task
    state,agents = ReplayState(trial.feed.deal(seed)),players()
    prefix,cases,stats = [],[],Counter()
    for t in path:
        if state.finished:
            break   # A full game archive may also contain placement play.
        if (t["step"],t["seat"],t["lead"])!=(state.seq,state.seat,state.owner is None):
            raise ValueError(f"Invalid public prefix at {seed}/{state.seq}")
        if eligible(state,prefix):
            cases.append(compare(seed,state,agents,prefix,stats))
        agent = agents[state.seat]
        observed_action(dict(state.request(),game_no=seed+1_000_001),agent,deepcopy(t["action"]))
        trial.delivery.verify(agent,prefix,[])
        trial.feed.append_turn(state,prefix,t["action"])
    if not state.finished:
        raise ValueError(f"Truncated path for {seed}")
    return cases,stats


def calibration(cases):
    # Average within decision, then within deal, so a long game or larger
    # candidate menu does not dominate the comparison.
    errors = defaultdict(list)
    count = 0
    for case in cases:
        common = [r for r in case["options"] if "v3" in r and "v4" in r]
        if len(common)<2:
            continue
        count += len(common)
        errors[case["seed"]].append(tuple(
            mean((r[arm]-r["outcome"]["team_first"])**2 for r in common) for arm in ("v3","v4")))
    result = dict(deals=len(errors),events=sum(map(len,errors.values())),common_actions=count)
    if errors:
        loss = [tuple(map(mean,zip(*group))) for group in errors.values()]
        delta = [b-a for a,b in loss]
        v3,v4 = map(mean,zip(*loss))
        result.update(v3_brier=v3,v4_brier=v4,delta=mean(delta),
                      paired_se=stdev(delta)/len(delta)**.5 if len(delta)>1 else None)
    return result


def summary(cases):
    choices = [(c["options"][c["old_index"]],c["options"][c["new_index"]]) for c in cases]
    data = dict(events=len(cases),deals=len({c["seed"] for c in cases}),
                changed=sum(a is not b for a,b in choices),
                multiple=sum(len(c["options"])>1 for c in cases),
                sources=Counter(c["source"] for c in cases),calibration=calibration(cases))
    for key in ("team_first","trick_control","partner_first","retook_control","response_bomb"):
        before,after = ([int(pair[i]["outcome"][key]) for pair in choices] for i in (0,1))
        diff = Counter(b-a for a,b in zip(before,after))
        data[key] = dict(v3=sum(before),v4=sum(after),gain=diff[1],loss=diff[-1])
    for arm in ("v3","v4"):
        data[arm] = dict(consulted=sum(bool(c[arm]) for c in cases),
                         compared=sum(len(c[arm].get("candidates",()))>1 for c in cases),
                         reasons=Counter(c[arm].get("reason","skipped") for c in cases))
    data["control_gain_head_loss"] = sum(b["control_delta"]>0 and b["head_delta"]<0 for _,b in choices)
    # If V3 skipped simulation, its chosen action still belongs to its menu.
    added_pass = [c for c in cases if any(
        r["action"]["action"]=="pass" and "v4" in r and "v3" not in r and i!=c["old_index"]
        for i,r in enumerate(c["options"]))]
    data["pass_added"] = len(added_pass)
    data["pass_added_chosen"] = sum(c["options"][c["new_index"]]["action"]["action"]=="pass"
                                    for c in added_pass)
    data["alternative_control_gain_head_loss"] = sum(
        any(r["control_delta"]>0 and r["head_delta"]<0 for r in c["options"]) for c in cases)
    return data


def inputs(paths):
    seen,tasks,archives = set(),[],[]
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        rows = data["results"]
        seeds = {r["seed"] for r in rows}
        if (not rows or data.get("replay_of") or data.get("complete") is False
                or len(rows)!=data.get("summary",{}).get("deals",len(rows))
                or seen & seeds or len(seeds)!=len(rows)):
            raise ValueError("Expected distinct natural deals from complete archives")
        seen.update(seeds)
        selected = [(r["seed"],r["baseline_path"]) for r in rows if r["baseline_path"] is not None]
        tasks.extend(selected)
        archives.append(dict(name=path.name,sha256=sha256(raw).hexdigest(),
                             deals=len(rows),paths=len(selected)))
    return tasks,archives


def run(args):
    start = perf_counter()
    hashes = fingerprints()
    tasks,archives = inputs(args.input)
    cases,stats = [],Counter()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=trial.feed.policy.setup,
                             initargs=(args.budget,)) as pool:
        for i,(items,counts) in enumerate(pool.map(replay,tasks),1):
            cases.extend(items)
            peak = max(stats["peak_ms"],counts["peak_ms"])
            stats.update(counts)
            stats["peak_ms"] = peak
            if i%50==0 or i==len(tasks):
                print(i,len(tasks),"paths",len(cases),"events",round(perf_counter()-start,2),"s",flush=True)
    if hashes!=fingerprints() or any(sha256(path.read_bytes()).hexdigest()!=info["sha256"]
                                       for path,info in zip(args.input,archives)):
        raise RuntimeError("Inputs changed during replay")
    paired = [c for c in cases if c["source"] not in ("upstream","budget")]
    first = {}
    for case in paired:
        first.setdefault(case["seed"],case)
    return dict(inputs=archives,source_sha256=hashes,budget_seconds=args.budget,workers=args.workers,
                elapsed_seconds=round(perf_counter()-start,2),hash_seed=0,stats=stats,
                definitions=[
                    "All archived lead singles followed by partner passing on one and the sender facing a rival. No consultation or legal alternative is required.",
                    "V3 and V4 use identical observed prefixes. Force each distinct shortlisted or selected action, then continue with V3 for all seats to first place.",
                    "Paired excludes changed actions after budget exhaustion or where the recovery override did not start from the same incumbent. First per deal takes the first paired response.",
                    "Denied requires a reachable lead stopped by the intervening player. Trick control includes a team exit or winning the next lead.",
                    "Calibration is mean squared team-first error for common candidate menus of size >=2. Average by action within decision, then decision within deal, then deal. V4 uses head_rate when present.",
                    "Alternative trade-offs are hindsight diagnostics. Multiple decisions on one deal overlap. No hidden hand or continuation is an agent input."
                ],all=summary(cases),paired=summary(paired),first_per_deal=summary(list(first.values())),
                denied=summary([c for c in paired if c["denied"]]),
                changed=summary([c for c in paired if c["source"]!="same"]),cases=cases)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--budget",type=float,default=.85)
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED")!="0" or not 1<=args.workers<=4 or not isfinite(args.budget) or args.budget<=0:
        parser.error("Require PYTHONHASHSEED=0, 1-4 workers, and positive budget")
    if args.output.exists():
        parser.error("Choose an unused output path")
    report = run(args)
    with args.output.open("x",encoding="utf8") as output:
        output.write(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(report["paired"],report["stats"])
