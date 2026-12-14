"""Post-match, paired single-action interventions for proposed ordinary bomb draws."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_pressure as test
from rules import PARTNER, beats, classify, generate


def branch(hands, number, prefix, actor, move):
    agents, state = test.players(""), test.ReplayState(hands)
    for action in prefix:
        req = dict(state.request(), game_no=number)
        test.observed_action(req, agents[state.seat], action)
        state.advance(action)
    if state.seat != actor or state.finished:
        raise ValueError("Mismatched or settled prefix")
    calls = Counter()
    turns, details, opportunities = [], [], []
    while not state.finished:
        s, owner = state.seat, state.owner
        req = dict(state.request(), game_no=number)
        if not turns:
            action = move
            test.observed_action(req, agents[s], action)
        else:
            trace = {}
            start = perf_counter()
            action = agents[s].act(req, trace)
            test.count_call(calls, trace, (perf_counter()-start)*1000, False)
        played = action["action"] == "play"
        m = classify(action["cards"],action.get("wildcard")) if played else None
        # Label only rivals who actually saw the root move as their target.
        # Retrospective hands are inspected after their action, outside the policy.
        if 1 <= len(turns) <= 3 and owner == actor and s not in (actor,PARTNER[actor]):
            legal = [x for x in generate(state.hands[s],variants=None) if beats(x,state.target)]
            opportunities.append(dict(seat=s, bomb=any(x.tier > 1 for x in legal),
                                      plain=any(x.tier == 1 for x in legal),
                                      used=bool(m and m.tier > 1)))
        mate_left = len(state.hands[PARTNER[s]])
        state.advance(action)
        turns.append(test.Turn(s, owner, mate_left, played=played,
                               bomb=bool(m and m.tier > 1),out=not state.hands[s]))
        details.append(dict(left=len(state.hands[s]),kind=m.kind if played else "PASS",
                            reason="draw_bomb" if len(turns)==1 else "model", action=action))
    event = next(test.ordinary_events(turns,details,state.finished[0]))
    if event["step"] != 1:
        raise ValueError("Expected a non-finishing ordinary intervention")
    for k in ("step","reply","settled"):
        event[k] += len(prefix)
    if any(x["used"] for x in opportunities) != (event["outcome"] == "bomb_cut"):
        raise ValueError("Direct bomb attribution differs from the observed response")
    return dict(event, first_seat=state.finished[0], calls=dict(calls),opportunities=opportunities)


def probe(task):
    seed, saved = task
    side, number = saved["side"], 1_000_001 + seed
    hands = test.chain.deal(seed)
    rerun, turns, details, _ = test.game(hands, number, side, False)
    def counts(row):
        return {key:value for key,value in row["calls"]["candidate"].items()
                if key.startswith("proposal_draw_bomb_")}
    checks = {key:rerun[key]==saved[key] for key in ("finishers","points","baseline_points","ordinary","race")}
    checks["proposal_counts"] = counts(rerun) == counts(saved)
    rows = []
    for i, d in enumerate(details):
        log = d.get("pressure") or {}
        if log.get("intent") != "draw_bomb":
            continue
        t = turns[i]
        if t.seat not in side or not t.before_first:
            raise ValueError("Unexpected proposal")
        branches = {key:branch(hands,number,[x["action"] for x in details[:i]],t.seat,log[key]["action"])
                    for key in ("proposal","original")}
        a,b = branches.values()
        trial = log.get("trial",{})
        net = trial.get("gained",0) - trial.get("lost",0) if trial else None
        held = trial["held_gained"] - trial["held_lost"] if "held_gained" in trial else None
        rows.append(dict(seed=seed,side=side,step=i+1,seat=t.seat,accepted=d["reason"]=="draw_bomb",
                         reason=log["reason"],pressure=log,net=net,held_net=held,
                         held_minus_regular=held-net if held is not None else None,
                         flip=test.chain.flip(t.seat,a["first_seat"],b["first_seat"]),**branches))
    return dict(seed=seed,side=side,expected=counts(saved),actual=counts(rerun),checks=checks,rows=rows)


def summary(rows):
    result = dict(n=len(rows),flips=dict(Counter(r["flip"] for r in rows)))
    result["net_first"] = result["flips"].get("gained",0)-result["flips"].get("lost",0)
    result["direct_bombs"] = dict.fromkeys(("neither","both","only_proposal","only_original"),0)
    for r in rows:
        a,b = (r[k]["outcome"]=="bomb_cut" for k in ("proposal","original"))
        which = ("neither","only_proposal","only_original","both")[int(a)+2*int(b)]
        result["direct_bombs"][which] += 1
    trials = [r["pressure"]["trial"] for r in rows if r["held_net"] is not None]
    result["trials"] = {k:sum(t[k] for t in trials) for k in (
        "pairs","candidate_first","alternative_first","gained","lost","held_gained","held_lost",
        "held_candidate_first","held_alternative_first")}
    result["held_diff"] = dict(Counter("lower" if r["held_minus_regular"] < 0 else
                                      "higher" if r["held_minus_regular"] > 0 else "same"
                                      for r in rows if r["held_net"] is not None))
    for key in ("proposal","original"):
        c, calls, chances = Counter(),Counter(),Counter()
        for r in rows:
            test.record(c,r[key])
            calls.update(r[key]["calls"])
            replies = r[key].get("opportunities",[])
            chances["plays_with_bomb_available"] += any(x["bomb"] for x in replies)
            for x in replies:
                if x["bomb"]:
                    label = "bomb_and_plain" if x["plain"] else "bomb_only"
                    chances[label] += 1
                    chances[label+"_used"] += x["used"]
        result[key] = dict(test.rates(c),calls=dict(calls),opportunities=dict(chances))
    return result


def run(path, workers=2):
    content = path.read_bytes()
    source = json.loads(content)
    if not source["complete"] or source["mirror"] or source["hash_seed"]!="0" or os.getenv("PYTHONHASHSEED")!="0":
        raise ValueError("Require a complete non-mirror comparison with PYTHONHASHSEED=0")
    if source["source_sha256"] != test.fingerprints():
        raise ValueError("Comparison sources have changed")
    tasks = [(r["seed"],g) for r in source["results"] for g in r["games"]
             if g["calls"]["candidate"].get("proposal_draw_bomb_count",0)>0]
    with ProcessPoolExecutor(workers, initializer=test.setup,initargs=(source["budget_seconds"],)) as pool:
        matches = list(pool.map(probe,tasks))
    rows = [r for m in matches for r in m.pop("rows")]
    mismatch = [m for m in matches if not all(m["checks"].values())]
    expected = sum(m["expected"]["proposal_draw_bomb_count"] for m in matches)
    covered = sum(min(m["expected"]["proposal_draw_bomb_count"],m["actual"].get("proposal_draw_bomb_count",0))
                  for m in matches)
    if source["source_sha256"] != test.fingerprints() or path.read_bytes() != content:
        raise ValueError("Source or comparison changed while probing")
    return dict(input=path.name, input_sha256=sha256(content).hexdigest(),source_sha256={
                **source["source_sha256"],"review/probe_draw.py":sha256(Path(__file__).read_bytes()).hexdigest()},
                protocol=["One pair per rerun draw_bomb proposal, including rejected moves. Both branches "
                          "use the same rerun prefix and old policy for all subsequent turns up to first exit.",
                          "Direct bomb means the next non-pass play is an enemy bomb. Control is the next "
                          "free lead or earlier first exit. Held metrics are internal paired simulations, "
                          "not additional measured games. Repeated proposals within games are correlated.",
                          "plays_with_bomb_available counts root plays facing any legal direct rival bomb. "
                          "bomb_only and bomb_and_plain count individual rival turns before the first reply.",
                          "Coverage compares proposal counts within each seed and side. Original input has "
                          "no step labels for rejected proposals. Checks compare saved observable summaries."],
                coverage=dict(games=len(tasks),matched_games=len(tasks)-len(mismatch),expected=expected,
                              rerun=len(rows),covered=covered,rate=covered/expected if expected else None),
                mismatches=mismatch,summary=summary(rows),by_status={
                    k:summary([r for r in rows if r["accepted"]==v]) for k,v in (("accepted",True),("rejected",False))},
                by_reason={k:summary([r for r in rows if r["reason"]==k]) for k in sorted({r["reason"] for r in rows})},
                events=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"review"/"pressure_final.json")
    parser.add_argument("--output",type=Path,default=ROOT/"review"/"pressure_draw_probe.json")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    result=run(args.input,args.workers)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps([result["coverage"],result["summary"]]))
