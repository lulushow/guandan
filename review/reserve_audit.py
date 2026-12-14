"""Audit historical first divergences attributed to reserve_guard, using baseline prefixes."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Agent
from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from rules import RANKS, SEATS, classify, generate, rank, table_target, validate

SOURCES = [Path(__file__).with_name(f"phase2_acceptance{s}.json") for s in ("", "_2")]
UNIT = {r:1 << (i * 5) for i,r in enumerate((*RANKS,"H2"))}
GUARD = 16 * sum(UNIT.values())


def ranks(cards):
    return tuple("H2" if c=="H2" else rank(c) for c in cards)


def code(cards):
    return sum(UNIT[c] for c in ranks(cards))


def strength(m):
    return (m.tier,m.n,m.main,m.suit)


def layout(hand, first, second):
    """Full physical enumeration, then rank-based exact partition for free leads."""
    moves = generate(hand, variants=None)
    groups = {code(m.cards):tuple(sorted(ranks(m.cards))) for m in moves}
    by_rank = {u:sorted((v for v in groups if v & (15*u)), key=lambda v:(-len(groups[v]),v))
               for u in UNIT.values()}
    pivots = sorted(UNIT.values(),key=lambda u:len(by_rank[u]))
    choice = {}

    @lru_cache(None)
    def solve(state):
        if not state:
            return 0,0
        pivot = next(u for u in pivots if state & (15*u))
        optimum = 28,28
        for part in by_rank[pivot]:
            if ((state | GUARD)-part) & GUARD != GUARD:
                continue
            t,s = solve(state-part)
            cost = (t+1, s+int(len(groups[part])==1))
            if cost < optimum:
                optimum = cost
                choice[state] = part
        return optimum

    def line(state):
        path=[]
        while state:
            part=choice[state]
            path.append(" ".join(groups[part]))
            state -= part
        return path

    def evaluate(action):
        left = list((Counter(hand)-Counter(action.get("cards",()))).elements())
        state = code(left)
        turns,singles = solve(state)
        # When a natural flush card is played a wildcard can replace it.
        # The full hand generator may have preferred the original natural suit.
        bombs = [m for m in generate(left,variants=None) if m.tier>1]
        best = max(map(strength,bombs),default=None)
        locked = None
        if best is not None:
            cost,m = min(((solve(state-code(m.cards)),m) for m in bombs if strength(m)==best),key=lambda x:x[0])
            locked = dict(action=m.response(),turns=cost[0]+1,singles=cost[1],
                          line=line(state-code(m.cards)))
        count=Counter(ranks(left))
        return dict(action=action,hand_left=left,turns=turns,singles=singles,line=line(state),
                    pairs=sum(k==2 for k in count.values()), triples=sum(k==3 for k in count.values()),
                    loose=sum(k==1 for k in count.values()),strongest=best,locked=locked)
    info = [evaluate(action) for action in (first,second)]
    solve.cache_clear()
    return max(strength(m) for m in moves if m.tier>1),*info


def play(a,req):
    trace={}
    action=a.act(req,trace)
    if (trace.get("fallback_reason") or trace.get("truncated") or trace.get("generation_budget_reached")
            or not a.model.history.complete or len(a.model.history.events)!=req["seq"]-1):
        raise ValueError((req["game_no"],req["seq"],"incomplete"))
    a.callback(dict({k:req[k] for k in ("round","stage","game_no","seq","seat")},success=True,reason=None))
    return action,trace


def position(template, row):
    old,new=sorted(row["first_difference"],key=lambda d:d["version"])
    assert old["version"]=="A" and new["version"]=="B" and new["reason"]=="reserve_guard"
    assert (old["step"],old["seat"])==(new["step"],new["seat"])
    seed=row["seed"]
    state=ReplayState(deal(seed))
    agents={s:deepcopy(template,{id(template.model.net):template.model.net}) for s in SEATS}
    assert len({id(a.model.history) for a in agents.values()})==4
    prefix=[]
    while True:
        seat=state.seat
        req=dict(state.request(),stage="R1",round=1,game_no=seed*2+int(seat in "EW"))
        action,trace=play(agents[seat],req)
        if state.seq==old["step"]:
            break
        prefix.append([seat,action])
        state.advance(action)
    assert not state.finished and seat==old["seat"]
    assert action==old["action"],(seed,seat,state.seq,action,old["action"])
    hand=req["hand"]
    target,owner=table_target(req["current_trick"])
    assert all(not validate(hand,t["action"],target) for t in (old,new))
    assert len(hand)==27-sum(len(a.get("cards",())) for s,a in prefix if s==seat)
    before,a,b=layout(hand,old["action"],new["action"])
    assert (a["strongest"] or (0,))[:2] < before[:2], (seed,before,a["strongest"],hand)
    assert (b["strongest"] or (0,))[:2] >= before[:2], (seed,before,b["strongest"],hand)
    x=classify(action["cards"],action.get("wildcard"))
    alt=new["action"]
    y=classify(alt["cards"],alt.get("wildcard")) if alt["action"]=="play" else None
    assert not y or x.kind==y.kind
    category = ("pass" if not y else "suit_only" if Counter(ranks(x.cards))==Counter(ranks(y.cards))
                else "higher" if y.main>x.main else "lower" if y.main<x.main else "same_main")
    heads=sum((g["points"]["B"]>0)-(g["points"]["A"]>0) for g in row["games"])
    score=sum(g["points"]["B"]-g["points"]["A"] for g in row["games"])
    assert heads in (-2,0,2)
    tags=[]
    if (b["turns"],b["singles"])>(a["turns"],a["singles"]):
        tags.append("worse_unrestricted")
    if (b["locked"]["turns"],b["locked"]["singles"])>(b["turns"],b["singles"]):
        tags.append("reserve_conflict")
    if (b["locked"]["turns"],b["locked"]["singles"])>(a["turns"],a["singles"]):
        tags.append("worse_locked_vs_A")
    if b["loose"]>a["loose"]:
        tags.append("more_loose_ranks")
    if y and y.main>x.main+2:
        tags.append("raise_three_plus")
    if category=="suit_only":
        assert (a["turns"],a["singles"])==(b["turns"],b["singles"])
    if owner is None:
        tags.append("lead")
    if not target or target.tier==1:
        tags.append("ordinary")
    return dict(seed=seed,step=state.seq,seat=seat,category=category,tags=tags,
                kind=x.kind,main_A=x.main,main_B=y.main if y else None,
                target=target.response() if target else None,owner=owner,
                hand=hand,counts={s:len(state.hands[s]) for s in SEATS},before=before,
                A=a,B=b,prefix=prefix,head_pair=heads//2,points_delta=score,
                archived_outcomes=[dict(south=g["south"],first=g["first"],points=g["points"]) for g in row["games"]],
                replayed_top=trace.get("top_candidates"))


def summary(rows):
    return dict(deals=len(rows),head_gain=sum(r["head_pair"]>0 for r in rows),
                head_loss=sum(r["head_pair"]<0 for r in rows),
                points_B_minus_A=sum(r["points_delta"] for r in rows),
                lower_points=sum(r["points_delta"]<0 for r in rows),
                higher_points=sum(r["points_delta"]>0 for r in rows))


def main():
    import torch
    torch.set_num_threads(1)
    assert os.environ["PYTHONHASHSEED"]=="0"
    template=Agent(.85,"danlm")
    template.model.optimize_phase2=False
    inputs={p.name:sha256(p.read_bytes()).hexdigest() for p in SOURCES}
    rows=[]
    for path in SOURCES:
        source=json.loads(path.read_bytes())
        assert source["hash_seed"]==0 and source["stage"]=="R1" and not source["mirror"]
        for row in source["results"]:
            if any(x["reason"]=="reserve_guard" for x in row["first_difference"] or []):
                r=position(template,row)
                rows.append(r)
                if r["head_pair"]<0:
                    print(r["seed"],r["step"],r["tags"],flush=True)
    assert len(rows)==len({r["seed"] for r in rows})==66
    assert inputs=={p.name:sha256(p.read_bytes()).hexdigest() for p in SOURCES}
    tags=sorted({t for r in rows for t in r["tags"]})
    subsets={k:summary([r for r in rows if r["category"]==k]) for k in sorted({r["category"] for r in rows})}
    for t in tags:
        subsets[t]=summary([r for r in rows if t in r["tags"]])
    out=dict(summary=summary(rows),subsets=subsets,inputs=inputs,rows=rows,
        definitions=[
        "Selection: the first divergent action in the archived paired games was attributed to B reserve_guard. Paired outcomes are from the archives, not rerun.",
        "Prefixes are reconstructed with four distinct agents using only their requests, phase2 off. Every reconstructed A root matches the stored action and both roots are legal. The source archives contain no prefix hashes, so common-prefix identity cannot be proved.",
        "Gameplay never sees hidden cards. The block after each root is assessed only from the actor's own hand. No opponent continuation is inferred.",
        "head_pair = +1 when B won both legs, -1 when A won both legs, 0 when split. points_delta is the total B minus A over both legs. Subsequent strategy differences can affect these outcomes.",
        "Free-lead partitions minimize remaining turns then singleton plays. A locked partition must include one highest-strength bomb from that remainder. They do not model actual regain of lead.",
        "A suit_only substitution changes physical suits without changing ranks or H2 consumption. A same_main substitution keeps main strength but changes other ranks or H2. Strength is (tier, count, power, suit).",
        "Subsets overlap except for the five action categories. Each rank-only line lists natural ranks with H2 separate, without a specified lead order. replayed_top is the reconstructed A policy diagnostic."])
    with Path(__file__).with_suffix(".json").open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print(out["summary"],out["subsets"])


if __name__=="__main__":
    main()

