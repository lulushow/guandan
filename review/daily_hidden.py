"""Offline multi-policy hidden-card sensitivity checks on paired DEBUG games."""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from chain_risk import make_risk
from counter_model import CounterChoices
from danlm_history import Event
from endgame import public_remainder
from head_rollout import cards
from mc_rollout import _Menu, _deals, _play
from reserve_model import ReserveModel
from review.replay_export import read_export, recorded_action, signature
from rollout_opponent import RolloutOpponent
from rules import SEATS, beats, classify, generate, rank, table_target, validate
from support_play import SupportOpponent
from tail_belief import for_decision, schedule

EXPORT=ROOT/"export/guandan-export-TEAM-2ec89dd62cfb4d22-20261215-004420"
LOG=ROOT/"review/ecs-20261214-debug15-34.log"
OUT=Path(__file__).with_suffix(".json")
INF=float("inf")
# Acted response always first. Additional ranks are legal alternatives from
# the actor's own hand, with any candidates from that step's log also included.
PRIORITY={(32,14):["JJJJ"],(26,54):["K"],(27,39):["TT","JJ"],(22,24):[]}
OTHER={(15,67):["22","22222"],(16,38):["555KK","55555"],(17,47):["-","QQQQ"],
       (18,38):["-","567*9","99955"],(19,33):["44444"],(19,51):["R"],
       (20,50):["JJ","QQQQ"],(20,54):["JJ","99"],(21,43):["-"],
       (22,36):["QQQQ"],(22,38):["999KK","99999"],(23,59):["55555"],(23,61):["KKKK"],
       (24,44):["-","QQQQQ*"],(25,55):["-","JJJJ"],(26,74):["6666"],
       (28,54):["-","TTTT"],(29,49):["4444*"],(30,54):["JJJJ"],(31,27):["-"],
       (33,59):["-","888JJ"],(33,63):["22","K"],(33,67):["K","A"],(33,71):["K"],
       (34,38):["-"],(34,42):["B","R"],
       (16,52):["TTT","TTTJJJ","TTT55","789TJ"],(19,29):["44444"],
       (22,26):["R","99999"],(22,40):["QQQQ"],(22,42):["99999","999KK"],
       (23,65):["KKKK"],(26,58):["6666"],(26,64):["66"],(34,36):["777*","6666","TTTT"]}


def label(m):
    if m is None:
        return "-"
    return "".join("*" if c=="H2" else {"10":"T","RJ":"R","BJ":"B"}.get(rank(c),rank(c)) for c in m.cards)


class Pressure:
    """Stress opponent: always follow in kind, spend bombs under pressure."""
    @staticmethod
    def lead_weight(n,kind):
        return 1.

    @staticmethod
    def rates(n,left,target,plain,bomb):
        if plain:
            return 0.,1.,0.
        if bomb and (n<=8 or left<=9):
            return 0.,0.,1.
        return 1.,0.,0.


def public(no,seq,seat,initial,prefix):
    hand=Counter(initial)
    events=[]
    for i,t in enumerate(prefix,1):
        assert i==t["seq"] and SEATS[(i-1)%4]==t["seat"] and min(t["handCountAfter"].values())>0
        action=recorded_action(t)
        if t["seat"]==seat:
            hand.subtract(action.get("cards",()))
            assert min(hand.values())>=0
        events.append(Event(t["seat"],action,False))
    trick=[dict(e.response,seat=e.seat) for e in events[-3:]]
    req=dict(seq=seq,seat=seat,stage="DEBUG",round=0,game_no=no,level="2",finished=[],
             current_trick=trick,hand=list(hand.elements()))
    counts,pool=public_remainder(req,events)
    return req,events,counts,pool


def roots(req,actual,logged,extras):
    target,_=table_target(req["current_trick"])
    menu=[m for m in generate(req["hand"]) if beats(m,target)]
    moves=[]
    options=[actual]+[x["action"] for x in logged.get("candidates",[])]
    for text in extras:
        if text=="-":
            options.append({"action":"pass"})
        else:
            matches=[m for m in menu if label(m)==text]
            assert matches,(req["game_no"],req["seq"],text)
            options.append(max(matches,key=lambda m:(m.tier,m.main,m.suit)).response())
    for action in options:
        assert not validate(req["hand"],action,target),action
        m=classify(action["cards"],action.get("wildcard")) if action["action"]=="play" else None
        if m not in moves:
            moves.append(m)
    assert len(moves)>=2
    return moves


def policies(req,events,counts,pool,number):
    # Freeze all training at the start of this evaluation window. Neither
    # the opposite leg nor any DEBUG 15-34 record can be in a fitted table.
    reserve,counter,rival=ReserveModel(),CounterChoices(),RolloutOpponent()
    for obj,last in ((reserve,9),(counter,9),(rival,10)):
        obj.games=tuple((n,g) for n,g in obj.games if 0<n<=last)
        assert [n for n,_ in obj.games]==list(range(1,last+1))
        obj.prepare("DEBUG",req["game_no"])
    inferred=make_risk(counter,for_decision(req,True),counts,pool,events,reserve)
    inferred.SAMPLES=number*4
    inferred.plan=schedule(inferred.sizes,inferred.SAMPLES)
    learned=SimpleNamespace(enemies=inferred.enemies,team_model=SupportOpponent(rival,req),counter_choices=counter)
    stress=SimpleNamespace(enemies=inferred.enemies,team_model=Pressure())
    return inferred,{"empirical":learned,"pressure":stress}


def distributions(model,number,seed):
    rng=Random(seed)
    a,b=model.sizes
    values=model.stock[:]
    uniform=[]
    for _ in range(number):
        rng.shuffle(values)
        uniform.append((sum(values[:a]),sum(values[a:a+b])))
    return {"uniform":uniform,"weighted":list(_deals(model,number,Random(seed+1),INF))}


def batch(req,counts,pool,moves,policies,allocations,seed):
    seat=req["seat"]
    own=_Menu(req["hand"],INF)
    target,owner=table_target(req["current_trick"])
    summary={p:[Counter() for _ in moves] for p in policies}
    draws=Random(seed)
    outcomes=sha256()
    unique=set()
    for assignment in allocations:
        assert Counter(c for h in assignment.values() for c in h)==pool
        menus={seat:own,**{s:_Menu(hand,INF) for s,hand in assignment.items()}}
        assert all(counts[s]==len(assignment[s]) for s in assignment)
        unique.add(tuple(menus[s].hand for s in SEATS))
        stream=tuple(draws.random() for _ in range(4*(1+sum(counts.values()))))
        for name,policy in policies.items():
            for j,move in enumerate(moves):
                score,bomb,plain,exit_,control=_play(seat,menus,counts,(),target,owner,move,policy,stream,INF)
                assert score in (-3,-2,-1,1,2,3)
                outcomes.update(bytes([score+3,int(control),int(bomb),int(plain)]))
                if j==0:
                    base=score
                summary[name][j].update(head=score>0,points=max(0,score),against=max(0,-score),
                    double=score==3,head_gained=score>0>base,head_lost=score<0<base,
                    control=control,bomb_cut=bomb,plain_cut=plain,enemy_exit=exit_)
    n=len(allocations)
    for records in summary.values():
        for row in records:
            assert row["head"]-records[0]["head"]==row["head_gained"]-row["head_lost"]
            row.update(head_rate=round(row["head"]/n,5),points_mean=round(row["points"]/n,5),
                       head_delta=round((row["head"]-records[0]["head"])/n,5),
                       points_delta=round((row["points"]-records[0]["points"])/n,5))
    return dict(n=n,unique=len(unique),digest=outcomes.hexdigest(),policies=summary)


def evaluate(game,step,extras,log,number):
    no=game["gameNo"]
    current=game["steps"][step-1]
    assert current["mine"] and not current["violation"] and current["source"]=="AGENT"
    seat=current["seat"]
    prefix=game["steps"][:step-1]
    req,events,counts,pool=public(no,step,seat,game["initialHands"][seat],prefix)
    assert counts==current["handCountBefore"]
    moves=roots(req,recorded_action(current),log,extras)
    model,foes=policies(req,events,counts,pool,number)
    seed=2026121400+no*1000+step
    sets=distributions(model,number,seed)
    stock=sum(model.stock)
    tests={}
    for key,deals in sets.items():
        hands=[]
        for a,b in deals:
            assert not a&b and not (a|b)&~stock
            hands.append(dict(zip((*model.enemies,model.mate),map(cards,(a,b,stock^a^b)))))
        tests[key]=batch(req,counts,pool,moves,foes,hands,seed+2)
    # Only now read the other seats' archived cards for the oracle diagnostic.
    actual={}
    for s in SEATS:
        if s==seat:
            continue
        cards_left=Counter(game["initialHands"][s])
        for t in prefix:
            if t["seat"]==s:
                cards_left.subtract(t["cards"] or ())
        assert min(cards_left.values())>=0
        actual[s]=list(cards_left.elements())
    diagnostic=batch(req,counts,pool,moves,foes,[actual]*min(64,number),seed+3)
    target,owner=table_target(req["current_trick"])
    table=[(key,p,v["policies"][p]) for key,v in tests.items() for p in foes]
    short=[]
    for j,m in enumerate(moves):
        record=dict(label=label(m),action=m.response() if m else {"action":"pass"})
        record.update(head=[rows[j]["head"] for _,_,rows in table],points=[rows[j]["points"] for _,_,rows in table])
        record["all_head_and_points_up"]=all(rows[j]["head"]>rows[0]["head"] and
                rows[j]["points"]>rows[0]["points"] for _,_,rows in table)
        short.append(record)
    print(f"{no}-{step}",[(r["label"],r["head"],r["points"]) for r in short],flush=True)
    return dict(game=no,game_id=game["gameId"],step=step,seat=seat,seed=seed,counts=counts,own=req["hand"],
                target=target.response() if target else None,owner=owner,roots=short,
                online_candidates=log.get("candidates",[]),public=tests,actual_deal_diagnostic=diagnostic,
                archived=game["result"])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--samples",type=int,default=128)
    ap.add_argument("--priority-samples",type=int,default=512)
    ap.add_argument("--priority",action="store_true")
    args=ap.parse_args()
    assert os.environ["PYTHONHASHSEED"]=="0"
    paths=[Path(__file__).resolve(), EXPORT/"matches.json", LOG]
    paths.extend(ROOT/name for name in (
        "rules.py","endgame.py","danlm_history.py","mc_rollout.py","mc_team.py","support_play.py",
        "chain_risk.py","counter_model.py","bomb_belief.py","hold_belief.py","tail_belief.py",
        "head_rollout.py","reserve_model.py","rollout_opponent.py","review/replay_export.py",
        "models/counter_choices.json","models/rollout_opponent.json","models/reserve.json"))
    hashes={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}
    games={g["gameNo"]:g for g in read_export(EXPORT) if 15<=g["gameNo"]<=34}
    assert sorted(games)==list(range(15,35))
    assert all(games[n]["initialHands"]==games[n+1]["initialHands"] for n in range(15,35,2))
    for n,g in games.items():
        assert g["stage"]=="DEBUG" and g["firstSeat"]=="S" and str(g["level"])=="2"
        start=datetime.fromisoformat(g["steps"][0]["at"]).astimezone(timezone(timedelta(hours=8)))
        assert start.date().isoformat()=="2026-12-14"
    logs={}
    for line in LOG.read_text(encoding="utf8").splitlines():
        if "GUANDAN_TRACE " not in line:
            continue
        item=json.loads(line.split("GUANDAN_TRACE ")[-1])
        if item.get("event")=="act" and item.get("stage")=="DEBUG":
            no,seq=item["game_no"],item["seq"]
            if no in games:
                g=games[no]
                step=g["steps"][seq-1]
                assert (no,seq) not in logs and item["game_id"]==g["gameId"] and item["seat"]==step["seat"]
                if step["source"]=="AGENT":
                    assert signature(item["response"])==signature(recorded_action(step))
                    logs[no,seq]=item["decision"].get("monte_carlo",{})
    selected=PRIORITY if args.priority else {**PRIORITY,**OTHER}
    rows=[evaluate(games[n],step,extra,logs.get((n,step),{}),
                   args.priority_samples if (n,step) in PRIORITY else args.samples)
          for (n,step),extra in selected.items()]
    if args.priority:
        return
    assert {r["game"] for r in rows}==set(games)
    for p in paths:
        assert hashes[p.relative_to(ROOT).as_posix()]==sha256(p.read_bytes()).hexdigest(),p
    public_paths=sum(r["public"]["uniform"]["n"]*4*len(r["roots"]) for r in rows)
    retrospective_paths=sum(r["actual_deal_diagnostic"]["n"]*2*len(r["roots"]) for r in rows)
    data=dict(samples=args.samples,priority_samples=args.priority_samples,source_sha256=hashes,
              hashseed=0,roots=sum(len(r["roots"]) for r in rows),situations=len(rows),
              public_paths=public_paths,retrospective_paths=retrospective_paths,
              protocols=[
                "Beijing date 2026-12-14, DEBUG 15-34, 10 shared deals swapped, selected pre-first-exit positions. Overlapping positions and alternate policies are not independent matches.",
                "Own hand + public prefix only. Index 0 = archived action. Alternatives are legal root moves from own hand and/or the matching historical ECS decision log. No other seat's initial cards or later plays inform the root pool, simulated draws, or policies.",
                "Each public allocation redistributes all unseen cards across the two opponents AND partner. Uniform means physical draws without replacement. Weighted uses public passes and plays, reserve odds, the 5-card shape prior, and retained-bomb proposal, systematically resampled from a 4N base pool. Unique counts distinguish faces, not identical physical copies.",
                "Every option sees the same deals and draw streams. Root head/points arrays = uniform empirical, uniform pressure, weighted empirical, weighted pressure. Rates and paired net head gains/losses use one sample per assigned deal. Teams are scored 3/2/1 for the first finisher's team and 0 for the loser.",
                "All rollout decisions use the shared tactical Plan. Empirical rivals use response frequencies and bomb choices frozen to reserve/counter DEBUG 1-9 and rollout DEBUG 1-10. Pressure rivals always reply in kind where possible, otherwise bomb at <=8 own or <=9 leader cards. Long-hand menus are approximations. Neither simulates the live platform exactly.",
                "The actual_deal_diagnostic block uses the sole archived deal only after the public tests are complete, with 64 paired random streams per option and policy. Pressure is deterministic. Diagnostic runs do not count as additional independent deals. Archived outcome is the historical result.",
                "Priority points were selected for investigation, not held out from retrospective analysis. All_head_and_points_up flags raw directional agreement only, not statistical significance."],
              rows=rows)
    OUT.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main()

