"""Retrospective paired changes of a single action on one exported deal, games 19 and 20."""
import json, os, sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from agent import Agent
from rules import classify, SEATS
from review.debug1_branches import ReplayState, observed_action
from review.replay_export import read_export, recorded_action
from review.replay_team import PROFILES

EXPORT = ROOT/'export/guandan-export-TEAM-2ec89dd62cfb4d22-20261214-135156'
OUT = Path(__file__).with_suffix('.json')
FOUR = "C4 D4 D4 H4 S4"
THREE = "D3 H3 H3 S3"
TWO = "C2 D2 S2 S2"
CASES = {
    19: {1:["C3 S3"], 5:["", FOUR], 23:["CK HK SK CA DA HA"],
         33:[FOUR], 51:["RJ"], 59:["RJ"], 69:[FOUR], 77:["C3 S3"]},
    20: {4:[""], 18:["RJ"], 22:["C9 H9 S9 HJ SJ"], 36:[THREE],
         40:[THREE,TWO],44:[THREE,TWO],48:["",THREE,TWO],
         50:["HJ SJ"],60:[TWO],64:[TWO]}
}


def branches(template,no,hands,ours,prefix,roots):
    results=[]
    for profile in ["danlm-no-mc","balanced","greedy"]:
        agents={}
        for s in SEATS:
            if s not in ours and profile!="danlm-no-mc":
                a=Agent(.85,profile)
            else:
                a=deepcopy(template,{id(template.model.net):template.model.net})
                if s not in ours:
                    a.model.optimize_mc=False
                a.model.opponents.carry_debug=False
                for name in PROFILES:
                    p=getattr(a.model,name)
                    p.games=tuple((n,g) for n,g in p.games if n<19)
            agents[s]=a
        base=ReplayState(hands)
        for seat,action in prefix:
            assert base.seat==seat and not base.finished
            req=dict(base.request(),game_no=no)
            observed_action(req,agents[seat],deepcopy(action))
            base.advance(action)
        for i,root in enumerate(roots):
            assert base.seat in ours and not base.finished
            state=deepcopy(base)
            players=deepcopy(agents,{id(template.model.net):template.model.net})
            first_lead=None
            plays=[]
            limits=[]
            while not state.finished:
                assert state.seq<435
                seat=state.seat
                req=dict(state.request(),game_no=no)
                a=players[seat]
                if state.seq==base.seq:
                    action=deepcopy(root)
                    observed_action(req,a,action)
                else:
                    if state.target is None and first_lead is None:
                        first_lead=seat
                    trace={}
                    action=a.act(req,trace)
                    if any(trace.get(k) for k in ['generation_budget_reached','fallback_reason','truncated']):
                        raise ValueError((no,state.seq,seat,trace.get("fallback_reason")))
                    if trace.get("counter_timeout") or trace.get("monte_carlo",{}).get("status") in ["budget","timeout"]:
                        limits.append(state.seq)
                if a.model is not None:
                    assert a.model.history.complete and len(a.model.history.events)==state.seq-1
                if action["action"]=="play":
                    plays.append([state.seq,seat,action])
                state.advance(action)
            first=state.finished[0]
            results.append(dict(profile=profile,root=i,first=first,head=first in ours,
                                regained=(first_lead or first) in ours,plays=plays,limits=limits))
    return results


def run():
    import torch
    torch.set_num_threads(1)
    assert os.environ["PYTHONHASHSEED"]=="0"
    template=Agent(.85,"danlm")
    a,b=sorted((g for g in read_export(EXPORT) if g["gameNo"] in CASES), key=lambda g:g["gameNo"])
    assert a['initialHands']==b['initialHands'] and a['seed']==b['seed']
    rows=[]
    for game in [a,b]:
        no=game['gameNo']
        state=ReplayState(game['initialHands'])
        prefix=[]
        for t in game['steps']:
            seat=state.seat
            assert (state.seq,seat)==(t['seq'],t['seat'])
            action=recorded_action(t)
            if state.seq in CASES[no]:
                roots=[action]+[classify(s.split()).response() if s else {"action":"pass"} for s in CASES[no][state.seq]]
                runs=branches(template,no,game["initialHands"],game['mySeats'],prefix,roots)
                summary=[]
                for i,c in enumerate(roots):
                    sims=[r for r in runs if r["root"]==i]
                    summary.append(dict(cards=c.get("cards",[]),heads=sum(r['head'] for r in sims),
                                        leads=sum(r["regained"] for r in sims),
                                        first=[r["first"] for r in sims]))
                rows.append(dict(no=no,step=state.seq,seat=seat,visible_counts=t['handCountBefore'],hand=state.hands[seat],roots=roots,summary=summary,runs=runs))
                print(no,state.seq,summary,flush=True)
            prefix.append((seat,action))
            state.advance(action)
        assert state.over and state.finished[0]==game["ranks"][0]["seat"]
    res=dict(export=EXPORT.name,matches_sha256=sha256((EXPORT/'matches.json').read_bytes()).hexdigest(),
             seed=a['seed'],rows=rows,
             method="Fixed actual prefix then force one action, no recorded suffix. Legal plays checked by ReplayState until first exit. One agent per seat. Our team uses local DanLM, opponents use DanLM with MC off, balanced, greedy. Heads and leads are counts over 3 proxy profiles on the same deal, not probabilities or actual results. Leads count the next free lead or earlier finisher. Root index 0 always matches the recorded action. Both games exclude all prior data from games 19 or later.")
    with OUT.open('x',encoding='utf8') as f:
        json.dump(res,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()

