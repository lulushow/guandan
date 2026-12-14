"""Match ECS actions to DEBUG 17-20 and check late-game counterexamples offline."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from review.debug1_branches import ReplayState
from review.replay_export import read_matches, recorded_action, signature
from review.sparring.pairs import verify_sessions, summary
from rules import beats, classify, generate, validate

FOLDER = ROOT / "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261214-135156"
LOG = HERE.with_name("ecs-20261214-debug17-20.log")
PASS = {"action":"pass"}


def prefix(game, step):
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    for row in game["steps"][:step-1]:
        state.advance(recorded_action(row))
    assert state.seq==step and not state.finished
    return state


@lru_cache(None)
def menu(hand):
    return generate(list(hand),variants=None)


def moves(state):
    legal = [m.response() for m in menu(tuple(state.hands[state.seat])) if beats(m,state.target)]
    if state.target:
        legal.append(PASS)
    return legal


def opposing_line(no, actor, state):
    """One feasible opponent plan, selected in hindsight from the actual deal."""
    if state.seat!=actor:
        return PASS
    if no==18:
        plan = [("S3 H3 H3 D3 C3", None), ("SQ",None)]
    elif no==20:
        plan = [("S4 H4 D4 D4 C4",None),("S7 H7 D7 H2",{"H2":"C7"})]
    elif no==19:
        # Force the larger counter first. Then the unprotected JJ is enough.
        plan = [("S4 H4 C4 S5 C5 C5",None),("S9 H9 C9 H8 H8",None),
                ("SJ HJ",None),("SQ SQ DQ CQ",None)]
        if state.target:
            plan=plan[-1:]
    for cards,wild in plan:
        action = classify(cards.split(),wild).response()
        if not validate(state.hands[actor],action,state.target):
            return action
    return PASS


def verify_line(game, step, actor):
    """For all legal team responses to the specified plan, check who exits first."""
    no = game["gameNo"]
    state = prefix(game,step)
    outcomes = Counter()
    widths = Counter()
    def visit(s):
        if s.finished:
            outcomes[s.finished[0]] += 1
            return
        assert s.seq-step < 50
        ours = s.seat in game["mySeats"]
        options = moves(s) if ours else [opposing_line(no,actor,s)]
        assert options
        if ours:
            widths[len(options)] += 1
        for a in options:
            t = deepcopy(s)
            t.advance(a)
            visit(t)
    visit(state)
    assert set(outcomes)=={actor}
    return dict(start=step, hand_counts={k:len(h) for k,h in state.hands.items()},
                first_by_path=outcomes,team_decision_widths=widths)


def audit(game, entries):
    no = game["gameNo"]
    ours = [s for s in game["steps"] if s["seat"] in game["mySeats"]]
    keyed = {(r["event"],r["seq"]):r for r in entries if r["game_id"]==game["gameId"]}
    assert len(keyed)==len(ours)*2
    first = next(s for s in game["steps"] if s["handCountAfter"][s["seat"]]==0)
    search = Counter()
    timeouts, changed, five, timings = [], [], [], []
    for s in ours:
        i = s["seq"]
        a,c = keyed["act",i],keyed["callback",i]
        assert all(r["seat"]==s["seat"] and r["game_no"]==no and r["tail_belief"] and
                   r["profile"]=="danlm" and r["stage"]=="DEBUG" for r in (a,c))
        assert a["instance"]==c["instance"] and c["success"] and not a["fallback_reason"]
        assert signature(a["response"])==signature(recorded_action(s))
        assert not s["violation"] and s["source"]=="AGENT"
        d=a["decision"]
        assert not d.get("truncated") and not d.get("generation_budget_reached")
        timings.append(a["elapsed_ms"])
        if d.get("five_card_samples"):
            five.append(i)
        if mc:=d.get("monte_carlo"):
            search[mc["status"]] += 1
            if mc["status"]=="timeout":
                timeouts.append(i)
            if mc["applied"]:
                changed.append(i)
    return dict(no=no,debug_id=game["debugId"],game_id=game["gameId"],side=game["mySide"],
                points=[game["result"]["myPoints"],game["result"]["opponentPoints"]],
                ranks=[r["seat"] for r in sorted(game["ranks"],key=lambda x:x["rank"])],
                head=first["seat"],head_step=first["seq"],matched_actions=len(ours),callbacks=len(ours),
                peak_ms=dict(platform=max(r["latencyMs"] for r in ours),ecs=max(timings)),
                mc=search,local_timeouts=timeouts,mc_applied=changed,five_card_steps=five)


def main():
    pairs=[p for p in verify_sessions(read_matches(FOLDER)) if p[0]["gameNo"] in (17,19)]
    games={g["gameNo"]:g for p in pairs for g in p}
    assert sorted(games)==[17,18,19,20]
    logs=[json.loads(s.split("GUANDAN_TRACE ",1)[1]) for s in LOG.read_text(encoding="utf8").splitlines()]
    results=[audit(games[n],logs) for n in sorted(games)]
    assert len(logs)==2*sum(r["matched_actions"] for r in results)
    witness={n:verify_line(games[n],step,actor) for n,step,actor in
             ((18,39,"S"),(19,69,"E"),(20,58,"S"))}
    data=dict(paired=summary(pairs),games=results,late_positions=witness,
              inputs={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
                      for p in (FOLDER/"matches.json",LOG,HERE,ROOT/"rules.py",ROOT/"review/debug1_branches.py")},
              interpretation="One legal opposing continuation for each deal beats every enumerated team response. "
                             "Uses revealed cards offline only. It does not predict what the actual opponent "
                             "would have played after a deviation. Branches are not independent games.")
    print(results,witness)
    with HERE.with_suffix(".json").open("x",encoding="utf8") as out:
        json.dump(data,out,indent=2)


if __name__=="__main__":
    main()
