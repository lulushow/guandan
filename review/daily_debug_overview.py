"""Verify and summarize one Beijing calendar day of paired arena replays."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

from review.debug1_branches import ReplayState
from review.replay_export import recorded_action
from review.sparring.pairs import verify_sessions
from rules import SEATS, classify, generate

BEIJING = timezone(timedelta(hours=8))


def beijing(at):
    return datetime.fromisoformat(at).astimezone(BEIJING)


def opening(hand):
    combinations = generate(hand)
    bombs = [m for m in combinations if m.tier > 1]
    top = max(bombs,key=lambda m:(m.tier,m.n,m.main,m.suit),default=None)
    signatures = {(m.kind,m.n,m.main,m.suit) for m in combinations}
    return dict(cards=hand, wild=hand.count("H2"),
                jokers={r:hand.count(r) for r in ("RJ","BJ")},
                strongest_bomb=top.response() if top else None,
                bomb_groups=len({(m.kind,m.n,m.main,m.suit) for m in bombs}),
                ordinary_shapes=dict(Counter(kind for kind,n,main,suit in signatures
                                             if kind not in ("STRAIGHT_FLUSH","BOMB","FOUR_JOKERS"))))


def counts(state):
    return {seat:len(state.hands[seat]) for seat in SEATS}


def replay(game):
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    hands = {seat:opening(game["initialHands"][seat]) for seat in SEATS}
    steps, first, first_plays = [], None, []
    ours = set(game["mySeats"])
    for s in game["steps"]:
        if (state.seq,state.seat,counts(state)) != (s["seq"],s["seat"],s["handCountBefore"]):
            raise ValueError(f"Invalid prefix at game {game['gameNo']} turn {s['seq']}")
        action = recorded_action(s)
        t = dict(seq=state.seq,seat=state.seat,mine=state.seat in ours,
                 at=beijing(s["at"]).isoformat(), owner_before=state.owner,
                 target=state.target.response() if state.target else None,
                 handCountBefore=counts(state),response=action, kind=s["cardType"],
                 latencyMs=s["latencyMs"],source=s["source"],violation=s.get("violationReason"))
        state.advance(action)
        t.update(lead_after=state.seat if state.target is None and not state.over else None,
                 handCountAfter=counts(state))
        if t["handCountAfter"] != s["handCountAfter"]:
            raise ValueError("Card count does not match after action")
        steps.append(t)
        if first is None and state.finished:
            first = t
    ranked = [r["seat"] for r in sorted(game["ranks"],key=lambda r:r["rank"])]
    points = game["result"]["myPoints"],game["result"]["opponentPoints"]
    expected = points if game["mySide"] == "SN" else points[::-1]
    if (not state.over or not first or state.score() != expected or
            state.finished != ranked[:len(state.finished)]):
        raise ValueError("Ranks or scores do not match")
    first_plays = [dict(seq=t["seq"],kind=t["kind"],response=t["response"],
                       left=t["handCountAfter"][t["seat"]],leader_before=t["owner_before"])
                   for t in steps[:first["seq"]] if t["seat"]==first["seat"] and
                   t["response"]["action"]=="play"]
    own = [t for t in steps if t["mine"]]
    highlights = []
    for t in steps[:first["seq"]]:
        if t["response"]["action"] != "play":
            continue
        move = classify(t["response"]["cards"],t["response"].get("wildcard"))
        left = t["handCountAfter"][t["seat"]]
        if left <= 3 or (move.tier > 1 and (left <= 10 or t["owner_before"] is not None)):
            highlights.append(t["seq"])
    return dict(game=game["gameNo"],game_id=game["gameId"],debug_id=game["debugId"],
                seed=game["seed"], started_at=steps[0]["at"], ended_at=steps[-1]["at"],
                first_lead=game["firstSeat"],ours=game["mySeats"], finish_order=ranked,
                points=points,result=game["result"],head_seat=first["seat"],head_step=first["seq"],
                head_ours=first["mine"],head_exit=first["response"],head_route=first_plays,
                checkpoints=highlights,initial=hands,steps=steps,
                counts=dict(turns=len(steps),own_turns=len(own),
                            timeouts=sum(t["violation"]=="TIMEOUT" for t in own),
                            fallbacks=sum(t["source"]!="AGENT" for t in own),
                            own_peak_ms=max(t["latencyMs"] for t in own)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--date",type=date.fromisoformat,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    source = args.folder/"matches.json"
    raw = source.read_bytes()
    data = json.loads(raw)
    all_pairs = verify_sessions(data["matches"])
    games = []
    pairs = []
    for a,b in sorted(all_pairs,key=lambda p:p[0]["gameNo"]):
        a_date = beijing(a["steps"][0]["at"]).date()
        b_date = beijing(b["steps"][0]["at"]).date()
        if args.date not in (a_date,b_date):
            continue
        first, second = replay(a),replay(b)
        pairs.append(dict(debug_id=a["debugId"],games=[a["gameNo"],b["gameNo"]],
                          points=[sum(g["points"][i] for g in (first,second)) for i in (0,1)],
                          our_heads=sum(g["head_ours"] for g in (first,second))))
        games.extend(g for g in (first,second) if beijing(g["started_at"]).date() == args.date)
    if not games:
        raise ValueError("No complete paired games for the requested day")
    total = sum((Counter(g["counts"]) for g in games),Counter())
    total.pop("own_peak_ms")
    total["own_peak_ms"] = max(g["counts"]["own_peak_ms"] for g in games)
    result = dict(date=args.date.isoformat(), timezone="Asia/Shanghai", source=str(source),
                  sha256=sha256(raw).hexdigest(),counts=total, pairs=pairs,games=games)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(total, "pairs",len(pairs),"games",len(games))


if __name__ == "__main__":
    main()
