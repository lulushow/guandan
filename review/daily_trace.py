"""Join the ECS traces to the official replay and measure the experimental policy."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import daily_candidate
from review.debug1_branches import ReplayState
from review.phase2_compare import template
from review.replay_export import recorded_action, signature
from review.sparring.pairs import verify_sessions
from rules import validate

FOCUS = range(15, 35)


def load_data(folder, log):
    data = json.loads((folder / "matches.json").read_bytes())
    pairs = [x for x in verify_sessions(data["matches"]) if any(g["gameNo"] in FOCUS for g in x)]
    games = sorted((g for pair in pairs for g in pair),key=lambda g:g["gameNo"])
    if len(pairs) != 10 or tuple(g["gameNo"] for g in games) != tuple(FOCUS):
        raise ValueError("Incomplete day of paired games")
    rows = [json.loads(line.split("GUANDAN_TRACE ",1)[1])
            for line in log.read_text(encoding="utf-8-sig").splitlines() if "GUANDAN_TRACE " in line]
    ids = {g["gameId"] for g in games}
    entries = {(r["game_id"],r["seq"],r["event"]):r for r in rows if r.get("game_id") in ids}
    if len(entries) != len(rows):
        raise ValueError("Unknown or duplicate trace records")
    return games, entries


def diagnose(game, entries, base):
    seat_agents = {seat:deepcopy(base,{id(base.model.net):base.model.net}) for seat in game["mySeats"]}
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    stats = Counter()
    actions = []
    for step in game["steps"]:
        seat, seq = state.seat,state.seq
        if seat != step["seat"] or seq != step["seq"]:
            raise ValueError("Public prefix disagrees")
        actual = recorded_action(step)
        if seat in seat_agents:
            stats["platform_acts"] += 1
            act = entries.get((game["gameId"],seq,"act"))
            cb = entries.get((game["gameId"],seq,"callback"))
            if act is not None:
                stats["ecs_acts"] += 1
                if act["seat"] != seat or (step["source"] == "AGENT" and
                                          signature(act["response"]) != signature(actual)):
                    raise ValueError("Recorded agent response disagrees")
                stats["ecs_fallback"] += bool(act.get("fallback_reason"))
                stats["new_release_acts"] += bool(act.get("reserve_plan") and act.get("phase2"))
            if cb is not None:
                stats["ecs_callbacks"] += 1
                if cb["seat"] != seat or (act and act["instance"] != cb["instance"]):
                    raise ValueError("Callback mismatch")
                stats["ecs_callback_failed"] += not cb["success"]
            decision = act["decision"] if act else {}
            if mc := decision.get("monte_carlo"):
                stats["mc_" + mc["status"]] += 1
                stats["mc_applied"] += bool(mc["applied"])
            stats["platform_fallback"] += step["source"] != "AGENT"
            stats["platform_violations"] += bool(step["violation"])
            if not state.finished:
                daily_candidate.take_diagnostics()
                agent = seat_agents[seat]
                req = dict(state.request(), stage="DEBUG", round=0, game_no=game["gameNo"])
                trace = {}
                observed = agent.act(req, trace)
                if not agent.model.history.complete or validate(req["hand"],observed,state.target):
                    raise ValueError("Invalid candidate replay")
                agent._save(actual)
                diag = daily_candidate.take_diagnostics()
                stats["candidate_replays"] += 1
                stats["probe_fallback"] += bool(trace.get("fallback_reason"))
                if diag:
                    stats["probe_" + diag["status"]] += 1
                    applied = diag["applied_candidate"]
                    used = applied is not None and signature(applied) == signature(observed)
                    stats["probe_used"] += used
                    actions.append(dict(seq=seq,seat=seat,actual=actual,experimental=observed,
                                        used=used,probe=diag))
        state.advance(actual)
    if state.score() != tuple(game["result"][k] for k in
                              (("myPoints","opponentPoints") if game["mySide"]=="SN" else
                               ("opponentPoints","myPoints"))):
        raise ValueError("Score mismatch")
    return dict(game=game["gameNo"],stats=stats,actions=actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("log",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    games, entries = load_data(args.folder,args.log)
    daily_candidate.install()
    base = template()
    output = [diagnose(g,entries,base) for g in games]
    total = sum((x["stats"] for x in output),Counter())
    if total["ecs_acts"]+total["ecs_callbacks"] != len(entries):
        raise ValueError("Traces outside reconstructed games")
    source = [args.folder/"matches.json",args.log,SCRIPT,Path(daily_candidate.__file__)]
    result = dict(sha256={str(p):sha256(p.read_bytes()).hexdigest() for p in source},
                  total=total,games=output)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(total)
    for row in output:
        for act in row["actions"]:
            if act["used"]:
                probe = act["probe"]
                print(row["game"],act["seq"],act["actual"],act["experimental"],probe["mode"])


if __name__ == "__main__":
    main()
