"""Force each MC root at the recorded position, using the same policies afterwards."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from mc_team import Exchange, TEAM_FIELDS
from review import replay_team as team
from review.debug1_branches import ReplayState, observed_action
from review.mc_debug10_branches import OPPONENTS, SIDE
from review.replay_mc import Agent, EXPORT, load_games
from review.replay_export import recorded_action, signature
from rules import PARTNER, SEATS, classify


CASES = ((7, 59), (7, 67), (9, 41), (9, 55), (10, 33))
REPLAY = ROOT / "review/team_wind_replay.json"


def players(template, no, opponent):
    # Freshly filtered copies per seat and branch share only the frozen network.
    agents = {}
    for seat, versions in team.players(template, no, SEATS).items():
        agent = versions["candidate"]
        if seat not in SIDE:
            if opponent != "danlm":
                agent = Agent(template.budget, opponent)
            else:
                agent.model.optimize_team = agent.model.optimize_mc = False
        agents[seat] = agent
    return agents


def verify(agent, history, step):
    if agent.model is not None:
        observed = agent.model.history
        if not observed.complete or [(e.seat, signature(e.response)) for e in observed.events] != history:
            raise ValueError(f"Public history mismatch before step {step}")


def retakes(plays):
    """Observed ordinary responses followed by another free lead before first exit."""
    first = next(i for i, p in enumerate(plays) if p["exit"])
    before = plays[:first+1]
    result = []
    for i, play in enumerate(before[:-1]):
        if (play["seat"] not in SIDE or play["owner"] is None or play["owner"] in SIDE
                or play["bomb"]):
            continue
        lead = before[i+1]
        if lead["owner"] is not None:
            continue
        if lead["seat"] != play["seat"]:
            raise ValueError("Unexpected lead after a non-terminal reply")
        end = lead if lead["exit"] else next(p for p in before[i+2:] if not p["owner"] or p["exit"])
        result.append(dict(reply=play["step"], lead=lead["step"], settled=end["step"],
                           secure=end["seat"] in SIDE))
    return result


def branch(template, no, hands, prefix, actor, root, opponent):
    """Only the referee has the deal. No historical action after the forced root is accepted."""
    agents = players(template, no, opponent)
    state = ReplayState(hands)
    history = []
    for seat, action in prefix:
        if state.seat != seat or state.finished:
            raise ValueError("Unexpected recorded prefix")
        req = dict(state.request(), game_no=no)
        observed_action(req, agents[seat], deepcopy(action))
        verify(agents[seat], history, state.seq)
        history.append((seat, signature(action)))
        state.advance(action)
    if state.seat != actor or actor not in SIDE or state.finished:
        raise ValueError("Invalid intervention seat or phase")
    totals = Counter()
    track = Exchange(actor, totals, {s: len(h) for s, h in state.hands.items()})
    turns, plays = [], []
    control = None
    mc_calls = mc_changed = 0
    while not state.over:
        step, seat, owner, target = state.seq, state.seat, state.owner, state.target
        req = dict(state.request(), game_no=no)
        agent = agents[seat]
        if not turns:
            action = deepcopy(root)
            observed_action(req, agent, action)
        else:
            trace = {}
            action = agent.act(req, trace)
            if any(trace.get(k) for k in ("fallback_reason", "truncated", "generation_budget_reached",
                                          "counter_timeout")):
                raise ValueError(f"Incomplete decision at {no}/{step} by {seat}")
            search = trace.get("monte_carlo")
            if search:
                if seat not in SIDE or not search["team"] or search["status"] not in ("complete", "one_choice"):
                    raise ValueError(f"Unexpected search at {no}/{step}")
                mc_calls += 1
                mc_changed += bool(search.get("applied"))
            if owner is None and track.round < 2:
                track.close(seat)
        verify(agent, history, step)
        history.append((seat, signature(action)))
        state.advance(action)
        out = seat in state.finished
        if control is None and (out or (turns and owner is None)):
            control = dict(step=step, seat=seat, ours=seat in SIDE, exit=out)
        move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
        row = dict(step=step, seat=seat, owner=owner, action=action,
                   kind=move.kind if move else "PASS", bomb=bool(move and move.tier > 1), exit=out)
        turns.append(row)
        if move:
            plays.append(row)
            if track.round < 2:
                track.play(seat, move, owner, target, out)
    first = state.finished[0]
    totals["partner_first"] = int(first == PARTNER[actor])
    points, against = state.score()
    direct = plays[1] if root["action"] == "play" and len(plays) > 1 and plays[1]["owner"] else None
    return dict(head=first in SIDE, first=first, finishers=state.finished, points=points, against=against,
                first_exit_step=next(p["step"] for p in plays if p["exit"]),
                control=control, direct_reply=direct, exchange={k: totals[k] for k in TEAM_FIELDS},
                retakes=retakes(plays), simulated_calls=len(turns)-1, mc_calls=mc_calls,
                mc_applied=mc_changed, turns=turns)


def compare(template, game, saved, step):
    no = game["gameNo"]
    if (set(game["mySeats"]) != set(SIDE) or game["firstSeat"] != "S" or game["stage"] != "DEBUG"
            or game["round"] != 0 or not saved["complete"]):
        raise ValueError("Unexpected seats or game")
    decision, = (r for r in saved["decisions"] if r["seq"] == step)
    actor = decision["seat"]
    versions = ("baseline", "candidate")
    roots = {v: decision[v]["action"] for v in versions}
    different = signature(roots["baseline"]) != signature(roots["candidate"])
    if (decision["different"] != different or not decision["before_first"]
            or any("monte_carlo" in decision[v] and decision[v]["monte_carlo"]["team"] != (v == "candidate")
                   for v in versions)
            or signature(decision["actual"]) != signature(recorded_action(game["steps"][step-1]))):
        raise ValueError(f"Inconsistent recorded decision at {no}/{step}")
    prefix = [(r["seat"], recorded_action(r)) for r in game["steps"][:step-1]]
    rows = []
    for opponent in OPPONENTS:
        old = branch(template, no, game["initialHands"], prefix, actor, roots["baseline"], opponent)
        reuse = roots["candidate"] == roots["baseline"]
        new = old if reuse else branch(template, no, game["initialHands"], prefix, actor, roots["candidate"], opponent)
        paths = dict(baseline=old, candidate=new)
        divergence = next((a["step"] for a, b in zip(old["turns"], new["turns"])
                           if signature(a["action"]) != signature(b["action"])), None)
        if ((different and divergence != step) or (not different and divergence == step)
                or any(paths[v]["turns"][0]["action"] != roots[v] for v in versions)):
            raise ValueError("Incorrect forced action")
        diff = dict(head=int(new["head"])-int(old["head"]), points=new["points"]-old["points"],
                    against=new["against"]-old["against"], control=int(new["control"]["ours"])-int(old["control"]["ours"]),
                    continuation=new["exchange"]["continuation"]-old["exchange"]["continuation"],
                    plain_chain=new["exchange"]["plain_chain"]-old["exchange"]["plain_chain"])
        rows.append(dict(opponent=opponent, first_divergence=divergence, reused=bool(reuse), delta=diff, **paths))
    return dict(game=no, step=step, seat=actor, roots=roots, different=different, prior_games=saved["prior_games"],
                first_difference_in_recorded_replay=next((r["seq"] for r in saved["decisions"] if r["different"]), None),
                prefix_sha256=sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest(), simulations=rows)


def summarize(rows):
    result = {}
    for v in ("baseline", "candidate"):
        paths = [row[v] for row in rows]
        chances = [event for p in paths for event in p["retakes"]]
        result[v] = dict(heads=sum(p["head"] for p in paths), points=sum(p["points"] for p in paths),
                         against=sum(p["against"] for p in paths), control=sum(p["control"]["ours"] for p in paths),
                         continuation=sum(p["exchange"]["continuation"] for p in paths),
                         plain_retake=sum(p["exchange"]["plain_retake"] for p in paths),
                         plain_chain=sum(p["exchange"]["plain_chain"] for p in paths),
                         all_ordinary_retakes=len(chances), secure_after_retake=sum(r["secure"] for r in chances))
    reused = sum(r["reused"] for r in rows)
    return dict(pairs=len(rows), reused=reused, simulated_paths=2*len(rows)-reused,
                gained=sum(r["delta"]["head"] > 0 for r in rows),
                lost=sum(r["delta"]["head"] < 0 for r in rows), **result)


def run(replay=REPLAY):
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0")
    raw = replay.read_bytes()
    saved = json.loads(raw)
    source = team.fingerprints()
    matches = sha256((EXPORT / "matches.json").read_bytes()).hexdigest()
    if (source != saved["source_sha256"] or saved["hash_seed"] != "0" or saved["matches_sha256"] != matches
            or saved["budget_seconds"] != .85):
        raise ValueError("Replay was not produced from these inputs")
    records = {g["game_no"]: g for g in saved["games"]}
    games = {g["gameNo"]: g for g in load_games(EXPORT, sorted({n for n, _ in CASES}))}
    import torch
    torch.set_num_threads(1)
    template = Agent(.85, "danlm")
    cases = []
    for no, step in CASES:
        case = compare(template, games[no], records[no], step)
        cases.append(case)
        print(no, step, summarize(case["simulations"]), flush=True)
    if (source != team.fingerprints() or replay.read_bytes() != raw or
            matches != sha256((EXPORT / "matches.json").read_bytes()).hexdigest()):
        raise ValueError("Simulation inputs changed")
    for name in ("review/team_branches.py", "review/mc_debug10_branches.py"):
        source[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    rows = [r for case in cases for r in case["simulations"]]
    return dict(protocol=[
        "Restore the actual actions strictly before each selected step. Force exactly one MC root. Reuse no recorded suffix.",
        "If both actions are identical, simulate one continuation per opponent and report it twice. Reused pairs carry no evidence for a policy difference.",
        "Both continuations run the same new MC team policy for S/N. E/W are independent DanLM with MC off, greedy or balanced.",
        "Each DanLM seat observes only its own request and public prefix, with profiles restricted to games 1 through k-1.",
        "Control is the first free lead or earlier exit. Exchange uses the rollout's two-trick credit including the root.",
        "Retakes count ordinary responses to a rival leading directly to a new free lead before first exit, including later tricks.",
        "Selected steps overlap across three actual deals. Proxy simulations are neither independent samples nor platform wins."],
        hash_seed=0, budget_seconds=template.budget, matches_sha256=matches, replay_sha256=sha256(raw).hexdigest(),
        source_sha256=source, summary=summarize(rows),
        distinct_roots=summarize([r for case in cases if case["different"] for r in case["simulations"]]),
        by_opponent={p:summarize([r for r in rows if r["opponent"] == p]) for p in OPPONENTS},
        cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=REPLAY)
    parser.add_argument("--output", type=Path, default=ROOT / "review/team_wind_branches.json")
    args = parser.parse_args()
    report = run(args.replay)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Total", report["summary"])
