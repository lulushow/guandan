"""Paired score audit for post-first-place changes, with DanLM on all four seats."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Agent
from review.debug1_branches import ReplayState, observed_action
from review.evaluate_head import deal
from rules import SEATS


def decide(agent, request):
    trace = {}
    start = monotonic()
    action = agent.act(request, trace)
    ms = (monotonic() - start) * 1000
    if (ms >= 2000 or trace.get("fallback_reason") or trace.get("truncated")
            or trace.get("generation_budget_reached")):
        raise RuntimeError(f"Incomplete decision at {request['game_no']} step {request['seq']}: "
                           f"{ms:.1f} ms, {trace.get('fallback_reason')}")
    return action, trace.get("override"), ms


def baseline(agents, hands, game_no):
    state = ReplayState(hands)
    for agent in agents.values():
        agent.model.optimize_points = False
    actions = []
    while not state.over:
        request = dict(state.request(), game_no=game_no)
        action, _, _ = decide(agents[state.seat], request)
        state.advance(action)
        actions.append(action)
    return dict(actions=actions, first=state.finished[0], score=state.score())


def compare(agents, hands, game_no, side, old, check_opening):
    """Share the first-place prefix unless validating it from the initial deal."""
    state = ReplayState(hands)
    for seat, agent in agents.items():
        agent.model.optimize_points = seat in side
    changes = []
    peak = 0
    diverged = False
    calls = 0
    while not state.over:
        actor = state.seat
        request = dict(state.request(), game_no=game_no)
        if not diverged:
            expected = old["actions"][state.seq - 1]
        if not state.finished and not check_opening:
            action = expected
            observed_action(request, agents[actor], action)
        else:
            action, override, ms = decide(agents[actor], request)
            peak = max(peak, ms)
            calls += 1
            if not diverged and action != expected:
                if not state.finished or actor not in side:
                    raise ValueError(f"Unexpected divergence at game {game_no}, step {state.seq}")
                changes.append(dict(step=state.seq, seat=actor, old=expected, new=action,
                                    reason=(override or {}).get("reason", "unexplained")))
                diverged = True
            elif diverged and actor in side and override and override["reason"] != "two_turn_finish":
                changes.append(dict(step=state.seq, seat=actor, new=action, reason=override["reason"]))
        state.advance(action)
    if state.finished[0] != old["first"]:
        raise ValueError("Changed first finisher")
    if not diverged and tuple(old["score"]) != state.score():
        raise ValueError("Unexpected score for identical moves")
    return dict(side=side, first=state.finished[0], points=sum(state.score()),
                changes=changes, calls=calls, peak_ms=round(peak, 2))


def summarize(rows):
    # Same cards, both seating assignments. Only the winner earns points.
    # The old-vs-old result is used to split gains into attack and defense.
    new, old = Counter(), Counter()
    reasons = Counter()
    offense = defense = calls = 0
    peak = 0
    flips = Counter()
    for row in rows:
        for game in row["games"]:
            won = game["first"] in game["side"]
            points = game["points"]
            new[points if won else 0] += 1
            old[0 if won else points] += 1
            if won:
                offense += points - row["control_points"]
            else:
                defense += row["control_points"] - points
            calls += game["calls"]
            peak = max(peak, game["peak_ms"])
            reasons.update(item["reason"] for item in game["changes"])
        net = sum(g["points"] if g["first"] in g["side"] else -g["points"] for g in row["games"])
        flips["gain" if net > 0 else "loss" if net < 0 else "tie"] += 1
    return dict(deals=len(rows), games=2 * len(rows),
                candidate_points=sum(k * v for k, v in new.items()),
                original_points=sum(k * v for k, v in old.items()),
                candidate_distribution=dict(new), original_distribution=dict(old),
                extra_points_when_first=offense, points_denied_without_first=defense,
                pairs=dict(flips), change_reasons=dict(reasons), decisions=calls,
                peak_ms=peak, first_mismatches=0, illegal_actions=0, fallbacks=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6313000)
    parser.add_argument("--pairs", type=int, default=192)
    parser.add_argument("--verify-openings", type=int, default=6,
                        help="Pairs to play independently before sharing unchanged first-place prefixes")
    parser.add_argument("--baseline-cache", type=Path, help="Optional saved pre-change full trajectories")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    if args.pairs <= 0 or args.verify_openings < 0:
        parser.error("Invalid deal count")
    sources = ["agent.py", "danlm_policy.py", "danlm_history.py", "endgame.py", "headrace.py",
               "head_threat.py", "rules.py", "models/DanLM_v1/dansformer_v1_best_eval.pt"]
    current = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
    prior = current
    if args.baseline_cache:
        prior = json.loads((args.baseline_cache / "sources.json").read_text())
    agents = {seat: Agent(.85, "danlm") for seat in SEATS}
    # Match the original placement experiment and its cached pre-first trajectories.
    for agent in agents.values():
        agent.model.optimize_bombs = False
        agent.model.optimize_plan = False
    if not all(hasattr(agent.model, "optimize_points") for agent in agents.values()):
        raise RuntimeError("DanLMPolicy needs the optimize_points flag")
    torch.set_num_threads(1)
    rows = []
    for i in range(args.pairs):
        seed = args.seed + i
        hands = deal(seed)
        if args.baseline_cache:
            control = json.loads((args.baseline_cache / f"{seed}.json").read_text())
            if control["seed"] != seed:
                raise ValueError("Cached seed mismatch")
        else:
            control = baseline(agents, hands, 3 * i + 1)
        games = [compare(agents, hands, 3 * i + 2 + j, side, control, i < args.verify_openings)
                 for j, side in enumerate(("SN", "EW"))]
        rows.append(dict(seed=seed, control_points=sum(control["score"]), games=games))
        if len(rows) % 32 == 0 or len(rows) == args.pairs:
            stats = summarize(rows)
            print(stats, flush=True)
            report = dict(complete=len(rows) == args.pairs, summary=stats, seed=args.seed,
                          hash_seed=os.getenv("PYTHONHASHSEED"), budget_seconds=.85,
                          full_opening_pairs=min(len(rows), args.verify_openings),
                          original_sha256=prior, candidate_sha256=current, results=rows)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
