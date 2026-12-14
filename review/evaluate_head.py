"""Compare first-finisher policies on paired, full-deal games through Agent.act."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb
import os
from pathlib import Path
import random
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Agent
from review.debug1_branches import ReplayState
from rules import DECK, SEATS


class ClockInterruption(RuntimeError):
    """An extreme wall-clock pause invalidated a local timing measurement."""


def deal(seed):
    cards = list(DECK)
    random.Random(seed).shuffle(cards)
    return {s: cards[i * 27:(i + 1) * 27] for i, s in enumerate(SEATS)}


def first_finisher(agents, hands, opening_seat, game_no, candidate_seats, mirror):
    state = ReplayState(hands)
    state.seat = opening_seat
    calls = Counter()
    overrides = []
    for seat, agent in agents.items():
        if not mirror and not hasattr(agent.model, "optimize_head"):
            raise ValueError("The candidate policy must implement optimize_head")
        agent.model.optimize_head = not mirror and seat in candidate_seats
    while not state.finished:
        actor = state.seat
        request = dict(state.request(), game_no=game_no)
        trace = {}
        start = monotonic()
        response = agents[actor].act(request, trace)
        milliseconds = (monotonic() - start) * 1000
        if milliseconds >= 60000:
            raise ClockInterruption(f"game {game_no}, step {state.seq}, {milliseconds:.0f} ms")
        if trace.get("fallback_reason") or milliseconds >= 2000:
            raise RuntimeError(f"Decision failed at game {game_no}, step {state.seq}: "
                               f"{trace.get('fallback_reason')}, {milliseconds:.1f} ms")
        if trace.get("truncated") or trace.get("generation_budget_reached"):
            calls["budget_limited"] += 1
        calls["decisions"] += 1
        override = trace.get("override")
        if override and override["reason"] != "block_last_card":
            overrides.append({"step": state.seq, "seat": actor, "reason": override["reason"],
                              "response": response, "model": override.get("model_response")})
        state.advance(response)
        if state.seq > 1000:
            raise RuntimeError("No finisher after 1000 steps")
    return {"candidate_side": "".join(candidate_seats), "first": state.finished[0],
            "candidate_won": state.finished[0] in candidate_seats,
            "calls": dict(calls), "overrides": overrides}


def paired_summary(results):
    # A seed is the independent unit. Splits can reflect strong hands, so do
    # not treat two games from the same deal as independent Bernoulli trials.
    counts = Counter(sum(row["candidate_won"] for row in d["games"]) for d in results)
    pairs = len(results)
    decisive = counts[0] + counts[2]
    smaller = min(counts[0], counts[2])
    sign_p = min(1.0, 2 * sum(comb(decisive, k) for k in range(smaller + 1)) / 2**decisive)
    wins = counts[1] + 2 * counts[2]
    reasons = Counter()
    comparison = Counter()
    by_side = Counter()
    for d in results:
        games = d["games"]
        # A game with no head override follows the old-vs-old trajectory.
        # If both diverge, the winner of that unplayed control is unknown.
        controls = {g["first"] for g in games if not g["overrides"]}
        for g in games:
            by_side[g["candidate_side"]] += g["candidate_won"]
            reasons.update(o["reason"] for o in g["overrides"])
            if len(controls) != 1 or any(row["calls"].get("budget_limited") for row in games):
                comparison["unknown"] += 1
            else:
                was_win = next(iter(controls)) in g["candidate_side"]
                delta = int(g["candidate_won"]) - int(was_win)
                comparison[{-1: "lost_first", 0: "same_team_first", 1: "gained_first"}[delta]] += 1
    return {"deals": pairs, "games": pairs * 2, "candidate_firsts": wins,
            "baseline_firsts": 2 * pairs - wins, "candidate_rate": wins / (2 * pairs),
            "swept": counts[2], "split": counts[1], "lost_both": counts[0],
            "paired_sign_test_p_two_sided": sign_p,
            "candidate_firsts_by_side": dict(by_side), "overrides_by_reason": dict(reasons),
            "comparison_to_unaltered_deal_where_observed": dict(comparison),
            "overridden_turns": sum(len(g["overrides"]) for d in results for g in d["games"]),
            "budget_limited_calls": sum(g["calls"].get("budget_limited", 0)
                                       for d in results for g in d["games"])}


def inputs(args):
    if args.export:
        from review.replay_export import read_export
        for g in read_export(args.export):
            yield g["gameId"], g["initialHands"], g["firstSeat"]
    else:
        for seed in range(args.seed, args.seed + args.pairs):
            yield seed, deal(seed), "S"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=64, help="Number of independent deals")
    parser.add_argument("--seed", type=int, default=4103000)
    parser.add_argument("--export", type=Path, help="Use all exported initial deals instead of shuffling")
    parser.add_argument("--budget", type=float, default=0.85)
    parser.add_argument("--mirror", action="store_true", help="Use the previous policy on all four seats")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pairs <= 0 or args.budget <= 0:
        parser.error("pairs and budget must be positive")
    if not os.environ.get("PYTHONHASHSEED"):
        print("Set PYTHONHASHSEED=0 for reproducible candidate tie ordering.", file=sys.stderr)
    started = monotonic()
    sources = ("agent.py", "danlm_policy.py", "danlm_history.py", "endgame.py", "headrace.py", "head_threat.py",
               "rules.py", "models/DanLM_v1/dansformer_v1_best_eval.pt")
    hashes = {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in sources if (ROOT / p).is_file()}
    agents = {s: Agent(args.budget, "danlm") for s in SEATS}
    results = []
    interruptions = []
    for index, (identifier, hands, first_seat) in enumerate(inputs(args)):
        for attempt in range(2):
            try:
                games = [first_finisher(agents, hands, first_seat, 4 * index + 2 * attempt + side + 1,
                                        seats, args.mirror)
                         for side, seats in enumerate((("S", "N"), ("E", "W")))]
                break
            except ClockInterruption as error:
                interruptions.append({"deal": identifier, "pause": str(error)})
                if attempt == 1:
                    raise
        results.append({"deal": identifier, "opening": first_seat, "games": games})
        if (index + 1) % 16 == 0:
            completed = paired_summary(results)
            print(f"{index + 1} pairs complete, candidate first in "
                  f"{completed['candidate_firsts']}/{completed['games']} games", flush=True)
            if args.output:
                args.output.write_text(json.dumps({"complete": False, "summary": completed,
                                                   "source_sha256": hashes, "details": results}),
                                       encoding="utf-8")
    if not results:
        parser.error("No deals")
    summary = paired_summary(results)
    report = {"complete": True, "summary": summary, "hash_seed": os.environ.get("PYTHONHASHSEED"),
              "budget_seconds": args.budget, "baseline_mirror": args.mirror,
              "seed_start": None if args.export else args.seed, "source_sha256": hashes,
              "elapsed_seconds": round(monotonic() - started, 2),
              "clock_interruptions_replayed": interruptions, "details": results}
    print(json.dumps(summary, ensure_ascii=False))
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
