"""Play DanLM vs DanLM from the first move, swapping the new bomb policy between teams."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from math import comb
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Agent
from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from rules import SEATS, classify


SOURCES = ("agent.py", "danlm_policy.py", "danlm_history.py", "endgame.py", "headrace.py",
           "head_threat.py", "rules.py", "models/DanLM_v1/dansformer_v1_best_eval.pt",
           "vendor/danlm/encoder.py", "vendor/danlm/model.py", "review/debug1_branches.py",
           "review/evaluate_head.py", "review/compare_rival.py")
RIVAL_SOURCES = ("opponent_model.py", "bomb_timing.py", "models/debug_opponents.json")
BOMB_REASONS = {"hold_bomb", "play_bomb", "choose_bomb"}


def fingerprints(mirror):
    names = SOURCES + tuple(name for name in RIVAL_SOURCES if not mirror or (ROOT / name).is_file())
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def setup():
    global template
    import torch
    torch.set_num_threads(1)
    template = Agent(.85, "danlm")


def game(hands, number, side, mirror):
    # Share read-only weights only. Neither earlier deals nor other seats can
    # contribute observations to this game's public histories and rival model.
    net = template.model.net
    agents = {s: deepcopy(template, {id(net): net}) for s in SEATS}
    for seat, agent in agents.items():
        if not mirror and not hasattr(agent.model, "optimize_bombs"):
            raise ValueError("Missing bomb optimization switch")
        agent.model.optimize_bombs = not mirror and seat in side
    state = ReplayState(hands)
    actions, overrides, calls = [], [], Counter()
    peak = 0.0
    while not state.over:
        actor = state.seat
        ours = actor in side
        request = dict(state.request(), game_no=number)
        trace = {}
        t = perf_counter()
        action = agents[actor].act(request, trace)
        elapsed = (perf_counter() - t) * 1000
        peak = max(peak, elapsed)
        if (elapsed >= 2000 or trace.get("fallback_reason") or trace.get("truncated")
                or trace.get("generation_budget_reached")):
            raise RuntimeError(f"Incomplete game {number}, step {state.seq}: {elapsed:.1f} ms, {trace}")
        calls["decisions"] += 1
        if "bomb_timing" in trace:
            calls["candidate_evaluations" if ours else "baseline_evaluations"] += 1
        if action["action"] == "play" and classify(action["cards"], action.get("wildcard")).tier > 1:
            calls["candidate_bombs" if ours else "baseline_bombs"] += 1
        override = trace.get("override", {})
        if override.get("reason") in BOMB_REASONS:
            if not ours or mirror:
                raise ValueError("Bomb adjustment in baseline")
            overrides.append(dict(step=state.seq, seat=actor, before_first=not state.finished,
                                  override=override, action=action, timing=trace.get("bomb_timing")))
        actions.append((actor, action))
        state.advance(action)  # Rejects every illegal response before applying it.
    sn, ew = state.score()
    return dict(side=side, first=state.finished[0], finishers=state.finished,
                points=sn if side == "SN" else ew, baseline_points=ew if side == "SN" else sn,
                calls=dict(calls), peak_ms=round(peak, 3), overrides=overrides), actions


def pair(task):
    seed, mirror = task
    hands = deal(seed)
    games, actions = [], []
    for offset, side in enumerate(("SN", "EW")):
        result, transcript = game(hands, 1_000_001 + 2 * seed + offset, side, mirror)
        games.append(result)
        actions.append(transcript)
    first_diff = next((i for i, (a, b) in enumerate(zip(*actions), 1) if a != b), None)
    if first_diff and not any(o["step"] == first_diff for g in games for o in g["overrides"]):
        raise ValueError(f"Unexplained divergence at seed {seed} step {first_diff}")
    return dict(seed=seed, first_difference=first_diff, games=games)


def summarize(rows):
    games = [g for row in rows for g in row["games"]]
    flips = Counter(sum(bool(g["points"]) for g in row["games"]) for row in rows)
    margin = Counter(sum(g["points"] - g["baseline_points"] for g in row["games"]) for row in rows)
    changes = [o for g in games for o in g["overrides"]]
    calls = sum((Counter(g["calls"]) for g in games), Counter())
    # A deal, not an individual game, is the unit for the paired sign test.
    n = flips[0] + flips[2]
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(flips[0], flips[2]) + 1)) / 2**n)
    return dict(deals=len(rows), games=len(games), candidate_firsts=2 * flips[2] + flips[1],
                baseline_firsts=2 * flips[0] + flips[1], swept=flips[2], split=flips[1], lost_both=flips[0],
                paired_first_sign_test_p=p, candidate_points=sum(g["points"] for g in games),
                baseline_points=sum(g["baseline_points"] for g in games),
                points_pairs=dict(gain=sum(v for k, v in margin.items() if k > 0),
                                  tie=margin[0], loss=sum(v for k, v in margin.items() if k < 0)),
                changed_deals=sum(r["first_difference"] is not None for r in rows),
                changes=dict(Counter(o["override"]["reason"] for o in changes)),
                changed_before_first=sum(o["before_first"] for o in changes),
                peak_ms=max(g["peak_ms"] for g in games), calls=dict(calls),
                fallbacks=0, illegal=0, timeouts=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=8520300)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mirror", action="store_true", help="Disable the new policy on both sides")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pairs < 1 or args.workers < 1 or args.seed < 0:
        parser.error("Require positive pairs and workers and nonnegative seed")
    if not os.getenv("PYTHONHASHSEED"):
        print("Set PYTHONHASHSEED=0 before running for reproducible ties.", file=sys.stderr)
    start = perf_counter()
    hashes = fingerprints(args.mirror)
    rows = []
    tasks = [(s, args.mirror) for s in range(args.seed, args.seed + args.pairs)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup) as pool:
        for row in pool.map(pair, tasks):
            rows.append(row)
            if len(rows) % 16 == 0 or len(rows) == args.pairs:
                summary = summarize(rows)
                elapsed = round(perf_counter() - start, 2)
                print(f"{elapsed}s", summary, flush=True)
                if args.output:
                    if hashes != fingerprints(args.mirror):
                        raise RuntimeError("Inputs changed during comparison")
                    report = dict(complete=len(rows) == args.pairs, summary=summary, seed=args.seed,
                                  workers=args.workers, budget_seconds=.85, elapsed_seconds=elapsed,
                                  hash_seed=os.getenv("PYTHONHASHSEED"), mirror=args.mirror,
                                  source_sha256=hashes, results=rows)
                    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
