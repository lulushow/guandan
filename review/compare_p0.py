"""Full-deal crossover test of two-stage counter risk and no-bomb planning."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil, comb
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Agent
from hand_plan import has_bomb
from review.compare_rival import BOMB_REASONS, RIVAL_SOURCES, SOURCES
from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from rules import SEATS, classify, generate

SIDES = ("SN", "EW")
EXTRA = ("hand_plan.py", "counter_model.py", "models/counter_choices.json", "review/compare_p0.py")
TRIGGERS = BOMB_REASONS | {"hand_plan"}


def fingerprints():
    return {name: sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (*SOURCES, *RIVAL_SOURCES, *EXTRA)}


def seeds(args):
    selected = []
    n = args.seed
    while len(selected) < args.pairs:
        if args.stop_seed is not None and n >= args.stop_seed:
            raise ValueError(f"Only {len(selected)} eligible deals before seed {args.stop_seed}")
        if args.no_bomb:
            hands = deal(n)
            if not any(all(not has_bomb(hands[s]) for s in side) for side in SIDES):
                n += 1
                continue
        selected.append(n)
        n += 1
    return selected


def setup(budget):
    global template
    import torch
    torch.set_num_threads(1)
    template = Agent(budget, "danlm")
    model = template.model
    if not all(hasattr(model, key) for key in ("optimize_bombs", "two_stage", "optimize_plan")):
        raise RuntimeError("Missing P0 policy switches")
    model.optimize_bombs = True
    model.optimize_control = False  # Keep the original P0 ablation isolated.
    model.opponents.carry_debug = False
    prior = tuple((n, rows) for n, rows in model.opponents.games if 1 <= n <= 7)
    if sorted(n for n, _ in prior) != list(range(1, 8)):
        raise ValueError("Require exactly one copy of DEBUG 1 through 7")
    model.opponents.games = prior


def game(hands, number, side, mode, empty):
    # Independent histories per game and seat. Only the frozen network is shared.
    net = template.model.net
    agents = {s: deepcopy(template, {id(net): net}) for s in SEATS}
    for s, agent in agents.items():
        agent.model.two_stage = s in side and mode in ("counter", "both")
        agent.model.optimize_plan = s in side and mode in ("plan", "both")
    state = ReplayState(hands)
    actions, changes, issues = [], [], []
    counters, times = Counter(), {"candidate": [], "baseline": []}
    while not state.over:
        seat = state.seat
        which = "candidate" if seat in side else "baseline"
        request = dict(state.request(), game_no=number)
        trace = {}
        tick = perf_counter()
        action = agents[seat].act(request, trace)
        ms = (perf_counter() - tick) * 1000
        times[which].append(round(ms, 3))
        counters[which + "_decisions"] += 1
        if ms >= 2000 or any(trace.get(k) for k in ("fallback_reason", "truncated", "generation_budget_reached")):
            counters["timeouts"] += int(ms >= 2000)
            counters["fallbacks"] += int(bool(trace.get("fallback_reason")))
            counters["budget_limited"] += int(bool(trace.get("truncated") or trace.get("generation_budget_reached")))
            issues.append(dict(step=state.seq, seat=seat, ms=ms, fallback=trace.get("fallback_reason"),
                               truncated=trace.get("truncated"), generation=trace.get("generation_budget_reached")))
        if action["action"] == "play" and classify(action["cards"], action.get("wildcard")).tier > 1:
            counters[which + "_bombs"] += 1
        for name in ("hand_plan", "bomb_timing"):
            if name in trace:
                counters[which + "_" + name + "_evaluations"] += 1
                if trace[name].get("complete") is False:
                    counters[which + "_" + name + "_incomplete"] += 1
        if trace.get("counter_timeout"):
            counters[which + "_counter_timeout"] += 1
        method = trace.get("bomb_timing", {}).get("method")
        if method:
            counters[which + "_counter_" + method] += 1
        override = trace.get("override", {})
        reason = override.get("reason")
        detail = dict(step=state.seq, seat=seat, action=action, before_first=not state.finished,
                      policy=which, opening_without_bomb=seat in empty, override=override,
                      hand_plan=trace.get("hand_plan"), bomb_timing=trace.get("bomb_timing"),
                      counter_timeout=bool(trace.get("counter_timeout")))
        if reason in TRIGGERS:
            counters[which + "_" + reason] += 1
            changes.append(detail)
        actions.append(detail)
        state.advance(action)  # Reject illegal moves, including an opening pass.
    sn, ew = state.score()
    result = dict(side=side, first=state.finished[0], finishers=state.finished,
                  points=sn if side == "SN" else ew, baseline_points=ew if side == "SN" else sn,
                  calls=dict(counters), overrides=changes, issues=issues)
    return result, actions, times


def pair(task):
    seed, mode, filtered = task
    hands = deal(seed)
    # Verify the prefilter against the real rule engine on every accepted seat.
    empty = [s for s in SEATS if not any(m.tier > 1 for m in generate(hands[s]))]
    if empty != [s for s in SEATS if not has_bomb(hands[s])]:
        raise ValueError(f"No-bomb classification mismatch at seed {seed}")
    clean = [side for side in SIDES if all(s in empty for s in side)]
    if filtered and not clean:
        raise ValueError("Unexpected bomb in selected team")
    a, b = [game(hands, 1_000_001 + 2 * seed + i, side, mode, empty) for i, side in enumerate(SIDES)]
    divergence = None
    for x, y in zip(a[1], b[1]):
        if x["action"] != y["action"]:
            if x["seat"] != y["seat"]:
                raise ValueError("Turn order differs before action divergence")
            divergence = {x["policy"]: x, y["policy"]: y}
            break
    if not divergence and len(a[1]) != len(b[1]):
        raise ValueError("Identical actions, different game lengths")
    row = dict(seed=seed, no_bomb_seats=empty, no_bomb_sides=clean, games=[a[0], b[0]],
               first_difference=divergence and divergence["candidate"]["step"], divergence=divergence)
    return row, {k: a[2][k] + b[2][k] for k in a[2]}


def subset(rows, by_seat=False):
    """Keep the same qualifying hand(s) in both games, regardless of the result."""
    totals = Counter()
    for row in rows:
        for key in row["no_bomb_seats" if by_seat else "no_bomb_sides"]:
            g, h = row["games"]
            if key[0] not in g["side"]:
                g, h = h, g
            totals["units"] += 1
            for name, first, points in (("candidate", g["first"], g["points"]),
                                        ("baseline", h["first"], h["baseline_points"])):
                totals[name + "_firsts"] += int(first in key)
                totals[name + "_points"] += points
            totals["gained_firsts"] += int(g["first"] in key and h["first"] not in key)
            totals["lost_firsts"] += int(g["first"] not in key and h["first"] in key)
    return {k: totals[k] for k in ("units", "candidate_firsts", "baseline_firsts", "gained_firsts",
                                   "lost_firsts", "candidate_points", "baseline_points")}


def latency(times):
    ordered = sorted(times)
    return dict(p95_ms=ordered[ceil(.95*len(ordered))-1], p99_ms=ordered[ceil(.99*len(ordered))-1],
                peak_ms=ordered[-1], mean_ms=round(sum(ordered)/len(ordered), 3))


def summarize(rows, times):
    games = [g for row in rows for g in row["games"]]
    flips = Counter(sum(bool(g["points"]) for g in row["games"]) for row in rows)
    margins = Counter(sum(g["points"]-g["baseline_points"] for g in row["games"]) for row in rows)
    calls = Counter()
    for g in games:
        calls.update(g["calls"])
    n = flips[0] + flips[2]
    p = min(1., 2 * sum(comb(n, k) for k in range(min(flips[0], flips[2])+1)) / 2**n)
    divergent = [r["divergence"] for r in rows if r["divergence"]]
    causes = Counter("plan" if d["candidate"]["override"].get("reason") == "hand_plan"
                     else "counter" if any(t["bomb_timing"] for t in d.values()) else "other"
                     for d in divergent)
    return dict(deals=len(rows), games=len(games), candidate_firsts=2*flips[2]+flips[1],
                baseline_firsts=2*flips[0]+flips[1], swept=flips[2], split=flips[1], lost_both=flips[0],
                paired_first_sign_test_p=p, candidate_points=sum(g["points"] for g in games),
                baseline_points=sum(g["baseline_points"] for g in games),
                points_pairs=dict(gain=sum(v for k, v in margins.items() if k > 0), tie=margins[0],
                                  loss=sum(v for k, v in margins.items() if k < 0)),
                no_bomb_teams=subset(rows), no_bomb_players=subset(rows, True),
                changed_deals=len(divergent), first_changes=dict(causes),
                latency={k: latency(v) for k, v in times.items()}, calls=dict(calls),
                fallbacks=calls["fallbacks"], timeouts=calls["timeouts"], budget_limited=calls["budget_limited"],
                counter_timeouts=sum(calls[k + "_counter_timeout"] for k in times),
                plan_incomplete=sum(calls[k + "_hand_plan_incomplete"] for k in times),
                illegal=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=9136000)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget", type=float, default=.85)
    parser.add_argument("--mode", choices=("both", "counter", "plan", "mirror"), default="both")
    parser.add_argument("--no-bomb", action="store_true", help="Require two bomb-free hands on at least one side")
    parser.add_argument("--stop-seed", type=int, help="Exclusive seed limit for sampling without overlap")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pairs < 1 or args.workers < 1 or args.seed < 0 or args.budget <= 0:
        parser.error("Require positive pairs, workers and budget and nonnegative seed")
    if not os.getenv("PYTHONHASHSEED"):
        print("Set PYTHONHASHSEED=0 for reproducible ties.", file=sys.stderr)
    start = perf_counter()
    hashes = fingerprints()
    selected = seeds(args)
    rows, times = [], {"candidate": [], "baseline": []}
    print(f"{len(selected)} pairs, seeds {selected[0]} to {selected[-1]}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(args.budget,)) as pool:
        tasks = [(s, args.mode, args.no_bomb) for s in selected]
        for row, timings in pool.map(pair, tasks):
            rows.append(row)
            for k, v in timings.items():
                times[k].extend(v)
            if len(rows) % 16 == 0 or len(rows) == args.pairs:
                summary = summarize(rows, times)
                elapsed = round(perf_counter() - start, 2)
                if hashes != fingerprints():
                    raise RuntimeError("Inputs changed during comparison")
                print(f"{elapsed}s", summary, flush=True)
                if args.output:
                    report = dict(complete=len(rows) == args.pairs, summary=summary, seed=args.seed,
                                  workers=args.workers, budget_seconds=args.budget, elapsed_seconds=elapsed,
                                  hash_seed=os.getenv("PYTHONHASHSEED"), mode=args.mode, no_bomb=args.no_bomb,
                                  debug_prior=list(range(1, 8)), source_sha256=hashes, results=rows)
                    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
