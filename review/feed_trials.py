"""Target one-card partner offers on natural control-policy leads, through first place."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_continuation as policy
from review.debug1_branches import ReplayState, observed_action
from review.evaluate_head import deal
from review.replay_export import signature
from rules import PARTNER, SEATS, classify, generate, rank, strength, validate


def fingerprints():
    names = ("review/feed_trials.py", "review/evaluate_head.py", "review/debug1_branches.py")
    return dict(policy.fingerprints(), **{k: sha256((ROOT / k).read_bytes()).hexdigest() for k in names})


def players():
    agents = policy.players(())
    if not all(x.model.optimize_support and not x.model.optimize_continuation for x in agents.values()):
        raise ValueError("Unexpected baseline policy")
    return agents


def act(agent, req, stats):
    trace = {}
    start = perf_counter()
    action = agent.act(req, trace)
    ms = (perf_counter() - start) * 1000
    stats["calls"] += 1
    stats["peak_ms"] = max(stats["peak_ms"], round(ms, 2))
    stats["counter_timeout"] += int(bool(trace.get("counter_timeout")))
    stats["mc_timeout"] += int(trace.get("monte_carlo", {}).get("status") == "timeout")
    if (not agent.model.history.complete or len(agent.model.history.events) != req["seq"] - 1
            or ms >= 2000 or any(trace.get(k) for k in ("fallback_reason", "generation_budget_reached", "truncated"))):
        raise RuntimeError(f"Incomplete decision {req['game_no']}/{req['seq']}")
    return action, trace


def append_turn(state, path, action):
    turn = dict(step=state.seq, seat=state.seat, lead=state.owner is None, action=action)
    state.advance(action)
    path.append(turn)


def outcome(path, partner_card):
    root, first = path[0], path[-1]["seat"]
    seat = root["seat"]
    mate = PARTNER[seat]
    team = (seat, mate)
    cards = root["action"]["cards"]
    end = next((i for i, t in enumerate(path[1:], 1) if t["lead"]), len(path))
    reply = path[1]["action"]
    played = reply["action"] == "play"
    move = classify(reply["cards"], reply.get("wildcard")) if played else None
    lower = len(cards) == 1 and strength(cards[0]) < strength(partner_card)
    denied = lower and played and (len(path) == 2 or move.tier > 1 or move.main >= strength(partner_card))
    return dict(first=first, team_first=first in team, partner_first=first == mate,
                single=len(cards) == 1, lower_than_partner=lower, next_enemy_played=played,
                next_enemy_bomb=bool(played and move.tier > 1), denied=denied,
                partner_immediate=first == mate and len(path) == 3,
                partner_exit=first == mate and end == len(path),
                rival_exit=first not in team and end == len(path),
                trick_control=path[min(end, len(path)-1)]["seat"] in team)


def new_branch(state, agents, number, root, stats):
    # Start from the real cards at this turn. The agent sees only its own request.
    path = []
    append_turn(state, path, root)
    while not state.finished:
        req = dict(state.request(), game_no=number)
        action, _ = act(agents[state.seat], req, stats)
        append_turn(state, path, action)
    return path


def eligible(state):
    if state.owner is not None or len(state.hands[PARTNER[state.seat]]) != 1:
        return False
    hand = state.hands[state.seat]
    return len(hand) > 10 or not any(x.n == len(hand) for x in generate(hand, variants=None))


def probe(state, agents, number, stats):
    seat = state.seat
    req = dict(state.request(), game_no=number)
    # Freeze all mutable histories before the control acts. The immutable net is shared.
    net = agents[seat].model.net
    alt = deepcopy(agents, {id(net): net})
    alt[seat].model.optimize_continuation = True
    baseline, old = act(agents[seat], req, stats)
    selected, trace = act(alt[seat], req, stats)
    alt[seat].model.optimize_continuation = False
    info = trace.get("continuation", {})
    if info and info["mode"] != "feed":
        raise ValueError("Unexpected mode")
    override = trace.get("override", {}).get("reason")
    changed = signature(selected) != signature(baseline)
    applied = (changed and override == "continuation" and info.get("applied")
               and signature(info["original"]) == signature(baseline)
               and signature(info["selected"]) == signature(selected))
    if validate(req["hand"], selected, None):
        raise ValueError("Illegal candidate lead")
    # A difference before the extra search may be due to wall-clock limits.
    path = new_branch(deepcopy(state), alt, number, selected, stats) if applied else None
    partner_card, = state.hands[PARTNER[seat]]
    counts = {s: len(h) for s, h in state.hands.items()}
    freq = Counter(map(rank, req["hand"]))
    singles = [c for c in req["hand"] if c != "H2" and freq[rank(c)] == 1]
    return baseline, dict(step=state.seq, seat=seat, hand=req["hand"], counts=counts,
                          isolated=singles, baseline=baseline, candidate=selected,
                          old_reason=old.get("override", {}).get("reason", old.get("reason")),
                          new_reason=override or trace.get("reason"), trace=info,
                          changed=changed, applied=bool(applied), unpaired=changed and not applied,
                          hindsight_partner=partner_card, alternative_path=path)


def trial(task):
    seed, saved = task
    number = seed + 1_000_001
    state = ReplayState(deal(seed))
    agents, path, cases, stats = players(), [], [], Counter()
    while not state.finished:
        seat = state.seat
        if eligible(state):
            action, case = probe(state, agents, number, stats)
            cases.append(case)
            if saved is not None and signature(saved[len(path)]["action"]) != signature(action):
                raise ValueError(f"Baseline drift at {seed}/{state.seq}")
        elif saved is None:
            action, _ = act(agents[seat], dict(state.request(), game_no=number), stats)
        else:
            turn = saved[len(path)]
            if (turn["step"], turn["seat"]) != (state.seq, seat):
                raise ValueError("Stale replay")
            action = turn["action"]
            observed_action(dict(state.request(), game_no=number), agents[seat], deepcopy(action))
        append_turn(state, path, action)
    if saved is not None and saved != path:
        raise ValueError("Different baseline trajectory")
    for c in cases:
        before = path[c["step"]-1:]
        c["old"] = outcome(before, c["hindsight_partner"])
        c["new"] = (outcome(c["alternative_path"] or before, c["hindsight_partner"])
                    if not c["unpaired"] else None)
    return dict(seed=seed, steps=len(path), stats=stats, cases=cases, baseline_path=path if cases else None)


def summarize(rows):
    cases = [c for r in rows for c in r["cases"]]
    paired = [c for c in cases if not c["unpaired"]]
    changed = [c for c in paired if c["applied"]]
    def metrics(items):
        keys = ("team_first", "partner_first", "partner_immediate", "rival_exit", "single",
                "lower_than_partner", "next_enemy_played", "next_enemy_bomb", "denied", "trick_control")
        return {k: {v: sum(c[k][v] for c in items) for v in keys} for k in ("old", "new")}
    return dict(deals=len(rows), opportunity_deals=sum(bool(r["cases"]) for r in rows),
                opportunities=len(cases), isolated=sum(bool(c["isolated"]) for c in cases),
                comparisons=sum("candidates" in c["trace"] for c in cases),
                reasons=Counter(c["trace"].get("reason", "not_called") for c in cases),
                unpaired=len(cases)-len(paired), applied=len(changed),
                gains=sum(c["new"]["team_first"] and not c["old"]["team_first"] for c in changed),
                losses=sum(c["old"]["team_first"] and not c["new"]["team_first"] for c in changed),
                all_paired=metrics(paired), changed_only=metrics(changed),
                calls=sum(r["stats"]["calls"] for r in rows), peak_ms=max(r["stats"]["peak_ms"] for r in rows),
                mc_timeouts=sum(r["stats"]["mc_timeout"] for r in rows),
                counter_timeouts=sum(r["stats"]["counter_timeout"] for r in rows))


def run(args):
    start, checks = perf_counter(), fingerprints()
    parent = None
    tasks = [(s, None) for s in range(args.seed, args.seed + args.deals)]
    if args.replay:
        data = args.replay.read_bytes()
        prior = json.loads(data)
        tasks = [(r["seed"], r["baseline_path"]) for r in prior["results"] if r["baseline_path"]]
        parent = dict(sha256=sha256(data).hexdigest(), original_deals=prior["summary"]["deals"])
        if not tasks or args.budget != prior["budget_seconds"]:
            raise ValueError("Need matching budget and saved feed opportunities")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=policy.setup, initargs=(args.budget,)) as pool:
        for row in pool.map(trial, tasks):
            rows.append(row)
            if len(rows) % 20 == 0 or len(rows) == len(tasks):
                if checks != fingerprints():
                    raise RuntimeError("Source changed during trials")
                totals = summarize(rows)
                print(round(perf_counter()-start, 2), {k: totals[k] for k in
                      ("deals", "opportunities", "comparisons", "applied", "gains", "losses")}, flush=True)
    return dict(summary=totals, workers=args.workers, elapsed_seconds=round(perf_counter()-start, 2),
                budget_seconds=args.budget, hash_seed=0, source_sha256=checks, replay_of=parent,
                definitions=[
                    "Synthetic DanLM self-play to first place. All four seats enable support and disable continuation.",
                    "Every non-finishing free lead with partner on one is tested. Independent root-only switches share the baseline trajectory.",
                    "Replays include only saved deals with opportunities. The original denominator is in replay_of.",
                    "Only applied feed changes receive a new continuation on the same deal. Other differences are unpaired.",
                    "Partner card and denial are hindsight labels. Denied counts lower singles cut by the intervening rival before partner can exit.",
                    "A trick stops on first exit or the next free lead. Counts can share the same winner and are not independent win-rate estimates."
                ], results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6200000)
    parser.add_argument("--deals", type=int, default=160)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=float, default=.85)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0" or not (1 <= args.workers <= 4) or min(args.deals,args.budget) <= 0:
        parser.error("Require PYTHONHASHSEED=0, 1-4 workers and positive deals/budget")
    if args.replay and args.replay.resolve() == args.output.resolve():
        parser.error("Choose a separate output path")
    result = run(args)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
