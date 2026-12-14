"""Full-game paired test of control and cooperation against the previous P0 policy."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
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
from review import compare_p0
from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from rules import PARTNER, SEATS, classify


VERSIONS = ("candidate", "baseline")
EXTRA = ("hold_belief.py", "initiative.py", "cooperation.py", "bomb_log.py", "review/compare_control.py")
NEW_REASONS = {"yield_partner", "receive_wind", "deny_wind", "cover_partner", "feed_partner", "continue_lead"}
METRICS = {
    "bomb_lead": ("bombs", "Non-final bombs followed immediately by a free lead from the bomber."),
    "two_leads": ("bombs", "Two consecutive free leads by the bomber, or the first free lead goes out."),
    "yield_pass": ("yield_chances", "Passed despite a legal reply to a live partner."),
    "yield_lead": ("yield_pass", "After a voluntary pass, partner led the next play freely."),
    "short_yield_lead": ("short_yields", "Same as yield_lead, partner had 1-3 cards left at pass time."),
    "receive_wind": ("wind_chances", "After going out with partner still active and game continuing, "
                     "partner immediately led the next play freely."),
    "deny_wind": ("deny_chances", "Beat a finished enemy's top play when a legal reply was available."),
    "cover": ("cover_chances", "Before first place, with partner on 1-3 and a live enemy on top, "
              "beat that enemy when possible. Exclude own immediate finishes."),
    "cover_first": ("cover", "Partner went out first on their next turn after that cover."),
    "feed_exit": ("feed_chances", "When leading with one card left at the next active seat (partner), "
                  "partner immediately went out in response. Exclude own direct finishes."),
}


@dataclass(frozen=True)
class Turn:
    seat: str
    owner: str | None
    mate_left: int
    owner_out: bool = False
    can_reply: bool = False
    played: bool = True
    bomb: bool = False
    out: bool = False
    before_first: bool = True
    over: bool = False


def outcomes(turns):
    """Count by acting seat, independent of policy labels and override traces.

    A direct lead must be the next non-pass action. Winning back a trick after
    an intervening counter does not count as holding the original play.
    """
    counts = {s: Counter() for s in SEATS}
    next_play = following = immediate = None
    next_turn = {}
    for turn in reversed(turns):
        actor, mate = turn.seat, PARTNER[turn.seat]
        c = counts[actor]
        leader = next_play.seat if next_play and next_play.owner is None else None
        if turn.bomb and not turn.out:
            c["bombs"] += 1
            if leader == actor:
                c["bomb_lead"] += 1
                if next_play.out or (following and following.seat == actor and following.owner is None):
                    c["two_leads"] += 1
        if turn.out and turn.mate_left and not turn.over:
            c["wind_chances"] += 1
            c["receive_wind"] += int(leader == mate)
        if (turn.owner is None and turn.mate_left == 1 and not turn.out and not turn.before_first
                and immediate and immediate.seat == mate):
            c["feed_chances"] += 1
            c["feed_exit"] += int(immediate.out)
        if turn.can_reply and turn.owner == mate and turn.mate_left:
            c["yield_chances"] += 1
            if not turn.played:
                c["yield_pass"] += 1
                c["yield_lead"] += int(leader == mate)
                if turn.mate_left <= 3:
                    c["short_yields"] += 1
                    c["short_yield_lead"] += int(leader == mate)
        if turn.can_reply and turn.owner not in (actor, mate, None):
            if turn.owner_out:
                c["deny_chances"] += 1
                c["deny_wind"] += int(turn.played)
            elif turn.before_first and 1 <= turn.mate_left <= 3 and not turn.out:
                c["cover_chances"] += 1
                if turn.played:
                    c["cover"] += 1
                    reply = next_turn.get(mate)
                    if reply and reply.before_first and reply.out:
                        c["cover_first"] += 1
        next_turn[actor] = turn
        immediate = turn
        if turn.played:
            following, next_play = next_play, turn
    return counts


def rates(counts):
    return {name: dict(hits=counts[name], total=counts[denom],
                       rate=round(counts[name] / counts[denom], 6) if counts[denom] else None)
            for name, (denom, _) in METRICS.items()}


def fingerprints(mirror):
    hashes = compare_p0.fingerprints()
    for name in EXTRA:
        path = ROOT / name
        if path.is_file() or not mirror:
            hashes[name] = sha256(path.read_bytes()).hexdigest()
    return hashes


def setup(budget, mirror):
    global template
    import torch
    torch.set_num_threads(1)
    template = Agent(budget, "danlm")
    model = template.model
    model.optimize_chain = False  # Isolate this earlier control-versus-P0 comparison.
    if not mirror and not hasattr(model, "optimize_control"):
        raise ValueError("Missing optimize_control switch")
    model.optimize_head = model.optimize_points = model.optimize_bombs = True
    model.two_stage = model.optimize_plan = True
    model.opponents.carry_debug = False
    for source in (model.opponents, model.counter_choices):
        source.games = tuple((n, rows) for n, rows in source.games if 1 <= n <= 9)
        if sorted(n for n, _ in source.games) != list(range(1, 10)):
            raise ValueError("Require DEBUG 1 through 9 in both profiles")


def compact(action, trace):
    """Only this small snapshot at the first differing step enters the report."""
    reason = trace.get("override", {}).get("reason", trace.get("reason", "unknown"))
    data = {"action": action, "reason": reason}
    for key in ("cooperation", "bomb_timing", "bomb_decision", "initiative", "counter_timeout", "belief"):
        item = trace.get(key)
        if isinstance(item, dict):
            item = {k: v for k, v in item.items() if isinstance(v, (str, int, float))}
        if item:
            data[key] = item
    follow = trace.get("bomb_timing", {}).get("follow")
    if follow:
        data["follow"] = {k:follow[k] for k in ("turns", "lead", "continuation", "bonus")}
    return data


def game(hands, number, side, mirror):
    # No shared seat state, even across mirrored games. The network is read-only.
    net = template.model.net
    agents = {s: deepcopy(template, {id(net): net}) for s in SEATS}
    for s, agent in agents.items():
        agent.model.optimize_control = not mirror and s in side
    state = ReplayState(hands)
    turns, details = [], []
    totals = {k: Counter() for k in VERSIONS}
    times = {k: [] for k in VERSIONS}
    while not state.over:
        s, owner = state.seat, state.owner
        version = "candidate" if s in side else "baseline"
        req, trace = dict(state.request(), game_no=number), {}
        start = perf_counter()
        action = agents[s].act(req, trace)
        ms = (perf_counter() - start) * 1000
        times[version].append(round(ms, 3))
        calls = totals[version]
        calls["decisions"] += 1
        calls["timeouts"] += int(ms >= 2000)
        calls["fallbacks"] += int(bool(trace.get("fallback_reason")))
        calls["budget_limited"] += int(bool(trace.get("truncated") or trace.get("generation_budget_reached")))
        calls["counter_timeouts"] += int(bool(trace.get("counter_timeout")))
        calls["plan_incomplete"] += int(trace.get("hand_plan", {}).get("complete") is False)
        reason = trace.get("override", {}).get("reason")
        if reason:
            if reason in NEW_REASONS and (mirror or s not in side):
                raise ValueError(f"New override reached a baseline seat: {reason}")
            calls["override_" + reason] += 1
        for key in ("bomb_timing", "cooperation", "initiative", "belief"):
            if key in trace:
                calls[key + "_evaluations"] += 1
        if trace.get("bomb_decision"):
            calls["legal_bomb_" + trace["bomb_decision"]["outcome"]] += 1
        follow = trace.get("bomb_timing", {}).get("follow")
        if follow and follow.get("continuation") is not None:
            calls["continuation_evaluations"] += 1
        played = action["action"] == "play"
        bomb = played and classify(action["cards"], action.get("wildcard")).tier > 1
        # A response candidate list includes PASS. A lone pass is forced.
        can_reply = (owner is not None and trace.get("candidate_count", 0) > 1
                     and not trace.get("fallback_reason") and not trace.get("generation_budget_reached"))
        mate_left = len(state.hands[PARTNER[s]])
        before_first, owner_out = not state.finished, owner in state.finished
        state.advance(action)  # Raises on any illegal action. No invalid game can score.
        turns.append(Turn(s, owner, mate_left, owner_out, can_reply, played, bomb,
                          not state.hands[s], before_first, state.over))
        details.append(compact(action, trace))
    counts = outcomes(turns)
    for s, c in counts.items():
        totals["candidate" if s in side else "baseline"].update(c)
    sn, ew = state.score()
    result = dict(side=side, first=state.finished[0], finishers=state.finished,
                  points=sn if side == "SN" else ew, baseline_points=ew if side == "SN" else sn,
                  calls=totals)
    return result, turns, details, times


def pair(task):
    seed, mirror = task
    hands = deal(seed)
    a, b = [game(hands, 1_000_001 + seed, side, mirror) for side in compare_p0.SIDES]
    divergence = None
    for i, (x, y) in enumerate(zip(a[2], b[2])):
        if x["action"] != y["action"]:
            t = a[1][i]
            if t.seat != b[1][i].seat:
                raise ValueError(f"Turn order differs at seed {seed}")
            candidate, baseline = (x, y) if t.seat in a[0]["side"] else (y, x)
            divergence = dict(step=i+1, seat=t.seat, before_first=t.before_first, owner=t.owner,
                              partner_left=t.mate_left, candidate=candidate, baseline=baseline)
            break
    if not divergence and len(a[1]) != len(b[1]):
        raise ValueError("Game lengths differ without any differing action")
    return dict(seed=seed, divergence=divergence, games=[a[0], b[0]]), {k: a[3][k]+b[3][k] for k in VERSIONS}


def summarize(rows, times):
    games = [g for row in rows for g in row["games"]]
    calls = {v: Counter() for v in VERSIONS}
    for g in games:
        for version in VERSIONS:
            calls[version].update(g["calls"][version])
    flips = Counter(sum(bool(g["points"]) for g in row["games"]) for row in rows)
    margins = Counter(sum(g["points"]-g["baseline_points"] for g in row["games"]) for row in rows)
    n = flips[0] + flips[2]
    p = min(1., 2 * sum(comb(n, k) for k in range(min(flips[0], flips[2])+1)) / 2**n)
    changes = [r["divergence"] for r in rows if r["divergence"]]
    reasons = Counter(d["baseline"]["reason"] + " -> " + d["candidate"]["reason"] for d in changes)
    return dict(deals=len(rows), games=len(games), candidate_firsts=2*flips[2]+flips[1],
                baseline_firsts=2*flips[0]+flips[1], swept=flips[2], split=flips[1], lost_both=flips[0],
                paired_first_sign_test_p=p, candidate_points=sum(g["points"] for g in games),
                baseline_points=sum(g["baseline_points"] for g in games),
                points_pairs=dict(gain=sum(v for k,v in margins.items() if k > 0), tie=margins[0],
                                  loss=sum(v for k,v in margins.items() if k < 0)),
                changed_deals=len(changes), changed_before_first=sum(d["before_first"] for d in changes),
                first_changes=dict(reasons), latency={v: compare_p0.latency(times[v]) for v in VERSIONS},
                calls=calls, metrics={v: rates(calls[v]) for v in VERSIONS}, illegal=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1371000)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget", type=float, default=.85)
    parser.add_argument("--mirror", action="store_true", help="Use the prior P0 policy on both sides")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pairs < 1 or args.workers < 1 or args.seed < 0 or args.budget <= 0:
        parser.error("Require positive pairs, workers and budget and nonnegative seed")
    if not os.getenv("PYTHONHASHSEED"):
        print("Set PYTHONHASHSEED=0 before running for reproducible ties.", file=sys.stderr)
    start = perf_counter()
    hashes = fingerprints(args.mirror)
    rows, times = [], {k: [] for k in VERSIONS}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(args.budget, args.mirror)) as pool:
        tasks = [(seed, args.mirror) for seed in range(args.seed, args.seed + args.pairs)]
        for row, timings in pool.map(pair, tasks):
            rows.append(row)
            for k, v in timings.items():
                times[k].extend(v)
            if len(rows) % 16 == 0 or len(rows) == args.pairs:
                summary = summarize(rows, times)
                elapsed = round(perf_counter() - start, 2)
                if hashes != fingerprints(args.mirror):
                    raise RuntimeError("Source revision changed during comparison")
                print(f"{elapsed}s", {k:v for k,v in summary.items() if k not in ("calls","metrics")}, flush=True)
                if args.output:
                    report = dict(complete=len(rows) == args.pairs, summary=summary, seed=args.seed,
                                  workers=args.workers, budget_seconds=args.budget, elapsed_seconds=elapsed,
                                  hash_seed=os.getenv("PYTHONHASHSEED"), mirror=args.mirror,
                                  definitions=METRICS, debug_prior=list(range(1, 10)),
                                  source_sha256=hashes, results=rows)
                    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
