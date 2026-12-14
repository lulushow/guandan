"""Compare the chain policy to the preceding control policy on paired deals."""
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

from review import compare_control as control
from review.compare_control import Turn, VERSIONS
from review.compare_p0 import SIDES
from review.debug1_branches import ReplayState, observed_action
from review.evaluate_head import deal
from rules import PARTNER, SEATS, classify


EXTRA = ("review/compare_chain.py", "reserve_model.py", "models/reserve.json", "chain_risk.py")
STAGES = {
    "countered": "Opponent directly countered the initial bomb.",
    "partner_counter": "Partner directly countered the initial bomb.",
    "first_exit": "The bomber had a free lead and finished on it.",
    "second_lead": "The bomber had a free lead, stayed in, and obtained another free lead.",
    "bomb_cut": "Opponent bombed the bomber's first non-finishing free lead.",
    "ordinary_cut": "Opponent beat the bomber's first non-finishing free lead with an ordinary play.",
    "partner_take": "Partner beat the bomber's first non-finishing free lead.",
}
CHAIN = {"first_exit", "second_lead"}
INTERRUPTIONS = {"bomb_cut", "ordinary_cut", "partner_take"}
DEFINITIONS = dict(
    control=control.METRICS, stages=STAGES,
    race="Each non-finishing bomb before first place. Use the next non-pass plays only. "
         "Second lead and first exit are counted as chain successes.",
    interruption="Conditional on taking a free lead after the bomb and not going out on it. "
                 "A partner taking over is separate from an opponent interception.",
    association="Observed team-first rates by bomb and team-game. Team-games with no eligible bomb "
                "are separate. The open subset excludes cases settled by the next two plays. "
                "Open_cut counts only opponent interceptions. Open_partner counts partner takeovers. "
                "Associations are descriptive. Multiple bombs within a game can share the result.",
    paired="At the first differing turn, compare the same actor's team on both sides of the crossover. "
           "Other decisions can differ after that move. Margin sums candidate minus baseline scores.",
    isolated="Replay the common prefix and force only the first differing move. Continue both branches "
             "under the previous control policy until first place. Additional branch calls are separate "
             "from the crossover totals. These effects concern local simulations only.",
    head_trial="Per-policy counts of internal rollout attempts and timeouts. Only completed calls add "
               "paired simulation votes. Positive/negative adjustments are support, not observed wins.")


def version(seat, side):
    return "candidate" if seat in side else "baseline"


def race_events(turns):
    """Classify each bomb once. Track win association separately from the events."""
    plays = [(i, t) for i, t in enumerate(turns, 1) if t.before_first and t.played]
    for index, (step, t) in enumerate(plays):
        if not t.bomb or t.out:
            continue
        actor, mate = t.seat, PARTNER[t.seat]
        reply_step, reply = plays[index + 1]
        if reply.seat != actor:
            category = "partner_counter" if reply.seat == mate else "countered"
        elif reply.out:
            category = "first_exit"
        else:
            if reply.owner is not None:
                raise ValueError("Bomber cannot follow own winning play")
            reply_step, reply = plays[index + 2]
            if reply.seat == actor and reply.owner is None:
                category = "second_lead"
            elif reply.seat == mate:
                category = "partner_take"
            else:
                category = "bomb_cut" if reply.bomb else "ordinary_cut"
        yield dict(step=step, seat=actor, stage=category, result_step=reply_step, ended=reply.out)


def race_counts(events, first, side):
    """Keep team-game denominators disjoint even after consecutive bombs."""
    totals = {v: Counter() for v in VERSIONS}
    for event in events:
        stage = event["stage"]
        c = totals[version(event["seat"], side)]
        c["bombs"] += 1
        c[stage] += 1
        c["chain" if stage in CHAIN else "no_chain"] += 1
        if stage in INTERRUPTIONS or stage == "second_lead":
            c["exposed"] += 1
            if not event["ended"]:
                group = {"second_lead": "open_second", "partner_take": "open_partner"}.get(stage, "open_cut")
                c[group] += 1
    for v, c in totals.items():
        c["game_chain" if c["chain"] else "game_no_chain" if c["bombs"] else "game_no_bomb"] += 1
        c["lead"] = c["exposed"] + c["first_exit"]
        if version(first, side) == v:
            c.update({key + "_won": n for key, n in c.items()})
    return totals


def ratio(n, d):
    return dict(hits=n, total=d, rate=round(n/d, 6) if d else None)


def race_summary(counts):
    rates = {key: ratio(counts[key], counts["bombs"])
             for key in ("lead", "chain", "countered", "partner_counter", "first_exit", "second_lead")}
    for key in ("bomb_cut", "ordinary_cut", "partner_take"):
        rates[key] = ratio(counts[key], counts["exposed"])
    rates["intercepted"] = ratio(counts["bomb_cut"] + counts["ordinary_cut"], counts["exposed"])
    rates["second_given_exposed"] = ratio(counts["second_lead"], counts["exposed"])
    assoc = {key: ratio(counts[key + "_won"], counts[key]) for key in (
        "chain", "no_chain", "open_second", "open_cut", "open_partner", "game_chain", "game_no_chain", "game_no_bomb",
        *STAGES)}
    return dict(rates=rates, team_first=assoc)


def fingerprints():
    hashes = control.fingerprints(False)
    for name in (*EXTRA, "head_rollout.py"):
        path = ROOT / name
        if name in EXTRA or path.is_file():
            hashes[name] = sha256(path.read_bytes()).hexdigest()
    return hashes


def setup(budget, mirror=False):
    control.setup(budget, False)
    model = control.template.model
    if not hasattr(model, "optimize_chain"):
        raise ValueError("Missing optimize_chain switch")
    model.optimize_control = True
    model.optimize_chain = False
    model.optimize_pressure = False  # Isolate the previous experiment.
    reserve = model.reserve_model
    reserve.games = tuple(item for item in reserve.games if 1 <= item[0] <= 9)
    if sorted(item[0] for item in reserve.games) != list(range(1, 10)):
        raise ValueError("Require one reserve profile for each of DEBUG 1 through 9")


def players(side):
    template = control.template
    net = template.model.net
    agents = {s: deepcopy(template, {id(net): net}) for s in SEATS}
    for s, agent in agents.items():
        agent.model.optimize_chain = s in side
    return agents


def count_call(calls, trace, ms):
    calls["decisions"] += 1
    calls["timeouts"] += int(ms >= 2000)
    calls["fallbacks"] += int(bool(trace.get("fallback_reason")))
    calls["budget_limited"] += int(bool(trace.get("truncated") or trace.get("generation_budget_reached")))
    calls["counter_timeouts"] += int(bool(trace.get("counter_timeout")))
    calls["plan_incomplete"] += int(trace.get("hand_plan", {}).get("complete") is False)
    reason = trace.get("override", {}).get("reason")
    if reason:
        calls["override_" + reason] += 1
    for name in ("bomb_timing", "cooperation", "initiative", "belief"):
        if name in trace:
            calls[name + "_evaluations"] += 1
    if trace.get("bomb_decision"):
        calls["legal_bomb_" + trace["bomb_decision"]["outcome"]] += 1
    follow = trace.get("bomb_timing", {}).get("follow")
    if follow and follow.get("continuation") is not None:
        calls["continuation_evaluations"] += 1
    for name in ("head_trial", "post_bomb"):
        result = trace.get(name)
        if not isinstance(result, dict):
            continue
        calls[name + "_attempts"] += 1
        if result.get("timeout"):
            calls[name + "_timeouts"] += 1
            continue
        calls[name + "_complete"] += 1
        if name == "head_trial":
            for key in ("pairs", "gained", "lost", "candidate_first", "alternative_first", "free_leads",
                        "countered", "countered_wins", "mate_first"):
                calls[name + "_" + key] += result.get(key, 0)
            # Risk guards may veto a trial's proposed adjustment.
            delta = result.get("applied", result.get("adjustment", 0.))
            calls["head_trial_positive"] += int(delta > 0.)
            calls["head_trial_negative"] += int(delta < 0.)


def game(hands, number, side, mirror):
    """Use the validated control replay and metrics, varying only optimize_chain."""
    agents = players("" if mirror else side)
    state = ReplayState(hands)
    turns, details = [], []
    calls, times = {v: Counter() for v in VERSIONS}, {v: [] for v in VERSIONS}
    while not state.over:
        s, owner = state.seat, state.owner
        v = version(s, side)
        req, trace = dict(state.request(), game_no=number), {}
        start = perf_counter()
        action = agents[s].act(req, trace)
        ms = (perf_counter() - start) * 1000
        times[v].append(round(ms, 3))
        count_call(calls[v], trace, ms)
        played = action["action"] == "play"
        bomb = played and classify(action["cards"], action.get("wildcard")).tier > 1
        can_reply = (owner is not None and trace.get("candidate_count", 0) > 1
                     and not trace.get("fallback_reason") and not trace.get("generation_budget_reached"))
        mate_left = len(state.hands[PARTNER[s]])
        before, out = not state.finished, owner in state.finished
        state.advance(action)
        turns.append(Turn(s, owner, mate_left, out, can_reply, played, bomb, not state.hands[s], before, state.over))
        detail = control.compact(action, trace)
        for key in ("initiative", "head_trial", "post_bomb", "bomb_timing"):
            if key in trace:
                detail[key] = trace[key]
        details.append(detail)
    for s, totals in control.outcomes(turns).items():
        calls[version(s, side)].update(totals)
    sn, ew = state.score()
    result = dict(side=side, first=state.finished[0], finishers=state.finished,
                  points=sn if side == "SN" else ew, baseline_points=ew if side == "SN" else sn,
                  calls=calls, race=list(race_events(turns)))
    return result, turns, details, times


def flip(seat, new_first, old_first):
    team = (seat, PARTNER[seat])
    if (new_first in team) == (old_first in team):
        return "same"
    return "gained" if new_first in team else "lost"


def isolated(hands, number, prefix, divergence):
    """Force a single changed action following identical visible histories."""
    results = {}
    calls = Counter()
    for v in VERSIONS:
        agents, state = players(""), ReplayState(hands)
        for action in [*prefix, divergence[v]["action"]]:
            req = dict(state.request(), game_no=number)
            if state.seq == divergence["step"] and state.seat != divergence["seat"]:
                raise ValueError("Branch seat mismatch")
            observed_action(req, agents[state.seat], action)
            state.advance(action)
        while not state.finished:
            req, trace = dict(state.request(), game_no=number), {}
            start = perf_counter()
            action = agents[state.seat].act(req, trace)
            count_call(calls, trace, (perf_counter() - start) * 1000)
            state.advance(action)
        results[v] = state.finished[0]
    return dict(first=results, flip=flip(divergence["seat"], *[results[v] for v in VERSIONS]), calls=calls)


def outcome_at(bundle, index):
    result, turns, details, _ = bundle
    actor = turns[index].seat
    plays = [dict(step=i+1, seat=t.seat, action=details[i]["action"], out=t.out)
             for i, t in enumerate(turns) if i > index and t.played and t.before_first]
    event = next((e for e in result["race"] if e["step"] == index+1), None)
    return dict(first=result["first"], won=result["first"] in (actor, PARTNER[actor]),
                bomb_outcome=event, next_plays=plays[:3])


def pair(task):
    seed, mirror = task
    hands, number = deal(seed), 1_000_001 + seed
    a, b = [game(hands, number, side, mirror) for side in SIDES]
    difference = None
    for i, (x, y) in enumerate(zip(a[2], b[2])):
        if x["action"] == y["action"]:
            continue
        turn = a[1][i]
        if turn.seat != b[1][i].seat:
            raise ValueError(f"Different seat before divergence at seed {seed}")
        new, old = (a, b) if turn.seat in a[0]["side"] else (b, a)
        difference = dict(step=i+1, seat=turn.seat, before_first=turn.before_first, owner=turn.owner,
                          partner_left=turn.mate_left, candidate=new[2][i], baseline=old[2][i],
                          candidate_result=outcome_at(new, i), baseline_result=outcome_at(old, i),
                          flip=flip(turn.seat, new[0]["first"], old[0]["first"]),
                          margin=sum(g[0]["points"] - g[0]["baseline_points"] for g in (a, b)))
        if turn.before_first:
            difference["isolated"] = isolated(hands, number, [row["action"] for row in a[2][:i]], difference)
        break
    if difference is None and len(a[1]) != len(b[1]):
        raise ValueError("Length mismatch without action divergence")
    return (dict(seed=seed, games=[a[0], b[0]], divergence=difference),
            {v: a[3][v] + b[3][v] for v in VERSIONS})


def summarize(rows, times):
    summary = control.summarize(rows, times)
    counts = {v: Counter() for v in VERSIONS}
    paired, single, branch_calls = Counter(), Counter(), Counter()
    for row in rows:
        for g in row["games"]:
            for v, c in race_counts(g["race"], g["first"], g["side"]).items():
                counts[v].update(c)
        d = row["divergence"]
        if d and d["before_first"]:
            paired[d["flip"]] += 1
            single[d["isolated"]["flip"]] += 1
            branch_calls.update(d["isolated"]["calls"])
    if (paired["gained"], paired["lost"]) != (summary["swept"], summary["lost_both"]):
        raise ValueError("Head flips disagree with full-game outcomes")
    summary["race"] = {v: race_summary(counts[v]) for v in VERSIONS}
    for name, tally in (("paired", paired), ("isolated", single)):
        summary[name] = {key: tally[key] for key in ("gained", "same", "lost")}
    summary["branch_calls"] = branch_calls
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2001000)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=float, default=.85)
    parser.add_argument("--mirror", action="store_true", help="Both sides use the previous control policy.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.pairs, args.workers) < 1 or args.seed < 0 or args.budget <= 0:
        parser.error("Require positive pairs, workers and budget and nonnegative seed")
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 before starting Python for reproducible ties")
    start = perf_counter()
    hashes = fingerprints()
    rows, times = [], {v: [] for v in VERSIONS}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(args.budget,)) as pool:
        tasks = [(seed, args.mirror) for seed in range(args.seed, args.seed + args.pairs)]
        for row, timings in pool.map(pair, tasks):
            rows.append(row)
            for v in VERSIONS:
                times[v].extend(timings[v])
            if len(rows) % 16 == 0 or len(rows) == args.pairs:
                summary = summarize(rows, times)
                elapsed = round(perf_counter() - start, 2)
                if hashes != fingerprints():
                    raise RuntimeError("Source, model or prior changed during comparison")
                print(f"{elapsed}s", {k: summary[k] for k in ("deals", "candidate_firsts", "baseline_firsts",
                      "candidate_points", "baseline_points", "changed_deals", "paired", "isolated")}, flush=True)
                if args.output:
                    report = dict(complete=len(rows) == args.pairs, summary=summary, seed=args.seed,
                                  workers=args.workers, budget_seconds=args.budget, elapsed_seconds=elapsed,
                                  hash_seed=os.getenv("PYTHONHASHSEED"), mirror=args.mirror,
                                  definitions=DEFINITIONS, debug_prior=list(range(1, 10)),
                                  source_sha256=hashes, results=rows)
                    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
