"""Paired complete games with the MC switch as the only policy difference."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_pressure as pressure
from review.compare_chain import (SIDES, VERSIONS, Turn, control, flip, race_counts, race_events,
                                  race_summary, ratio, version)
from review.compare_p0 import latency
from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from rules import PARTNER, SEATS, classify


DEFINITIONS = dict(
    pressure.chain.DEFINITIONS,
    policy="Both sides use the pressure policy with DEBUG profiles 1-9 only. Only the candidate "
           "has optimize_mc enabled. Mirror disables it on both sides.",
    doubles="First two finishers are teammates. Count by winning policy. Swept and lost_both refer "
            "to wins in both legs of a deal, not both partners going out first and second.",
    paired_stats="Sum candidate minus baseline within each pair of games. A positive difference is "
                 "a gain. Exact two-sided sign-flip tests exchange the two policies within each deal.",
    single_enemy="At least one active rival has exactly one card before a non-finishing play. "
                 "Count each play once even if both rivals have one. Split by free lead or reply, "
                 "before or after first place. Direct exit means that rival immediately beat this "
                 "play and finished. Trick exit includes intervening replies before the next free "
                 "lead. Next exit looks through later tricks to the next finisher. Event counts can "
                 "share an eventual finisher. True lengths are used only for offline evaluation.",
    search="Each MC trace is a consultation. Status, completed samples and search time come from "
           "the policy. Proposed changes and executed overrides are separate. A fallback never "
           "counts as an executed override. All changed decisions retain the candidate estimates. "
           "Rollouts count fully evaluated candidate actions across sampled deals.",
    isolated="No additional rollout branches. First divergence and later outcomes describe full games.",
)


def fingerprints():
    hashes = pressure.fingerprints()
    for name in ("mc_search.py", "mc_rollout.py", "review/compare_mc.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def setup(budget):
    pressure.setup(budget)
    model = control.template.model
    # pressure.setup filters all three profiles in memory before any game is started.
    for profile in (model.opponents, model.counter_choices, model.reserve_model):
        if sorted(x[0] for x in profile.games) != list(range(1, 10)):
            raise ValueError("Expected one profile for each of DEBUG 1 through 9")
    model.optimize_pressure = True
    model.optimize_mc = False
    model.optimize_team = False  # Preserve the original MC-versus-pressure comparison.


def players(side):
    agents = pressure.players(SEATS)
    for seat, agent in agents.items():
        agent.model.optimize_mc = seat in side
    return agents


def search_record(trace, enabled, step, seat, action):
    info = trace.get("monte_carlo")
    override = trace.get("override", {})
    selected = override.get("reason") in ("monte_carlo", "team_search", "support")
    if not enabled and (info is not None or selected):
        raise ValueError("MC reached a baseline seat")
    if info is None:
        if selected:
            raise ValueError("Missing search trace for MC override")
        return None
    changed = bool(info.get("changed"))
    applied = selected and not trace.get("fallback_reason")
    confirmation = info.get("confirmation") or {}
    row = dict(step=step, seat=seat, mode=info.get("mode") or "other",
               status=info.get("status") or "unknown", samples=info.get("samples") or 0,
               verification_samples=confirmation.get("samples",0),
               supported=bool(confirmation.get("supported")),
               candidates=len(info.get("candidates") or []), elapsed_ms=info.get("elapsed_ms"),
               changed=changed, applied=applied)
    if "team" in info:
        row["team"] = bool(info["team"])
    if applied or changed:
        row.update(monte_carlo=info, override=override, action=action)
    return row


def search_summary(rows):
    def totals(items):
        times = [x["elapsed_ms"] for x in items if x["elapsed_ms"] is not None]
        completed = [x["elapsed_ms"] for x in items if x["elapsed_ms"] is not None and x["status"] == "complete"]
        return dict(attempts=len(items), complete=sum(x["status"] == "complete" for x in items),
                    status=Counter(x["status"] for x in items), samples=sum(x["samples"] for x in items),
                    rollouts=sum(x["samples"] * x["candidates"] for x in items if x["status"] == "complete"),
                    confirmations=sum(bool(x.get("verification_samples")) for x in items),
                    confirmed=sum(bool(x.get("supported")) for x in items),
                    verification_rollouts=sum(2*x.get("verification_samples",0) for x in items),
                    candidates=sum(x["candidates"] for x in items), changed=sum(x["changed"] for x in items),
                    applied=sum(x["applied"] for x in items), latency=latency(times) if times else None,
                    completed_latency=latency(completed) if completed else None)
    modes = sorted({x["mode"] for x in rows})
    return dict(totals(rows), modes={k: totals([x for x in rows if x["mode"] == k]) for k in modes})


def single_enemy_events(turns, details):
    """Use the actual pre-action lengths only after play. Ignore passes and own finishes."""
    for i, t in enumerate(turns):
        if not t.played or t.out:
            continue
        sizes = details[i]["sizes"]
        short = [s for s in SEATS if s not in (t.seat, PARTNER[t.seat]) and sizes[s] == 1]
        if not short:
            continue
        direct = trick = False
        first_reply = same_trick = True
        for later in turns[i+1:]:
            if not later.played:
                continue
            if later.owner is None:
                same_trick = False
            if later.out:
                exits = later.seat in short
                trick = same_trick and exits
                direct = first_reply and later.owner == t.seat and trick
                break
            first_reply = False
        else:
            raise ValueError("Incomplete play after one-card threat")
        yield dict(step=i+1, seat=t.seat, short=short, before_first=t.before_first,
                   lead=t.owner is None, size=len(details[i]["action"]["cards"]),
                   direct=direct, trick=trick, next_exit=exits)


def single_summary(rows):
    def split(items):
        result = {"plays": len(items)}
        for kind in ("single", "multi"):
            data = [e for e in items if (e["size"] == 1) == (kind == "single")]
            result[kind] = dict(share=ratio(len(data), len(items)),
                                **{k: ratio(sum(e[k] for e in data), len(data))
                                   for k in ("direct", "trick", "next_exit")})
        return result
    return {name: split([e for e in rows if (head is None or head == e["before_first"])
                         and (lead is None or lead == e["lead"])])
            for name, head, lead in (("all", None, None), ("lead", None, True), ("follow", None, False),
                                     ("before_first", True, None), ("after_first", False, None),
                                     ("head_lead", True, True), ("head_follow", True, False),
                                     ("placement_lead", False, True), ("placement_follow", False, False))}


def game(hands, number, side, mirror, *, make_players=None, both_mc=False):
    agents, state = (make_players or players)("" if mirror else side), ReplayState(hands)
    turns, details, searches, issues = [], [], [], []
    calls, times = {v: Counter() for v in VERSIONS}, {v: [] for v in VERSIONS}
    while not state.over:
        s, owner = state.seat, state.owner
        v = version(s, side)
        req, trace = dict(state.request(), game_no=number), {}
        start = perf_counter()
        action = agents[s].act(req, trace)
        ms = (perf_counter() - start) * 1000
        times[v].append(round(ms, 3))
        pressure.count_call(calls[v], trace, ms, True)
        search = search_record(trace, both_mc or (v == "candidate" and not mirror), state.seq, s, action)
        if search is not None:
            searches.append(search)
        if ms >= 2000 or any(trace.get(k) for k in ("fallback_reason", "truncated", "generation_budget_reached")):
            issues.append(dict(step=state.seq, seat=s, ms=round(ms, 3), fallback=trace.get("fallback_reason"),
                               rejected=trace.get("rejected_response"), truncated=trace.get("truncated"),
                               generation=trace.get("generation_budget_reached")))
        sizes = {p: len(h) for p, h in state.hands.items()}
        played = action["action"] == "play"
        move = classify(action["cards"], action.get("wildcard")) if played else None
        can_reply = (owner is not None and trace.get("candidate_count", 0) > 1 and
                     not trace.get("fallback_reason") and not trace.get("generation_budget_reached"))
        before, out = not state.finished, owner in state.finished
        state.advance(action)  # Reject any illegal actual response before reporting a score.
        turns.append(Turn(s, owner, sizes[PARTNER[s]], out, can_reply, played, bool(move and move.tier > 1),
                          not state.hands[s], before, state.over))
        detail = control.compact(action, trace)
        detail.update(sizes=sizes, kind=move.kind if played else "PASS", ms=round(ms, 3))
        for key in ("override", "pressure", "monte_carlo", "fallback_reason", "post_bomb"):
            if key in trace:
                detail[key] = trace[key]
        details.append(detail)
    for s, totals in control.outcomes(turns).items():
        calls[version(s, side)].update(totals)
    sn, ew = state.score()
    result = dict(side=side, first=state.finished[0], finishers=state.finished, calls=calls,
                  points=sn if side == "SN" else ew, baseline_points=ew if side == "SN" else sn,
                  race=list(race_events(turns)), single_enemy=list(single_enemy_events(turns, details)),
                  searches=searches, issues=issues)
    return result, turns, details, times


def outcome_at(bundle, i):
    result, turns, details, _ = bundle
    actor = turns[i].seat
    plays = [dict(step=k+1, seat=t.seat, action=details[k]["action"], out=t.out)
             for k, t in enumerate(turns) if k > i and t.played]
    return dict(first=result["first"], won=result["first"] in (actor, PARTNER[actor]),
                finishers=result["finishers"], next_plays=plays[:3],
                bomb_outcome=next((e for e in result["race"] if e["step"] == i+1), None),
                single_enemy=next((e for e in result["single_enemy"] if e["step"] == i+1), None))


def pair(task, *, play_game=None):
    seed, mirror = task
    hands = deal(seed)
    a, b = [(play_game or game)(hands, 1_000_001 + seed, side, mirror) for side in SIDES]
    difference = None
    for i, (x, y) in enumerate(zip(a[2], b[2])):
        if x["action"] == y["action"]:
            continue
        t = a[1][i]
        if t.seat != b[1][i].seat or x["sizes"] != y["sizes"]:
            raise ValueError(f"Inconsistent common prefix at seed {seed}")
        new, old = (a, b) if t.seat in a[0]["side"] else (b, a)
        difference = dict(step=i+1, seat=t.seat, before_first=t.before_first, owner=t.owner,
                          partner_left=t.mate_left, candidate=new[2][i], baseline=old[2][i],
                          candidate_result=outcome_at(new, i), baseline_result=outcome_at(old, i),
                          flip=flip(t.seat, new[0]["first"], old[0]["first"]),
                          margin=sum(g[0]["points"] - g[0]["baseline_points"] for g in (a, b)))
        break
    if difference is None and len(a[1]) != len(b[1]):
        raise ValueError("Length mismatch without action divergence")
    return (dict(seed=seed, games=[a[0], b[0]], divergence=difference),
            {v: a[3][v] + b[3][v] for v in VERSIONS})


def paired_stats(margins):
    """Exact paired randomization distribution, ignoring ties that add no information."""
    dist = Counter({0: 1})
    for diff in margins:
        if diff:
            updated = Counter()
            for total, count in dist.items():
                updated[total+diff] += count
                updated[total-diff] += count
            dist = updated
    delta = sum(margins)
    p = sum(n for x, n in dist.items() if abs(x) >= abs(delta)) / sum(dist.values())
    return dict(gain=sum(x > 0 for x in margins), tie=margins.count(0), loss=sum(x < 0 for x in margins),
                delta=delta, sign_flip_p=p)


def summarize(rows, times):
    summary = control.summarize(rows, times)
    race = {v: Counter() for v in VERSIONS}
    singles = {v: [] for v in VERSIONS}
    searches = {v: [] for v in VERSIONS}
    paired, doubles = Counter(), Counter()
    margins = {name: [] for name in ("firsts", "doubles", "points")}
    for row in rows:
        net = Counter()
        for g in row["games"]:
            side = g["side"]
            for v, counts in race_counts(g["race"], g["first"], side).items():
                race[v].update(counts)
            for k, group in (("single_enemy", singles), ("searches", searches)):
                for event in g[k]:
                    group[version(event["seat"], side)].append(event)
            winner = version(g["first"], side)
            sign = 1 if winner == "candidate" else -1
            net["firsts"] += sign
            net["points"] += g["points"] - g["baseline_points"]
            if PARTNER[g["first"]] == g["finishers"][1]:
                doubles[winner] += 1
                net["doubles"] += sign
        for name in margins:
            margins[name].append(net[name])
        d = row["divergence"]
        if d and d["before_first"]:
            paired[d["flip"]] += 1
    if (paired["gained"], paired["lost"]) != (summary["swept"], summary["lost_both"]):
        raise ValueError("First-place flips disagree with the game scores")
    summary.update(candidate_doubles=doubles["candidate"], baseline_doubles=doubles["baseline"],
                   paired_stats={k: paired_stats(m) for k, m in margins.items()},
                   race={v: race_summary(race[v]) for v in VERSIONS},
                   single_enemy={v: single_summary(singles[v]) for v in VERSIONS},
                   search={v: search_summary(searches[v]) for v in VERSIONS},
                   paired={k: paired[k] for k in ("gained", "same", "lost")})
    return summary


def main(*, runner=None):
    """Allow another comparison to supply worker entry points without changing module state."""
    runner = runner or sys.modules[__name__]
    parser = argparse.ArgumentParser(description=runner.__doc__)
    parser.add_argument("--seed", type=int, default=getattr(runner, "DEFAULT_SEED", 3101000))
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=float, default=.85)
    parser.add_argument("--mirror", action="store_true", help="Use the previous policy on both sides")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.pairs, args.workers) < 1 or args.seed < 0 or args.budget <= 0:
        parser.error("Require positive pairs, workers and budget and nonnegative seed")
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 before starting Python for reproducible ties")
    start = perf_counter()
    hashes = runner.fingerprints()
    rows, times = [], {v: [] for v in VERSIONS}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=runner.setup, initargs=(args.budget,)) as pool:
        tasks = [(seed, args.mirror) for seed in range(args.seed, args.seed + args.pairs)]
        for row, timings in pool.map(runner.pair, tasks):
            rows.append(row)
            for v in VERSIONS:
                times[v].extend(timings[v])
            if len(rows) % 16 == 0 or len(rows) == args.pairs:
                summary = runner.summarize(rows, times)
                elapsed = round(perf_counter() - start, 2)
                if hashes != runner.fingerprints():
                    raise RuntimeError("Source, model or prior changed during comparison")
                print(f"{elapsed}s", {k: summary[k] for k in ("deals", "candidate_firsts", "baseline_firsts",
                      "candidate_doubles", "baseline_doubles", "candidate_points", "baseline_points",
                      "changed_deals", "paired")}, flush=True)
                if args.output:
                    report = dict(complete=len(rows) == args.pairs, summary=summary, seed=args.seed,
                                  workers=args.workers, budget_seconds=args.budget, elapsed_seconds=elapsed,
                                  hash_seed=os.getenv("PYTHONHASHSEED"), mirror=args.mirror,
                                  definitions=runner.DEFINITIONS, debug_prior=list(range(1, 10)),
                                  source_sha256=hashes, results=rows, **getattr(runner, "EXTRA_REPORT", {}))
                    args.output.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n",
                                           encoding="utf8")


if __name__ == "__main__":
    main()
