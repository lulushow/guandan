"""Paired ordinary-play pressure and bomb-draw comparison against the frozen chain policy."""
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

from review import compare_chain as chain
from review.compare_chain import Turn, VERSIONS, SIDES, ratio, version
from review.debug1_branches import ReplayState, observed_action
from rules import PARTNER, SEATS, classify


REASONS = ("pressure", "draw_bomb")
INTENTS = (*REASONS, "reclaim_bomb")
GROUPS = ("all", "lead", "follow", "follow_rival", "follow_partner", "post_bomb", "reclaim_plain",
          *REASONS, *(f"{reason}_{mode}" for reason in REASONS for mode in ("lead", "follow")))
DEFINITIONS = dict(
    chain.DEFINITIONS,
    isolated="Both continuations use the previous chain policy. Only the first differing action is forced.",
    policy="Both teams have optimize_control and optimize_chain. Only the candidate has optimize_pressure. "
           "In mirror mode both have optimize_pressure disabled.",
    pressure="Every ordinary non-finishing play before first place, split into free leads and replies. "
             "Only the next non-pass action determines direct pressure. A subsequent bomb following an "
             "ordinary reply is credited to that reply alone. Early means more than three cards left "
             "at the seat making the ordinary play. A bomb reply is an observed result, not evidence of intent.",
    control_after="The first free lead or first exit after this play belongs to the acting team. "
                  "A bomb that immediately finishes the opponent's hand is a failed recovery.",
    plain_answer="After a rival's direct ordinary reply, the next non-pass action must be an ordinary "
                 "response from the actor's team in the same trick. Answer control additionally requires "
                 "the team to win the next free lead or exit first.",
    groups="Lead and follow partition all. Other groups overlap. Post_bomb is a free lead immediately "
           "after the actor's own bomb. Pressure and draw_bomb count actual final overrides only. "
           "Reclaim_plain is a pressure response instead of a pass. Reclaim_bomb is a counter-bomb "
           "instead of a pass, reported separately and excluded from ordinary-play denominators. "
           "Each team's final first place may be associated with multiple actions in one game.",
    proposals="Count each intended mode once. A later final override or fallback is not an accepted proposal. "
              "A deadline before generating a proposal belongs to skipped, not to either intent.")


def fingerprints():
    hashes = chain.fingerprints()
    for name in ("pressure.py", "review/compare_pressure.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def setup(budget):
    chain.setup(budget)
    model = chain.control.template.model
    if not hasattr(model, "optimize_pressure"):
        raise ValueError("Missing optimize_pressure switch")
    model.optimize_chain = True
    model.optimize_pressure = False
    model.optimize_mc = False  # This comparison predates the multi-action search.


def players(side):
    # Fresh history per seat, per branch and per deal. Only network weights are shared.
    agents = chain.players(SEATS)
    for seat, agent in agents.items():
        agent.model.optimize_pressure = seat in side
    return agents


def ordinary_events(turns, details, first, *, reclaims=False):
    """Retrospective attribution only. Never expose future turns to the live agents."""
    plays = [(i, t) for i, t in enumerate(turns) if t.before_first and t.played]
    direct_bombs = set()
    for j, (i, t) in enumerate(plays):
        detail = details[i]
        if t.out or (t.bomb != reclaims) or (reclaims and detail["reason"] != "reclaim_bomb"):
            continue
        actor = t.seat
        team = (actor, PARTNER[actor])
        lead = t.owner is None
        k, reply = plays[j + 1]
        if reply.owner is None:
            if reply.seat != actor:
                raise ValueError("Free lead skipped a live trick winner")
            outcome = "same_lead"
        elif reply.owner != actor:
            raise ValueError("Wrong target for immediate reply")
        elif reply.seat == PARTNER[actor]:
            outcome = "partner_take"
        elif reply.bomb:
            if k in direct_bombs:
                raise ValueError("Bomb attributed to multiple plays")
            direct_bombs.add(k)
            outcome = "bomb_cut"
        else:
            outcome = "ordinary_cut"
        # The first new free lead closes this trick, unless someone exits sooner.
        end = j + 1
        while not plays[end][1].out and plays[end][1].owner is not None:
            end += 1
        end_step, winner = plays[end]
        answer = False
        if outcome == "ordinary_cut" and not reply.out:
            response = plays[j + 2][1]
            answer = response.owner == reply.seat and response.seat in team and not response.bomb
        post = lead and j > 0 and plays[j-1][1].seat == actor and plays[j-1][1].bomb
        event = dict(step=i+1, seat=actor, owner=t.owner, left=detail["left"], kind=detail["kind"],
                     post_bomb=post, outcome=outcome, reply=k+1, plain_answer=answer,
                     control=winner.seat in team, settled=end_step+1, first=first in team)
        if detail["reason"] in INTENTS:
            event.update(reason=detail["reason"], action=detail["action"],
                         pressure=detail.get("pressure"), override=detail.get("override"),
                         reply_action=details[k]["action"], reply_seat=reply.seat,
                         control_seat=winner.seat)
        yield event


def groups(event):
    mode = "lead" if event["owner"] is None else "follow"
    yield "all"
    yield mode
    if event["post_bomb"]:
        yield "post_bomb"
    if mode == "follow":
        yield "follow_partner" if event["owner"] == PARTNER[event["seat"]] else "follow_rival"
    if event.get("reason") in REASONS:
        yield event["reason"]
        yield event["reason"] + "_" + mode
        if event["reason"] == "pressure" and (event.get("pressure") or {}).get("reclaim"):
            yield "reclaim_plain"


def record(counts, e):
    counts["plays"] += 1
    counts[e["outcome"]] += 1
    counts["early"] += e["left"] > 3
    counts["control"] += e["control"]
    counts["team_first"] += e["first"]
    if e["outcome"] == "ordinary_cut":
        counts["plain_answer"] += e["plain_answer"]
        counts["answer_control"] += e["plain_answer"] and e["control"]
        counts["ordinary_control"] += e["control"]
    elif e["outcome"] == "bomb_cut":
        counts["bomb_control"] += e["control"]
        counts["bomb_first"] += e["first"]
        if e["left"] > 3:
            counts["early_bomb"] += 1
            counts["early_control"] += e["control"]
            counts["early_first"] += e["first"]


def rates(c):
    result = {k: ratio(c[k], c["plays"]) for k in
              ("same_lead", "partner_take", "ordinary_cut", "bomb_cut", "control", "team_first")}
    for key, denominator in (("plain_answer", "ordinary_cut"), ("ordinary_control", "ordinary_cut"),
                             ("answer_control", "plain_answer"), ("bomb_control", "bomb_cut"),
                             ("bomb_first", "bomb_cut"), ("early_bomb", "early"),
                             ("early_control", "early_bomb"), ("early_first", "early_bomb")):
        result[key] = ratio(c[key], c[denominator])
    return dict(plays=c["plays"], early=c["early"], **result)


def count_call(calls, trace, ms, enabled):
    chain.count_call(calls, trace, ms)
    reason = trace.get("override", {}).get("reason")
    log = trace.get("pressure")
    if not enabled and (reason in INTENTS or log):
        raise ValueError("Pressure policy reached a baseline seat")
    if isinstance(log, dict):
        calls["pressure_attempts"] += 1
        calls["pressure_" + str(log.get("mode", "unknown"))] += 1
        intent = log.get("intent")
        why = "timeout" if log.get("timeout") else log.get("reason", "unknown")
        for tag in ([intent, "reclaim_plain"] if intent == "pressure" and log.get("reclaim")
                    else [intent] if intent in INTENTS else []):
            prefix = "proposal_" + tag + "_"
            calls[prefix + "count"] += 1
            calls[prefix + "mode_" + log.get("mode", "unknown")] += 1
            if trace.get("fallback_reason"):
                why = "fallback"
            elif log.get("selected") == intent and reason != intent:
                why = "superseded_" + str(reason)
            if reason == intent and not trace.get("fallback_reason"):
                calls[prefix + "accepted"] += 1
            else:
                calls[prefix + "reject_" + why] += 1
        if intent not in INTENTS:
            calls["skipped_" + why] += 1
        if log.get("timeout"):
            calls["pressure_timeouts"] += 1
            return
        calls["pressure_complete"] += 1
        trial = log.get("trial")
        if isinstance(trial, dict):
            calls["pressure_trials"] += 1
            if trial.get("timeout"):
                calls["pressure_trial_timeouts"] += 1
            else:
                for key in ("pairs", "candidate_first", "alternative_first", "gained", "lost"):
                    calls["pressure_trial_" + key] += trial.get(key, 0)


def proposals(calls):
    def section(prefix):
        return {k[len(prefix):]: v for k, v in calls.items() if k.startswith(prefix)}
    result = dict(skipped=section("skipped_"))
    for name in (*INTENTS, "reclaim_plain"):
        prefix = "proposal_" + name + "_"
        result[name] = dict(count=calls.get(prefix + "count", 0), accepted=calls.get(prefix + "accepted", 0),
                            rejected=section(prefix + "reject_"), mode=section(prefix + "mode_"))
    return result


def game(hands, number, side, mirror):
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
        count_call(calls[v], trace, ms, not mirror and s in side)
        played = action["action"] == "play"
        move = classify(action["cards"], action.get("wildcard")) if played else None
        can_reply = (owner is not None and trace.get("candidate_count", 0) > 1
                     and not trace.get("fallback_reason") and not trace.get("generation_budget_reached"))
        mate_left = len(state.hands[PARTNER[s]])
        before, out = not state.finished, owner in state.finished
        state.advance(action)
        turns.append(Turn(s, owner, mate_left, out, can_reply, played, bool(move and move.tier > 1),
                          not state.hands[s], before, state.over))
        detail = chain.control.compact(action, trace)
        detail.update(left=len(state.hands[s]), kind=move.kind if played else "PASS")
        for key in ("pressure", "override", "initiative", "head_trial", "post_bomb", "bomb_timing"):
            if key in trace:
                detail[key] = trace[key]
        details.append(detail)
    for s, totals in chain.control.outcomes(turns).items():
        calls[version(s, side)].update(totals)
    sn, ew = state.score()
    result = dict(side=side, first=state.finished[0], finishers=state.finished,
                  points=sn if side == "SN" else ew, baseline_points=ew if side == "SN" else sn,
                  calls=calls, race=list(chain.race_events(turns)),
                  ordinary=list(ordinary_events(turns, details, state.finished[0])),
                  reclaim_bomb=list(ordinary_events(turns, details, state.finished[0], reclaims=True)))
    return result, turns, details, times


def isolated(hands, number, prefix, divergence):
    """Replay the common prefix. Both branches then run chain with pressure disabled."""
    results, calls = {}, Counter()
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
            count_call(calls, trace, (perf_counter() - start) * 1000, False)
            state.advance(action)
        results[v] = state.finished[0]
    return dict(first=results, flip=chain.flip(divergence["seat"], *[results[v] for v in VERSIONS]), calls=calls)


def outcome_at(bundle, index):
    result = chain.outcome_at(bundle, index)
    result["ordinary"] = next((e for e in bundle[0]["ordinary"] if e["step"] == index + 1), None)
    result["reclaim_bomb"] = next((e for e in bundle[0]["reclaim_bomb"] if e["step"] == index + 1), None)
    return result


def pair(task):
    seed, mirror = task
    hands, number = chain.deal(seed), 1_000_001 + seed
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
                          flip=chain.flip(turn.seat, new[0]["first"], old[0]["first"]),
                          margin=sum(g[0]["points"] - g[0]["baseline_points"] for g in (a, b)))
        if turn.before_first:
            difference["isolated"] = isolated(hands, number, [row["action"] for row in a[2][:i]], difference)
        break
    if difference is None and len(a[1]) != len(b[1]):
        raise ValueError("Length mismatch without action divergence")
    return (dict(seed=seed, games=[a[0], b[0]], divergence=difference),
            {v: a[3][v] + b[3][v] for v in VERSIONS})


def summarize(rows, times):
    summary = chain.summarize(rows, times)
    totals = {v: {key:Counter() for key in GROUPS} for v in VERSIONS}
    reclaims = {v:Counter() for v in VERSIONS}
    for row in rows:
        for game_data in row["games"]:
            for event in game_data.get("reclaim_bomb", ()):
                record(reclaims[version(event["seat"], game_data["side"])], event)
            for event in game_data["ordinary"]:
                group = totals[version(event["seat"], game_data["side"])]
                for key in groups(event):
                    record(group[key], event)
    for v, group in totals.items():
        if reclaims[v]["plays"] != summary["calls"][v].get("override_reclaim_bomb", 0):
            raise ValueError("Expected a non-finishing counter-bomb")
        for reason in REASONS:
            if group[reason]["plays"] != summary["calls"][v].get("override_" + reason, 0):
                raise ValueError("Pressure override did not produce an eligible ordinary play")
        if group["all"]["plays"] != group["lead"]["plays"] + group["follow"]["plays"]:
            raise ValueError("Invalid pressure denominators")
    summary["pressure"] = {v: {name: rates(c) for name,c in group.items()} for v, group in totals.items()}
    summary["reclaim_bomb"] = {v: {key: rates(c)[key] for key in
        ("plays", "same_lead", "partner_take", "bomb_cut", "control", "team_first")} for v,c in reclaims.items()}
    summary["proposals"] = {v: proposals(summary["calls"][v]) for v in VERSIONS}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2701000)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=float, default=.85)
    parser.add_argument("--mirror", action="store_true", help="Both teams use the previous chain policy.")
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
                    args.output.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n",
                                           encoding="utf8")


if __name__ == "__main__":
    main()
