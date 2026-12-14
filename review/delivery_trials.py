"""Compare delivery from each eligible free lead through first place, including recoveries."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import feed_trials as feed
from review.debug1_branches import ReplayState, observed_action
from review.replay_export import signature
from rules import PARTNER, SEATS, classify


def fingerprints():
    hashes = feed.fingerprints()
    for name in ("delivery.py", "review/delivery_trials.py", "review/replay_export.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def players():
    agents = feed.policy.players(SEATS)
    for agent in agents.values():
        model = agent.model
        if not (model.optimize_support and model.optimize_continuation and hasattr(model, "optimize_delivery")):
            raise ValueError("Expected continuation, support and a delivery switch")
        model.optimize_delivery = False
        model.optimize_handoff = False
    return agents


def fork(agents, active):
    # The net is read-only. No history, observation cache or opponent model is shared.
    copies = deepcopy(agents, {id(a.model.net):a.model.net for a in agents.values()})
    for seat, agent in copies.items():
        agent.model.optimize_delivery = seat in active
    return copies


def verify(agent, prefix, tail):
    h = agent.model.history
    if not h.complete or len(h.events) != len(prefix)+len(tail):
        raise ValueError("Missing public history")
    # Four seats remain active until first place. Each callback adds at most four turns.
    for e, t in zip(h.events[-4:], (prefix[-4:]+tail[-4:])[-4:], strict=True):
        if e.seat != t["seat"] or signature(e.response) != signature(t["action"]):
            raise ValueError("Observed different actions than the referee")


def decision(state, agents, number, prefix, tail, stats, logs):
    seat = state.seat
    agent = agents[seat]
    action, trace = feed.act(agent, dict(state.request(), game_no=number), stats)
    verify(agent, prefix, tail)
    info = trace.get("delivery")
    if info is not None:
        if not agent.model.optimize_delivery or info["mode"] not in ("offer", "recover"):
            raise ValueError("Unexpected delivery consultation")
        if info.get("applied") and (not info["changed"] or signature(action) != signature(info["selected"])
                                    or signature(action) == signature(info["original"])):
            raise ValueError("Delivery trace and action disagree")
        logs.append(dict(step=state.seq, seat=seat, action=action,
                         final=trace.get("override", {}).get("reason", trace.get("reason")),
                         trace=info))
    return action


def branch(start, frozen, number, prefix, active, stats):
    state, agents = deepcopy(start), fork(frozen, active)
    path, logs = [], []
    while not state.finished:
        action = decision(state, agents, number, prefix, path, stats, logs)
        feed.append_turn(state, path, action)
    return path, logs


def metrics(path, last):
    data = feed.outcome(path, last)
    seat = path[0]["seat"]
    end = next((i for i,t in enumerate(path[1:], 1) if t["lead"]), len(path))
    replies = [t for t in path[1:end] if t["seat"] == seat]
    actual = [t["action"] for t in replies if t["action"]["action"] == "play"]
    bomb = any(classify(a["cards"], a.get("wildcard")).tier > 1 for a in actual)
    recovered = bool(actual) and data["trick_control"]
    cut = data["next_enemy_played"] and not data["partner_immediate"]
    # Also count cases where the intervening seat passed but the other rival answered.
    return dict(data, intervening_cut=cut, response_turn=bool(replies),
                response_play=bool(actual), response_bomb=bomb, retook_control=recovered,
                ordinary_retake=recovered and not bomb, cut_recovery=cut and recovered,
                denied_recovery=data["denied"] and recovered,
                single_cut=data["single"] and cut,
                single_cut_recovery=data["single"] and cut and recovered,
                last_trick_step=path[end-1]["step"],
                settled_step=path[min(end, len(path)-1)]["step"])


def compare(before, after, logs, index, prefix, last, counts, from_saved):
    old, new = metrics(before, last), metrics(after, last)
    actor = before[0]["seat"]
    divergence = None
    for i, (a,b) in enumerate(zip(before,after)):
        if (a["step"], a["seat"], a["lead"]) != (b["step"], b["seat"], b["lead"]):
            raise ValueError("Different actors on identical prefix")
        if signature(a["action"]) == signature(b["action"]):
            continue
        event = next((x["trace"] for x in logs if x["step"] == b["step"]), {})
        attributed = bool(event.get("applied") and signature(event["original"]) == signature(a["action"]))
        phase = "root" if i == 0 else "later_trick" if any(t["lead"] for t in before[1:i+1]) else "reply"
        divergence = dict(step=b["step"], seat=b["seat"], phase=phase,
                          mode=event["mode"] if attributed else "unpaired",
                          prefix_sha256=sha256(json.dumps(prefix+before[:i], sort_keys=True).encode()).hexdigest(),
                          old=a["action"], new=b["action"])
        break
    if divergence is None and (len(before) != len(after) or old != new):
        raise ValueError("Different outcomes without an action change")
    return dict(step=index+1, seat=actor, counts=counts, hindsight_partner=last,
                prefix_sha256=sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest(),
                baseline=before[0]["action"], candidate=after[0]["action"], old=old, new=new,
                root_changed=bool(divergence and divergence["phase"] == "root"),
                unpaired=bool(divergence and divergence["mode"] == "unpaired"),
                divergence=divergence, delivery=logs, baseline_recomputed=from_saved is not None,
                baseline_matches_saved=before == from_saved if from_saved is not None else None,
                baseline_suffix=before if from_saved is not None and before != from_saved else None,
                alternative_path=after if divergence else None)


def trial(task):
    seed, saved = task
    number = seed + 1_000_001
    state, agents = ReplayState(feed.deal(seed)), players()
    path, stats, pending = [], Counter(), []
    while not state.finished:
        seat = state.seat
        if feed.eligible(state):
            # Freeze immediately before acting. No saved suffix is sent to either branch.
            side = (seat, PARTNER[seat])
            alt, logs = branch(state, agents, number, path, side, stats)
            # Natural trials use the baseline trajectory itself. Legacy saved trials may
            # predate continuation, so recompute baseline after *each* original prefix.
            old = branch(state, agents, number, path, (), stats)[0] if saved else None
            counts = {s:len(h) for s,h in state.hands.items()}
            last, = state.hands[PARTNER[seat]]
            pending.append((len(path), old, alt, logs, last, counts))
        if saved is None:
            action = decision(state, agents, number, path, [], stats, [])
        else:
            t = saved[len(path)]
            if (t["step"],t["seat"],t["lead"]) != (state.seq,seat,state.owner is None):
                raise ValueError("Bad replay prefix")
            action = t["action"]
            observed_action(dict(state.request(), game_no=number), agents[seat], deepcopy(action))
            verify(agents[seat], path, [])
        feed.append_turn(state, path, action)
    if saved is not None and saved != path:
        raise ValueError("Incomplete replay")
    cases = [compare(old or path[i:], alt, logs, i, path[:i], last, counts,
                     path[i:] if saved is not None else None)
             for i, old, alt, logs, last, counts in pending]
    return dict(seed=seed, steps=len(path), stats=stats, cases=cases, baseline_path=path if cases else None)


def summarize(rows):
    events = [(r["seed"],c) for r in rows for c in r["cases"]]
    paired = [(s,c) for s,c in events if not c["unpaired"]]
    changed = [(s,c) for s,c in paired if c["divergence"]]
    # One later recovery can occur on multiple overlapping continuations from a deal.
    unique = {}
    for s,c in changed:
        d = c["divergence"]
        unique[s, d["step"], d["seat"], d["prefix_sha256"]] = (s,c)
    earliest = [(r["seed"],r["cases"][0]) for r in rows if r["cases"] and not r["cases"][0]["unpaired"]]
    def group(items):
        cols = ("single", "lower_than_partner", "next_enemy_played", "next_enemy_bomb",
                "intervening_cut", "denied", "partner_immediate", "partner_exit", "rival_exit",
                "response_turn", "response_play", "response_bomb", "retook_control", "ordinary_retake",
                "cut_recovery", "denied_recovery", "single_cut", "single_cut_recovery",
                "trick_control", "partner_first", "team_first")
        def totals(version):
            return {k:sum(c[version][k] for _,c in items) for k in cols}
        differences = Counter(int(c["new"]["team_first"]) - int(c["old"]["team_first"]) for _,c in items)
        return dict(events=len(items), deals=len({s for s,_ in items}), old=totals("old"), new=totals("new"),
                    gains=differences[1], losses=differences[-1], same=differences[0])
    # Consultations attributed to the opening trick only. Subsequent leads have their
    # own events. All calls, including after divergence, remain in each event log.
    logs = [(s,x["trace"]) for s,c in paired for x in c["delivery"]
            if x["step"] <= c["new"]["last_trick_step"]]
    def calls(mode):
        data = [(s,t) for s,t in logs if t["mode"] == mode]
        return dict(calls=len(data), deals=len({s for s,t in data}), reasons=Counter(t["reason"] for s,t in data),
                    compared=sum(bool(t.get("candidates")) for s,t in data),
                    proposed=sum(bool(t.get("changed")) for s,t in data),
                    applied=sum(bool(t.get("applied")) for s,t in data))
    return dict(deals=len(rows), opportunity_deals=sum(bool(r["cases"]) for r in rows),
                opportunities=len(events), unpaired=len(events)-len(paired),
                changed_deals=len({s for s,c in changed}), changed_events=len(changed),
                root_changes=sum(c["root_changed"] for s,c in changed),
                reply_changes=sum(c["divergence"]["phase"]=="reply" for s,c in changed),
                later_changes=sum(c["divergence"]["phase"]=="later_trick" for s,c in changed),
                saved_baseline_differences=sum(c["baseline_matches_saved"] is False for s,c in events),
                all_paired=group(paired), first_per_deal=group(earliest), changed_only=group(changed),
                unique_changes=group(list(unique.values())),
                by_mode={m:group([p for p in unique.values() if p[1]["divergence"]["mode"] == m])
                         for m in ("offer","recover")},
                opening_trick={m:calls(m) for m in ("offer","recover")},
                calls=sum(r["stats"]["calls"] for r in rows), peak_ms=max(r["stats"]["peak_ms"] for r in rows),
                mc_timeouts=sum(r["stats"]["mc_timeout"] for r in rows),
                counter_timeouts=sum(r["stats"]["counter_timeout"] for r in rows))


def run(args):
    start, checks = perf_counter(), fingerprints()
    parent = None
    tasks = [(i,None) for i in range(args.seed,args.seed+args.deals)]
    if args.replay:
        raw = args.replay.read_bytes()
        prior = json.loads(raw)
        tasks = [(r["seed"],r["baseline_path"]) for r in prior["results"] if r["baseline_path"]]
        if not tasks or prior["budget_seconds"] != args.budget or len(set(s for s,_ in tasks)) != len(tasks):
            raise ValueError("Expected saved opportunities with a matching time budget and unique seeds")
        parent = dict(sha256=sha256(raw).hexdigest(), original_deals=prior["summary"]["deals"])
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=feed.policy.setup, initargs=(args.budget,)) as pool:
        for row in pool.map(trial, tasks):
            rows.append(row)
            if len(rows) % 20 == 0 or len(rows) == len(tasks):
                if checks != fingerprints():
                    raise RuntimeError("Source or model changed during trial")
                totals = summarize(rows)
                print(round(perf_counter()-start, 2), {k:totals[k] for k in
                      ("deals","opportunities","changed_deals","root_changes","reply_changes","unpaired")},
                      totals["unique_changes"]["gains"], totals["unique_changes"]["losses"], flush=True)
    return dict(summary=totals, workers=args.workers, elapsed_seconds=round(perf_counter()-start,2),
                budget_seconds=args.budget, hash_seed=0, source_sha256=checks, replay_of=parent,
                definitions=[
                    "DanLM self-play until first place, support and continuation on for everyone. Only the acting team in the candidate branch enables delivery, through first place.",
                    "Each event begins on a free lead with a one-card partner and no immediate legal finish. Events overlap. First per deal uses only the earliest eligible event.",
                    "Replays retain original legal prefixes only on deals with saved opportunities. Both continuations are recomputed even for old feed_trials inputs.",
                    "Baseline is baseline_suffix if present, otherwise baseline_path from the event step. An unchanged candidate reuses the identical result.",
                    "A cut means the intervening rival played and partner did not immediately finish. Denied restricts to single leads actually lower than the partner card.",
                    "Response means the original leader acted again during that trick. Retook control requires playing again and winning the next free lead or a team exit.",
                    "Unique changes deduplicate first divergences by deal, step, actor and common prefix. Attribution includes later play and cannot isolate the value of a single move. Unattributed differences are excluded."
                ], results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6550000)
    parser.add_argument("--deals", type=int, default=160)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=float, default=.85)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (os.getenv("PYTHONHASHSEED") != "0" or not 1 <= args.workers <= 4 or args.seed < 0
            or args.deals < 1 or not isfinite(args.budget) or args.budget <= 0):
        parser.error("Require PYTHONHASHSEED=0, 1-4 workers and positive deals/budget")
    if args.output.exists():
        parser.error("Choose an unused report path")
    result = run(args)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
