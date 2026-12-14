"""Isolate handoff overrides during one offering trick, then resume V2 to first place."""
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

from review import delivery_trials as delivery
from review import feed_trials as feed
from review.debug1_branches import ReplayState, observed_action
from review.replay_export import signature
from rules import PARTNER, SEATS


def fingerprints():
    files = delivery.fingerprints()
    for name in ("handoff.py", "review/handoff_trials.py", "danlm_policy.py", "delivery.py",
                 "mc_team.py", "mc_rollout.py"):
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def players():
    agents = feed.policy.players(SEATS)
    for agent in agents.values():
        m = agent.model
        if not (m.optimize_support and m.optimize_continuation and hasattr(m, "optimize_handoff")):
            raise ValueError("Need V2 and the handoff switch")
        m.optimize_delivery = True
        m.optimize_handoff = False
        m.optimize_recovery = False
    return agents


def clone(agent):
    return deepcopy(agent, {id(agent.model.net): agent.model.net})


def decide(agent, state, number, prefix, path, stats, handoff=False):
    if not agent.model.optimize_delivery or agent.model.optimize_handoff != handoff:
        raise ValueError("Wrong policy switch")
    action, trace = feed.act(agent, dict(state.request(), game_no=number), stats)
    delivery.verify(agent, prefix, path)
    source = "handoff" if handoff else "delivery"
    if ("delivery" if handoff else "handoff") in trace:
        raise ValueError("The two delivery policies must be mutually exclusive")
    info = trace.get(source)
    final = trace.get("override", {}).get("reason", trace.get("reason"))
    stats[source+"_budget"] += int((info or {}).get("reason") == "budget")
    if info is None:
        if final in ("handoff", "delivery"):
            raise ValueError("Missing policy trace")
        return action, None
    if info["mode"] != ("offer" if state.owner is None else "recover"):
        raise ValueError("Unexpected delivery mode")
    applied = final == source
    if applied and (not info.get("applied", True) or not info["changed"]
                    or signature(action) != signature(info["selected"])
                    or signature(action) == signature(info["original"])):
        raise ValueError("Mismatched policy trace")
    log = dict(step=state.seq, seat=state.seat, action=action, final=final, trace=dict(info, applied=applied))
    return action, log


def attribution(original, proposed, old_log, new_log):
    """Attribute only changes from the same decision before the V2/V3 review."""
    def unwrap(action, log):
        info = log["trace"] if log else {}
        applied = bool(info.get("applied"))
        # A missing consultation counts only if its final action is the common incumbent.
        incumbent = info.get("original") or action
        if not applied and signature(incumbent) != signature(action):
            return None, False
        return signature(incumbent), applied

    a, old = unwrap(original, old_log)
    b, new = unwrap(proposed, new_log)
    if a is None or a != b or not (old or new):
        return "unpaired"
    return "both_different" if old and new else "v2_only" if old else "v3_only"


def changed_tail(state, agents, shadow, root, number, prefix, stats, logs):
    """Enter only at the first differing action. Never expose the control suffix."""
    actor = state.seat
    agents = {s:shadow if s == actor else clone(a) for s,a in agents.items()}
    state, tail = deepcopy(state), []
    feed.append_turn(state, tail, root)
    while not state.finished:
        if state.owner is None:
            shadow.model.optimize_handoff = False
        agent = agents[state.seat]
        action, log = decide(agent, state, number, prefix, tail, stats,
                             handoff=state.seat == actor and shadow.model.optimize_handoff)
        if agent.model.optimize_handoff:
            stats["reply_probes"] += 1
        if log and shadow.model.optimize_handoff and state.seat == actor:
            logs.append(log)
        feed.append_turn(state, tail, action)
    return tail


def simulate(state, agents, number, stats, prefix=None):
    """A natural control game, or a single paired event on a saved public prefix."""
    isolated = prefix is not None
    prefix = prefix or []
    path, pending, shadow, actor = [], [], None, None
    while not state.finished:
        seat = state.seat
        if state.owner is None:
            actor = shadow = None
            if (not isolated or not path) and feed.eligible(state):
                actor = seat
                shadow = clone(agents[actor])
                shadow.model.optimize_handoff = True
                entry = dict(index=len(path), last=state.hands[PARTNER[actor]][0],
                             counts={s:len(h) for s,h in state.hands.items()}, logs=[], prior=[],
                             source=None, alt=None)
                pending.append(entry)
        original, old_log = decide(agents[seat], state, number, prefix, path, stats)
        if seat == actor and old_log:
            entry["prior"].append(old_log)
        if shadow is not None and seat == actor:
            # A matching offer does not end the comparison. Keep this private agent's
            # history for every response until the trick closes or a difference occurs.
            proposed, log = decide(shadow, state, number, prefix, path, stats, handoff=True)
            stats["offer_probes" if state.owner is None else "reply_probes"] += 1
            if log:
                entry["logs"].append(log)
            if signature(original) != signature(proposed):
                entry["source"] = attribution(original, proposed, old_log, log)
                tail = changed_tail(state, agents, shadow, proposed, number, prefix+path, stats, entry["logs"])
                entry["alt"] = path[entry["index"]:] + tail
                shadow = None
        feed.append_turn(state, path, original)
    cases = []
    for e in pending:
        i = e["index"]
        before = path[i:]
        c = delivery.compare(before, e["alt"] or before, e["logs"], len(prefix)+i,
                             prefix+path[:i], e["last"], e["counts"], None)
        c["handoff"] = c.pop("delivery")
        c["v2_delivery"] = e["prior"]
        if c["divergence"]:
            d = c["divergence"]
            if d["phase"] == "later_trick" or d["seat"] != c["seat"]:
                raise ValueError("Only the opening seat can change the first trick")
            c["unpaired"] = e["source"] == "unpaired"
            d["source"] = e["source"]
            d["mode"] = "unpaired" if c["unpaired"] else "offer" if c["root_changed"] else "recover"
        cases.append(c)
    return path, cases


def replay(seed, saved, stats):
    """Never trust an old policy's action as current V2. Keep the archive for calibration."""
    agents, state = players(), ReplayState(feed.deal(seed))
    cases, prefix = [], []
    number = seed+1_000_001
    for t in saved:
        if state.finished or (state.seq,state.seat,state.owner is None) != (t["step"],t["seat"],t["lead"]):
            raise ValueError("Invalid saved trajectory")
        if feed.eligible(state):
            agents_copy = {s:clone(a) for s,a in agents.items()}
            path, (c,) = simulate(deepcopy(state), agents_copy, number, stats, prefix)
            archived = saved[len(prefix):]
            c.update(baseline_recomputed=True, baseline_matches_saved=path == archived)
            if path != archived:
                c.update(baseline_suffix=path, v2_action=c["baseline"], v2_outcome=c["old"],
                         baseline=t["action"], old=delivery.metrics(archived, c["hindsight_partner"]))
            cases.append(c)
        agent = agents[state.seat]
        observed_action(dict(state.request(), game_no=number), agent, deepcopy(t["action"]))
        delivery.verify(agent, prefix, [])
        feed.append_turn(state, prefix, t["action"])
    if prefix != saved or not state.finished:
        raise ValueError("Incomplete saved game")
    return prefix, cases


def trial(task):
    seed, saved = task
    stats = Counter()
    if saved is None:
        path, cases = simulate(ReplayState(feed.deal(seed)), players(), seed+1_000_001, stats)
    else:
        path, cases = replay(seed, saved, stats)
    return dict(seed=seed, steps=len(path), stats=stats, cases=cases, baseline_path=path if cases else None)


def summarize(rows):
    # delivery.summarize works on comparison outcomes. Saved trajectories can predate
    # V2, so keep the archived outcomes only in the record consumed by calibration.
    def paired(c):
        return dict(c, old=c.get("v2_outcome", c["old"]), delivery=c["handoff"])
    comparisons = [dict(r, cases=[paired(c) for c in r["cases"]]) for r in rows]
    summary = delivery.summarize(comparisons)
    events = [(r["seed"], c) for r in comparisons for c in r["cases"] if not c["unpaired"]]
    summary["opening_trick_v2"] = {}
    for mode, totals in summary["opening_trick"].items():
        logs = [(s,x["trace"]) for s,c in events for x in c["delivery"] if x["trace"]["mode"] == mode]
        compared = [s for s,t in logs if len(t.get("candidates") or []) > 1]
        totals.update(evaluated=totals["compared"], compared=len(compared), compared_deals=len(set(compared)))
        prior = [(s,x["trace"]) for s,c in events for x in c["v2_delivery"] if x["trace"]["mode"] == mode]
        summary["opening_trick_v2"][mode] = dict(
            calls=len(prior), deals=len({s for s,_ in prior}),
            compared=sum(len(t.get("candidates") or []) > 1 for _,t in prior),
            applied=sum(t["applied"] for _,t in prior))

    def intercepted(items):
        outcome = dict(events=len(items), deals=len({s for s,c in items}))
        for key in ("response_turn", "response_play", "response_bomb", "ordinary_retake", "retook_control",
                    "trick_control", "team_first", "partner_first", "rival_exit"):
            delta = Counter(int(c["new"][key])-int(c["old"][key]) for s,c in items)
            outcome[key] = dict(old=sum(c["old"][key] for s,c in items),
                                new=sum(c["new"][key] for s,c in items), gained=delta[1], lost=delta[-1])
        return outcome

    # Condition only on the control observation. The stricter subset compares the
    # same lead and same rival response, since divergences can occur only on our turns.
    for metric in ("single_cut", "denied"):
        selected = [(s,c) for s,c in events if c["old"][metric]]
        summary["baseline_"+metric] = intercepted(selected)
        summary["same_"+metric] = intercepted([(s,c) for s,c in selected if not c["root_changed"]])
    summary["by_source"] = {key: intercepted([(s,c) for s,c in events if c["divergence"]
                            and c["divergence"]["source"] == key])
                            for key in ("v2_only","v3_only","both_different")}
    for k in ("offer_probes", "reply_probes", "delivery_budget", "handoff_budget"):
        summary[k] = sum(r["stats"].get(k,0) for r in rows)
    return summary


def run(args):
    start, checks = perf_counter(), fingerprints()
    parent = None
    tasks = [(s,None) for s in range(args.seed,args.seed+args.deals)]
    if args.replay:
        raw = args.replay.read_bytes()
        prior = json.loads(raw)
        tasks = [(r["seed"],r["baseline_path"]) for r in prior["results"] if r["baseline_path"]]
        if not tasks or len({s for s,_ in tasks}) != len(tasks) or args.budget != prior["budget_seconds"]:
            raise ValueError("Need distinct saved game prefixes and matching budget")
        parent = dict(sha256=sha256(raw).hexdigest(), original_deals=prior["summary"]["deals"])
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=feed.policy.setup, initargs=(args.budget,)) as pool:
        for row in pool.map(trial, tasks):
            rows.append(row)
            if len(rows) % 20 == 0 or len(rows) == len(tasks):
                if checks != fingerprints():
                    raise RuntimeError("Source or model changed during trials")
                totals = summarize(rows)
                print(round(perf_counter()-start,2), {k:totals[k] for k in
                      ("deals","opportunities","root_changes","reply_changes","unpaired")},
                      totals["unique_changes"]["gains"], totals["unique_changes"]["losses"], flush=True)
    return dict(summary=totals, workers=args.workers, elapsed_seconds=round(perf_counter()-start,2),
                hash_seed=0, budget_seconds=args.budget, source_sha256=checks, replay_of=parent,
                definitions=[
                    "Both sides use V2 including delivery. Only the opening seat enables handoff in the candidate branch and only until that trick ends. Both arms continue to first place.",
                    "On equal actions the branches share the same opponent decisions. A separate agent checks the opening and all subsequent responses on that trick.",
                    "Every pre-first free lead with a one-card partner and no direct finish is included. First per deal uses only the first opportunity. Other counts may overlap.",
                    "Single cut means the next opponent answered a single and partner did not go out immediately. Denied additionally requires a lead lower than the actual partner card. Same fixes the lead and actual interception.",
                    "Retook control requires the opener to play again and the team to win the next lead or exit first this trick. Compared requires at least two sampled candidate actions.",
                    "For calibration, baseline and old match baseline_path. Replays recompute both arms on every saved prefix. On a control difference, baseline_suffix, v2_action and v2_outcome supply the V2 comparison instead.",
                    "Alternative path starts at the free lead. If unchanged it equals the V2 suffix. V2-only means V3 kept the common incumbent. V3-only means V2 kept it. Both-different means distinct overrides. Unattributed differences are excluded."
                ], results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7550000)
    parser.add_argument("--deals", type=int, default=160)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--budget", type=float, default=.85)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (os.getenv("PYTHONHASHSEED") != "0" or not 1 <= args.workers <= 4 or args.seed < 0
            or args.deals < 1 or not isfinite(args.budget) or args.budget <= 0):
        parser.error("Require PYTHONHASHSEED=0, 1-4 workers and positive deals/budget")
    if args.output.exists():
        parser.error("Choose an unused report path")
    report = run(args)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
