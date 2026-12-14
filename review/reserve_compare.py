"""R1 paired ablation of optimize_reserve_plan. Tail and phase2 stay on for both teams."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import phase2_compare as phase2


def compact_guard(guard):
    """Retain decision-level evidence, not the whole candidate log or private hands."""
    from rules import rank
    if not guard:
        return {}
    plan = guard.get("plan") or {}
    out = {k:guard[k] for k in ("original", "selected", "reason", "changed", "applied", "q_gap")}
    out["rejected"] = {k:n for k,n in (plan.get("rejected") or {}).items() if n > 0}
    if plan.get("veto"):
        out["first_veto"] = {k: plan["veto"][k] for k in ("action", "reason")}
    if guard["changed"]:
        old, new = guard["original"], guard["selected"]
        if new["action"] == "pass":
            kind = "pass"
        else:
            def cost(action):
                return Counter("H2" if c == "H2" else rank(c) for c in action["cards"])
            kind = "suit" if cost(old) == cost(new) else "rank"
        if plan.get("kind") and plan["kind"] != kind:
            raise RuntimeError("Guard kind disagrees with the physical cards")
        out["kind"] = kind
    return out


def decide(agent, req, enabled):
    if agent.model.optimize_reserve_plan is not enabled:
        raise RuntimeError("Reserve-plan configuration changed")
    # The third argument checks optimize_phase2. Both strategies require it.
    move, report = phase2.decision(agent, req, True, detail=True)
    guard = report["reserve_guard"] = compact_guard(report["reserve_guard"])
    for key in ("action", "endgame", "support", "mc", "adaptive_details", "candidate_count"):
        report.pop(key)
    if guard:
        if guard["applied"] and not guard["changed"]:
            raise RuntimeError("Unchanged guard action marked as applied")
        if not enabled and guard["rejected"]:
            raise RuntimeError("Enhanced vetoes leaked into control")
        report["hand_size"] = len(req["hand"])
    return move, report


def bot(enabled):
    import torch
    base = phase2.template()
    if base.model.optimize_reserve_plan is not True:
        raise RuntimeError("Expected reserve plan to default to enabled")
    base.model.optimize_reserve_plan = enabled
    flags = {k: v for k, v in vars(base.model).items() if k.startswith("optimize_")}
    print(json.dumps(dict(pid=os.getpid(), flags=flags, torch=str(torch.__version__))), flush=True)
    agent = actor = None
    for line in sys.stdin:
        req = json.loads(line)
        if req == "reset":
            agent = deepcopy(base, {id(base.model.net): base.model.net})
            actor = None
            continue
        if not agent or actor not in (None, req["seat"]) or (req["stage"], req["round"]) != ("R1", 1):
            raise RuntimeError("Expected a single R1 seat per process per game")
        actor = req["seat"]
        move, d = decide(agent, req, enabled)
        agent.callback(dict({k: req[k] for k in ("round", "stage", "game_no", "seq", "seat")},
                            success=True, reason=None))
        print(json.dumps([move, d["ms"], d, d["tail"], d["fallback"], d["truncated"], d["limits"]],
                         separators=(",", ":"), allow_nan=False), flush=True)


@contextmanager
def interpreter(enabled):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    with subprocess.Popen([sys.executable, "-B", "-s", "-P", "-X", "utf8", "-u", str(SCRIPT),
                           "--bot", str(int(enabled))], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf8") as child:
        try:
            meta = json.loads(child.stdout.readline())
            flags = meta["flags"]
            if (meta["pid"] != child.pid or flags["optimize_reserve_plan"] is not enabled or
                    not flags["optimize_tail"] or not flags["optimize_phase2"]):
                raise RuntimeError("Incorrect worker configuration")
            yield child, meta
        finally:
            child.stdin.close()
            try:
                child.wait(8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def collect(game, *args):
    """Record reserve reviews even if they happen after the first divergence."""
    result, path, times = game(*args)
    events = result["reserve_reviews"] = []
    for t in path:
        d = t["reason"]  # extra information carried through versions_duel.game
        if d["guard"]:
            events.append(dict(step=t["step"], seat=t["seat"], version=t["version"],
                               action=t["action"], phase=d["phase"], reason=d["reason"],
                               hand_size=d["hand_size"], guard=d["reserve_guard"]))
    return result, path, times


def cause(t):
    guard = t["diagnostics"]["reserve_guard"]
    if guard.get("applied"):
        return f"{guard['reason']}({guard['kind']})"
    return guard.get("reason") or t["reason"]


def summarize(rows):
    """Describe the observed outcomes per first-difference reason, without causal attribution."""
    buckets = defaultdict(list)
    counters = ("reviews", "applied", "proposed_kind", "applied_kind", "rejected_turns",
                "rejected_candidates", "rejected_without_switch")
    counts = {v: {key:Counter() for key in counters} for v in "AB"}
    for row in rows:
        first = row["first_difference"]
        if first:
            a, b = sorted(first, key=lambda t: t["version"])
            label = f"{cause(a)} -> {cause(b)}"
            if any(t["limits"] or t["diagnostics"]["fallback"] or t["diagnostics"]["truncated"]
                   for t in first):
                label = "limited"
            buckets[label].append(row)
        for game in row["games"]:
            for t in game["reserve_reviews"]:
                detail = t["guard"]
                stat = counts[t["version"]]
                stat["reviews"][detail["reason"]] += 1
                stat["rejected_turns"].update(detail["rejected"].keys())
                stat["rejected_candidates"].update(detail["rejected"])
                if not detail["changed"]:
                    stat["rejected_without_switch"].update(detail["rejected"].keys())
                else:
                    stat["proposed_kind"][detail["kind"]] += 1
                if detail["applied"]:
                    stat["applied"][detail["reason"]] += 1
                    stat["applied_kind"][detail["kind"]] += 1
    outcomes = {}
    for label, deals in buckets.items():
        deltas = []
        for row in deals:
            margins = [g["points"]["B"] - g["points"]["A"] for g in row["games"]]
            deltas.append((sum(1 if m > 0 else -1 for m in margins), sum(margins),
                           margins.count(3) - margins.count(-3)))
        outcomes[label] = dict(deals=len(deals), seeds=[r["seed"] for r in deals],
                               head_delta=sum(d[0] for d in deltas), point_delta=sum(d[1] for d in deltas),
                               doubles_delta=sum(d[2] for d in deltas),
                               points_gained=sum(d[1] > 0 for d in deltas),
                               points_lost=sum(d[1] < 0 for d in deltas))
    return counts, outcomes


def run(args):
    # Override only the offline runner's worker factory and data collection for this
    # CLI invocation. No production function or previously frozen file is patched.
    wrapped = partial(collect, phase2.p0.duel.game)
    inputs = partial(phase2.sources, SCRIPT)
    with (patch.object(phase2, "interpreter", interpreter),
          patch.object(phase2, "sources", inputs),
          patch.object(phase2.p0.duel, "game", wrapped)):
        out = phase2.run(args)
    others = {tuple(sorted((k, flag) for k, flag in m["flags"].items()
                           if k != "optimize_reserve_plan"))
              for group in out["groups"] for v in "AB" for m in group[v]}
    if len(others) != 1:
        raise RuntimeError("Additional strategy switches differ between workers")
    summary = out["summary"]
    counts, reasons = summarize(out["results"])
    for arm in "AB":
        calls = summary["by_version"][arm]["calls"]
        if (counts[arm]["reviews"].total() != calls["guard"] or
                counts[arm]["proposed_kind"].total() != calls["guard_changed"] or
                counts[arm]["applied_kind"].total() != calls["guarded"]):
            raise RuntimeError("Missing guard events")
    if sum(x["deals"] for x in reasons.values()) != summary["changed_deals"]:
        raise RuntimeError("Missing divergent trajectories")
    summary.update(reserve=counts, by_first_guard_reason=reasons)
    out["definitions"][0] = ("Both sides have optimize_phase2 and optimize_tail on. "
                             "Only optimize_reserve_plan differs: A off, B on unless mirror.")
    out["definitions"].append("Reviewed, proposed and ultimately applied actions may differ. "
                              "First divergence groups are descriptive and include later effects.")
    out["definitions"].append("rejected_turns counts a reason at most once per decision. Reasons can co-occur "
                              "or accompany an accepted alternative. rejected_without_switch excludes proposals. "
                              "suit preserves all physical rank counts including H2 usage, rank changes them, pass means yield.")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", choices=("0", "1"))
    parser.add_argument("--start", type=int, default=9520000)
    parser.add_argument("--deals", type=int, default=256)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bot is not None:
        bot(args.bot == "1")
    else:
        if (not args.output or args.output.exists() or args.start < 1 or
                not 1 <= args.workers <= min(4, args.deals)):
            parser.error("Require unused output path, positive start and 1-4 active groups")
        report = run(args)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(report["summary"])
