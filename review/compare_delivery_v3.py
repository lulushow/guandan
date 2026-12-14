"""Full-game crossover comparing the V3 handoff policy with the V2 delivery policy."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_delivery as v2
from review import compare_mc as mc
from rules import SEATS


DEFAULT_SEED = 7101000
EXTRA_REPORT = v2.EXTRA_REPORT
setup = v2.setup
DEFINITIONS = dict(
    v2.DEFINITIONS,
    policy="Both teams enable optimize_delivery and all preceding policies. Only the candidate "
           "runs V3 instead of V2 in the same time window. Mirror runs V2 on both sides. Both "
           "use DEBUG 1-9 for the original priors and DEBUG 1-10 for the rollout profile.",
    handoff="V2 delivery and V3 handoff are mutually exclusive. Both start from the best action "
            "after continuation. Applied requires a distinct selected action, a matching final "
            "override and no fallback. Delivery holds V2 traces. Handoff holds V3 traces.",
    attribution="Classify the first differing action by which side overrode its incumbent. "
                "V2-only sources have prefix v2_. Offer and recover denote V3 execution. "
                "Upstream means the two incumbents already differed. Comparison also groups "
                "by v2_only, v3_only, both or other. Subsequent decisions affect the outcome.",
)


def fingerprints():
    hashes = v2.fingerprints()
    for name in ("handoff.py", "review/compare_delivery_v3.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def players(side):
    agents = v2.players(SEATS)
    for seat, agent in agents.items():
        if not agent.model.optimize_delivery or not hasattr(agent.model, "optimize_handoff"):
            raise ValueError("Expected V2 delivery and an independent optimize_handoff switch")
        agent.model.optimize_handoff = seat in side
        agent.model.optimize_recovery = False
    return agents


class _Observer:
    def __init__(self, agent, logs):
        self.agent, self.logs = agent, logs

    def act(self, req, trace):
        response = self.agent.act(req, trace)
        self.logs[req["seq"]] = (trace.get("support"), trace.get("continuation"),
                                 trace.get("delivery"), trace.get("handoff"))
        return response


def handoff_record(info, detail, enabled, step, seat):
    final = detail.get("override", {}).get("reason")
    if not enabled and (info is not None or final == "handoff"):
        raise ValueError("Handoff reached a V2 seat")
    if info is None:
        if final == "handoff":
            raise ValueError("Missing handoff trace")
        return None
    key = v2.prior.support._action_key
    applied = bool(info.get("changed") and info.get("applied") and final == "handoff"
                   and not detail.get("fallback_reason")
                   and key(info["original"]) != key(info["selected"]) == key(detail["action"]))
    return dict(info, seat=seat, step=step, changed=bool(info.get("changed")), applied=applied,
                reported_applied=bool(info.get("applied")),
                action=detail["action"], final_reason=final, fallback=detail.get("fallback_reason"),
                reason=info.get("reason") or "unknown", elapsed_ms=info.get("elapsed_ms"))


def game(hands, number, side, mirror):
    logs = {}

    def observe(active):
        return {s: _Observer(agent, logs) for s, agent in players(active).items()}

    bundle = mc.game(hands, number, side, mirror, make_players=observe, both_mc=True)
    result, turns, details, _ = bundle
    if any(not item.get("team") for item in result["searches"]):
        raise ValueError("Both sides require team search")
    result.update(calibrated_seats=list(SEATS), handoff_seats=[] if mirror else list(side),
                  support=[], continuation=[], delivery=[], handoff=[])
    for i, (t, detail) in enumerate(zip(turns, details), 1):
        detail["left"] = detail["sizes"][t.seat] - len(detail["action"].get("cards") or [])
        if t.before_first:
            detail["outcome"] = v2._outcome(turns, i-1, result["first"])
        support, continuation, delivery, handoff = logs[i]
        enabled = not mirror and t.seat in side
        for name, info, row in (
            ("support", support, v2.prior.support.support_record(support, detail, True, i, t.seat)),
            ("continuation", continuation, v2.prior.continuation_record(continuation, detail, True, i, t.seat)),
            ("delivery", delivery, v2.delivery_record(delivery, detail, not enabled, i, t.seat)),
            ("handoff", handoff, handoff_record(handoff, detail, enabled, i, t.seat)),
        ):
            if row is not None:
                row["before_first"] = t.before_first
                if name in ("delivery", "handoff") and t.before_first:
                    row["outcome"] = detail["outcome"]
                detail[name] = info
                result[name].append(row)
    for seat, counts in v2.prior.support.calibrated.team.team_counts(turns, details, result["first"]).items():
        result["calls"][mc.version(seat, side)].update(counts)
    result["retake"], result["feed"], result["direct_retake"] = v2.prior.lead_events(turns, details, result["first"])
    result["offers"] = list(v2.offer_events(hands, turns, details, result["feed"]))
    return bundle


def classify_difference(d):
    new = d["candidate_result"]["handoff"]
    old = d["baseline_result"]["delivery"]
    a, b = bool(new and new["applied"]), bool(old and old["applied"])
    d["comparison"] = "both" if a and b else "v3_only" if a else "v2_only" if b else "other"
    key = v2.prior.support._action_key
    current = new["original"] if new else d["candidate"]["action"]
    previous = old["original"] if old else d["baseline"]["action"]
    d["same_incumbent"] = key(current) == key(previous)
    if not d["same_incumbent"]:
        d["source"] = "upstream"
    elif a:
        d["source"] = new["mode"]
    elif b:
        d["source"] = "v2_" + old["mode"]
    else:
        d["source"] = "other"


def pair(task):
    row, times = mc.pair(task, play_game=game)
    d = row["divergence"]
    if d:
        for g in row["games"]:
            v = mc.version(d["seat"], g["side"])
            branch = d[v+"_result"]
            for name in ("handoff", "delivery", "continuation", "retake", "direct_retake", "feed"):
                branch[name] = next((e for e in reversed(g[name]) if e["step"] == d["step"]), None)
            branch["offer"] = next((e for e in g["offers"] if e["step"] == d["step"]
                                    or d["step"] in e["recovery_steps"]), None)
            branch["outcome"] = d[v].get("outcome")
        classify_difference(d)
    return row, times


def summarize(rows, times):
    result = v2.summarize(rows, times)
    logs = {v: [] for v in mc.VERSIONS}
    result["comparison"] = {k: Counter(deals=0, gained=0, lost=0, same=0, points=0, doubles=0, same_incumbent=0)
                            for k in ("v2_only", "v3_only", "both", "other")}
    for row in rows:
        for g in row["games"]:
            for item in g["handoff"]:
                logs[mc.version(item["seat"], g["side"])].append(item)
        d = row["divergence"]
        if d:
            c = result["comparison"][d["comparison"]]
            c["deals"] += 1
            c["same_incumbent"] += d["same_incumbent"]
            c[d["flip"]] += 1
            c["points"] += d["margin"]
            c["doubles"] += sum(int(g["points"] == 3) - int(g["baseline_points"] == 3) for g in row["games"])
    result["handoff"] = {v: v2.prior.support.support_summary(events) for v, events in logs.items()}
    return result


if __name__ == "__main__":
    mc.main(runner=sys.modules[__name__])
