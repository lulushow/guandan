"""Crossover of the V3 handoff policy with and without the recovery decision change."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_delivery_v3 as v3
from rules import SEATS

mc, v2 = v3.mc, v3.v2
prior = v2.prior
DEFAULT_SEED = 8121000
EXTRA_REPORT = v3.EXTRA_REPORT
setup = v3.setup
DEFINITIONS = dict(
    v3.DEFINITIONS,
    policy="All seats use V3 handoff with identical preceding policies, DEBUG 1-9 for earlier "
           "priors and DEBUG 1-10 for rollout. Only the candidate enables optimize_recovery. "
           "Mirror runs V3 with recovery optimization disabled for every seat.",
    handoff="All V3 traces, including both free leads and recoveries. Applied requires that "
            "a different selected action was returned with the handoff override and no fallback.",
    attribution="First differing response in a deal. Recover requires the same incoming decision, "
                "completed recovery reviews at both seats and an executed change on at least one "
                "side. Upstream, budget exhaustion, missing reviews, superseded decisions and "
                "mirror noise are separate. After the first divergence later decisions may differ.",
    recovery_decisions="Before the first exit, every handoff recovery consultation is linked to "
                       "the opening single. Blocked means a genuine denial by the intervening "
                       "opponent. Fourth means the intervening player passed. Control credits "
                       "either teammate's free lead or first exit in this trick. Events can share "
                       "a team's eventual head. Attribution uses one divergence per deal.",
)


def fingerprints():
    hashes = v3.fingerprints()
    for name in ("recovery.py", "review/compare_recovery.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def players(side):
    agents = v3.players(SEATS)
    for seat, agent in agents.items():
        model = agent.model
        if not (model.optimize_handoff and model.optimize_delivery and
                model.optimize_continuation and hasattr(model, "optimize_recovery")):
            raise ValueError("Need V3 on every seat and an independent recovery switch")
        model.optimize_recovery = seat in side
    return agents


def game(hands, number, side, mirror):
    logs = {}

    def observe(active):
        return {s: v3._Observer(a, logs) for s, a in players(active).items()}

    bundle = mc.game(hands, number, side, mirror, make_players=observe, both_mc=True)
    g, turns, details, _ = bundle
    if any(not e.get("team") for e in g["searches"]):
        raise ValueError("Both sides must use team search")
    g.update(calibrated_seats=list(SEATS), handoff_seats=list(SEATS),
             recovery_seats=[] if mirror else list(side),
             support=[], continuation=[], delivery=[], handoff=[])
    for i, (turn, detail) in enumerate(zip(turns, details, strict=True), 1):
        s = turn.seat
        detail["left"] = detail["sizes"][s] - len(detail["action"].get("cards") or [])
        if turn.before_first:
            detail["outcome"] = v2._outcome(turns, i-1, g["first"])
        support, continuation, delivery, handoff = logs[i]
        v2.delivery_record(delivery, detail, False, i, s)  # V2 must never be selected.
        for key, info, record in (
            ("support", support, prior.support.support_record),
            ("continuation", continuation, prior.continuation_record),
            ("handoff", handoff, v3.handoff_record),
        ):
            event = record(info, detail, True, i, s)
            if event is None:
                continue
            event["before_first"] = turn.before_first
            if key == "handoff" and turn.before_first:
                event["outcome"] = detail["outcome"]
            detail[key] = info
            g[key].append(event)
    for seat, counts in prior.support.calibrated.team.team_counts(turns, details, g["first"]).items():
        g["calls"][mc.version(seat, side)].update(counts)
    g["retake"], g["feed"], g["direct_retake"] = prior.lead_events(turns, details, g["first"])
    g["offers"] = list(v2.offer_events(hands, turns, details, g["feed"]))
    # Only the referee labels a true interception, after all play has finished.
    offers = {e["step"]:e for e in g["offers"]}
    for event in g["handoff"]:
        if event["mode"] != "recover":
            continue
        lead = event["step"] - 4
        origin = offers.get(lead)
        if not origin or origin["seat"] != event["seat"] or event["step"] > origin["settled"]:
            raise ValueError("Recovery without a matching original single")
        event.update(lead_step=lead, blocked=origin["blocked"], fourth=not origin["middle_reply"])
    return bundle


def classify_difference(d, mirror=False):
    new, old = (d[v+"_result"]["handoff"] for v in mc.VERSIONS)
    key = prior.support._action_key
    a = new["original"] if new else d["candidate"]["action"]
    b = old["original"] if old else d["baseline"]["action"]
    d["same_incumbent"] = key(a) == key(b)
    d["recovery_difference"] = False
    if mirror:
        source = "mirror"
    elif not d["same_incumbent"]:
        source = "upstream"
    elif not new or not old:
        source = "missing"
    elif new["mode"] != old["mode"]:
        raise ValueError("Different handoff modes on identical history")
    elif any(e["reason"] == "budget" for e in (new, old)):
        source = "budget"
    elif any(e["fallback"] or (not e["applied"] and key(e["action"]) != key(e["original"]))
             for e in (new, old)):
        source = "superseded"
    elif not (new["applied"] or old["applied"]):
        source = "other"
    else:
        source = new["mode"]
    d["source"] = source
    if source == "recover":
        d["recovery_difference"] = True
        d["applied_by"] = ("both" if new["applied"] and old["applied"]
                           else "candidate" if new["applied"] else "baseline")
        d["blocked"] = new["blocked"]


def pair(task):
    row, times = mc.pair(task, play_game=game)
    d = row["divergence"]
    if d:
        for g in row["games"]:
            v = mc.version(d["seat"], g["side"])
            branch = d[v+"_result"]
            for name in ("handoff", "continuation", "retake", "direct_retake", "feed"):
                branch[name] = next((e for e in reversed(g[name]) if e["step"] == d["step"]), None)
            info = branch["handoff"] or {}
            lead = info.get("lead_step", d["step"])
            branch["offer"] = next((e for e in g["offers"] if e["step"] == lead), None)
            branch["outcome"] = d[v].get("outcome")
        classify_difference(d, task[1])
    return row, times


def recovery_summary(logs):
    def totals(group):
        return dict(calls=len(group),
                    compared=sum(len(e.get("candidates", ())) > 1 for e in group),
                    applied=sum(e["applied"] for e in group),
                    responded=sum(e["action"]["action"] == "play" for e in group),
                    control=sum(e["outcome"]["control"] for e in group),
                    team_first=sum(e["outcome"]["team_first"] for e in group),
                    control_without_head=sum(e["outcome"]["control"] and not e["outcome"]["team_first"]
                                             for e in group))
    events = [e for e in logs if e["mode"] == "recover"]
    return dict(all=totals(events), blocked=totals([e for e in events if e["blocked"]]),
                fourth=totals([e for e in events if e["fourth"]]))


def summarize(rows, times):
    summary = v2.summarize(rows, times)
    logs = {v: [] for v in mc.VERSIONS}
    effects = Counter(deals=0, gained=0, lost=0, same=0, points=0, blocked=0,
                      control_gain=0, control_loss=0, control_gain_head_loss=0)
    for row in rows:
        for g in row["games"]:
            for event in g["handoff"]:
                logs[mc.version(event["seat"], g["side"])].append(event)
        d = row["divergence"]
        if not d or not d["recovery_difference"]:
            continue
        effects.update(["deals", d["flip"], d["applied_by"]])
        effects["points"] += d["margin"]
        effects["blocked"] += d["blocked"]
        new, old = (d[v+"_result"]["outcome"]["control"] for v in mc.VERSIONS)
        effects["control_gain"] += new and not old
        effects["control_loss"] += old and not new
        effects["control_gain_head_loss"] += new and not old and d["flip"] == "lost"
    summary["handoff"] = {v: prior.support.support_summary(group) for v, group in logs.items()}
    summary["recovery_decisions"] = {v: recovery_summary(group) for v, group in logs.items()}
    summary["recovery_differences"] = effects
    return summary


if __name__ == "__main__":
    mc.main(runner=sys.modules[__name__])
