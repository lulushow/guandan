"""Paired delivery and recovery comparison against the full continuation policy."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_continuation as prior
from review import compare_mc as mc
from rules import PARTNER, SEATS, beats, classify


DEFAULT_SEED = 5811000
EXTRA_REPORT = prior.EXTRA_REPORT
setup = prior.setup
DEFINITIONS = dict(
    prior.DEFINITIONS,
    policy="Both sides use the same full continuation policy, calibrated rollout profile for "
           "DEBUG 1-10 and three earlier profiles for DEBUG 1-9. Only the candidate enables "
           "optimize_delivery. Mirror disables delivery on both sides.",
    offers="Before first place, a player with a one-card partner freely leads a single and stays "
           "in. Reconstruct the partner's last card only after the game to evaluate a legal catch. "
           "A middle reply is a play by the intervening rival. A block requires that partner could "
           "have beaten the lead and lost that ability due to the reply. Separate a rival going "
           "out, a higher or equal single and a bomb. An already unreachable lead is not a block.",
    recovery="After a middle reply, the sender's first opportunity to reply to a rival in the same "
             "trick counts as the recovery turn. A recovery requires playing on this turn and "
             "winning the next free lead or going out first as a team. Reclaimed follows the policy's "
             "stricter event: after a genuine block, the sender eventually wins the trick or goes "
             "out first, classified by the sender's last reply. Caught means partner can and "
             "does go out directly on the turn following the middle seat.",
    delivery="Each trace records offer or recover, proposal and actual override. Applied requires "
             "a distinct selected response, a matching action and override, and no fallback. "
             "Track the trick outcome and team first separately for every executed override.",
    attribution="Group a pair by its first differing applied delivery decision or other. "
                "Compare the same actor's team on both sides. Later actions can also differ. "
                "Recover links back to the single even when the two branches then play differently.",
)


def fingerprints():
    hashes = prior.fingerprints()
    for name in ("delivery.py", "review/compare_delivery.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def players(side):
    agents = prior.players(SEATS)
    for seat, agent in agents.items():
        if not hasattr(agent.model, "optimize_delivery"):
            raise ValueError("Missing optimize_delivery switch")
        agent.model.optimize_delivery = seat in side
        agent.model.optimize_handoff = False
    return agents


class _Observer:
    def __init__(self, agent, traces):
        self.agent, self.traces = agent, traces

    def act(self, req, trace):
        action = self.agent.act(req, trace)
        self.traces[req["seq"]] = trace.get("support"), trace.get("continuation"), trace.get("delivery")
        return action


def delivery_record(info, detail, enabled, step, seat):
    final = detail.get("override", {}).get("reason")
    if not enabled and (info is not None or final == "delivery"):
        raise ValueError("Delivery reached a baseline seat")
    if info is None:
        if final == "delivery":
            raise ValueError("Missing delivery trace")
        return None
    key = prior.support._action_key
    applied = bool(info.get("changed") and info.get("applied") and final == "delivery"
                   and not detail.get("fallback_reason")
                   and key(info["original"]) != key(info["selected"]) == key(detail["action"]))
    return dict(info, seat=seat, step=step, applied=applied, reported_applied=bool(info.get("applied")),
                action=detail["action"], final_reason=final, fallback=detail.get("fallback_reason"),
                changed=bool(info.get("changed")), reason=info.get("reason") or "unknown",
                elapsed_ms=info.get("elapsed_ms"))


def _move(action):
    return classify(action["cards"], action.get("wildcard"))


def offer_events(hands, turns, details, feeds):
    """Audit actual one-card offers offline. Never add private hand data to a request or report."""
    for feed in feeds:
        if not feed["single"] or feed["lead_exit"]:
            continue
        step, seat = feed["step"], feed["seat"]
        mate = PARTNER[seat]
        left = Counter(hands[mate])
        for j, earlier in enumerate(turns[:step-1]):
            if earlier.played and earlier.seat == mate:
                left.subtract(details[j]["action"]["cards"])
        if left.total() != 1 or any(n < 0 for n in left.values()):
            raise ValueError("One-card premise does not match the played cards")
        last = classify(list(left.elements()))
        playable = beats(last, _move(details[step-1]["action"]))
        # One-based step is the zero-based index of the intervening rival.
        middle = turns[step]
        if middle.seat != SEATS[(SEATS.index(seat)+1) % 4] or middle.owner != seat:
            raise ValueError("Expected a live rival between offer and partner")
        can_catch = playable if not middle.played else (
            not middle.out and beats(last, _move(details[step]["action"])))
        blocked = playable and not can_catch
        caught = not middle.out and turns[step+1].seat == mate and turns[step+1].out
        if caught and not can_catch:
            raise ValueError("Partner went out on an unreachable single")
        # The settlement may be a free lead. Exclude that lead, include an exit on a reply.
        recovery_steps = [i+1 for i in range(step+1, feed["settled"])
                          if middle.played and turns[i].seat == seat and turns[i].owner not in (None, seat, mate)]
        reply = turns[recovery_steps[0]-1] if recovery_steps else None
        acted = bool(reply and reply.played)
        last_reply = next((turns[k-1] for k in reversed(recovery_steps) if turns[k-1].played), None)
        reclaimed = blocked and last_reply is not None and feed["winner"] == seat
        yield dict(feed, playable=playable, middle_reply=middle.played, middle_bomb=middle.bomb,
                   middle_exit=middle.out, blocked=blocked, blocked_exit=blocked and middle.out,
                   blocked_bomb=blocked and not middle.out and middle.bomb,
                   blocked_single=blocked and not middle.out and not middle.bomb,
                   still_open=middle.played and can_catch, unplayable_reply=middle.played and not playable,
                   can_catch=can_catch, caught=caught, recovery_steps=recovery_steps,
                   recover_turn=bool(reply), can_reply=bool(reply and reply.can_reply),
                   sender_reply=acted, ordinary=acted and not reply.bomb, bomb=acted and reply.bomb,
                   recovered=acted and feed["continued"],
                   ordinary_control=acted and not reply.bomb and feed["continued"],
                   reclaimed=reclaimed, plain_reclaimed=reclaimed and not last_reply.bomb)


def offer_summary(events):
    def rates(rows):
        counts = Counter()
        flags = ("playable", "middle_reply", "middle_bomb", "middle_exit", "blocked", "blocked_exit",
                 "blocked_bomb", "blocked_single", "still_open", "unplayable_reply", "can_catch",
                 "caught", "recover_turn", "can_reply", "sender_reply", "ordinary", "bomb", "recovered",
                 "ordinary_control", "reclaimed", "plain_reclaimed", "continued", "partner_exit",
                 "rival_exit", "team_first")
        for e in rows:
            counts.update(k for k in flags if e[k])
        if (counts["middle_reply"] != counts["blocked"] + counts["still_open"] + counts["unplayable_reply"]
                or counts["blocked"] != counts["blocked_single"] + counts["blocked_bomb"] + counts["blocked_exit"]):
            raise ValueError("Ambiguous middle reply classification")
        return dict(plays=len(rows), **{k: mc.ratio(counts[k], len(rows)) for k in flags},
                    caught_when_legal=mc.ratio(counts["caught"], counts["can_catch"]),
                    reply_when_reached=mc.ratio(counts["sender_reply"], counts["recover_turn"]),
                    control_after_reply=mc.ratio(counts["recovered"], counts["sender_reply"]),
                    control_after_ordinary=mc.ratio(counts["ordinary_control"], counts["ordinary"]))
    groups = {k: [e for e in events if e[k]] for k in ("playable", "middle_reply", "blocked", "still_open")}
    return dict(all=rates(events), **{k: rates(v) for k, v in groups.items()})


def _outcome(turns, index, first):
    current = turns[index]
    actor, mate = current.seat, PARTNER[current.seat]
    end = current if current.out else prior.support.calibrated.team._settle(turns, index)
    return dict(control=end.seat in (actor, mate), partner_exit=end.seat == mate and end.out
                and end.owner is not None, rival_exit=end.seat not in (actor, mate) and end.out
                and end.owner is not None, team_first=first in (actor, mate))


def game(hands, number, side, mirror):
    logs = {}

    def observe(active):
        return {s: _Observer(agent, logs) for s, agent in players(active).items()}

    bundle = mc.game(hands, number, side, mirror, make_players=observe, both_mc=True)
    result, turns, details, _ = bundle
    if any(not item.get("team") for item in result["searches"]):
        raise ValueError("Both sides require team search")
    result.update(calibrated_seats=list(SEATS), support=[], continuation=[], delivery=[])
    for i, (t, detail) in enumerate(zip(turns, details), 1):
        detail["left"] = detail["sizes"][t.seat] - len(detail["action"].get("cards") or [])
        if t.before_first:
            detail["outcome"] = _outcome(turns, i-1, result["first"])
        support, continuation, delivery = logs[i]
        for name, info, row in (
            ("support", support, prior.support.support_record(support, detail, True, i, t.seat)),
            ("continuation", continuation, prior.continuation_record(continuation, detail, True, i, t.seat)),
            ("delivery", delivery, delivery_record(delivery, detail, not mirror and t.seat in side, i, t.seat)),
        ):
            if row is not None:
                row["before_first"] = t.before_first
                if name == "delivery" and t.before_first:
                    row["outcome"] = detail["outcome"]
                detail[name] = info
                result[name].append(row)
    for seat, counts in prior.support.calibrated.team.team_counts(turns, details, result["first"]).items():
        result["calls"][mc.version(seat, side)].update(counts)
    result["retake"], result["feed"], result["direct_retake"] = prior.lead_events(turns, details, result["first"])
    result["offers"] = list(offer_events(hands, turns, details, result["feed"]))
    return bundle


def pair(task):
    row, times = mc.pair(task, play_game=game)
    d = row["divergence"]
    if d:
        d["source"] = "other"
        for g in row["games"]:
            v = mc.version(d["seat"], g["side"])
            branch = d[v+"_result"]
            for name in ("delivery", "continuation", "retake", "direct_retake", "feed"):
                item = next((e for e in reversed(g[name]) if e["step"] == d["step"]), None)
                branch[name] = item
                if v == "candidate" and name == "delivery" and item and item["applied"]:
                    d["source"] = item["mode"]
            branch["offer"] = next((e for e in g["offers"] if e["step"] == d["step"]
                                    or d["step"] in e["recovery_steps"]), None)
            branch["outcome"] = d[v].get("outcome")
    return row, times


def summarize(rows, times):
    result = prior.summarize(rows, times)
    logs, offers = {v: [] for v in mc.VERSIONS}, {v: [] for v in mc.VERSIONS}
    for row in rows:
        for g in row["games"]:
            for key, target in (("offers", offers), ("delivery", logs)):
                for item in g[key]:
                    target[mc.version(item["seat"], g["side"])].append(item)
        d = row["divergence"]
        if not d:
            continue
        stats = result["attribution"][d["source"]]
        for v in mc.VERSIONS:
            branch = d[v+"_result"]
            if branch["outcome"]:
                for k, flag in branch["outcome"].items():
                    stats[f"{v}_{k}"] += flag
            if branch["offer"]:
                stats[f"{v}_offers"] += 1
                for k in ("playable", "middle_reply", "blocked", "caught", "sender_reply",
                          "recovered", "reclaimed", "plain_reclaimed"):
                    stats[f"{v}_{k}"] += branch["offer"][k]
    result["offers"] = {v: offer_summary(offers[v]) for v in mc.VERSIONS}
    result["delivery"] = {v: prior.support.support_summary(logs[v]) for v in mc.VERSIONS}
    for v in mc.VERSIONS:
        if len(offers[v]) != result["feed"][v]["single"]["plays"]:
            raise ValueError("Offer and single-feed denominators disagree")
    return result


if __name__ == "__main__":
    mc.main(runner=sys.modules[__name__])
