"""Paired full games of the support policy with and without continuation decisions."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_mc as mc
from review import compare_support as support
from rules import PARTNER, SEATS


DEFAULT_SEED = 5331000
EXTRA_REPORT = support.EXTRA_REPORT
setup = support.setup
DEFINITIONS = dict(
    support.DEFINITIONS,
    policy="Both sides enable pressure, MC, team search, bomb calibration and support. Only the "
           "candidate enables optimize_continuation. Mirror disables continuation on both sides. "
           "Both use DEBUG 1-9 for earlier priors and 1-10 for the rollout opponent.",
    retake="Before first place, a team's ordinary play, a rival's ordinary reply, then that team's "
           "ordinary answer, ignoring passes. Count only when that team gains the next free lead. "
           "All counts each such exchange. Unique counts the regained lead once even after repeated "
           "answers. Self means the original actor leads. Responder means the answering seat leads. "
           "Plain excludes bombs in the contested trick. A bomb on the new lead starts another trick.",
    continued="Team either takes the next free lead or is first out before the next lead, including "
              "going out on the regained lead. The teammate can do either. Eventual team first "
              "is separate, and different events in one game may share that result.",
    direct_retake="Also count the acting seat's own ordinary answer to a rival followed by three "
                  "passes and its own free lead. This includes answering the rival's opening play. "
                  "Direct eligible restricts own hand to 2-26, partner to 4+, both rivals to 2+. "
                  "Measured offline from actual counts independently of invocation or time limits.",
    feed="Every pre-first free lead with partner holding one card. Eligible excludes leads that "
         "immediately finish the leader. Single and multi partition eligible leads. A partner exit "
         "or rival exit in the trick must occur before another free lead. Rival first is eventual.",
    continuation="Every continuation trace counts once. Applied requires a changed, confirmed "
                 "proposal with the final override, a matching actual response and no fallback.",
    attribution="First divergence by applied continuation mode, or other. Compare the same acting "
                "seat in both crossover legs. Point and double margins use the two games. "
                "Outcomes include subsequent decisions and are not isolated causal effects.",
)


def fingerprints():
    hashes = support.fingerprints()
    for name in ("continuation.py", "review/compare_continuation.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def players(side):
    agents = support.players(SEATS)
    for seat, agent in agents.items():
        if not hasattr(agent.model, "optimize_continuation"):
            raise ValueError("Missing optimize_continuation switch")
        agent.model.optimize_continuation = seat in side
        agent.model.optimize_delivery = False  # Keep the previous comparison reproducible.
    return agents


class _Observer:
    def __init__(self, agent, logs):
        self.agent, self.logs = agent, logs

    def act(self, req, trace):
        action = self.agent.act(req, trace)
        self.logs[req["seq"]] = trace.get("support"), trace.get("continuation")
        return action


def continuation_record(info, detail, enabled, step, seat):
    final = detail.get("override", {}).get("reason")
    if not enabled and (info is not None or final == "continuation"):
        raise ValueError("Continuation reached a baseline seat")
    if info is None:
        if final == "continuation":
            raise ValueError("Missing continuation decision trace")
        return None
    changed = bool(info.get("changed"))
    key = support._action_key
    applied = bool(changed and info.get("applied") and final == "continuation"
                   and not detail.get("fallback_reason")
                   and key(info["original"]) != key(info["selected"]) == key(detail["action"]))
    event = dict(step=step, seat=seat, mode=info["mode"], reason=info.get("reason") or "unknown",
                 changed=changed, applied=applied, elapsed_ms=info.get("elapsed_ms"))
    if info["mode"] == "feed" or changed:
        for name in ("samples", "candidates", "verification", "ceiling"):
            if name in info:
                event[name] = info[name]
    if changed:
        event.update(original=info["original"], selected=info["selected"],
                     action=detail["action"], final_reason=final)
    return event


def lead_events(turns, details, first):
    """Reconstruct pre-first tricks from actual non-pass actions, independently of model traces."""
    tricks = []
    for i, t in enumerate(turns):
        if not t.before_first:
            break
        if not t.played:
            continue
        if t.owner is None:
            tricks.append([])
        tricks[-1].append((i, t))
    retakes, feeds, direct = [], [], []
    for j, trick in enumerate(tricks):
        i, lead = trick[0]
        actor, mate = lead.seat, PARTNER[lead.seat]
        ours = (actor, mate)
        exit_now = trick[-1][1].out
        end, winner = trick[-1] if exit_now else tricks[j+1][0]
        continued = winner.seat in ours
        event = dict(step=i+1, seat=actor, settled=end+1, winner=winner.seat,
                     single=len(details[i]["action"]["cards"]) == 1,
                     lead_exit=lead.out, team_first=first in ours,
                     continued=continued, next_lead=continued and not exit_now,
                     self_next=not exit_now and winner.seat == actor,
                     team_exit=continued and exit_now, partner_exit=exit_now and winner.seat == mate,
                     rival_exit=exit_now and not continued)
        if lead.mate_left == 1:
            feeds.append(dict(event, partner_first=first == mate, rival_first=first not in ours))
        if not j:
            continue
        previous = tricks[j-1]
        last_step, last = previous[-1]
        if (last.seat == actor and not last.bomb and last.owner not in (None, actor, mate)
                and i - last_step == 4):
            sizes = details[i]["sizes"]
            eligible = (2 <= sizes[actor] <= 26 and lead.mate_left > 3
                        and all(sizes[s] >= 2 for s in SEATS if s not in ours))
            direct.append(dict(event, answer=last_step+1, eligible=eligible))
        plain = not any(t.bomb for _, t in previous)
        answers = []
        for (k, opening), (_, rival), (a, response) in zip(previous, previous[1:], previous[2:]):
            if (opening.seat in ours and rival.seat not in ours and response.seat in ours
                    and not (opening.bomb or rival.bomb or response.bomb)):
                answers.append(dict(event, opening=k+1, answer=a+1, plain=plain,
                                    self_lead=opening.seat == actor, responder_lead=response.seat == actor))
        for n, answer in enumerate(answers):
            answer["unique"] = n == len(answers)-1
        retakes.extend(answers)
    return retakes, feeds, direct


def _rates(rows, fields):
    return dict(plays=len(rows), **{key: mc.ratio(sum(e[key] for e in rows), len(rows)) for key in fields})


def retake_summary(rows, direct=()):
    groups = {"all": rows, "direct": direct, "direct_eligible": [e for e in direct if e["eligible"]]}
    for key in ("unique", "self_lead", "responder_lead", "plain"):
        groups[key] = [e for e in rows if e[key]]
    groups["partner_lead"] = [e for e in rows if not e["self_lead"]]
    groups["plain_self_lead"] = [e for e in rows if e["plain"] and e["self_lead"]]
    return {k: _rates(v, ("continued", "next_lead", "self_next", "team_exit", "lead_exit",
                           "partner_exit", "rival_exit", "team_first")) for k, v in groups.items()}


def feed_summary(rows):
    eligible = [e for e in rows if not e["lead_exit"]]
    groups = dict(all=rows, eligible=eligible, single=[e for e in eligible if e["single"]],
                  multi=[e for e in eligible if not e["single"]])
    return {k: _rates(v, ("single", "lead_exit", "partner_exit", "rival_exit", "continued",
                           "team_first", "partner_first", "rival_first")) for k, v in groups.items()}


def game(hands, number, side, mirror):
    logs = {}

    def observe(active):
        return {s: _Observer(agent, logs) for s, agent in players(active).items()}

    bundle = mc.game(hands, number, side, mirror, make_players=observe, both_mc=True)
    result, turns, details, _ = bundle
    if any(not item.get("team") for item in result["searches"]):
        raise ValueError("Both sides require team search")
    result.update(calibrated_seats=list(SEATS), support=[], continuation=[])
    for i, (t, detail) in enumerate(zip(turns, details), 1):
        detail["left"] = detail["sizes"][t.seat] - len(detail["action"].get("cards") or [])
        prior, extra = logs[i]
        for name, info, row in (
            ("support", prior, support.support_record(prior, detail, True, i, t.seat)),
            ("continuation", extra, continuation_record(extra, detail, not mirror and t.seat in side, i, t.seat)),
        ):
            if row is not None:
                detail[name] = info
                row["before_first"] = t.before_first
                result[name].append(row)
    for seat, counts in support.calibrated.team.team_counts(turns, details, result["first"]).items():
        result["calls"][mc.version(seat, side)].update(counts)
    result["retake"], result["feed"], result["direct_retake"] = lead_events(turns, details, result["first"])
    return bundle


def pair(task):
    row, times = mc.pair(task, play_game=game)
    d = row["divergence"]
    if d:
        d["source"] = "other"
        for g in row["games"]:
            v = mc.version(d["seat"], g["side"])
            for name in ("continuation", "retake", "direct_retake", "feed"):
                event = next((x for x in reversed(g[name]) if x["step"] == d["step"]), None)
                d[v+"_result"][name] = event
                if v == "candidate" and name == "continuation" and event and event["applied"]:
                    d["source"] = event["mode"]
    return row, times


def summarize(rows, times):
    summary = support.summarize(rows, times)
    groups = {v: defaultdict(list) for v in mc.VERSIONS}
    sources = defaultdict(Counter)
    for row in rows:
        for g in row["games"]:
            for key in ("retake", "direct_retake", "feed", "continuation"):
                for event in g[key]:
                    groups[mc.version(event["seat"], g["side"])][key].append(event)
        d = row["divergence"]
        if d:
            counts = sources[d["source"]]
            counts["deals"] += 1
            counts[d["flip"]] += 1
            counts["points"] += d["margin"]
            counts["doubles"] += sum(int(g["points"] == 3) - int(g["baseline_points"] == 3)
                                     for g in row["games"])
            for v in mc.VERSIONS:
                for key in ("retake", "direct_retake", "feed"):
                    event = d[v+"_result"][key]
                    if event:
                        for metric in ("continued", "single", "partner_exit", "rival_exit", "team_first"):
                            counts[f"{v}_{key}_{metric}"] += event[metric]
                        counts[f"{v}_{key}"] += 1
    summary["attribution"] = dict(sources)
    summary["retake"] = {v: retake_summary(g["retake"], g["direct_retake"]) for v, g in groups.items()}
    for key, fn in (("feed", feed_summary), ("continuation", support.support_summary)):
        summary[key] = {v: fn(groups[v][key]) for v in mc.VERSIONS}
    for v in mc.VERSIONS:
        for group, metric in (("all", "answer_chain"), ("plain", "plain_chain")):
            observed = summary["retake"][v][group]["continued"]
            earlier = summary["team"][v][metric]
            if (observed["hits"], observed["total"]) != (earlier["hits"], earlier["total"]):
                raise ValueError(f"Independent retake attribution disagrees for {v} {group}")
    return summary


if __name__ == "__main__":
    mc.main(runner=sys.modules[__name__])
