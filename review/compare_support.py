"""Paired full games of calibrated team search with and without support decisions."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_bomb_calibration as calibrated
from review import compare_mc as mc
from rules import SEATS


DEFAULT_SEED = 4651000
DEFINITIONS = dict(
    calibrated.DEFINITIONS,
    policy="Both sides enable pressure, MC, team search and bomb calibration. The three earlier "
           "profiles use DEBUG 1-9 and both rollout profiles use DEBUG 1-10. Only the candidate "
           "enables optimize_support. Mirror disables support on both sides.",
    support="Every support trace is a consultation. Changed denotes a proposed override. Applied "
            "requires the support override, a matching final action different from the incumbent "
            "and no fallback. Superseded counts proposals that did not become the final action. "
            "Each first divergence keeps the full support trace, even for rejected proposals.",
)
EXTRA_REPORT = calibrated.EXTRA_REPORT
setup = calibrated.setup


def fingerprints():
    hashes = calibrated.fingerprints()
    for name in ("support_play.py", "review/compare_support.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def players(side):
    agents = calibrated.players(SEATS)
    for seat, agent in agents.items():
        if not hasattr(agent.model, "optimize_support"):
            raise ValueError("Missing optimize_support switch")
        agent.model.optimize_support = seat in side
        agent.model.optimize_continuation = False  # Retain the DEBUG 12/13 comparison.
    return agents


class _Observer:
    """Capture only the extra trace. Scoring and attribution stay outside the timed call."""

    def __init__(self, agent, traces):
        self.agent, self.traces = agent, traces

    def act(self, req, trace):
        action = self.agent.act(req, trace)
        if "support" in trace:
            self.traces[req["seq"]] = trace["support"]
        return action


def _action_key(action):
    return (action["action"], tuple(sorted(action.get("cards") or [])),
            tuple(sorted((action.get("wildcard") or {}).items())))


def support_record(info, detail, enabled, step, seat):
    final = detail.get("override", {}).get("reason")
    if not enabled and (info is not None or final == "support"):
        raise ValueError("Support reached a baseline seat")
    if info is None:
        if final == "support":
            raise ValueError("Missing trace for support override")
        return None
    changed = bool(info.get("changed"))
    applied = bool(changed and info.get("applied") and final == "support"
                   and not detail.get("fallback_reason")
                   and _action_key(info["original"]) != _action_key(info["selected"])
                   and _action_key(detail["action"]) == _action_key(info["selected"]))
    row = dict(seat=seat, step=step, mode=info.get("mode") or "other",
               reason=info.get("reason") or "unknown", changed=changed, applied=applied,
               elapsed_ms=info.get("elapsed_ms"))
    if changed or final == "support":
        row.update(original=info.get("original"), selected=info.get("selected"),
                   action=detail["action"], final_reason=final, fallback=detail.get("fallback_reason"),
                   reported_applied=bool(info.get("applied")))
    return row


def support_summary(rows):
    def totals(items):
        times = [x["elapsed_ms"] for x in items if x["elapsed_ms"] is not None]
        changed, applied = sum(x["changed"] for x in items), sum(x["applied"] for x in items)
        return dict(attempts=len(items), changed=changed, applied=applied,
                    superseded=changed-applied, reasons=Counter(x["reason"] for x in items),
                    latency=mc.latency(times) if times else None)
    modes = sorted({x["mode"] for x in rows})
    return dict(totals(rows), modes={m: totals([x for x in rows if x["mode"] == m]) for m in modes})


def game(hands, number, side, mirror):
    traces = {}

    def observe(active):
        return {s: _Observer(agent, traces) for s, agent in players(active).items()}

    bundle = mc.game(hands, number, side, mirror, make_players=observe, both_mc=True)
    result, turns, details, _ = bundle
    if any(not item.get("team") for item in result["searches"]):
        raise ValueError("Unexpected non-team search in support comparison")
    result.update(calibrated_seats=list(SEATS), support=[])
    for i, (turn, detail) in enumerate(zip(turns, details), 1):
        detail["left"] = detail["sizes"][turn.seat] - len(detail["action"].get("cards") or [])
        info = traces.get(i)
        item = support_record(info, detail, not mirror and turn.seat in side, i, turn.seat)
        if item is not None:
            detail["support"] = info
            item["before_first"] = turn.before_first
            result["support"].append(item)
    for seat, counts in calibrated.team.team_counts(turns, details, result["first"]).items():
        result["calls"][mc.version(seat, side)].update(counts)
    return bundle


def pair(task):
    return mc.pair(task, play_game=game)


def summarize(rows, times):
    result = calibrated.summarize(rows, times)
    logs = {v: [] for v in mc.VERSIONS}
    for row in rows:
        for game_data in row["games"]:
            for event in game_data["support"]:
                logs[mc.version(event["seat"], game_data["side"])].append(event)
    result["support"] = {v: support_summary(logs[v]) for v in mc.VERSIONS}
    return result


if __name__ == "__main__":
    mc.main(runner=sys.modules[__name__])
