"""Replay DEBUG 12 and 13 through two isolated local HTTP instances, including callbacks."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from danlm_history import ObservedHistory
from review import http_mc as http
from review.debug1_branches import ReplayState
from review.replay_export import recorded_action, signature
from review.replay_mc import load_games
from rules import PARTNER, SEATS, table_target, validate


EXPORT = ROOT / "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-141609"
OUTPUT = ROOT / "review/http_support.json"


def fingerprints():
    files = [p for p in ROOT.glob("*.py") if p.name not in ("simulate.py", "analyze_game.py")]
    files.extend((ROOT / "vendor/danlm").glob("*.py"))
    files.extend(ROOT / name for name in (
        "models/debug_opponents.json", "models/counter_choices.json", "models/reserve.json",
        "models/rollout_opponent.json", "models/DanLM_v1/dansformer_v1_best_eval.pt",
        "review/http_support.py", "review/http_mc.py", "review/debug1_branches.py",
        "review/replay_export.py", "review/replay_mc.py", "review/build_opponents.py"))
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


class Instance(http.Instance):
    """Preserve support diagnostics while reusing the paired HTTP and trace checks."""

    def _read(self):
        # One outstanding request per instance. Publish the decision before
        # putting its trace on the queue consumed by Instance.act.
        for line in self.process.stderr:
            if "GUANDAN_TRACE " in line:
                event = json.loads(line.split("GUANDAN_TRACE ", 1)[1])
                if event["event"] == "act":
                    self.decision = event["decision"]
                self.events.put(event)
            elif " ERROR " in line or "Traceback (" in line:
                self.errors += 1

    def act(self, req):
        # The parent validates /act and /callback status, request snapshots,
        # trace IDs, action legality, all completed MC candidates and selection.
        action, row = super().act(req)
        trace, self.decision = self.decision, None
        mc, support = trace.get("monte_carlo"), trace.get("support")
        row.update(game=req["game_no"], seat=req["seat"], response=action,
                   reason=trace.get("override", {}).get("reason", trace.get("reason")))
        if mc:
            target, _ = table_target(req["current_trick"])
            if (not mc.get("team") or not mc.get("mode") or not mc.get("status")
                    or any(validate(req["hand"], mc[k], target) for k in ("original", "selected"))
                    or mc["changed"] != (mc["original"] != mc["selected"])
                    or (mc["changed"] and mc["status"] != "complete")):
                raise RuntimeError("Invalid MC trace")
            if mc["status"] == "complete":
                options = [v["action"] for v in mc["candidates"]]
                if not options or mc["original"] != options[0] or mc["selected"] not in options:
                    raise RuntimeError("MC proposal outside the scored shortlist")
            row["mc"].update({k: mc[k] for k in ("changed", "team", "original", "selected",
                              "after_retake", "single_enemy", "post_bomb", "unique_deals") if k in mc})
            row["mc"]["reasons"] = [c.get("reason") for c in mc.get("candidates", ())]
        if support is not None:
            if (not mc or req["finished"] or any(support.get(k) != mc.get(k) for k in
                    ("mode", "changed", "applied", "original", "selected"))):
                raise RuntimeError("Support diagnostics disagree with MC")
            row["support"] = {k: support[k] for k in ("mode", "reason", "changed", "applied",
                                                       "partner_left", "elapsed_ms") if k in support}
        return action, row


def summary(rows):
    data = http.summary(rows)
    searches = [r["mc"] for r in rows if r["mc"]]
    support = [r["support"] for r in rows if "support" in r]
    data.update(mc_modes=Counter(m["mode"] for m in searches),
                mc_changed=sum(bool(m["changed"]) for m in searches),
                support_count=len(support), support_modes=Counter(m["mode"] for m in support),
                support_reasons=Counter(m["reason"] for m in support),
                support_changed=sum(bool(m["changed"]) for m in support),
                support_applied=sum(bool(m["applied"]) for m in support),
                different_from_record=sum(r.get("same_as_recorded") is False for r in rows),
                prefix_mismatches=sum(r.get("prefix_matches") is False for r in rows))
    return data


def replay(game, servers):
    if set(game["mySeats"]) != set(servers):
        raise ValueError("Unexpected seat assignment")
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    mirrors = {s: ObservedHistory() for s in servers}
    rows, prefix = [], []
    for step in game["steps"]:
        seq, seat = state.seq, state.seat
        if ((seq, seat) != (step["seq"], step["seat"]) or
                step["handCountBefore"] != {s: len(h) for s, h in state.hands.items()}):
            raise ValueError(f"Bad recorded prefix before step {seq}")
        if seat in servers:
            req = dict(state.request(), game_no=game["gameNo"], round=game["round"], stage=game["stage"])
            action, row = servers[seat].act(req)
            # HTTP has no API to overwrite the proposed move. Mirror the actual
            # information available to each process. A different proposal is
            # acceptable only if the next reported hand recovers the full prefix.
            mirror = mirrors[seat]
            events = mirror.update(req)
            row["prefix_matches"] = (mirror.complete and row["history_events"] == len(prefix)
                                     and [(e.seat, signature(e.response), e.finished) for e in events] == prefix)
            mirror.remember(action)
            if "support" in row and row["support"]["partner_left"] != len(state.hands[PARTNER[seat]]):
                raise RuntimeError("Unexpected public partner count in support diagnostics")
        actual = recorded_action(step)
        if seat in servers:
            row.update(recorded=actual, same_as_recorded=signature(action) == signature(actual))
            rows.append(row)
        # The actual action alone advances the referee, regardless of the proposal.
        state.advance(actual)
        prefix.append((seat, signature(actual), seat in state.finished))
        if step["handCountAfter"] != {s: len(h) for s, h in state.hands.items()}:
            raise ValueError(f"Unexpected remaining counts after step {seq}")
    if (not state.over or state.score() != (game["result"]["myPoints"], game["result"]["opponentPoints"])
            or len(rows) != sum(s["seat"] in servers for s in game["steps"])):
        raise RuntimeError("Incomplete replay or incorrect score")
    return dict(game_no=game["gameNo"], steps=len(prefix), recorded_points=state.score(),
                summary=summary(rows), different_steps=[r["seq"] for r in rows if not r["same_as_recorded"]],
                incomplete_history=[r["seq"] for r in rows if not r["prefix_matches"]],
                support_steps=[r["seq"] for r in rows if "support" in r],
                support_applied_steps=[r["seq"] for r in rows if r.get("support", {}).get("applied")],
                decisions=rows)


def run(directory=EXPORT):
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Start Python with PYTHONHASHSEED=0")
    source = fingerprints()
    matches = sha256((directory / "matches.json").read_bytes()).hexdigest()
    records = load_games(directory, [12, 13])
    checks = []
    with ExitStack() as stack:
        servers = {}
        for seat, name, port in zip("SN", "AB", http.ports()):
            servers[seat] = Instance(name, port)
            stack.callback(servers[seat].close)
        instances = [s.ready() for s in servers.values()]
        if len({i["pid"] for i in instances}) != 2:
            raise RuntimeError("Expected independent service processes")
        for seat, server in servers.items():
            i = SEATS.index(seat)
            order = SEATS[i+1:] + SEATS[:i]
            check = dict(round=0, stage="CHECK", game_no=0, seq=0, seat=seat, hand=http.CHECK_HAND,
                         finished=[], level="2", current_trick=[
                             dict(seat=s, action="pass", cards=None, card_type=None) for s in order])
            checks.append(server.act(check)[1])
        games = [replay(g, servers) for g in records]
        for server in servers.values():
            health, _ = server.call("/health")
            if health != dict(status="ok", instance=server.name, profile="danlm"):
                raise RuntimeError("Service unhealthy after replay")
    if source != fingerprints() or matches != sha256((directory / "matches.json").read_bytes()).hexdigest():
        raise RuntimeError("Runtime sources, models or replay changed during the test")
    if any(s.errors or not s.events.empty() for s in servers.values()):
        raise RuntimeError("Server errors or unmatched traces")
    rows = [r for g in games for r in g["decisions"]]
    total = summary(checks + rows)
    passed = (not total["act_over_2s"] and not total["callbacks_over_2s"] and not total["fallbacks"]
              and not total["truncated"] and not total["prefix_mismatches"]
              and bool(total["support_count"]) and total["mc_status"].get("complete", 0) > 0)
    return dict(passed=passed, host=http.HOST, budget_s=http.BUDGET, python=sys.version.split()[0],
                hash_seed=0, matches_sha256=matches, source_sha256=source, instances=instances,
                checks=checks, games=games, game_summary=summary(rows), all_calls=total,
                notes=[
                    "Loopback HTTP timings include response decoding. Callback timing is separate.",
                    "S and N use distinct processes throughout DEBUG 12 and 13. Real recorded actions advance every public prefix.",
                    "All responses are validated before synthetic callbacks. Support proposed, applied and divergent actions are separate.",
                    "Recorded points are the original results. This replay does not score alternative games."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = run(args.export)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("passed", "game_summary", "all_calls")}))
    if not report["passed"]:
        raise SystemExit("HTTP validation failed")
