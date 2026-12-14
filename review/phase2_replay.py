"""Compare only optimize_phase2 on every own decision of DEBUG 17-20."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from math import ceil
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import phase2_compare as experiment
from review.debug1_branches import ReplayState
from review.debug17_20_switch import ARCHIVE, FROZEN, NUMBERS
from review.replay_export import read_export, recorded_action, signature
from rules import DECK

AUDIT = SCRIPT.with_name("debug17_20_audit.json")
FOCUS = {(17, 83), (18, 38), (19, 51), (19, 69), (19, 73), (20, 50)}


def sources():
    return experiment.sources(SCRIPT, AUDIT, FROZEN, SCRIPT.with_name("debug17_20_switch.py"),
                              SCRIPT.with_name("replay_export.py"), ARCHIVE / "manifest.json",
                              ARCHIVE / "matches.json")


def summary(rows):
    out = dict(decisions=len(rows), changed=sum(r["changed"] for r in rows))
    for arm in "AB":
        items = [r[arm] for r in rows]
        times = sorted(d["ms"] for d in items)
        stats = Counter()
        for d in items:
            stats.update(experiment.metrics(d))
        out[arm] = dict(matched=sum(d["matches"] for d in items), legal=len(items),
                        over2s=sum(t >= 2000 for t in times), peak_ms=max(times, default=None),
                        p95_ms=times[ceil(len(times)*.95)-1] if times else None,
                        internal_limits=sum(bool(d["limits"]) for d in items),
                        truncated=sum(d["truncated"] for d in items),
                        fallback=sum(bool(d["fallback"]) for d in items),
                        reasons=Counter(d["reason"] for d in items), metrics=stats)
    return out


def replay(game, audit, base):
    no = game["gameNo"]
    if (game["kind"], game["stage"], game["round"], str(game["level"])) != ("DEBUG", "DEBUG", 0, "2"):
        raise ValueError("Incorrect game metadata")
    if game["gameId"] != audit["game_id"] or game["mySide"] != audit["side"]:
        raise ValueError("Audit belongs to a different match")
    if Counter(c for h in game["initialHands"].values() for c in h) != Counter(DECK):
        raise ValueError("Incorrect deck")
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    agents = {}
    for seat in game["mySeats"]:
        for arm in "AB":
            a = deepcopy(base, {id(base.model.net): base.model.net})
            a.model.optimize_phase2 = arm == "B"
            agents[seat, arm] = a
    prefix, rows = [], []
    for step in game["steps"]:
        seq, seat = state.seq, state.seat
        if (seq, seat) != (step["seq"], step["seat"]) or step["handCountBefore"] != {
                s: len(h) for s, h in state.hands.items()}:
            raise ValueError("Replay position mismatch")
        actual = recorded_action(step)
        if seat in game["mySeats"]:
            req = dict(state.request(), game_no=no)
            row = dict(game=no, seq=seq, seat=seat, counts=step["handCountBefore"],
                       phase=experiment.phase(req), finished=state.finished.copy(), owner=state.owner,
                       target=state.target.response() if state.target else None,
                       actual=actual, source=step["source"], platform_ms=step["latencyMs"],
                       archived_mc_timeout=seq in audit["local_timeouts"], focus=(no, seq) in FOCUS)
            # Alternating order reduces systematic first-call effects on budgeted search.
            for arm in ("AB" if len(rows) % 2 == 0 else "BA"):
                a = agents[seat, arm]
                move, info = experiment.decision(a, deepcopy(req), arm == "B", detail=True)
                hist = [(e.seat, signature(e.response), e.finished) for e in a.model.history.events]
                if hist != prefix:
                    raise ValueError(f"Input prefix mismatch at {no}/{seq}/{arm}")
                row[arm] = dict(info, matches=signature(move) == signature(actual))
                a._save(actual)  # condition every future turn on the archived action
            row["changed"] = signature(row["A"]["action"]) != signature(row["B"]["action"])
            rows.append(row)
        state.advance(actual)
        prefix.append((seat, signature(actual), seat in state.finished))
        if step["handCountAfter"] != {s: len(h) for s, h in state.hands.items()}:
            raise ValueError("Remaining hand sizes mismatch")
    ranks = [r["seat"] for r in sorted(game["ranks"], key=lambda r: r["rank"])]
    points = state.score() if game["mySide"] == "SN" else state.score()[::-1]
    if (state.finished != ranks[:len(state.finished)] or ranks != audit["ranks"] or
            points != (game["result"]["myPoints"], game["result"]["opponentPoints"]) or
            len(rows) != audit["matched_actions"]):
        raise ValueError("Score, ranking or decision count mismatch")
    return dict(game=no, side=game["mySide"], recorded_points=points, ranks=ranks,
                head_step=audit["head_step"], summary=summary(rows), rows=rows)


def run():
    frozen = sources()
    reference = json.loads(FROZEN.read_text(encoding="utf8"))["hashes"]
    if any(frozen.get(k) != v for k, v in reference.items() if k.startswith(("models/", "vendor/"))):
        raise ValueError("Expected unchanged DanLM and statistics")
    audit = {g["no"]: g for g in json.loads(AUDIT.read_text(encoding="utf8"))["games"]}
    selected = sorted((g for g in read_export(ARCHIVE) if g["gameNo"] in NUMBERS),
                      key=lambda g: g["gameNo"])
    if tuple(g["gameNo"] for g in selected) != NUMBERS:
        raise ValueError("Missing or duplicate games")
    base = experiment.template()
    games = [replay(g, audit[g["gameNo"]], base) for g in selected]
    rows = [r for g in games for r in g["rows"]]
    if {(r["game"], r["seq"]) for r in rows if r["focus"]} != FOCUS:
        raise ValueError("Missing focus decisions")
    if sources() != frozen:
        raise RuntimeError("Inputs changed during replay")
    return dict(hashes=frozen, budget=experiment.BUDGET, summary=summary(rows),
                by_phase={key: summary([r for r in rows if r["phase"] == key]) for key in experiment.PHASES},
                changed=[[r["game"], r["seq"]] for r in rows if r["changed"]],
                focus=sorted(FOCUS), games=games,
                definitions=[
                    "A = phase2 disabled, B = phase2 enabled. Tail and other strategy defaults are on in both.",
                    "Each game, seat and arm has isolated state. Only the checkpoint is shared. No cross-game DEBUG carry.",
                    "Archived scores are reconstruction checks only. Every action is conditioned on the actual prior moves.",
                    "Card order ignored, wildcard declaration retained. Phase is measured before the current move.",
                    "Archived MC limits come from the existing offline audit. Current timing is local Agent.act without HTTP."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SCRIPT.with_suffix(".json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Specify a new output path")
    result = run()
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["summary"])
    for game in result["games"]:
        for r in game["rows"]:
            if r["focus"] or r["changed"] or r["archived_mc_timeout"]:
                print(r["game"], r["seq"], r["phase"], r["actual"],
                      [(r[k]["action"], r[k]["reason"], r[k]["mc_status"]) for k in "AB"])
