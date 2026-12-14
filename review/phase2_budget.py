"""Replay the six archived local MC cutoffs with an artificial rollout cost.

This is a deadline exercise, not an estimate of production latency. Each
primary set of rollouts would take at least 270 ms if evaluated in full.
Both arms pay the same floor per candidate and deal at a given position.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

SCRIPT = Path(__file__).resolve()
if not __package__:
    sys.path.insert(0, str(SCRIPT.parents[1]))

import mc_rollout
from review import phase2_replay as replay


def run():
    audit = json.loads(replay.AUDIT.read_text(encoding="utf8"))["games"]
    focus = {(g["no"], seq) for g in audit for seq in g["local_timeouts"]}
    original = mc_rollout._play
    decide = replay.experiment.decision
    rows = []

    def slow_decision(agent, req, enabled, **kwargs):
        key = req["game_no"], req["seq"]
        if key not in focus:
            return decide(agent, req, enabled, **kwargs)
        floor = None

        def simulate(*args, **opts):
            nonlocal floor
            if floor is None:
                floor = .270 / (len(args[2]) * args[4])

            def slower(*p, **kw):
                start = perf_counter()
                result = original(*p, **kw)
                delay = floor - (perf_counter() - start)
                if delay > 0:
                    sleep(delay)
                return result
            with patch.object(mc_rollout, "_play", slower):
                return mc_rollout.simulate(*args, **opts)

        with patch("mc_search.simulate", simulate):
            move, info = decide(agent, req, enabled, **kwargs)
        if not floor or info["truncated"] or info["fallback"] or info["ms"] >= 2000:
            raise RuntimeError(f"Invalid pressure test at {key}")
        if info["mc_status"] != "complete" and (info["mc_applied"] or info["mc_samples"]):
            raise RuntimeError("Used partial simulation")
        rows.append(dict(game=key[0], seq=key[1], phase2=enabled, floor_ms=round(floor*1000, 3),
                         elapsed_ms=info["mc"]["elapsed_ms"], request_ms=info["ms"],
                         status=info["mc_status"], samples=info["mc_samples"],
                         requested=info["requested"], adaptive=info["adaptive_details"],
                         applied=info["mc_applied"]))
        return move, info

    with patch.object(replay.experiment, "decision", slow_decision):
        report = replay.run()
    if len(rows) != 2 * len(focus):
        raise RuntimeError("Missing target decision")
    return dict(note=__doc__, rows=rows, hashes=report["hashes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SCRIPT.with_suffix(".json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Supply a new output path")
    result = run()
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for row in result["rows"]:
        print(row)
