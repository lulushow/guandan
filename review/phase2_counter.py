"""Compare the game-18 alternatives offline, plus the conditional next counter."""
import argparse
import json
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
if not __package__:
    sys.path.insert(0, str(SCRIPT.parents[1]))

from review.debug17_18_replay import before, replies
from review.debug19_20_branches import EXPORT, PROFILES, ReplayState, branches, observed_action
from review.phase2_compare import sources, template
from review.replay_export import read_export, recorded_action


def run():
    base = template()
    for name in PROFILES:
        profile = getattr(base.model, name)
        profile.games = tuple((n, data) for n, data in profile.games if n < 18)
    game, = [g for g in read_export(EXPORT) if g["gameNo"] == 18]
    state, _, actual = before(game, 38)
    flush, = [m for m in replies(state.hands["E"], state.target) if m.kind == "STRAIGHT_FLUSH"]
    prefix = [(step["seat"], recorded_action(step)) for step in game["steps"][:37]]
    roots = [actual, {"action": "pass"}, flush.response()]
    runs = branches(base, 18, game["initialHands"], game["mySeats"], prefix, roots)
    # Separate diagnostic: keep the public prefix through 37, pass to South,
    # then let South freely lead the five threes played at 41.
    state = ReplayState(game["initialHands"])
    actor = template()
    for step in game["steps"][:41]:
        action = {"action": "pass"} if state.seq in (38, 39, 40) else recorded_action(step)
        if state.seat == "E":
            observed_action(dict(state.request(), game_no=18), actor, action)
        state.advance(action)
    trace = {}
    selected = actor.act(dict(state.request(), game_no=18), trace)
    if (not actor.model.history.complete or state.seat != "E" or selected != roots[2]
            or not trace.get("last_bomb") or trace.get("fallback_reason")):
        raise ValueError("Missing legal counter to the final bomb")
    return dict(roots=roots, results=runs, conditional_response=selected, risk=trace["last_bomb"],
                hashes=sources(SCRIPT, SCRIPT.with_name("debug19_20_branches.py"),
                               SCRIPT.with_name("debug17_18_replay.py"), EXPORT / "matches.json"),
                note="One deal, three proxy policies, forced East action at 38. Stop at first place. "
                     "Not independent matches. Conditional response assumes South's particular lead.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SCRIPT.with_suffix(".json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Supply a new output path")
    result = run()
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["conditional_response"], result["risk"])
    for row in result["results"]:
        print(row["profile"], row["root"], row["first"], row["limits"])
