"""Replay recorded turns, force one alternative, and compare subsequent team scores."""
import argparse
from contextlib import ExitStack, contextmanager
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from debug1_branches import ROOT, rollout
import danlm_policy
from rules import table_target


BRANCHES = {
    3: ["H6 S6 D7 H7 C8 H8", "", "H4 H5 H6 H7 H8"],
    7: ["C2 C3 D4 H5 D6", "C3", "C9 D9 H9 S9", "CA SA"],
    11: ["D10 CJ HQ CK SA", "", "C9 D9 H9 S9"],
    15: ["D4 H4", "S5 S5", "SJ", "CA", "C9 D9 H9 S9"],
    17: ["", "C7 C7 D7 S7", "CQ DQ DQ SQ"],
    19: ["", "C9 D9 H9 S9"],
    25: ["C7 C7 D7 S7", "", "CQ DQ DQ SQ"],
    29: ["HA S2 H3 S4 C5", "C9 H9", "H10", "CQ DQ DQ SQ"],
    31: ["", "C9 D9 H9 S9"],
    33: ["", "CQ DQ DQ SQ"],
    35: ["S5 S5", "", "C9 D9 H9 S9"],
    39: ["", "C9 D9 H9 S9"],
    41: ["", "CQ DQ DQ SQ"],
    43: ["SJ", "HK", "CA", "", "C9 D9 H9 S9"],
    45: ["CA", "RJ", "CQ DQ DQ SQ", ""],
    49: ["CQ DQ DQ SQ", ""],
    59: ["", "C9 D9 H9 S9", "C9 D9 H9"],
    61: ["H10", "RJ"],
    63: ["CA", "HK", "C9 D9 H9 S9", ""],
    69: ["", "C9 D9 H9 S9"],
}


def fixture_from_export(path):
    games = (g for match in json.loads(path.read_text(encoding="utf-8-sig"))["matches"]
             for g in match["games"])
    game, = [g for g in games if g["gameNo"] == 3 and g["kind"] == "DEBUG"]
    assert game["firstSeat"] == "S" and set(game["mySeats"]) == {"S", "N"}
    actions = []
    for row in game["steps"]:
        if row["action"] == "pass":
            actions.append(None)
        else:
            move, _ = table_target([row])
            action = move.response()
            action.pop("action")
            actions.append(action)
    return game, {"initial_hands": game["initialHands"], "actions": actions}


@contextmanager
def original_continuation():
    """Reproduce the policy before the first-place and two-player changes."""
    with ExitStack() as stack:
        for name in ("proven_endgame_play", "next_opponent", "proven_first_play"):
            if hasattr(danlm_policy, name):
                stack.enter_context(patch.object(danlm_policy, name, return_value=None))
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    game, fixture = fixture_from_export(args.matches)
    policy = sha256((ROOT / "danlm_policy.py").read_bytes()).hexdigest()
    results = []
    # Freeze the continuation used to judge each branch even after the new
    # endgame policy is installed. Only its first forced move should differ.
    with original_continuation():
        for seq, choices in BRANCHES.items():
            for choice in choices:
                for opponent in ("danlm", "balanced", "greedy"):
                    entry = rollout(fixture, seq, choice, "danlm", opponent)
                    results.append(entry)
                    print(seq, choice or "pass", opponent, entry["score_SN_EW"], flush=True)
    if args.output:
        report = {"game_id": game["gameId"], "policy_sha256": policy,
                  "proven_endgame_play_enabled": False, "optimize_head": False,
                  "design": "Recorded deal and public prefix, one forced action, then independent "
                            "S/N DanLM versus the listed E/W strategy. Scores are in S/N, E/W order.",
                  "results": results}
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
