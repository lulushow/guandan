"""Rebuild the fixed DEBUG baseline's public action counts from verified exports."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from opponent_model import PROFILE, load_profile, observe_key
from review.arena import FILES, TEAM
from review.debug1_branches import ReplayState
from review.replay_export import export_folder, read_matches, recorded_action
from review.sparring.pairs import clean_step, excluded_sessions, session_games, verify_sessions
from rules import DECK, SEATS, classify


def sample(game, *, verify_only=False):
    """Validate the applied moves, including official fallbacks in replay-only mode."""
    if (game["kind"] != "DEBUG" or game["stage"] != "DEBUG" or game["round"] != 0
            or game["status"] != "FINISHED" or str(game["level"]) != "2"
            or game["endReason"] not in ("ONE_TEAM_FINISHED", "ALL_BUT_ONE_FINISHED")):
        return None
    side = game["mySide"]
    other = "WE" if side == "SN" else "SN"
    ours, theirs = game["teams"][side], game["teams"][other]
    # Platform exports can contain team IDs or the corresponding team objects.
    if isinstance(ours, dict):
        ours = ours["teamId"]
    if isinstance(theirs, dict):
        theirs = theirs["teamId"]
    if (side not in ("SN", "WE") or sorted(game["mySeats"]) != sorted(side)
            or sorted(game["opponentSeats"]) != sorted(other) or ours != TEAM or theirs is not None
            or type(game["gameNo"]) is not int or game["gameNo"] < 1
            or not isinstance(game["gameId"], str) or not game["gameId"]):
        return None
    hands = game["initialHands"]
    if (set(hands) != set(SEATS) or any(len(h) != 27 for h in hands.values())
            or Counter(c for h in hands.values() for c in h) != Counter(DECK)):
        raise ValueError("Bad initial deck")
    state = ReplayState(hands)
    state.seat = game["firstSeat"]
    rows = Counter()
    for step in game["steps"]:
        if not verify_only and not clean_step(step):
            return None
        if step["source"] not in ("AGENT", "FALLBACK", "SYSTEM_MIN_CARD"):
            raise ValueError("Unexpected step source")
        counts = {s: len(h) for s, h in state.hands.items()}
        if (state.over or (step["seq"], step["seat"]) != (state.seq, state.seat)
                or step["handCountBefore"] != counts):
            raise ValueError("Invalid action sequence")
        action = recorded_action(step)
        if not verify_only and state.seat in other:
            # Private cards validate the replay but never enter the feature key.
            move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
            rows[observe_key(state.seat, counts, state.owner, state.target, move)] += 1
        state.advance(action)
        if step["handCountAfter"] != {s: len(h) for s, h in state.hands.items()}:
            raise ValueError("Invalid remaining cards")
    ranks = sorted(game["ranks"], key=lambda row: row["rank"])
    if (not state.over or [r["rank"] for r in ranks] != [1, 2, 3, 4]
            or {r["seat"] for r in ranks} != set(SEATS)
            or [r["seat"] for r in ranks[:len(state.finished)]] != state.finished):
        raise ValueError("Invalid final ranks")
    points = state.score()
    if side == "WE":
        points = points[::-1]
    if points != (game["result"]["myPoints"], game["result"]["opponentPoints"]):
        raise ValueError("Invalid final score")
    if verify_only:
        return True
    return {"id": game["gameId"], "no": game["gameNo"],
            "rows": [[*key, count] for key, count in sorted(rows.items())]}


def training_games(path):
    """Skip both games of a compromised pair even if only one has a fallback."""
    matches = read_matches(path)
    excluded = excluded_sessions(verify_sessions(matches))
    for game in session_games(matches):
        if game.get("debugId") not in excluded:
            yield game


def collect(directory, extract=sample):
    unique = {}
    verified = set()
    for path in sorted(directory.glob(f"guandan-export-{TEAM}-*")):
        if not path.is_dir():
            continue
        path = export_folder(path)
        manifest = json.loads((path / "manifest.json").read_bytes())
        if manifest["team"]["teamId"] != TEAM or {f["path"] for f in manifest["files"]} != FILES:
            raise ValueError(f"Wrong team or missing files in {path.name}")
        for game in training_games(path):
            try:
                # Each daily full export repeats earlier games. Replay identical
                # records once, but still check any changed copy for conflicts.
                signature = sha256(json.dumps(game, sort_keys=True).encode()).digest()
                if signature in verified:
                    continue
                row = extract(game)
            except (KeyError, ValueError, TypeError, IndexError) as error:
                print(f"Skipping invalid replay in {path.name}: {error}", file=sys.stderr)
                continue
            if row is None:
                continue
            if unique.setdefault(row["id"], row) != row:
                raise ValueError("Conflicting copies of the same DEBUG game")
            verified.add(signature)
    return sorted(unique.values(), key=lambda row: (row["no"], row["id"]))


def build_profile(directory=ROOT / "export", output=PROFILE):
    return save_profile(collect(directory), output)


def save_profile(games, output):
    """Use a same-directory temporary file. Never replace a profile with an empty one."""
    if not games:
        raise ValueError("No complete baseline games")
    payload = (json.dumps({"schema": 1, "games": games}, separators=(",", ":")) + "\n").encode()
    if output.is_file() and output.read_bytes() == payload:
        return games
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + "-" + uuid4().hex)
    try:
        stage.write_bytes(payload)
        if len(load_profile(stage)) != len(games):
            raise ValueError("Invalid opponent profile")
        stage.replace(output)
    finally:
        stage.unlink(missing_ok=True)
    return games


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=ROOT / "export")
    parser.add_argument("--output", type=Path, default=PROFILE)
    args = parser.parse_args()
    games = build_profile(args.exports, args.output)
    print(f"Saved {len(games)} DEBUG games, {sum(r[-1] for g in games for r in g['rows'])} "
          f"opponent decisions to {args.output}")
