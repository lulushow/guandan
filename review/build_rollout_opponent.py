"""Build conditional reply and lead counts from verified fixed-baseline DEBUG games."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review.arena import FILES, TEAM
from review.build_opponents import collect, sample, training_games
from review.debug1_branches import ReplayState
from review.replay_export import export_folder, recorded_action
from rollout_opponent import PROFILE, SCHEMA, context, load_profile, size_band
from rules import beats, classify, generate


EXPORT = ROOT / "export" / f"guandan-export-{TEAM}-20261213-101420"


def opportunities(game):
    """Offline labels only. Exclude forced exits, ally replies, forced passes and finished owners."""
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    for step in game["steps"]:
        seat, owner, target = state.seat, state.owner, state.target
        action = recorded_action(step)
        if seat in game["opponentSeats"] and (owner is None or owner in game["mySeats"] and state.hands[owner]):
            hand = state.hands[seat]
            legal = [m for m in generate(hand, variants=None) if beats(m, target)]
            if legal and not any(m.n == len(hand) for m in legal):
                kinds = {m.kind for m in legal}
                if target is None:
                    if len(kinds) > 1:
                        yield "lead", (len(hand), kinds), step["cardType"]
                else:
                    plain = any(m.tier == 1 for m in legal)
                    bomb = any(m.tier > 1 for m in legal)
                    move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
                    label = 0 if not move else 1 if move.tier == 1 else 2
                    if (label == 1 and not plain) or (label == 2 and not bomb):
                        raise ValueError("Recorded reply missing from the legal menu")
                    yield "reply", (len(hand), len(state.hands[owner]), target, plain, bomb), label
        state.advance(action)


def extract(game):
    verified = sample(game)
    if verified is None:
        return None
    replies = defaultdict(lambda: [0, 0, 0])
    leads = defaultdict(lambda: [0, 0])
    for mode, features, label in opportunities(game):
        if mode == "reply":
            replies[context(*features)][label] += 1
        else:
            n, kinds = features
            for kind in kinds:
                item = leads[size_band(n), kind, len(kinds)]
                item[0] += 1
                item[1] += kind == label
    return dict(id=verified["id"], no=verified["no"],
                replies=[[*k, *v] for k, v in sorted(replies.items())],
                leads=[[*k, *v] for k, v in sorted(leads.items())])


def verified_games(directory):
    directory = export_folder(Path(directory))
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["team"]["teamId"] != TEAM or {f["path"] for f in manifest["files"]} != FILES:
        raise ValueError("Wrong team or missing export files")
    return sorted(training_games(directory), key=lambda g: g["gameNo"])


def build(directory=EXPORT, output=PROFILE):
    directory, output = export_folder(Path(directory)), Path(output)
    if (directory / "manifest.json").is_file():
        games = [row for g in verified_games(directory) if (row := extract(g)) is not None]
    else:
        games = collect(directory, extract=extract)
    if not games:
        raise ValueError("No complete baseline games")
    payload = (json.dumps({"schema": SCHEMA, "games": games}, separators=(",", ":")) + "\n").encode()
    if output.is_file() and output.read_bytes() == payload:
        return games
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + "-" + uuid4().hex)
    try:
        stage.write_bytes(payload)
        if len(load_profile(stage)) != len(games):
            raise ValueError("Invalid or duplicate rollout profile")
        stage.replace(output)
    finally:
        stage.unlink(missing_ok=True)
    return games


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=EXPORT)
    parser.add_argument("--output", type=Path, default=PROFILE)
    args = parser.parse_args()
    games = build(args.exports, args.output)
    print(len(games), "games,", sum(sum(row[-3:]) for g in games for row in g["replies"]),
          "replies,", sum(row[-1] for g in games for row in g["leads"]), "leads")
