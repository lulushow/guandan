"""Extract bomb holding and response frequencies from completed DEBUG games."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from counter_model import _COPIES, _strongest
from hand_plan import has_bomb
from reserve_model import PROFILE, SCHEMA, hold_band, load_reserve
from review.arena import FILES, TEAM
from review.build_opponents import collect, sample, training_games
from review.debug1_branches import ReplayState
from review.replay_export import export_folder, recorded_action
from rules import CODES, DECK, beats, classify, generate


def uniform_hold(pool, size, draws=512):
    """Uniform comparison uses the acting player's unseen pool and public size."""
    if size < 4 or not has_bomb(list(pool.elements())):
        return 0.
    stock = [bit for c in CODES for bit in _COPIES[c][:pool[c]]]
    rng = Random(sum(stock) ^ (size << 112))
    return sum(_strongest(sum(rng.sample(stock, size)))[0] > 1 for _ in range(draws)) / draws


def choice(hand, target, left, action):
    """Return one action label per seat decision. Ignore forced passes."""
    if target is None or target.tier != 1:
        return None
    bomb = has_bomb(hand)
    plain = any(m.tier == 1 and beats(m, target) for m in generate(hand, variants=None))
    if not (bomb or plain):
        return None
    passed = action["action"] == "pass"
    used = not passed and classify(action["cards"], action.get("wildcard")).tier > 1
    followed = not passed and not used
    # Following with a single card split from a bomb may destroy the last
    # available bomb. Count that separately from preserving the option.
    kept = bomb and (passed or (followed and has_bomb(
        list((Counter(hand) - Counter(action["cards"])).elements()))))
    return (left <= 12, bomb, plain), (passed, followed, used, kept)


def reserve_sample(game):
    """Use hidden hands only to label a verified, finished historical game."""
    verified = sample(game)
    if verified is None:
        return None
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    stock = Counter(DECK)
    seen = set()
    holding = defaultdict(lambda: [0, 0, 0.])
    choices = defaultdict(lambda: [0, 0, 0, 0])
    for row in game["steps"]:
        if state.finished:
            break
        actor = state.seat
        action = recorded_action(row)
        counts = row["handCountBefore"]
        if actor in game["mySeats"]:
            # One exposure per rival per size bin per deal, even on long
            # pass streaks. No conditioning on a future response or winner.
            pool = stock - Counter(state.hands[actor])
            for rival in game["opponentSeats"]:
                size = counts[rival]
                band = hold_band(size)
                if band is None or (rival, band) in seen:
                    continue
                seen.add((rival, band))
                expected = uniform_hold(pool, size)
                holding[band][0] += 1
                holding[band][1] += has_bomb(state.hands[rival])
                holding[band][2] += expected
        elif state.owner in game["mySeats"]:
            label = choice(state.hands[actor], state.target, counts[state.owner], action)
            if label:
                key, values = label
                for i, v in enumerate(values):
                    choices[key][i] += v
        stock.subtract(action.get("cards", []))
        state.advance(action)
    return dict(id=verified["id"], no=verified["no"],
                hold=[[band, *v] for band, v in sorted(holding.items())],
                choices=[[*key, *v] for key, v in sorted(choices.items())])


def build(directory=ROOT / "export", output=PROFILE):
    """Rebuild from either the export root or a single verified snapshot."""
    directory, output = export_folder(Path(directory)), Path(output)
    if (directory / "manifest.json").is_file():
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if manifest["team"]["teamId"] != TEAM or {f["path"] for f in manifest["files"]} != FILES:
            raise ValueError("Wrong team or missing export files")
        unique = {}
        for game in training_games(directory):
            row = reserve_sample(game)
            if row and unique.setdefault(row["id"], row) != row:
                raise ValueError("Conflicting copies of the same DEBUG game")
        games = sorted(unique.values(), key=lambda g: g["no"])
    else:
        games = collect(directory, extract=reserve_sample)
    if not games:
        raise ValueError("No complete baseline games")
    payload = (json.dumps({"schema": SCHEMA, "games": games}, separators=(",", ":")) + "\n").encode()
    if output.is_file() and output.read_bytes() == payload:
        return games
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + "-" + uuid4().hex)
    try:
        stage.write_bytes(payload)
        if len(load_reserve(stage)) != len(games):
            raise ValueError("Invalid or ambiguously numbered reserve profile")
        stage.replace(output)
    finally:
        stage.unlink(missing_ok=True)
    return games


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=ROOT / "export")
    parser.add_argument("--output", type=Path, default=PROFILE)
    args = parser.parse_args()
    result = build(args.exports, args.output)
    rows = [r for g in result for r in g["choices"] if r[1]]
    print(f"Saved {len(result)} DEBUG games, {sum(sum(r[3:6]) for r in rows)} responses "
          f"with bombs available, {sum(r[6] for r in rows)} passes or ordinary replies "
          f"retaining a bomb to {args.output}")
