"""Estimate the fixed DEBUG opponent's decision to counter given a legal counter."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from opponent_model import observe_key
from review.build_opponents import collect, sample, save_profile
from review.debug1_branches import ReplayState
from review.replay_export import recorded_action
from rules import beats, classify, generate


OUTPUT = ROOT / "models" / "counter_choices.json"


def can_counter(hand, target):
    """Post-game only. Include wildcard, straight flush and four-joker counters."""
    return any(beats(reply, target) for reply in generate(hand, variants=None))


def choice_sample(game):
    """Require the entire validated replay, including the eventual final score."""
    verified = sample(game)
    if verified is None:
        return None
    rows = Counter()
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    for step in game["steps"]:
        action = recorded_action(step)
        seat, owner, target = state.seat, state.owner, state.target
        if (seat in game["opponentSeats"] and owner in game["mySeats"]
                and target is not None and target.tier > 1):
            # A validated play already proves eligibility. For a pass, test the
            # hidden hand immediately before this seat acts. Never export it.
            move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
            if move is not None or can_counter(state.hands[seat], target):
                rows[observe_key(seat, step["handCountBefore"], owner, target, move)] += 1
        state.advance(action)
    return dict(id=verified["id"], no=verified["no"],
                rows=[[*key, count] for key, count in sorted(rows.items())])


def build_choices(directory=ROOT / "export", output=OUTPUT):
    """Rebuild from verified, deduplicated snapshots. Keep empty games for coverage."""
    return save_profile(collect(directory, extract=choice_sample), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=ROOT / "export")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    games = build_choices(args.exports, args.output)
    results = Counter()
    for game in games:
        for row in game["rows"]:
            results[row[-2]] += row[-1]
    print(f"Saved {len(games)} DEBUG games, {sum(results.values())} eligible responses "
          f"({results['PASS']} passes) to {args.output}")
