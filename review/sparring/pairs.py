"""Report verified DEBUG pairs from one local arena export.

Run python review/sparring/pairs.py export/<directory> to compare both sides.
Older single games remain available for individual replay.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import sqrt
from pathlib import Path
from statistics import stdev
import sys


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rules import DECK, SEATS


def session_games(matches):
    """Preserve match-level IDs when the platform omits them on a game."""
    for match in matches:
        parent = match.get("debugId")
        for game in match["games"]:
            child = game.get("debugId")
            if parent and child and parent != child:
                raise ValueError("Conflicting match and game debugId")
            if parent or child:
                if match.get("kind", "DEBUG") != "DEBUG":
                    raise ValueError("Unexpected debugId on a non-DEBUG match")
                yield dict(game, debugId=parent or child)
            else:
                yield game


def deal_key(game):
    """Compare each seat's physical cards including the second copy of a card."""
    hands = game["initialHands"]
    if (set(hands) != set(SEATS) or any(len(h) != 27 for h in hands.values())
            or Counter(c for hand in hands.values() for c in hand) != Counter(DECK)):
        raise ValueError("Invalid initial deck")
    return tuple(tuple(sorted(hands[s])) for s in SEATS)


def points(game):
    result = game.get("result") or {}
    return result.get("myPoints"), result.get("opponentPoints")


def clean_step(step):
    return step["source"] == "AGENT" and not step["violation"] and not step.get("violationReason")


def excluded_sessions(pairs):
    """A downgrade in either game excludes both halves from learning."""
    return {pair[0]["debugId"] for pair in pairs
            if any(not clean_step(s) for game in pair for s in game["steps"])}


def _side(game):
    a, b = points(game)
    if (game.get("kind") != "DEBUG" or game.get("stage", "DEBUG") != "DEBUG"
            or game.get("round", 0) != 0 or game.get("status") != "FINISHED"
            or not isinstance(game.get("gameId"), str) or not game["gameId"].strip()
            or type(a) is not int or type(b) is not int or a * b or a + b not in (1, 2, 3)):
        raise ValueError("Expected a finished DEBUG game with a valid score")
    for side, other in (("SN", "WE"), ("WE", "SN")):
        if (sorted(game["mySeats"]) == sorted(side) and game.get("mySide", side) == side
                and sorted(game.get("opponentSeats", other)) == sorted(other)):
            return side
    raise ValueError("Invalid team seats")


def pair_up(games):
    """Group by debugId only. Never pick two games from an ambiguous group."""
    groups = defaultdict(list)
    ids = Counter()
    for game in games:
        groups[game.get("debugId")].append(game)
        ids[game.get("gameId")] += 1
    pairs, leftovers = [], []
    for key, group in groups.items():
        if isinstance(key, str) and key.strip() and len(group) == 2:
            try:
                by_side = {_side(g): g for g in group}
                if (len(by_side) == 2 and all(ids[g["gameId"]] == 1 for g in group)
                        and deal_key(group[0]) == deal_key(group[1])):
                    pairs.append((by_side["SN"], by_side["WE"]))
                    continue
            except (ValueError, KeyError, TypeError):
                pass
        leftovers.extend(group)
    return pairs, leftovers


def verify_sessions(matches, expected=None):
    """Require both replays for a new session. Keep historical singles readable."""
    required = {expected} if expected is not None else set()
    for match in matches:
        declared_pair = match.get("seriesGames") == 2 and match.get("kind", "DEBUG") == "DEBUG"
        if declared_pair or (match.get("kind") == "DEBUG" and len(match["games"]) == 2):
            required.add(match.get("debugId") or next(
                (g.get("debugId") for g in match["games"] if g.get("debugId")), None))
            if match.get("gamesFinished", 2) != 2 or match.get("status", "FINISHED") != "FINISHED":
                raise ValueError("DEBUG series has not finished")
    games = list(session_games(matches))
    counts = Counter(g.get("debugId") for g in games if g.get("debugId"))
    required.update(key for key, count in counts.items() if count > 1)
    pairs, _ = pair_up(games)
    missing = required - {south["debugId"] for south, _ in pairs}
    if missing:
        raise ValueError(f"Missing or invalid DEBUG pair for {missing}")
    if pairs:
        from review.build_opponents import sample
        for pair in pairs:
            for game in pair:
                if not sample(game, verify_only=True):
                    raise ValueError(f"Unusable DEBUG replay for {game['gameId']}")
    return pairs


def summary(pairs):
    margins, team, baseline = [], 0, 0
    wins = Counter()
    for south, west in pairs:
        (a, b), (c, d) = points(south), points(west)
        team += a + c
        baseline += b + d
        margins.append(a + c - b - d)
        wins[(a > 0) + (c > 0)] += 1
    n = len(margins)
    return dict(pairs=n, team=team, baseline=baseline, margins=margins,
                excluded_from_training=sorted(excluded_sessions(pairs)),
                mean=sum(margins) / n if n else None, error=stdev(margins) / sqrt(n) if n > 1 else None,
                won_both=wins[2], split=wins[1], lost_both=wins[0])


def main():
    from review.replay_export import read_matches
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    matches = read_matches(args.export)
    pairs = verify_sessions(matches)
    paired = {g["gameId"] for p in pairs for g in p}
    leftovers = [g["gameId"] for g in session_games(matches) if g["kind"] == "DEBUG" and g["gameId"] not in paired]
    print(json.dumps(dict(summary(pairs), unpaired=leftovers,
                          sessions=[dict(debugId=a["debugId"], SN=a["gameId"], WE=b["gameId"])
                                    for a, b in pairs]), indent=2))


if __name__ == "__main__":
    main()
