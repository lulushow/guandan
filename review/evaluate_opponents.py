"""Walk forward through a DEBUG export. Learn only after scoring an entire game."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from bomb_timing import _counter_risk
from headrace import _threats
from opponent_model import Frequencies, observe_key
from review.arena import TEAM
from review.build_opponents import sample
from review.debug1_branches import ReplayState
from review.replay_export import read_export, recorded_action
from rules import DECK, PARTNER, beats, classify, generate


LABELS = ("pass", "ordinary", "bomb")


def probabilities(prediction):
    values = prediction.passed, prediction.ordinary, prediction.bomb
    if min(values) < 0 or not isclose(sum(values), 1.0):
        raise ValueError("Invalid opponent probabilities")
    return values


def frequencies(counts, mode):
    """Simple comparison using only lead/ally/rival and one vote per action."""
    weights = [counts[label] + 1 for label in LABELS]
    if mode == "lead":
        weights[0] = 0
    return tuple(w / sum(weights) for w in weights)


def metrics(rows):
    if not rows:
        return {"n": 0}
    outcomes = Counter()
    multiclass, bomb = Counter(), Counter()
    for row in rows:
        actual = row["actual"]
        outcomes[actual] += 1
        for model, probs in row["predictions"].items():
            multiclass[model] += sum((p - (actual == c)) ** 2 for p, c in zip(probs, LABELS))
            bomb[model] += (probs[2] - (actual == "bomb")) ** 2

    def mean(scores):
        return {name: round(total / len(rows), 6) for name, total in scores.items()}

    return dict(n=len(rows), observed=dict(outcomes), brier=mean(multiclass), bomb_brier=mean(bomb))


def breakdown(rows):
    rival = [r for r in rows if r["mode"] == "rival"]
    race = [r for r in rival if r["race"]]
    return dict(all_actions=metrics(rows), leads=metrics([r for r in rows if r["mode"] == "lead"]),
                responding_to_partner=metrics([r for r in rows if r["mode"] == "ally"]),
                responding_to_us=metrics(rival), responding_to_us_before_first=metrics(race),
                responding_to_our_bombs_before_first=metrics([r for r in race if r["vs_bomb"]]))


def available(state):
    """Post-match audit only. The hidden hand never enters a prediction or update."""
    hand = state.hands[state.seat]
    options = [m for m in generate(hand, variants=None) if beats(m, state.target)]
    category = ("none" if not options else "ordinary_available" if any(m.tier == 1 for m in options)
                else "bomb_only")
    return category, any(m.n == len(hand) for m in options)


def counter_predictions(state, unplayed, counts, move, trained, cold):
    """Use the acting seat's public card pool for the two-opponent risk proxy."""
    seat = state.seat
    unseen = unplayed.copy()
    unseen.subtract(state.hands[seat])
    opponents = [s for s in counts if s not in (seat, PARTNER[seat])]
    threats = _threats(unseen, max(counts[s] for s in opponents))
    risks = {}
    for name, frequencies_ in (("model", trained), ("cold", cold)):
        risk, _ = _counter_risk(SimpleNamespace(stats=frequencies_), seat, counts, move, threats)
        if not -1e-9 <= risk <= 1 + 1e-9:
            raise ValueError("Invalid counter risk")
        risks[name] = round(risk, 9)
    return risks


def evaluate(directory):
    games = sorted(read_export(directory), key=lambda g: g["gameNo"])
    trained, cold, history = Frequencies(), Frequencies(), defaultdict(Counter)
    rows, by_game, bombs = [], [], []
    finish, responses, shapes = Counter(), defaultdict(Counter), defaultdict(Counter)
    seen = set()
    for game in games:
        verified = sample(game)
        if verified is None or game["gameId"] in seen:
            continue
        if by_game and game["gameNo"] <= by_game[-1]["number"]:
            raise ValueError("Ambiguous DEBUG game order")
        seen.add(game["gameId"])
        state = ReplayState(game["initialHands"])
        state.seat = game["firstSeat"]
        unplayed = Counter(DECK)
        pending, current = [], []
        active_bomb = None
        for step in game["steps"]:
            seat, owner, target = state.seat, state.owner, state.target
            counts = {s: len(hand) for s, hand in state.hands.items()}
            opponent = seat in game["opponentSeats"]
            if opponent:
                public = seat, counts, owner, target
                prior = probabilities(trained.predict(*public))
                empty = probabilities(cold.predict(*public))
            action = recorded_action(step)
            move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
            if opponent:
                key = observe_key(*public, move)
                mode = key[0]
                actual = "pass" if not move else "bomb" if move.tier > 1 else "ordinary"
                current.append(dict(mode=mode, race=not state.finished, actual=actual,
                                    vs_bomb=bool(target and target.tier > 1),
                                    predictions=dict(model=prior, cold=empty, by_role=frequencies(history[mode], mode))))
                pending.append(key)
                category, can_finish = available(state)
                if can_finish:
                    finish["possible"] += 1
                    finish["taken"] += int(bool(move and move.n == counts[seat]))
                if not state.finished and owner in game["mySeats"]:
                    responses[category][actual] += 1
                    if category == "bomb_only":
                        responses["bomb_only_owner_" + bucket(counts[owner])][actual] += 1
                    elif category == "ordinary_available":
                        shapes[target.kind][actual] += 1
                    if active_bomb is not None:
                        active_bomb["counter_possible"] |= category == "bomb_only"
                        active_bomb["counter_played"] |= actual == "bomb"
            if move:
                active_bomb = None
                if not opponent and not state.finished and move.tier > 1 and move.n < counts[seat]:
                    active_bomb = dict(game=game["gameNo"], step=state.seq, left=counts[seat] - move.n,
                                       risks=counter_predictions(state, unplayed, counts, move, trained, cold),
                                       counter_possible=False, counter_played=False)
                    bombs.append(active_bomb)
                unplayed.subtract(move.cards)
            state.advance(action)
            if not state.target:
                active_bomb = None

        if Counter(pending) != Counter({tuple(r[:-1]): r[-1] for r in verified["rows"]}):
            raise ValueError("Prediction sample differs from the deployment profile")
        by_game.append(dict(number=game["gameNo"], id=game["gameId"], previous_actions=len(rows),
                            steps=len(game["steps"]), **metrics(current)))
        rows.extend(current)
        for key, row in zip(pending, current):
            trained.add(key)
            history[row["mode"]][row["actual"]] += 1
    if not by_game:
        raise ValueError("No eligible DEBUG games in export")
    first_four = sum(game["n"] for game in by_game[:4])
    later_games = {game["number"] for game in by_game[4:]}
    return dict(
        export=directory.name, matches_sha256=sha256((directory / "matches.json").read_bytes()).hexdigest(),
        model_sha256=sha256((ROOT / "opponent_model.py").read_bytes()).hexdigest(),
        bomb_timing_sha256=sha256((ROOT / "bomb_timing.py").read_bytes()).hexdigest(),
        protocol="Before game k, fit on games 1 through k-1. No updates within game k. Include forced passes.",
        comparisons="cold = empty Frequencies. by_role = Laplace frequencies by lead, ally or rival.",
        scoring="Mean sum of squared probability errors for pass, ordinary and bomb. Bomb-only Brier is binary.",
        games=by_game, all_games=breakdown(rows), after_four_games=breakdown(rows[first_four:]),
        offline_audit=dict(
            note="Revealed hands label legal replies only. Score one counter per non-finishing own bomb "
                 "using the actor's public history and own hand, with the same prior-game split.",
            opponent_can_finish=finish, responses_to_us_before_first=responses,
            ordinary_available_by_target_before_first=shapes,
            own_bombs_before_first={name: counter_rates(group) for name, group in (
                ("all", bombs), ("1-12", [b for b in bombs if 1 <= b["left"] <= 12]),
                ("13+", [b for b in bombs if b["left"] >= 13]),
                ("after_four_games", [b for b in bombs if b["game"] in later_games]))},
            own_bomb_events=bombs))


def bucket(n):
    return "13+" if n >= 13 else "1-12"


def counter_rates(bombs):
    if not bombs:
        return {"n": 0}
    scores = {model: round(sum((b["risks"][model] - b["counter_played"]) ** 2 for b in bombs) / len(bombs), 6)
              for model in ("model", "cold")}
    return dict(n=len(bombs), counter_possible=sum(b["counter_possible"] for b in bombs),
                counter_played=sum(b["counter_played"] for b in bombs), counter_brier=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, nargs="?", help="Defaults to the latest local export")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("opponent_metrics.json"))
    args = parser.parse_args()
    directory = args.export or max((ROOT / "export").glob(f"guandan-export-{TEAM}-*"), default=None)
    if not directory:
        parser.error("No export found")
    report = evaluate(directory)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("All games:", report["all_games"]["all_actions"])
    print("After four games:", report["after_four_games"]["all_actions"])
