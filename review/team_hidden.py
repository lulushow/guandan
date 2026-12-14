"""Forecast the adjacent enemy's next turn from the acting seat's information only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from bomb_belief import retained_allocations
from chain_risk import make_risk
from danlm_history import Event
from endgame import public_remainder
from head_rollout import cards
from mc_rollout import _Menu
from review.audit_team_choices import earlier
from review.build_opponents import sample
from review.build_rollout_opponent import EXPORT, verified_games
from review.evaluate_rollout_opponent import previous
from review.replay_export import recorded_action
from rules import SEATS, beats, classify


CLASSES = ("pass", "ordinary", "bomb")


def probabilities(hand, target, left, old, new):
    """Shared rollout menu. Only non-forced draws depend on the response model."""
    legal = [m for m in _Menu(hand, float("inf")).moves if beats(m, target)]
    if not legal:
        return ((1., 0., 0.),) * 2
    finish = next((m for m in legal if m.n == len(hand)), None)
    if finish:
        return ((0., 1., 0.) if finish.tier == 1 else (0., 0., 1.),) * 2
    args = len(hand), left, target, any(m.tier == 1 for m in legal), any(m.tier > 1 for m in legal)
    return previous(old.profile, old.choices, *args), new.rates(*args)


def forecast(req, events, move, old, new):
    position = public_remainder(req, events)
    left = len(req["hand"]) - move.n
    if position is None or left <= 0 or req["finished"]:
        raise ValueError("Incomplete prefix or settled head race")
    counts, pool = position
    risk = make_risk(old.choices, req, counts, pool, events, old.profile)
    sums = [[0., 0., 0.], [0., 0., 0.]]
    mass = 0.
    cache = {}
    scenarios = risk.scenarios()
    allocations = (retained_allocations(risk, float("inf")) if new and new.calibrate_bombs
                   else (a for _,a in scenarios))
    for allocation in allocations:
        bits, weight = allocation[risk.first], allocation[2]
        if bits not in cache:
            cache[bits] = probabilities(cards(bits), move, left, old, new)
        mass += weight
        for totals, rates in zip(sums, cache[bits]):
            for i, p in enumerate(rates):
                totals[i] += weight * p
    if not mass > 0 or len(risk.allocations) != 128:
        raise ValueError("Incomplete posterior")
    predictions = [[x / mass for x in totals] for totals in sums]
    if any(not isclose(sum(p), 1.) for p in predictions):
        raise ValueError("Unnormalized forecast")
    return dict(game=req["game_no"], step=req["seq"], seat=req["seat"], kind=move.kind,
                next_seat=risk.enemies[risk.first], bomb=move.tier > 1, left=left,
                old=predictions[0], new=predictions[1])


def forecasts(seat, initial, no, steps, old, new):
    """Never receive any other initial hand. Stop before the first exit."""
    hand = Counter(initial)
    events, rows = [], []
    for step in steps:
        if min(step["handCountAfter"].values()) == 0:
            break
        action = recorded_action(step)
        if step["seat"] == seat and action["action"] == "play":
            if Counter(action["cards"]) - hand:
                raise ValueError("Inconsistent hand")
            req = dict(seat=seat, seq=step["seq"], hand=list(hand.elements()), finished=[],
                       round=0, game_no=no, stage="DEBUG", level="2")
            move = classify(action["cards"], action.get("wildcard"))
            rows.append(forecast(req, events, move, old, new))
            hand.subtract(action["cards"])
        events.append(Event(step["seat"], action, False))
    return rows


def attach(rows, steps):
    """Read the immediately following action only after all forecasts are frozen."""
    for row in rows:
        reply = steps[row["step"]]
        if reply["seat"] != row["next_seat"] or reply["seq"] != row["step"] + 1:
            raise ValueError("Nonadjacent reply")
        action = recorded_action(reply)
        move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
        row["actual"] = "pass" if not move else "ordinary" if move.tier == 1 else "bomb"


def metrics(rows):
    if not rows:
        return dict(n=0)
    data = dict(n=len(rows), observed=dict(Counter(r["actual"] for r in rows)))
    for name in ("old", "new"):
        brier, expected = {}, {}
        for i, label in enumerate(CLASSES):
            brier[label] = sum((r[name][i] - (r["actual"] == label))**2 for r in rows) / len(rows)
            expected[label] = round(sum(r[name][i] for r in rows), 4)
        data[name] = dict(brier=round(sum(brier.values()), 7), expected=expected,
                          by_class={k: round(v, 7) for k, v in brier.items()})
    return data


def evaluate(directory=EXPORT):
    games = verified_games(directory)
    if [g["gameNo"] for g in games] != list(range(1, len(games) + 1)) or not games:
        raise ValueError("Expected one full chronological DEBUG export")
    rows, by_game = [], []
    for game in games:
        if sample(game) is None:
            raise ValueError("Invalid DEBUG replay")
        no = game["gameNo"]
        old, new = earlier(no, game["opponentSeats"])
        # Keep the historical 9.4149 reference reproducible. The paired
        # comparison of the two team policies lives in live_bomb_audit.
        new.calibrate_bombs = False
        batch = []
        for seat in game["mySeats"]:
            batch.extend(forecasts(seat, game["initialHands"][seat], no, game["steps"], old, new))
        attach(batch, game["steps"])
        batch.sort(key=lambda r: r["step"])
        rows.extend(batch)
        by_game.append(dict(game=no, **metrics(batch)))
        print("DEBUG", no, len(batch), flush=True)
    files = ("rules.py", "bomb_belief.py", "chain_risk.py", "counter_model.py", "hold_belief.py", "endgame.py",
             "reserve_model.py", "rollout_opponent.py", "head_rollout.py", "mc_rollout.py",
             "review/team_hidden.py", "review/audit_team_choices.py", "review/evaluate_rollout_opponent.py",
             "models/counter_choices.json", "models/rollout_opponent.json", "models/reserve.json")
    return dict(matches_sha256=sha256((directory / "matches.json").read_bytes()).hexdigest(),
                source_sha256={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                protocol=[
                    "Each non-finishing play by either team member before first place forecasts only the "
                    "adjacent enemy turn, including passes. No later reply belongs to that trial.",
                    "Both models use strictly earlier DEBUG profiles and the same 128 weighted allocations "
                    "from the acting seat's own remaining cards and confirmed public prefix. Real hidden "
                    "hands are used by the offline export validator only.",
                    "Use the rollout menu with its long-hand approximation. Forced passes and legal finishes "
                    "override learned choices. Brier is the mean sum of squared errors across classes.",
                    "Retrospective calibration on shared games. Neither an independent holdout nor win rate."],
                labels=CLASSES, draws_per_forecast=128, all=metrics(rows),
                first_five=metrics([r for r in rows if r["game"] <= 5]),
                after_five=metrics([r for r in rows if r["game"] > 5]),
                ordinary=metrics([r for r in rows if not r["bomb"]]),
                bombs=metrics([r for r in rows if r["bomb"]]), games=by_game, forecasts=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--output", type=Path, default=ROOT / "review/team_hidden.json")
    args = parser.parse_args()
    result = evaluate(args.export)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["all"])
