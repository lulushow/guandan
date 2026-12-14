"""Retrospective top-1 shape and conditional reply-strength accuracy for the DEBUG rival."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from counter_model import CounterChoices
from head_rollout import _policy
from mc_team import Plan
from reserve_model import ReserveModel
from review.build_opponents import sample
from review.build_rollout_opponent import EXPORT, verified_games
from review.debug1_branches import ReplayState
from review.evaluate_rollout_opponent import previous
from review.replay_export import recorded_action
from rollout_opponent import RolloutOpponent
from rules import beats, classify, generate, mask


def earlier(no, enemies):
    reserve, counters, opponent = ReserveModel(), CounterChoices(), RolloutOpponent()
    for source in (reserve, counters, opponent):
        source.games = tuple((n, profile) for n, profile in source.games if 0 < n < no)
        if sorted(n for n, _ in source.games) != list(range(1, no)):
            raise ValueError(f"Incomplete or duplicate DEBUG profiles before game {no}")
        source.prepare("DEBUG", no)
    return SimpleNamespace(enemies=enemies, profile=reserve, choices=counters), opponent


def prediction_key(mode, move):
    if mode == "lead":
        return move.kind
    if mode == "ordinary":
        return move.main
    return move.tier, move.n, move.main, move.suit


def draw_for(mode, rates):
    # Both policies draw bomb first, then ordinary. Force a class, never the recorded rank.
    _, plain, bomb = rates
    if mode == "ordinary" and plain > 0:
        return bomb + .5 * plain
    if mode == "bomb" and bomb > 0:
        return .5 * bomb
    raise ValueError("No probability assigned to a legal reply class")


def predictions(hand, seat, counts, target, owner, old, new):
    """Score every available class before inspecting the actual action."""
    moves = sorted(generate(hand, variants=None), key=lambda m: m.bits)
    bits = mask(hand)
    legal = [m for m in moves if beats(m, target)]
    if not legal or any(m.bits == bits for m in legal):
        return {}
    plan = Plan(bits, moves)
    if target is None:
        choices = {"lead": legal}
        if len({m.kind for m in legal}) < 2:
            return {}
    else:
        choices = {"ordinary": [m for m in legal if m.tier == 1],
                   "bomb": [m for m in legal if m.tier > 1]}
        args = len(hand), counts[owner], target, bool(choices["ordinary"]), bool(choices["bomb"])
        old_rates = previous(old.profile, old.choices, *args)
        new_rates = new.rates(*args)
    result = {}
    for mode, menu in choices.items():
        if not menu:
            continue
        old_draw = .5 if mode == "lead" else draw_for(mode, old_rates)
        new_draw = .5 if mode == "lead" else draw_for(mode, new_rates)
        baseline = _policy(moves, bits, seat, target, owner, counts, old, old_draw)
        candidate = plan.choose(seat, target, owner, counts, new, new_draw)
        if baseline not in menu or candidate not in menu:
            raise ValueError(f"Prediction outside the legal {mode} menu")
        values = {prediction_key(mode, m) for m in menu}
        result[mode] = (values, prediction_key(mode, baseline), prediction_key(mode, candidate))
    return result


def events(game):
    if sample(game) is None:
        raise ValueError("Expected verified completed DEBUG game")
    no = game["gameNo"]
    old, new = earlier(no, game["opponentSeats"])
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    for step in game["steps"]:
        seat, target, owner = state.seat, state.target, state.owner
        counts = step["handCountBefore"]
        options = {}
        if seat in game["opponentSeats"] and (owner is None or owner in game["mySeats"] and counts[owner]):
            options = predictions(state.hands[seat], seat, counts, target, owner, old, new)
        action = recorded_action(step)
        if options and action["action"] == "play":
            played = classify(action["cards"], action.get("wildcard"))
            mode = "lead" if target is None else "ordinary" if played.tier == 1 else "bomb"
            values, baseline, candidate = options[mode]
            observed = prediction_key(mode, played)
            if observed not in values:
                raise ValueError(f"Unrecognized choice at game {no}, step {state.seq}")
            yield dict(game=no, step=state.seq, seat=seat, mode=mode, kind=played.kind,
                       target=target.kind if target else None, width=len(values),
                       minimum=min(values) if target else None, actual=observed,
                       old=baseline, new=candidate)
        state.advance(action)


def summary(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    def score(hits):
        return dict(hits=hits, rate=round(hits / n, 6))
    result = dict(n=n, disagreements=sum(r["old"] != r["new"] for r in rows))
    for key, other in (("old", "new"), ("new", "old")):
        result[key] = score(sum(r[key] == r["actual"] for r in rows))
        result[key + "_only"] = sum(r[key] == r["actual"] != r[other] for r in rows)
    if rows[0]["mode"] != "lead":
        result["minimum"] = {k: score(sum(r[k] == r["minimum"] for r in rows))
                             for k in ("actual", "old", "new")}
    return result


def audit(directory=EXPORT):
    games = verified_games(directory)
    if [g["gameNo"] for g in games] != list(range(1, len(games) + 1)) or not games:
        raise ValueError("Expected one full chronological DEBUG export")
    rows = [row for g in games for row in events(g)]
    def compare(items):
        return {mode: summary([r for r in items if r["mode"] == mode and r["width"] > 1])
                for mode in ("lead", "ordinary", "bomb")}
    files = ("rules.py", "head_rollout.py", "mc_team.py", "rollout_opponent.py", "counter_model.py",
             "reserve_model.py", "models/counter_choices.json", "models/reserve.json",
             "models/rollout_opponent.json", "review/audit_team_choices.py",
             "review/evaluate_rollout_opponent.py", "review/build_opponents.py",
             "review/debug1_branches.py", "review/replay_export.py", "review/build_rollout_opponent.py")
    return dict(matches_sha256=sha256((directory / "matches.json").read_bytes()).hexdigest(),
                source_sha256={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                protocol=[
                    "Retrospective fixed-baseline decisions only. Each policy sees the simulated actor's "
                    "own real hand, public counts and target, and profiles from strictly earlier games.",
                    "Same full legal candidate menu, sorted by card mask. This isolates the policy rule "
                    "from the runtime's approximate candidate generation and hidden-hand inference.",
                    "Exclude direct exits, ally and finished-owner replies and observed passes. Lead "
                    "accuracy is exact top-1 kind among multiple legal kinds, separate from weight calibration.",
                    "Predict each legal response class before reading the actual action. Given an observed "
                    "ordinary reply, match the main rank only. Ignore suit, kicker and wild realization. "
                    "Bomb strength uses tier, size, main and suit. Minimum is the weakest legal reply in class.",
                    "Primary comparisons require at least two distinct values. Inclusive diagnostics also "
                    "count single-value replies. Repeated turns in these ten games share contexts. "
                    "This audit does not estimate pass or bomb probabilities, game wins or future performance."],
                games=len(games), choices=compare(rows),
                first_five=compare([r for r in rows if r["game"] <= 5]),
                after_five=compare([r for r in rows if r["game"] > 5]),
                inclusive={mode: summary([r for r in rows if r["mode"] == mode])
                           for mode in ("ordinary", "bomb")},
                by_game=[dict(game=g["gameNo"], **compare([r for r in rows if r["game"] == g["gameNo"]]))
                         for g in games],
                disagreements=[r for r in rows if r["old"] != r["new"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--output", type=Path, default=ROOT / "review/team_choices.json")
    args = parser.parse_args()
    result = audit(args.export)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["choices"], result["inclusive"])
