"""Paired adjacent-seat calibration on DEBUG 1-13 against the archived deployed forecasts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import live_bomb_audit as live
from review import team_hidden as hidden
from review.late_bomb_audit import SAVED, inputs
from support_play import prefer_natural
from rules import beats, classify


OUTPUT = ROOT / "review/support_forecast.json"
ARMS = ("old", "rates_only", "weights_only", "new")


def probabilities(hand, target, left, deployed, wrapper):
    """Evaluate both rate rules on exactly the same simulated hand and rollout menu."""
    menu = hidden._Menu(hand, float("inf"))
    legal = [m for m in menu.moves if beats(m, target)]
    if not legal:
        return ((1., 0., 0.),) * 2
    finish = next((m for m in legal if m.n == len(hand)), None)
    if finish:
        return ((0., 1., 0.) if finish.tier == 1 else (0., 0., 1.),) * 2
    ordinary = [m for m in legal if m.tier == 1]
    bomb = min((m for m in legal if m.tier > 1), default=None,
               key=lambda m: (m.tier, m.n, m.main, m.suit))
    baseline = deployed.rates(len(hand), left, target, bool(ordinary), bomb is not None)
    bomb = prefer_natural(bomb,legal,target,ordinary,menu.hand)
    candidate = wrapper.response_rates(len(hand), left, target, ordinary, bomb, menu.hand)
    for p in (baseline, candidate):
        if (len(p) != 3 or not isclose(sum(p), 1.) or any(not 0 <= v <= 1 for v in p)
                or (not ordinary and p[1] > 1e-12) or (not bomb and p[2] > 1e-12)):
            raise ValueError("Invalid response distribution for legal menu")
    return baseline, candidate


def integrate(base, adjusted, first, score):
    """Keep joint samples paired. Changes in weights and decisions are scored separately."""
    if Counter((a, b) for a, b, _ in base) != Counter((a, b) for a, b, _ in adjusted):
        raise ValueError("Physical allocations changed while reweighting")
    cache = {}
    result = {}
    for batch, arms in ((base, ARMS[:2]), (adjusted, ARMS[2:])):
        total = 0.
        sums = [[0., 0., 0.], [0., 0., 0.]]
        for allocation in batch:
            bits, weight = allocation[first], allocation[2]
            if not isfinite(weight) or weight < 0:
                raise ValueError("Invalid posterior weight")
            if bits not in cache:
                cache[bits] = score(bits)
            total += weight
            for values, rates in zip(sums, cache[bits]):
                for i, p in enumerate(rates):
                    values[i] += weight * p
        if not total > 0:
            raise ValueError("Empty posterior")
        for name, values in zip(arms, sums):
            result[name] = [v / total for v in values]
            if not isclose(sum(result[name]), 1.):
                raise ValueError("Invalid integrated probabilities")
    return result


def forecast(req, events, move, original, deployed, candidate, wrapper_type):
    position = hidden.public_remainder(req, events)
    left = len(req["hand"]) - move.n
    if position is None or req["finished"] or left <= 0:
        raise ValueError("Expected a verified pre-exit public position")
    counts, pool = position
    risk = hidden.make_risk(original.choices, req, counts, pool, events, original.profile)
    risk.scenarios()  # Materialize the original 128 joint draws before either weighting rule.
    if len(risk.allocations) != 128:
        raise ValueError("Incomplete deal sampling")
    base = tuple(hidden.retained_allocations(risk, float("inf")))
    wrapper = wrapper_type(candidate, req, list(events))
    wrapper.prepare("DEBUG", req["game_no"])
    adjusted = tuple(wrapper.reweight(risk, list(base), float("inf")))
    rates = integrate(base, adjusted, risk.first,
                      lambda bits: probabilities(hidden.cards(bits), move, left, deployed, wrapper))
    return dict(game=req["game_no"], step=req["seq"], seat=req["seat"], next_seat=risk.enemies[risk.first],
                left=left, kind=move.kind, bomb=move.tier > 1, allocations=len(base), **rates)


def seat_forecasts(seat, initial, no, steps, enemies, wrapper_type):
    # Separate state for each game, each seat and each response rule, including all caches.
    original, deployed, prior = live._models(no, enemies, True)
    _, candidate, check = live._models(no, enemies, True)
    if prior != check or any(k >= no for history in prior.values() for k in history):
        raise ValueError("Ambiguous or non-causal training profile")
    hand = Counter(initial)
    events, rows, trick = [], [], {}
    passes = 0
    order = hidden.SEATS
    offset = order.index(seat)
    others = order[offset + 1:] + order[:offset]
    for step in steps:
        actor = step["seat"]
        action = hidden.recorded_action(step)
        # No one has gone out. Public turns follow the four active seats in order.
        if actor == seat and action["action"] == "play":
            if Counter(action["cards"]) - hand:
                raise ValueError("Action absent from the actor's hand")
            if len(action["cards"]) == hand.total():
                break
            req = dict(round=0, stage="DEBUG", game_no=no, level="2", seq=step["seq"], seat=seat,
                       hand=list(hand.elements()), finished=[],
                       current_trick=[trick.get(s, dict(seat=s, action="pass", cards=None, card_type=None))
                                      for s in others])
            move = classify(action["cards"], action.get("wildcard"))
            rows.append(forecast(req, events, move, original, deployed, candidate, wrapper_type))
            hand.subtract(action["cards"])
        if step["handCountAfter"][actor] == 0:
            break
        events.append(hidden.Event(actor, action, False))
        if action["action"] == "play":
            passes = 0
            trick[actor] = dict(action, seat=actor, card_type=step["cardType"])
        else:
            passes += 1
            trick.pop(actor, None)
            if passes == 3:
                trick.clear()
                passes = 0
    return rows, prior


def summary(rows):
    result = live.scores(rows)
    for arm in ARMS[1:3]:
        result[arm] = live.scores([dict(r, new=r[arm]) for r in rows])["new"]
    return result


def fingerprints():
    hashes = live.fingerprints()
    for name in ("support_play.py", "mc_team.py", "review/support_forecast.py", "review/pass_ablation.py", "review/late_bomb_audit.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def run():
    from review.pass_ablation import PassAblation as SupportOpponent
    hashes = fingerprints()
    games, saved, digest, _ = inputs()
    records, reports, max_error = [], [], 0.
    for game in games:
        if hidden.sample(game) is None:
            raise ValueError("Expected a complete fixed-baseline DEBUG replay")
        no = game["gameNo"]
        rows = []
        for seat in game["mySeats"]:
            predictions, prior = seat_forecasts(seat, game["initialHands"][seat], no, game["steps"],
                                               game["opponentSeats"], SupportOpponent)
            rows.extend(predictions)
        rows.sort(key=lambda r: r["step"])
        hidden.attach(rows, game["steps"])
        for row in rows:
            row["reply_step"] = row["step"] + 1
            ref = saved.pop((no, row["reply_step"]))
            if any(row[k] != ref[k] for k in ("seat", "next_seat", "kind", "left", "actual", "bomb")):
                raise ValueError(f"Forecast label mismatch at {no}/{row['step']}")
            error = max(abs(a-b) for a, b in zip(row["old"], ref["new"], strict=True))
            if error > 1e-10:
                raise ValueError(f"Deployed forecast drift at {no}/{row['step']}: {error}")
            max_error = max(max_error, error)
        reports.append(dict(game=no, prior_games=prior, **summary(rows)))
        records.extend(rows)
        print("DEBUG", no, len(rows), "positions", flush=True)
    if saved or len(records) != 201:
        raise ValueError("Reference coverage mismatch")
    current = fingerprints()
    if hashes != current:
        raise ValueError(f"Sources changed during replay: {[k for k in hashes if hashes[k] != current.get(k)]}")
    groups = dict(all=records, first_ten=[r for r in records if r["game"] <= 10],
                  later_three=[r for r in records if r["game"] > 10],
                  ordinary=[r for r in records if not r["bomb"]], bombs=[r for r in records if r["bomb"]])
    return dict(matches_sha256=digest, source_sha256=hashes,
                reference_sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in SAVED},
                matched=len(records), max_reference_error=max_error, labels=hidden.CLASSES,
                protocol=[
                    "The old arm reproduces the calibrated new arm in each archived report, checked at "
                    "every step. Both arms start with 128 shared weighted deals and the retained-bomb stratum.",
                    "Rates_only is the local candidate, changing just the response policy. Weights_only changes just allocation weights. "
                    "New combines both. Forced passes and direct exits are unchanged.",
                    "Use each seat's own hand and confirmed public prefix only. All prior games strictly "
                    "precede the current one and are capped at 9 for reserve/counter and 10 for rollout.",
                    "Forecast only the adjacent opponent reply before first place. Lower Brier is better. "
                    "All thirteen games informed development. These are retrospective diagnostics."],
                summary={k:summary(v) for k, v in groups.items()}, games=reports, forecasts=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    report_path = parser.parse_args().output
    report = run()
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for key in ("all", "first_ten", "later_three"):
        print(key, report["summary"][key])
