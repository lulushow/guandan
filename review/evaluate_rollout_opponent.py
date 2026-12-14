"""Score the same legal opponent decisions with earlier games only, in chronological order."""
import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from counter_model import CounterChoices
from reserve_model import ReserveModel
from review.build_counter_choices import choice_sample
from review.build_reserve import reserve_sample
from review.build_rollout_opponent import EXPORT, extract, opportunities, verified_games
from rollout_opponent import RolloutOpponent, context


def previous(reserve, counters, remaining, owner_left, target, has_plain, has_bomb):
    """Original head_rollout._policy draw thresholds after direct exits and ally passes."""
    bomb = 0.
    if has_bomb:
        bomb = (counters.willingness(owner_left)[0] if target.tier > 1
                else reserve.willingness(owner_left, has_plain)[0])
    plain = (1. - bomb) * reserve.plain_rate(owner_left, has_bomb)[0] if has_plain else 0.
    return 1. - bomb - plain, plain, bomb


def loss(rows, key):
    n = len(rows)
    if not n:
        return None
    brier = log_loss = 0.
    for row in rows:
        prediction = row[key]
        label = row["label"]
        brier += sum((p - int(i == label)) ** 2 for i, p in enumerate(prediction))
        log_loss -= log(prediction[label])
    return dict(brier=round(brier / n, 7), log_loss=round(log_loss / n, 7))


def metrics(rows):
    if not rows:
        return dict(n=0)
    result = dict(n=len(rows))
    for key in ("old", "prior", "unblended", "learned"):
        result[key] = loss(rows, key)
    for i, label in enumerate(("pass", "plain", "bomb")):
        result[label] = dict(observed=sum(r["label"] == i for r in rows),
                             old_expected=round(sum(r["old"][i] for r in rows), 3),
                             unblended_expected=round(sum(r["unblended"][i] for r in rows), 3),
                             expected=round(sum(r["learned"][i] for r in rows), 3))
    return result


def evaluate(directory=EXPORT):
    reserve, counters = ReserveModel(), CounterChoices()
    # This historical comparison isolates the original legal-menu blend.
    # Use live_bomb_audit for the paired hidden-card calibration.
    model, prior = RolloutOpponent(calibrate_bombs=False), RolloutOpponent(calibrate_bombs=False)
    # Discard every on-disk profile. Append only after scoring every decision in this game.
    reserve.games = counters.games = model.games = prior.games = ()
    replies, leads, by_game = [], [], []
    seen, last = set(), 0
    for game in verified_games(directory):
        profile = extract(game)
        if not profile:
            continue
        no = profile["no"]
        if no <= last or profile["id"] in seen:
            raise ValueError("Duplicate or invalid game")
        last = no
        seen.add(profile["id"])
        for source in (reserve, counters, model):
            source.prepare("DEBUG", no)
        rows = []
        for mode, features, label in opportunities(game):
            if mode == "lead":
                remaining, kinds = features
                kinds = sorted(kinds)
                weights = [model.lead_weight(remaining, k) for k in kinds]
                leads.append(dict(label=kinds.index(label), uniform=[1 / len(kinds)] * len(kinds),
                                  weighted=[w / sum(weights) for w in weights]))
                continue
            remaining, left, target, plain, bomb = features
            menu = ("counter" if target.tier > 1 else "both" if plain and bomb
                    else "ordinary_only" if plain else "bomb_only")
            rows.append(dict(game=no, menu=menu, shape=target.kind, left=left, remaining=remaining,
                             label=label, old=previous(reserve, counters, *features),
                             prior=prior.rates(*features), unblended=model._unblended(context(*features)),
                             learned=model.rates(*features)))
        by_game.append(dict(game=no, previous_games=len(model.games), **metrics(rows)))
        replies.extend(rows)
        # The legacy reserve model uses only the choices table for this comparison.
        # Its unrelated random-hand strength estimate cannot affect these probabilities.
        reserve.games += ((no, reserve_sample(game)),)
        counters.games += ((no, choice_sample(game)["rows"]),)
        model.games += ((no, profile),)
    if not replies:
        raise ValueError("No eligible opponent decisions")
    def groups(field):
        return {key: metrics([r for r in replies if r[field] == key])
                for key in sorted({r[field] for r in replies})}
    sources = ("rollout_opponent.py", "reserve_model.py", "counter_model.py", "rules.py",
               "review/build_rollout_opponent.py", "review/evaluate_rollout_opponent.py",
               "review/build_reserve.py", "review/build_counter_choices.py", "review/build_opponents.py")
    return dict(matches_sha256=sha256((directory / "matches.json").read_bytes()).hexdigest(),
                source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                protocol=[
                    "Condition on an opponent facing a live rival, with at least one legal play and no "
                    "direct finish. True hands label availability offline. No hand enters the trained profile.",
                    "Score all eligible responses in each game before adding that game to either model. "
                    "Model design used earlier replays, so this is retrospective time-ordered validation.",
                    "Old uses the original bomb-first then ordinary draw thresholds. Prior uses the new "
                    "cold-start rules alone. Learned uses previous DEBUG games. Lower losses are better.",
                    "Unblended is the initial conditional model. Following inspection of this same set, "
                    "learned averages its bomb-only rate against ordinary plays with an earlier-game "
                    "Beta(1,1) estimate split by owner holding at most 12 cards. No independent holdout.",
                    "Brier is the mean sum of squared errors over the three classes. Log loss uses natural "
                    "logs. Lead scores separately compare uniform legal shapes to normalized weights. "
                    "They do not measure full agent decisions or win rate."],
                all=metrics(replies), first_five=metrics([r for r in replies if r["game"] <= 5]),
                after_five=metrics([r for r in replies if r["game"] > 5]),
                owner_at_most_six=metrics([r for r in replies if r["left"] <= 6]),
                actor_at_most_six=metrics([r for r in replies if r["remaining"] <= 6]),
                menus=groups("menu"), shapes=groups("shape"), games=by_game,
                leads=dict(n=len(leads), uniform=loss(leads, "uniform"), weighted=loss(leads, "weighted")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--output", type=Path, default=ROOT / "review/rollout_calibration.json")
    args = parser.parse_args()
    report = evaluate(args.export)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["all"], report["leads"])
