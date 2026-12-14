"""Walk-forward calibration of uniform versus history-weighted counter estimates."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from counter_model import CounterChoices, CounterRisk
from danlm_history import ObservedHistory
from endgame import public_remainder
from hold_belief import HoldBelief
from review.build_counter_choices import choice_sample
from review.debug1_branches import ReplayState
from review.evaluate_counters import audit
from review.replay_export import read_export, recorded_action
from rules import classify


EXPORT = ROOT / "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-072947"


def predict(req, events, bomb, choices):
    """Only the acting seat's request, its observations and prior-game counts."""
    position = public_remainder(req, events)
    if position is None:
        raise ValueError("Incomplete public history at bomb decision")
    counts, pool = position
    belief = HoldBelief(req, events)
    result = dict(game=req["game_no"], step=req["seq"], seat=req["seat"], kind=bomb.kind,
                  size=bomb.n, left=len(req["hand"]) - bomb.n, belief=belief.summary())
    for name, model in (("uniform", None), ("hold", belief)):
        estimator = CounterRisk(choices, req, counts, pool, belief=model)
        estimate = estimator.estimate(bomb)
        if not 0 <= estimate["counter_risk"] <= estimate["capacity"] <= 1:
            raise ValueError("Invalid counter probabilities")
        result[name] = {key: estimate[key] for key in ("capacity", "counter_risk", "samples")}
        if name == "hold":
            if not isclose(estimate["uniform_capacity"], result["uniform"]["capacity"]):
                raise ValueError("Different underlying uniform distributions")
            result["uniform_method"] = estimate["method"]
            result["eligible_history"] = estimate["similar"]
    return result


def predictions(folder):
    choices = CounterChoices()
    choices.games = ()  # Ignore any profile on disk, including future exports.
    seen, rows = set(), []
    for game in sorted(read_export(folder), key=lambda g: g["gameNo"]):
        verified = choice_sample(game)
        if not verified or game["gameId"] in seen:
            continue
        seen.add(game["gameId"])
        number = game["gameNo"]
        if choices.games and number <= choices.games[-1][0]:
            raise ValueError("Ambiguous DEBUG order")
        history = {seat: ObservedHistory() for seat in game["mySeats"]}
        state = ReplayState(game["initialHands"])
        state.seat = game["firstSeat"]
        for step in game["steps"]:
            if state.finished:
                break
            action = recorded_action(step)
            if state.seat in history:
                req = dict(state.request(), game_no=number)
                observed = history[state.seat]
                events = observed.update(req)
                if action["action"] == "play":
                    move = classify(action["cards"], action.get("wildcard"))
                    if move.tier > 1 and move.n < len(req["hand"]):
                        if not observed.complete:
                            raise ValueError(f"Missing observations at game {number} step {state.seq}")
                        rows.append(predict(req, events, move, choices))
                observed.remember(action)
            state.advance(action)
        # Reveal the completed game's conditional counts only to later games.
        choices.games += ((number, verified["rows"]),)
    return [no for no, _ in choices.games], rows


def actual_leads(game):
    """Label the next two non-pass plays after each action for post-match use only."""
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    plays = []
    for step in game["steps"]:
        actor, free = state.seat, state.target is None
        action = recorded_action(step)
        state.advance(action)
        if action["action"] == "play":
            plays.append((step["seq"], actor, free, not state.hands[actor]))
    for i, (step, seat, _, _) in enumerate(plays):
        first = i + 1 < len(plays) and plays[i+1][1:3] == (seat, True)
        twice = first and (plays[i+1][3] or (i + 2 < len(plays) and plays[i+2][1:3] == (seat, True)))
        yield (game["gameNo"], step), (first, twice)


def metrics(rows):
    if not rows:
        return dict(n=0)
    summary = dict(n=len(rows), possible=sum(r["possible"] for r in rows),
                   played=sum(r["played"] for r in rows), bomb_lead=sum(r["bomb_lead"] for r in rows),
                   two_leads=sum(r["two_leads"] for r in rows))
    for name, label in (("capacity", "possible"), ("counter_risk", "played")):
        scores = {}
        for method in ("uniform", "hold"):
            probs = [r[method][name] for r in rows]
            loss = sum((p - r[label]) ** 2 for p, r in zip(probs, rows)) / len(rows)
            scores[method] = dict(brier=loss, mean_probability=sum(probs) / len(rows))
        scores["brier_change"] = scores["hold"]["brier"] - scores["uniform"]["brier"]
        summary[name] = scores
    return summary


def run(folder):
    numbers, rows = predictions(folder)
    # The separate retrospective audit knows the private hands. Join its labels
    # after every prediction, checking identical event coverage and baseline.
    reference = audit(folder)
    labels = {(r["game"], r["step"]): r for r in reference["events"]}
    leads = {}
    for game in read_export(folder):
        if game["gameNo"] in numbers and choice_sample(game):
            leads.update(actual_leads(game))
    if len(labels) != len(reference["events"]):
        raise ValueError("Duplicate reference bomb")
    for r in rows:
        other = labels.pop((r["game"], r["step"]))
        for key in ("capacity", "counter_risk"):
            if not isclose(other[key], r["uniform"][key], abs_tol=1e-12):
                raise ValueError(f"Public reconstruction differs at {r['game']} / {r['step']}")
        r.update(possible=other["possible"], played=other["played"])
        r["bomb_lead"], r["two_leads"] = leads[r["game"], r["step"]]
    if labels or not rows:
        raise ValueError("Real bomb events missing from comparison")
    sources = dict(reference["source_sha256"])
    for path in ("hold_belief.py", "danlm_history.py", "endgame.py", "review/debug1_branches.py",
                 "review/replay_export.py", "review/build_opponents.py", "review/control_audit.py"):
        sources[path] = sha256((ROOT / path).read_bytes()).hexdigest()
    return dict(
        export=folder.name, matches_sha256=reference["matches_sha256"], source_sha256=sources,
        protocol=[
            "One trial per actual non-finishing team bomb before first place, including straight flushes. "
            "No alternative actions or separate trials for the two opponents.",
            "Bomb lead means the bomber made the next non-pass play as a free lead. Two leads requires "
            "the next two non-pass plays as free leads, or going out on the first free lead.",
            "Each seat reconstructs its own public history from requests. Counter willingness uses eligible "
            "choices from strictly earlier games. Both estimates use the same uniform base and willingness model.",
            "Hold adjusts capability using public opponent actions observed before that bomb. "
            "An exact uniform prior can still have a sampled adjustment. No live time cutoffs in this audit.",
            "Capacity predicts at least one opponent could legally counter. Counter risk predicts an actual "
            "opponent counter. Labels come only from the separate completed-game audit.",
            "Binary Brier is mean squared error per trial. Change is hold minus uniform, lower is better. "
            "The games informed development and are not an independent prospective test."
        ],
        all=metrics(rows), first_four=metrics([r for r in rows if r["game"] <= 4]),
        later=metrics([r for r in rows if r["game"] > 4]),
        by_game=[dict(number=no, **metrics([r for r in rows if r["game"] == no])) for no in numbers],
        by_cards_left={"1-12": metrics([r for r in rows if r["left"] <= 12]),
                       "13+": metrics([r for r in rows if r["left"] > 12])},
        events=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=EXPORT)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    result = run(args.folder)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["all"], indent=2))
