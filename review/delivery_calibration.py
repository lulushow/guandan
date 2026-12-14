"""Score public one-card forecasts on untouched natural self-play, with one row per deal."""
import argparse
from hashlib import sha256
import json
from math import isclose, sqrt
import os
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from chain_risk import make_risk
from danlm_history import Event
from delivery import BlockingOpponent, DeliveryBelief, last_card_weights, rank_mass
from endgame import public_remainder
from mc_rollout import simulate
from review import feed_trials as feed
from review.delivery_trials import fingerprints
from review.live_bomb_audit import _models
from rules import PARTNER, RANKS, SEATS, beats, classify, generate, rank, strength
from support_play import SupportOpponent


FIELDS = ("reachable", "answered", "can_block", "blocked", "delivered")
ARMS = ("old", "new")
HERE = Path(__file__).resolve().parent


class OriginalTracker(DeliveryBelief):
    """Keep the original allocation weights and attach only the common referee."""

    def condition(self, model, allocations, cutoff):
        # Unit weights give the old rank marginal. Never replace the original deals.
        super().condition(model, allocations, cutoff)
        return allocations


def forecast(req, events, single, samples):
    """No referee state, future actions, private labels or branch results enter here."""
    counts, pool = public_remainder(req, events)
    mate = PARTNER[req["seat"]]
    if counts[mate] != 1 or req["finished"]:
        raise ValueError("Expected a live one-card partner")
    weights = last_card_weights(req, events, pool)
    result = dict(step=req["seq"], seat=req["seat"],
                  uniform=rank_mass(+pool),
                  weighted=rank_mass({c: pool[c]*w for c,w in weights.items()}))
    if single is None:
        return result
    enemies = tuple(s for s in SEATS if s not in (req["seat"], mate))
    base, opponent, _ = _models(req["game_no"], enemies, True)
    risk = make_risk(base.choices, req, counts, pool, events, base.profile)
    # Both arms use the same cached physical proposals. simulate seeds the systematic
    # sampler and rollout draws from the public position. Reweighting changes which
    # proposals are drawn, not the seed, number of draws or the observed opening.
    result["offer"] = single.main
    for key, wrapper, tracker in (
            ("old", SupportOpponent, OriginalTracker(dict.fromkeys(weights, 1.))),
            ("new", BlockingOpponent, DeliveryBelief(weights))):
        sim = simulate(req, risk, [single], float("inf"), samples,
                       team_model=wrapper(opponent, req), delivery=tracker)
        out, = sim["outcomes"]
        if sim["samples"] != samples or not (
                0 <= out["blocked"] <= out["can_block"] <= out["reachable"] <= samples
                and out["blocked"] <= out["answered"] <= samples
                and out["blocked"] + out["delivered"] == out["reachable"]):
            raise ValueError("Inconsistent offer counts")
        result[key] = dict(posterior=tracker.posterior, unique_deals=sim["unique_deals"],
                           **{k: out[k]/samples for k in FIELDS})
    return result


def label(path, hand, last):
    """Only the post-game scorer sees the rival hand and partner singleton."""
    start = path[0]["action"]
    offer = classify(start["cards"], start.get("wildcard"))
    truth = feed.outcome(path, last)
    reachable = truth["lower_than_partner"]
    can_block = reachable and any(
        beats(m, offer) and (m.n == len(hand) or m.tier > 1 or m.main >= strength(last))
        for m in generate(hand, variants=None))
    blocked, delivered = truth["denied"], truth["partner_immediate"]
    if blocked > can_block or blocked + delivered != reachable:
        raise ValueError("Inconsistent realized delivery")
    return dict(reachable=reachable, answered=truth["next_enemy_played"],
                can_block=can_block, blocked=blocked, delivered=delivered)


def replay(record, samples):
    """Select the first opportunity and first actual single independently of outcomes."""
    path = record["baseline_path"]
    seed = record["seed"]
    state = feed.ReplayState(feed.deal(seed))
    events, opportunities, forecasts = [], [], {}
    have_single = False
    for t in path:
        step, seat, action = t["step"], t["seat"], t["action"]
        if state.finished or (step, seat, t["lead"]) != (state.seq, state.seat, state.owner is None):
            raise ValueError("Invalid natural pre-first-place path")
        if feed.eligible(state):
            opportunities.append(step)
            single = len(action["cards"]) == 1
            if not forecasts or (single and not have_single):
                move = classify(action["cards"], action.get("wildcard")) if single else None
                req = dict(state.request(), game_no=seed+1_000_001)
                forecasts[step] = forecast(req, tuple(events), move, samples)
                have_single |= single
        state.advance(action)
        events.append(Event(seat, action, bool(state.finished)))
    cases = record["cases"]
    if not state.finished or len(path) != record["steps"] or opportunities != [c["step"] for c in cases]:
        raise ValueError("Incomplete opportunity coverage or trajectory")

    # All forecasts are frozen before looking up a single label, including for
    # deals in which the first single followed an earlier multi-card lead.
    state = feed.ReplayState(feed.deal(seed))
    result = dict(seed=seed)
    by_step = {c["step"]: c for c in cases}
    for t in path:
        step, seat = t["step"], t["seat"]
        if step in forecasts:
            row, case = forecasts[step], by_step[step]
            last, = state.hands[PARTNER[seat]]
            if (last, seat, t["action"]) != (case["hindsight_partner"], case["seat"], case["baseline"]):
                raise ValueError("Incorrect case label")
            if step == opportunities[0]:
                result["rank"] = dict(step=step, seat=seat, actual=rank(last),
                                      uniform=row["uniform"], weighted=row["weighted"])
            if "offer" in row:
                middle = SEATS[(SEATS.index(seat)+1)%4]
                actual = label(path[step-1:], state.hands[middle], last)
                if (actual["blocked"], actual["delivered"]) != (
                        case["old"]["denied"], case["old"]["partner_immediate"]):
                    raise ValueError("Offer outcome differs from the control trajectory")
                result["single"] = dict(step=step, seat=seat, offer=row["offer"], last=rank(last),
                                        actual=actual, old=row["old"], new=row["new"])
        state.advance(t["action"])
    return result


def paired(before, after):
    diff = [b-a for a,b in zip(before, after, strict=True)]
    return dict(brier_delta=round(mean(diff), 8),
                paired_se=round(stdev(diff)/sqrt(len(diff)), 8) if len(diff)>1 else None)


def rank_brier(probs, actual):
    if actual not in RANKS or not isclose(sum(probs.values()), 1., abs_tol=.00001):
        raise ValueError("Invalid rank distribution")
    return sum((probs.get(k, 0.) - (k == actual))**2 for k in RANKS)


def ranks(rows, posterior=False):
    if not rows:
        return dict(n=0)
    keys = ARMS if posterior else ("uniform", "weighted")
    loss = {}
    for k in keys:
        loss[k] = [(rank_brier(r[k]["posterior"], r["last"]) if posterior
                    else rank_brier(r[k], r["actual"])) for r in rows]
    return dict(n=len(rows), **{k:round(mean(v), 8) for k,v in loss.items()},
                **paired(*loss.values()))


def binary(rows, event, given=None):
    eligible = [r for r in rows if not given or r["actual"][given]]
    common = [r for r in eligible if not given or all(r[k][given] > 0 for k in ARMS)]
    result = dict(n=len(common), excluded_zero_support=len(eligible)-len(common),
                  observed=sum(r["actual"][event] for r in common))
    if not common:
        return result
    truth = [r["actual"][event] for r in common]
    loss = {}
    for k in ARMS:
        pred = [r[k][event]/r[k][given] if given else r[k][event] for r in common]
        loss[k] = [(p-y)**2 for p,y in zip(pred, truth)]
        result[k] = dict(expected=round(sum(pred), 5), bias=round(mean(pred)-mean(truth), 7),
                         brier=round(mean(loss[k]), 8))
    return dict(result, **paired(*loss.values()))


def summarize(rows):
    offers = [r["single"] for r in rows if "single" in r]
    return dict(first_opportunity_rank=ranks([r["rank"] for r in rows]),
                first_single_posterior_rank=ranks(offers, True),
                **{k:binary(offers, k) for k in FIELDS},
                blocked_given_reachable=binary(offers, "blocked", "reachable"),
                can_block_given_reachable=binary(offers, "can_block", "reachable"),
                blocked_given_can_block=binary(offers, "blocked", "can_block"))


def run(source, samples):
    raw = source.read_bytes()
    data = json.loads(raw)
    records = data["results"]
    seeds = {r["seed"] for r in records}
    if (data["replay_of"] is not None or len(seeds) != len(records)
            or not seeds or data["summary"]["deals"] != len(records)
            or any(bool(r["cases"]) != bool(r["baseline_path"]) for r in records)):
        raise ValueError("Expected distinct complete natural trials only")
    checked = {}
    for archive in ("feed_dev.json", "feed_holdout.json"):
        path = HERE / archive
        if path.is_file():
            earlier = {r["seed"] for r in json.loads(path.read_bytes())["results"]}
            if seeds & earlier:
                raise ValueError(f"Overlap with tuning sample {archive}")
            checked[archive] = len(earlier)
    code = fingerprints()
    rows = [replay(r, samples) for r in records if r["cases"]]
    if code != fingerprints():
        raise RuntimeError("Runtime changed during calibration")
    for name in ("delivery_calibration.py", "live_bomb_audit.py"):
        code["review/"+name] = sha256((HERE/name).read_bytes()).hexdigest()
    return dict(source=source.name, sha256=sha256(raw).hexdigest(), source_sha256=code,
                checked_disjoint=checked, deals=len(records), opportunity_deals=len(rows),
                seed_min=min(seeds), seed_max=max(seeds), samples_per_arm=samples,
                definitions=[
                    "Control self-play only, not arena results. One first eligible lead per deal for rank, one first observed single per deal for all other metrics. These turns may differ.",
                    "Rank Brier sums squared errors over 15 ranks. First opportunity compares uniform physical copies and last_card_weights. The single compares actual weighted allocation marginals before resampling.",
                    "Old is SupportOpponent and unchanged deals. New is BlockingOpponent with DeliveryBelief. Same public prefix, fixed single, public seed and allocation pool. DEBUG priors capped at 1-9 for reserve and counter, 1-10 for rollout.",
                    "Reachable means partner can beat the lead. Answered means the middle rival immediately played. Can_block requires reachable and a legal denying reply. Blocked requires actual denial, including an immediate rival exit. Delivered is a direct partner exit.",
                    "Binary Brier is mean squared probability error. Conditional rates divide forecasts before scoring on cases meeting the observed condition, excluding zero support in either arm. Bias is predicted minus observed frequency. Deltas are new minus old, SE paired by deal."
                ], summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"delivery_natural.json")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--output", type=Path, default=HERE/"delivery_calibration.json")
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0" or args.samples < 96:
        parser.error("Require PYTHONHASHSEED=0 and at least 96 samples")
    report = run(args.input, args.samples)
    with args.output.open("x", encoding="utf8") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["summary"], indent=2))
