"""Pair three actual DEBUG 9 passes with playing the only legal bomb instead."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from agent import Agent
from review.build_opponents import sample
from review.debug1_branches import ReplayState, observed_action
from review.replay_export import read_export, recorded_action
from rules import DECK, SEATS, beats, generate


GAME = "GAME-d765b86b632e4a04"
EXPORT = ROOT / "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-072947"
STEPS = {61: "S", 63: "N", 77: "S"}
PASS = {"action": "pass"}
KINGS = ["CK", "CK", "DK", "SK"]
SOURCES = ("agent.py", "danlm_policy.py", "danlm_history.py", "rules.py", "opponent_model.py",
           "headrace.py", "head_threat.py", "endgame.py", "bomb_timing.py",
           "review/debug1_branches.py", "review/game9_hold_branches.py",
           "models/DanLM_v1/dansformer_v1_best_eval.pt")


def layouts(game, seq, samples, seed, keep_kings):
    """Sample physical cards among all other hands, including our partner's."""
    actor = STEPS[seq]
    fixed = {s: [] for s in SEATS}
    for step in game["steps"][:seq - 1]:
        fixed[step["seat"]].extend(step["cards"] or ())
    fixed[actor] = game["initialHands"][actor]
    if keep_kings:
        fixed["W"].extend(KINGS)
    pool = Counter(DECK)
    for cards in fixed.values():
        pool.subtract(cards)
    if min(pool.values()) < 0 or any(len(h) > 27 for h in fixed.values()):
        raise ValueError("Impossible conditional deal")
    rng = Random(seed)
    for _ in range(samples):
        stock = list(pool.elements())
        rng.shuffle(stock)
        hands, start = {}, 0
        for seat in SEATS:
            end = start + 27 - len(fixed[seat])
            hands[seat] = fixed[seat] + stock[start:end]
            start = end
        assert start == len(stock)
        yield hands


def two_choices(game, seq):
    state = ReplayState(game["initialHands"])
    for step in game["steps"][:seq - 1]:
        state.advance(recorded_action(step))
    assert not state.finished and state.seat == STEPS[seq] and recorded_action(game["steps"][seq - 1]) == PASS
    only, = [m for m in generate(state.hands[state.seat], variants=None) if beats(m, state.target)]
    assert only.tier > 1 and Counter(KINGS) <= Counter(state.hands["W"])
    return {"pass": PASS, "bomb": only.response()}


class Continuation:
    def __init__(self, game, profile):
        self.prefix = [recorded_action(a) for a in game["steps"]]
        self.template = Agent(.85, "danlm")
        self.template.model.opponents.games = profile
        self.template.model.opponents.carry_debug = False
        self.number = 1000

    def run(self, hands, seq, forced, opponent="danlm", record=False):
        # Each rollout has four new private histories. Share only immutable data.
        net, profile = self.template.model.net, self.template.model.opponents.games
        agents = {}
        for s in SEATS:
            if s in "EW" and opponent != "danlm":
                agents[s] = Agent(.85, opponent)
            else:
                agents[s] = deepcopy(self.template, {id(net): net, id(profile): profile})
                agents[s].model.optimize_bombs = s in "SN"
        self.number += 1
        state = ReplayState(hands)
        timeline = []
        while not state.over:
            seat, step = state.seat, state.seq
            req = dict(state.request(), game_no=self.number)
            if step <= seq:
                action = forced if step == seq else self.prefix[step - 1]
                observed_action(req, agents[seat], action)
            else:
                trace = {}
                action = agents[seat].act(req, trace)
                if trace.get("fallback_reason") or trace.get("truncated") or trace.get("generation_budget_reached"):
                    raise ValueError(f"Incomplete decision at game {self.number} step {step}")
            if record and step >= seq and not state.finished and action["action"] == "play":
                timeline.append([step, seat, action["cards"]])
            state.advance(action)
        result = dict(first=state.finished[0], points=state.score()[0])
        if record:
            result.update(finish=state.finished, plays_to_first=timeline)
        return result


def test_layouts(runner, seq, choices, deals):
    pairs, west_has_kings = [], 0
    for hands in deals:
        west_has_kings += int(Counter(KINGS) <= Counter(hands["W"]))
        pairs.append([runner.run(hands, seq, choices[arm]) for arm in ("pass", "bomb")])
    first = [(a["first"] in "SN", b["first"] in "SN") for a, b in pairs]
    return dict(samples=len(pairs), west_holds_original_four_kings=west_has_kings,
                pass_first=sum(p for p, _ in first), bomb_first=sum(b for _, b in first),
                pass_only=sum(p and not b for p, b in first), bomb_only=sum(b and not p for p, b in first),
                pass_points=sum(p["points"] for p, _ in pairs), bomb_points=sum(b["points"] for _, b in pairs),
                outcomes_pass_to_bomb=dict(Counter(f"{p['first']}{p['points']}->{b['first']}{b['points']}"
                                                   for p, b in pairs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--stress", type=int, default=32)
    parser.add_argument("--seed", type=int, default=901837)
    args = parser.parse_args()
    if args.samples < 1 or args.stress < 1:
        parser.error("Sample sizes must be positive")
    torch.set_num_threads(1)
    games = read_export(args.export)
    game, = [g for g in games if g["gameId"] == GAME]
    assert sample(game) and game["firstSeat"] == "S" and game["mySide"] == "SN"
    prior = [sample(g) for g in games if g["kind"] == "DEBUG" and 1 <= g["gameNo"] <= 7]
    profile = tuple(sorted((p["no"], p["rows"]) for p in prior))
    assert [n for n, _ in profile] == list(range(1, 8))
    runner = Continuation(game, profile)
    report = dict(
        game_id=GAME, export=args.export.name, seed=args.seed, hash_seed=os.getenv("PYTHONHASHSEED"),
        matches_sha256=sha256((args.export / "matches.json").read_bytes()).hexdigest(),
        source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES},
        setup="SN DanLM uses DEBUG 1-7 frequencies and each seat's observed actions, without DEBUG 8 or carry. "
              "EW DanLM disables bomb optimization. Fixed-deal sensitivity also uses balanced and greedy EW. "
              "Fresh independent seat states, unique game IDs above 1000, 0.85s budget, one torch CPU thread.",
        design="Fix all actions before the decision, preserve acting hand, force pass or the sole legal bomb. "
               "Both arms continue independently from the same layout. Opponents are local proxies. "
               "Uniform hidden draws ignore past choice likelihoods. Stress draws separately fix West's actual "
               "four K cards using hindsight. Neither distribution estimates actual match win probability. "
               "Outcomes code the first finisher and SN points. Only fixed-deal plays before first are listed.",
        steps={})
    for seq, seat in STEPS.items():
        choices = two_choices(game, seq)
        result = dict(seat=seat, actions=choices, original_deal={})
        for opponent in ("danlm", "balanced", "greedy"):
            fixed = {arm: runner.run(game["initialHands"], seq, action, opponent, record=True)
                     for arm, action in choices.items()}
            result["original_deal"][opponent] = fixed
            print(seq, opponent, [(v["first"], v["points"]) for v in fixed.values()], flush=True)
        for name, n, offset in (("uniform", args.samples, 0), ("west_four_kings", args.stress, 1000)):
            seed = args.seed + seq + offset
            deals = layouts(game, seq, n, seed, offset != 0)
            result[name] = dict(seed=seed, **test_layouts(runner, seq, choices, deals))
            print(seq, name, result[name], flush=True)
        report["steps"][seq] = result
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
