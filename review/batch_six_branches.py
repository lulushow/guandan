"""Audit South's score after North takes first in DEBUG 6."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random

from debug1_branches import ROOT, Agent, ReplayState, observed_action
from debug4_branches import get_game, sample_hands
from review.replay_export import recorded_action
from rules import DECK, SEATS, rank


GAME_ID = "GAME-a6678f4546bf4645"
BOMB = "C9 C9 H9 S9"
HIGH_HOUSE = "CK SK SK C5 H5"
LOW_HOUSE = "C10 C10 D10 D8 H8"
CHOICES = {
    65: ["CA", "", "BJ", BOMB],
    68: ["BJ", "", BOMB],
    71: [LOW_HOUSE, "H6", "C10 C10 D10 C5 H5", "CK SK SK D8 H8", HIGH_HOUSE],
    74: ["H6", HIGH_HOUSE, "BJ", "CK SK SK", "C5 H5", BOMB],
    77: ["BJ", "CK", "", BOMB],
    80: [BOMB, ""],
    86: ["CK", "C5", ""],
}


class SouthBranches:
    def __init__(self, game, opponent):
        self.agents = {seat: Agent(float("inf"), "danlm" if seat in game["mySeats"] else opponent)
                       for seat in SEATS}
        for agent in self.agents.values():
            if agent.model is not None:
                agent.model.optimize_points = False
        self.actions = [recorded_action(row) for row in game["steps"]]
        self.number = 0

    def score(self, hands, seq, cards):
        state = ReplayState(hands)
        self.number += 1
        forced = {"action": "play", "cards": cards.split()} if cards else {"action": "pass"}
        while state.seq <= seq:
            if state.seq == seq:
                assert state.seat == "S" and state.finished == ["N"]
                action = forced
            else:
                action = self.actions[state.seq - 1]
            observed_action(dict(state.request(), game_no=self.number), self.agents[state.seat], action)
            state.advance(action)
        while not state.over:
            req = dict(state.request(), game_no=self.number)
            trace = {}
            action = self.agents[state.seat].act(req, trace)
            if trace.get("fallback_reason") or trace.get("truncated") or trace.get("generation_budget_reached"):
                raise ValueError(f"Local decision incomplete at {state.seq}")
            state.advance(action)
        return state.score()[0]


def paired(branch, seq, alternative, deals):
    original = CHOICES[seq][0]
    scores = [(branch.score(hands, seq, original), branch.score(hands, seq, alternative))
              for hands in deals]
    return {"step": seq, "original": original or "pass", "alternative": alternative or "pass",
            "samples": len(scores),
            "original_points": sum(a for a, _ in scores),
            "alternative_points": sum(b for _, b in scores),
            "better": sum(b > a for a, b in scores), "worse": sum(b < a for a, b in scores),
            "joint_points": dict(Counter(f"{a}->{b}" for a, b in scores))}


def bomb_stress_test(game, seq):
    """Stratify the public stock by intact four-of-a-kind groups."""
    played = {s: [] for s in SEATS}
    stock = Counter(DECK)
    stock.subtract(game["initialHands"]["S"])
    for step in game["steps"][:seq - 1]:
        if step["seat"] != "S":
            played[step["seat"]].extend(step["cards"])
            stock.subtract(step["cards"])
    assert min(stock.values()) >= 0 and stock.total() == {74: 16, 77: 15, 80: 11}[seq]
    assert len(played["N"]) == 27 and len(played["W"]) == 22
    ranks = Counter(map(rank, stock.elements()))
    possible = {r for r, n in ranks.items() if n >= 4}
    assert possible == ({"8", "K"} if seq < 80 else {"K"})
    totals = Counter()
    layouts = {"all_east": [], "west_bomb": []}
    strata = {"no_bomb": [], "8_only": [], "K_only": []}
    for west in combinations(stock.elements(), 5):
        counts = Counter(map(rank, west))
        bombs = [r for r in possible if counts[r] in (0, 4)]
        totals[len(bombs)] += 1
        east = list((stock - Counter(west)).elements())
        hands = {"N": played["N"], "S": game["initialHands"]["S"],
                 "W": played["W"] + list(west), "E": played["E"] + east}
        if len(bombs) == len(possible):
            group = "west_bomb" if any(counts[r] for r in possible) else "all_east"
            layouts[group].append(hands)
        elif seq == 77:
            strata[bombs[0] + "_only" if bombs else "no_bomb"].append(hands)
    return totals, layouts, strata


def stratified_77(game, opponents, seed):
    _, _, strata = bomb_stress_test(game, 77)
    rng = Random(seed)
    samples = {key: rng.sample(deals, 80) for key, deals in strata.items()}
    result = {"draws_per_stratum": 80, "seed": seed,
              "physical_counts": {key: len(deals) for key, deals in strata.items()}}
    for profile, branch in opponents.items():
        result[profile] = {key: paired(branch, 77, "CK", draws) for key, draws in samples.items()}
        print(profile, result[profile], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--seed", type=int, default=170652)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--lead-samples", type=int, default=128)
    args = parser.parse_args()
    game = get_game(args.source, GAME_ID)
    hashes = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in
              ("agent.py", "danlm_policy.py", "danlm_history.py", "rules.py", "headrace.py",
               "head_threat.py", "endgame.py")}
    data = {"game": GAME_ID, "policy_sha256": hashes, "seed": args.seed, "samples": args.samples,
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "design": "North took first at step 63. Keep recorded prefix and force one South decision. "
                      "Each score is SN points at the normal end of play. Hidden alternatives use the "
                      "same uniform physical draw of unseen cards conditional on public seat counts.",
            "optimize_points": False, "fixed_deal": {}, "hidden": {}}
    opponents = {}
    for profile in ("danlm", "balanced", "greedy"):
        branch = SouthBranches(game, profile)
        opponents[profile] = branch
        scores = {}
        for seq, choices in CHOICES.items():
            actual = branch.actions[seq - 1]
            assert Counter(actual["cards"]) == Counter(choices[0].split())
            scores[seq] = {move or "pass": branch.score(game["initialHands"], seq, move)
                           for move in choices}
        print(profile, scores, flush=True)
        data["fixed_deal"][profile] = scores
    data["stress_test"] = {"assumption": "Both fours (8, K) at steps 74 and 77 or four Ks at step 80 remain "
                           "intact. Enumerate every physical holding under this assumption, not a live inference."}
    for seq, alt in ((74, HIGH_HOUSE), (77, "CK"), (80, "")):
        totals, layouts, _ = bomb_stress_test(game, seq)
        stress = {"allocation_counts_by_intact_bombs": totals}
        data["stress_test"][seq] = stress
        for profile, branch in opponents.items():
            stress[profile] = {}
            for name, deals in layouts.items():
                result = paired(branch, seq, alt, deals)
                stress[profile][name] = result
                print(profile, name, result, flush=True)
    for seq, alt in ((74, HIGH_HOUSE), (77, "CK"), (71, "C10 C10 D10 C5 H5"),
                     (65, ""), (86, ""), (80, "")):
        for profile in ("danlm", "balanced", "greedy"):
            size = args.lead_samples if seq == 74 else args.samples
            deals = sample_hands(game, seq, size, args.seed + seq)
            result = paired(opponents[profile], seq, alt, deals)
            print(profile, result, flush=True)
            data["hidden"].setdefault(profile, []).append(result)
    data["stratified_77"] = stratified_77(game, opponents, args.seed + 770)
    Path(__file__).with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
