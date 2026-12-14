"""Branch the locally transcribed DEBUG game at a real decision and roll out to finish."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Agent
from rules import PARTNER, SEATS, card_key, classify, validate


class ReplayState:
    """Round state for a fixed deal, with the same turn and scoring rules as simulate.py."""

    def __init__(self, initial_hands):
        self.hands = {s: sorted(initial_hands[s], key=card_key, reverse=True) for s in SEATS}
        self.seat = "S"
        self.seq = 1
        self.rows = {}
        self.target = self.owner = None
        self.passes = 0
        self.finished = []
        self.over = False

    def request(self):
        i = SEATS.index(self.seat)
        others = SEATS[i + 1:] + SEATS[:i]
        trick = [self.rows.get(s, {"seat": s, "action": "pass", "cards": None, "card_type": None})
                 for s in others]
        return {"round": 0, "stage": "DEBUG", "game_no": 1, "seq": self.seq,
                "seat": self.seat, "hand": list(self.hands[self.seat]), "level": "2",
                "current_trick": trick, "finished": [{"seat": s, "rank": i + 1}
                                                       for i, s in enumerate(self.finished)]}

    def advance(self, response):
        seat = self.seat
        hand = self.hands[seat]
        error = validate(hand, response, self.target)
        if self.over or error:
            raise ValueError(f"Cannot advance #{self.seq} {seat}: {response}, {error}")
        if response["action"] == "play":
            cards = response["cards"]
            self.target, self.owner, self.passes = classify(cards, response.get("wildcard")), seat, 0
            self.rows[seat] = dict(response, seat=seat, card_type=self.target.kind)
            self.hands[seat] = sorted((Counter(hand) - Counter(cards)).elements(), key=card_key, reverse=True)
            if not self.hands[seat]:
                self.finished.append(seat)
                self.over = PARTNER[seat] in self.finished or len(self.finished) == 3
        else:
            self.passes += 1
            self.rows[seat] = {"seat": seat, "action": "pass", "cards": None, "card_type": None}
        self.seq += 1
        if self.over:
            return
        threshold = 4 - len(self.finished) - (self.owner not in self.finished)
        if self.target is not None and self.passes >= threshold:
            self.seat = PARTNER[self.owner] if self.owner in self.finished else self.owner
            self.rows = {}
            self.target = self.owner = None
            self.passes = 0
        else:
            i = SEATS.index(seat)
            self.seat = next(s for s in SEATS[i + 1:] + SEATS[:i + 1] if s not in self.finished)

    def score(self):
        if not self.over:
            raise ValueError("Unfinished round")
        first = self.finished[0]
        mate = PARTNER[first]
        mate_rank = self.finished.index(mate) + 1 if mate in self.finished else 4
        points = 5 - mate_rank
        return (points, 0) if first in ("S", "N") else (0, points)


def observed_action(req, agent, action):
    """Ingest only this seat's visible observation, then record the actual action."""
    agent.history.update(req)
    if agent.model is not None:
        agent.model.history.update(req)
    agent._save(action)


def rollout(fixture, branch_seq, variant, profile, opponent=None):
    state = ReplayState(fixture["initial_hands"])
    # This measures strategy differences. Wall-clock cuts would vary with CPU load.
    opponent = opponent or profile
    agents = {seat: Agent(float("inf"), profile if seat in ("S", "N") else opponent) for seat in SEATS}
    if isinstance(variant, str):
        variant = {"action": "play", "cards": variant.split()} if variant else {"action": "pass"}
    moves_after_branch = []
    while not state.over:
        req = state.request()
        agent = agents[state.seat]
        if state.seq < branch_seq:
            record = fixture["actions"][state.seq - 1]
            response = dict(record, action="play") if record else {"action": "pass"}
            observed_action(req, agent, response)
        elif state.seq == branch_seq:
            response = variant
            observed_action(req, agent, response)
        else:
            trace = {}
            response = agent.act(req, trace)
            if trace.get("fallback_reason") or trace.get("truncated") or trace.get("generation_budget_reached"):
                raise RuntimeError(f"Incomplete decision at #{state.seq}: {trace}")
        if branch_seq <= state.seq < branch_seq + 9:
            moves_after_branch.append([state.seq, state.seat, response.get("cards", "pass")])
        state.advance(response)
    return {"branch": branch_seq, "choice": variant.get("cards", "pass"), "profile": profile,
            "opponent": opponent,
            "score_SN_EW": state.score(), "finish": state.finished, "steps": state.seq - 1,
            "first_steps": moves_after_branch}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", nargs="+", choices=("danlm", "greedy", "balanced"), default=["danlm"])
    parser.add_argument("--opponent", nargs="+", choices=("danlm", "greedy", "balanced"),
                        help="Set the E/W profiles. Otherwise each rollout uses the same profile for all seats.")
    parser.add_argument("--output", type=Path, help="Save the branches and experiment settings together")
    args = parser.parse_args()
    fixture = json.loads(Path(__file__).with_name("debug1_replay.json").read_text(encoding="utf-8"))
    tens = "C10 C10 D10 D10 S10"
    variants = {37: ["", tens], 41: [tens, ""],
                45: ["C5 S5", "CA DA SA C5 S5", "H8 H8 S8 C5 S5"],
                47: ["C9 D9", "HJ HJ", "DQ HQ", "DK HK", ""]}
    results = []
    for profile, opponent in ((p, o) for p in args.profile for o in (args.opponent or [p])):
        for seq, moves in variants.items():
            for move in moves:
                result = rollout(fixture, seq, move, profile, opponent)
                results.append(result)
                print(json.dumps(result), flush=True)
    if args.output:
        report = {"fixture": "debug1_replay.json", "hash_seed": os.environ.get("PYTHONHASHSEED"),
                  "score_order": ["SN", "EW"], "profiles_SN": args.profile,
                  "profiles_EW": args.opponent or "Same as S/N",
                  "design": "One fixed deal, real prefix, one forced action, then private observations for each seat and no wall-clock cutoff.",
                  "results": results}
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
