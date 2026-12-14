"""Replay game four, stopping at first place. Use the arena export ZIP or matches.json."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from zipfile import ZipFile, is_zipfile

from debug1_branches import ROOT, Agent, ReplayState, observed_action
from review.replay_export import recorded_action
from rules import DECK, SEATS, generate


GAME_ID = "GAME-72f3338c5a7c409e"
BRANCHES = {
    27: ["", "BJ"],
    29: ["", "C4 D4 D4 H4"],
    33: ["", "C4 D4 D4 H4"],
    35: ["", "CJ DJ HJ HJ SJ"],
    39: ["", "CJ DJ HJ HJ SJ"],
    41: ["C4 D4 D4 H4", ""],
    43: ["CJ DJ HJ HJ SJ", ""],
    47: ["C3", "S4 S4", "S2", "C6 D6 D7 D7 D8 S8"],
    51: ["BJ", ""],
}


def get_game(source, game_id=GAME_ID):
    if is_zipfile(source):
        with ZipFile(source) as archive:
            name, = [s for s in archive.namelist() if s.endswith("/matches.json")]
            raw = archive.read(name)
    else:
        raw = source.read_bytes()
    game, = [g for m in json.loads(raw)["matches"] for g in m["games"] if g["gameId"] == game_id]
    assert game["mySide"] == "SN" and game["firstSeat"] == "S"
    return game


def sample_hands(game, seq, samples, seed):
    """Uniform physical re-deals conditional on visible cards and remaining counts."""
    me = game["steps"][seq - 1]["seat"]
    seen = {s: [] for s in SEATS}
    for record in game["steps"][:seq - 1]:
        seen[record["seat"]].extend(record.get("cards") or [])
    pool = Counter(DECK)
    pool.subtract(game["initialHands"][me])
    others = [s for s in SEATS if s != me]
    for s in others:
        pool.subtract(seen[s])
    assert min(pool.values()) >= 0
    stock = list(pool.elements())
    rng = random.Random(seed)
    for _ in range(samples):
        rng.shuffle(stock)
        start = 0
        hands = {me: game["initialHands"][me]}
        for s in others:
            end = start + 27 - len(seen[s])
            hands[s] = seen[s] + stock[start:end]
            start = end
        assert start == len(stock)
        yield hands


class Branch:
    def __init__(self, game, opponent):
        self.agents = {s: Agent(float("inf"), "danlm" if s in game["mySeats"] else opponent)
                       for s in SEATS}
        self.number = 0
        self.prefix = [recorded_action(row) for row in game["steps"]]

    def first(self, hands, seq, move):
        self.number += 1
        state = ReplayState(hands)
        forced = {"action": "play", "cards": move.split()} if move else {"action": "pass"}
        for action in [*self.prefix[:seq - 1], forced]:
            req = dict(state.request(), game_no=self.number)
            observed_action(req, self.agents[state.seat], action)
            state.advance(action)
        while not state.finished:
            req = dict(state.request(), game_no=self.number)
            trace = {}
            action = self.agents[state.seat].act(req, trace)
            if trace.get("fallback_reason") or trace.get("truncated") or trace.get("generation_budget_reached"):
                raise RuntimeError(f"Unexpected fallback or timeout at {state.seq}")
            state.advance(action)
        return state.finished[0]


def paired_trial(branch, seq, alternatives, deals):
    original, alternate = alternatives
    rows = [(branch.first(hands, seq, original), branch.first(hands, seq, alternate)) for hands in deals]
    changed = [int(b in "SN") - int(a in "SN") for a, b in rows]
    return {"seq": seq, "samples": len(rows), "original": original or "pass", "alternate": alternate or "pass",
            "original_firsts": sum(a in "SN" for a, _ in rows),
            "alternate_firsts": sum(b in "SN" for _, b in rows),
            "gained": changed.count(1), "lost": changed.count(-1), "seats": rows}


def check_free_lead(source):
    """Game 3: test the prior that a player with a full house would go out."""
    game = get_game(source, "GAME-573b3d4cce794409")
    # sample_hands appends the unseen remainder after each seat's public plays.
    deals = sample_hands(game, 59, 128, 192230)
    plausible = (hands for hands in deals if not any(m.n == 2 for m in generate(hands["W"][-2:])))
    trial = paired_trial(Branch(game, "danlm"), 59, ["", "C9 D9 H9 S9"], plausible)
    return dict(trial, game_id=game["gameId"], seed=192230, draws=128,
                condition="West chose to lead three eights from five. Exclude a playable last pair.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--seed", type=int, default=493512)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    game = get_game(args.source)
    report = {"game_id": GAME_ID, "seed": args.seed, "hash_seed": os.getenv("PYTHONHASHSEED"),
              "samples_per_comparison": args.samples, "policy_sha256": sha256((ROOT / "danlm_policy.py").read_bytes()).hexdigest(),
              "design": "SN uses current DanLM, EW uses the given profile. Force one move after the public prefix. "
                        "Hidden deals preserve the actor's hand and public plays, no weighting for prior choices.",
              "fixed_deal_first_seat": {}, "paired_hidden_deals": {}}
    report["game3_free_lead"] = check_free_lead(args.source)
    for opponent, sequences in {"danlm": [27, 35], "greedy": [27], "balanced": [35]}.items():
        branch = Branch(game, opponent)
        fixed = {seq: {move or "pass": branch.first(game["initialHands"], seq, move)
                       for move in moves} for seq, moves in BRANCHES.items()}
        print(opponent, fixed, flush=True)
        report["fixed_deal_first_seat"][opponent] = fixed
        for seq in sequences:
            trial = paired_trial(branch, seq, BRANCHES[seq], sample_hands(game, seq, args.samples, args.seed))
            print(opponent, {k: v for k, v in trial.items() if k != "seats"}, flush=True)
            report["paired_hidden_deals"].setdefault(str(seq), {})[opponent] = trial
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
