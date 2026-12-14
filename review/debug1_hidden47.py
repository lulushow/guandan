"""Compare three North actions on hidden deals consistent with the public prefix."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from debug1_branches import ReplayState, rollout
from rules import DECK, SEATS


CHOICES = {"99": "C9 D9", "KK": "DK HK", "pass": ""}
OTHERS = ["S", "E", "W"]


def public_information(fixture):
    state = ReplayState(fixture["initial_hands"])
    played = {seat: [] for seat in SEATS}
    for action in fixture["actions"][:46]:
        if action:
            played[state.seat].extend(action["cards"])
        state.advance(dict(action, action="play") if action else {"action": "pass"})
    assert state.seq == 47 and state.seat == "N"
    known = Counter(state.hands["N"])
    for cards in played.values():
        known.update(cards)
    unknown = Counter(DECK)
    unknown.subtract(known)
    assert min(unknown.values()) >= 0
    return played, state.hands["N"], list(unknown.elements())


def compare(fixture, samples, seed):
    played, north, pool = public_information(fixture)
    rng = random.Random(seed)
    seen = set()
    rows = []
    while len(rows) < samples:
        shuffled = pool.copy()
        rng.shuffle(shuffled)
        initial = {"N": played["N"] + north}
        start = 0
        for seat in OTHERS:
            stop = start + 27 - len(played[seat])
            initial[seat] = played[seat] + shuffled[start:stop]
            start = stop
        assert start == len(pool)
        signature = tuple(tuple(sorted(initial[seat])) for seat in OTHERS)
        if signature in seen:
            continue
        seen.add(signature)
        # rollout replays and validates the entire actual prefix before forcing the action.
        deal = {"initial_hands": initial, "actions": fixture["actions"][:46]}
        scores = {}
        for label, move in CHOICES.items():
            result = rollout(deal, 47, move, "danlm")
            own, opposing = result["score_SN_EW"]
            scores[label] = own - opposing
        rows.append(scores)
    summary = {label: {"SN_first": sum(row[label] > 0 for row in rows),
                       "sum_net": sum(row[label] for row in rows)}
               for label in CHOICES}
    differences = [row["pass"] - row["99"] for row in rows]
    return {"seed": seed, "samples": len(rows), "sequence": 47, "seat": "N",
            "profile_all_seats": "danlm", "north_hand": north,
            "remaining_counts": {s: 27 - len(played[s]) for s in SEATS},
            "sampling": "Uniform shuffle of remaining physical cards among S,E,W with fixed seat counts and validated real prefix; no weighting by likelihood of past actions.",
            "summary": summary, "pass_vs_99": {"better": sum(d > 0 for d in differences),
            "equal": differences.count(0), "worse": sum(d < 0 for d in differences)},
            "per_sample_net_SN_minus_EW": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    fixture = json.loads(Path(__file__).with_name("debug1_replay.json").read_text(encoding="utf-8"))
    report = compare(fixture, args.samples, args.seed)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_sample_net_SN_minus_EW"}))
