"""Compare two decisions from DEBUG 3 against alternative hidden deals."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

from debug1_branches import ReplayState, ROOT, rollout
from third_branches import original_continuation
from rules import DECK, table_target


CHOICES = {61: {"H10": "H10", "RJ": "RJ"},
           63: {"CA": "CA", "bomb9": "C9 D9 H9 S9", "pass": ""}}


def read_game(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return next(g for m in data["matches"] for g in m["games"]
                if g["gameId"] == "GAME-573b3d4cce794409")


def position(game, seq):
    state = ReplayState(game["initialHands"])
    prefix = []
    played = {s: [] for s in state.hands}
    for row in game["steps"][:seq - 1]:
        action = {"action": "pass"}
        if row["action"] == "play":
            move, _ = table_target([row])
            action = move.response()
            played[state.seat].extend(move.cards)
        prefix.append(action if action["action"] == "play" else None)
        assert state.seq == row["seq"] and state.seat == row["seat"]
        state.advance(action)
    known = Counter(state.hands[state.seat])
    for cards in played.values():
        known.update(cards)
    stock = Counter(DECK)
    stock.subtract(known)
    assert min(stock.values()) >= 0
    return state, prefix, played, list(stock.elements())


def assignments(state, pool, samples):
    if state.seq == 63:
        assert state.seat == "N"
        counts = Counter(pool)
        for s in sorted(counts):
            for w in sorted(counts):
                weight = counts[s] * (counts[w] - int(s == w))
                if weight:
                    east = list((counts - Counter([s, w])).elements())
                    yield {"W": [w], "E": east, "S": [s]}, weight
    else:
        rng = random.Random(20261213)
        seen = set()
        while len(seen) < samples:
            cards = rng.sample(pool, len(pool))
            n = len(state.hands["N"])
            signature = (tuple(sorted(cards[:n])), cards[-1])
            if signature in seen:
                continue
            seen.add(signature)
            yield {"N": cards[:n], "W": cards[-1:], "E": cards[n:-1]}, 1


def result(initial, prefix, seq, foe):
    fixture = {"initial_hands": initial, "actions": prefix}
    return {label: rollout(fixture, seq, move, "danlm", foe)
            for label, move in CHOICES[seq].items()}


def compare(game, seq, samples):
    state, prefix, played, pool = position(game, seq)
    actual = {foe: result(game["initialHands"], prefix, seq, foe)
              for foe in ("danlm", "greedy", "balanced")}
    print(seq, "actual", {foe: {k:v["score_SN_EW"] for k,v in r.items()} for foe,r in actual.items()},flush=True)
    rows = []
    for hidden, weight in assignments(state, pool, samples):
        initial = {s: played[s] + hidden[s] for s in hidden}
        initial[state.seat] = played[state.seat] + state.hands[state.seat]
        res = result(initial, prefix, seq, "danlm")
        scores = {k: v["score_SN_EW"][0] - v["score_SN_EW"][1] for k,v in res.items()}
        rows.append({"weight":weight, "net":scores, "W":hidden["W"],
                     "S" if seq == 63 else "N": hidden["S" if seq == 63 else "N"]})
    total = sum(r["weight"] for r in rows)
    summary = {k: {"SN_first":sum(r["weight"] for r in rows if r["net"][k] > 0),
                   "SN_net":sum(r["weight"] * r["net"][k] for r in rows)} for k in CHOICES[seq]}
    print(seq,total,summary,flush=True)
    return {"actual":actual,"total":total,"summary":summary,"samples":rows}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    game=read_game(args.export)
    output={"game_id":game["gameId"], "seed":20261213,
            "policy_sha256":sha256((ROOT/"danlm_policy.py").read_bytes()).hexdigest(),
            "design":"Legal actual prefix, uniform hidden physical cards, self-play continuations; 61 sampled, 63 exact."}
    output["two_player_finish_proof"] = False
    output["optimize_head"] = False
    with original_continuation():
        for seq in (61,63):
            output[str(seq)] = compare(game,seq,args.samples)
            args.output.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
