"""Recompute DanLM's rankings for the first DEBUG game from the platform replay."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from danlm_policy import CHECKPOINT, DanLMPolicy
from review.debug1_branches import ReplayState
from rules import DECK, SEATS, beats, generate, table_target


FOCUS = {37, 41, 45, 47}


def action_key(response):
    """Ignore display order while preserving the cards and wildcard declaration."""
    return (response["action"], tuple(sorted(response.get("cards", []))),
            tuple(sorted(response.get("wildcard", {}).items())))


def recompute(fixture):
    hands = fixture["initial_hands"]
    deck = Counter(card for seat in SEATS for card in hands[seat])
    if deck != Counter(DECK) or any(len(hands[s]) != 27 for s in SEATS):
        raise ValueError("Incomplete or invalid initial deal")
    state = ReplayState(hands)
    policies = {seat: DanLMPolicy() for seat in ("S", "N")}
    public = []
    checks = []
    rankings = {}
    for seq, item in enumerate(fixture["actions"], 1):
        actual = {"action": "play", **item} if item else {"action": "pass"}
        req = state.request()
        seat = req["seat"]
        assert req["seq"] == seq
        if seat in policies:
            policy = policies[seat]
            target, _ = table_target(req["current_trick"])
            moves = [m for m in generate(req["hand"]) if beats(m, target)]
            can_pass = target is not None
            # Keep the normal policy's feature encoding, 64-move batches and argmax.
            # The local replay lets every generated candidate finish scoring.
            q_values = []

            def record_scores(module, inputs, output):
                q_values.extend(output.flatten().tolist())

            trace = {}
            with policy.net.q_head.register_forward_hook(record_scores):
                selected = policy.choose(req, moves, can_pass, float("inf"), trace)
            observed = [(e.seat, action_key(e.response), e.finished)
                        for e in policy.history.events]
            if observed != public:
                raise ValueError(f"Seat {seat} has an incomplete or different history at {seq}")
            matched = action_key(selected) == action_key(actual)
            checks.append({"seq": seq, "seat": seat, "matches_cards": matched,
                           "recorded": actual, "recomputed": selected})
            if seq in FOCUS:
                responses = ([{"action": "pass"}] if can_pass else []) + [m.response() for m in moves]
                if len(responses) != len(q_values) or not q_values:
                    raise ValueError(f"Incomplete ranking at {seq}")
                ranked = sorted(zip(responses, q_values), key=lambda x: -x[1])
                assert action_key(ranked[0][0]) == action_key(selected)
                rankings[seq] = {
                    "seat": seat, "hand": req["hand"], "history_events": len(observed),
                    "history_tokens": trace["history_tokens"], "actual": actual,
                    "candidates": [{"rank": rank, "response": response, "q": q}
                                   for rank, (response, q) in enumerate(ranked, 1)]
                }
            # Continue along the actual deal even if a recomputed choice differed.
            policy.history.remember(actual)
        finished = len(actual.get("cards", [])) == len(req["hand"])
        public.append((seat, action_key(actual), finished))
        state.advance(actual)
    if not state.over:
        raise ValueError("Fixture ended before game settlement")
    checkpoint_sha256 = sha256(CHECKPOINT.read_bytes()).hexdigest()
    return {"fixture": "debug1_replay.json", "steps": len(public),
            "indirectly_reconstructed_steps": fixture["metadata"]["indirectly_reconstructed_steps"],
            "checkpoint_sha256": checkpoint_sha256, "score_SN_EW": list(state.score()),
            "seats_that_finished": state.finished, "own_decisions": len(checks),
            "matched": sum(c["matches_cards"] for c in checks),
            "checks": checks, "rankings": rankings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the complete comparison as JSON")
    args = parser.parse_args()
    fixture_path = Path(__file__).with_name("debug1_replay.json")
    report = recompute(json.loads(fixture_path.read_text(encoding="utf-8")))
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Matched {report['matched']}/{report['own_decisions']} own decisions through step {report['steps']}.")
    for seq, row in report["rankings"].items():
        print(f"Step {seq}, {row['seat']}, {row['history_events']} prior events")
        for entry in row["candidates"]:
            cards = " ".join(entry["response"].get("cards", ["pass"]))
            print(f"  {entry['rank']:2d} {entry['q']:+.5f}  {cards}")


if __name__ == "__main__":
    main()
