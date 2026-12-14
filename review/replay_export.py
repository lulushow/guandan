"""Replay official arena-match-export/1.0 actions and audit the current local policy."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Agent
from review.debug1_branches import ReplayState
from rules import DECK, beats, generate, table_target


def export_folder(directory):
    """Windows ZIP extraction may wrap the export in a folder with the same name."""
    inner = directory / directory.name
    if not (directory / "manifest.json").exists() and (inner / "manifest.json").is_file():
        return inner
    return directory


def read_matches(path):
    directory = export_folder(path) if path.is_dir() else path.parent
    if not path.is_dir() and path.name != "matches.json":
        raise ValueError("Select the export directory or its matches.json")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest["schemaVersion"] != "arena-match-export/1.0":
        raise ValueError("Unrecognized export format")
    if not manifest["selection"]["includeSteps"]:
        raise ValueError("Re-export the matches with step history enabled")
    for item in manifest["files"]:
        file = (directory / item["path"]).resolve()
        if file.parent != directory.resolve():
            raise ValueError("Unexpected path in the export manifest")
        content = file.read_bytes()
        if len(content) != item["bytes"] or sha256(content).hexdigest() != item["sha256"]:
            raise ValueError(f"Export checksum mismatch: {file.name}")
    return json.loads((directory / "matches.json").read_text(encoding="utf-8-sig"))["matches"]


def read_export(path):
    return [game for match in read_matches(path) for game in match["games"]]


def recorded_action(row):
    if row["action"] == "pass":
        return {"action": "pass"}
    if row["action"] != "play":
        raise ValueError(f"Unrecognized action at step {row['seq']}")
    # The export can store declared wildcards after the physical cards of a sequence.
    move, _ = table_target([row])
    if move is None or move.kind != row["cardType"]:
        raise ValueError(f"Unrecognized declared play at step {row['seq']}")
    return move.response()


def signature(action):
    return (action["action"], Counter(action.get("cards", [])), action.get("wildcard"))


def baseline_decision(state, action, our_seats, counts):
    """Post-match only. Never feed any opponent hand into a live policy."""
    hand = state.hands[state.seat]
    responding_to_us = not state.finished and state.target is not None and state.owner in our_seats
    if not responding_to_us and len(hand) > 10:
        return
    moves = [move for move in generate(hand) if beats(move, state.target)]
    if any(move.n == len(hand) for move in moves):
        counts["finish_available"] += 1
        counts["finish_taken"] += int(len(action.get("cards", ())) == len(hand))
    if not responding_to_us or not moves:
        return
    category = "ordinary_available" if any(m.tier == 1 for m in moves) else "bomb_only"
    counts[category] += 1
    counts[category + "_passed"] += int(action["action"] == "pass")


def audit(game):
    initial = game["initialHands"]
    if Counter(card for hand in initial.values() for card in hand) != Counter(DECK):
        raise ValueError("The initial hands do not form the competition deck")
    if str(game["level"]) != "2" or any(len(hand) != 27 for hand in initial.values()):
        raise ValueError("This agent supports two decks, level 2 and 27 cards per seat")
    state = ReplayState(initial)
    state.seat = game["firstSeat"]
    agents = {s: Agent(float("inf"), "danlm") for s in game["mySeats"]}
    decisions = []
    baseline = Counter()
    for row in game["steps"]:
        seq, seat = state.seq, state.seat
        if (seq, seat) != (row["seq"], row["seat"]) or row["handCountBefore"] != {
                s: len(h) for s, h in state.hands.items()}:
            raise ValueError(f"Unexpected seat or hand size at step {seq}")
        action = recorded_action(row)
        if seat in agents:
            req = dict(state.request(), game_no=game["gameNo"], round=game["round"],
                       stage=game["stage"])
            agent, trace = agents[seat], {}
            choice = agent.act(req, trace)
            if trace.get("truncated") or trace.get("fallback_reason"):
                raise ValueError(f"Incomplete local decision at step {seq}: {trace}")
            decisions.append({"seq": seq, "seat": seat, "observed_hand": req["hand"],
                              "actual": action, "local": choice, "source": row["source"],
                              "same_choice": signature(action) == signature(choice),
                              "candidates": trace["candidate_count"],
                              "scored_count": trace.get("scored_count"), "truncated": trace.get("truncated"),
                              "raw_top": trace["top_candidates"], "pass_q": trace["pass_q"],
                              "reason": trace["reason"], "override": trace.get("override")})
            for key in ("bomb_timing", "hand_plan", "counter_timeout", "belief", "bomb_decision",
                        "cooperation", "initiative", "head_trial", "post_bomb", "pressure", "monte_carlo", "support",
                        "continuation", "delivery", "handoff"):
                if key in trace:
                    decisions[-1][key] = trace[key]
            # Feed the recorded action back to this seat even after a mismatch.
            agent._save(action)
        elif game["kind"] == "DEBUG" and row["source"] == "AGENT":
            baseline_decision(state, action, game["mySeats"], baseline)
        state.advance(action)
        if row["handCountAfter"] != {s: len(h) for s, h in state.hands.items()}:
            raise ValueError(f"Unexpected remaining cards after step {seq}")
    expected = [r["seat"] for r in sorted(game["ranks"], key=lambda r: r["rank"])]
    if state.over and state.finished != expected[:len(state.finished)]:
        raise ValueError("Reconstructed finish order differs from the platform")
    if state.over:
        own, other = state.score()
        if game["mySide"] == "WE":
            own, other = other, own
        if [own, other] != [game["result"]["myPoints"], game["result"]["opponentPoints"]]:
            raise ValueError("Reconstructed team points differ from the platform")
    return {"game_id": game["gameId"], "game_no": game["gameNo"], "kind": game["kind"],
            "round": game["round"], "stage": game["stage"],
            "my_seats": game["mySeats"], "ranks": expected, "result": game["result"],
            "steps": len(game["steps"]), "end_reason": game["endReason"],
            "baseline": dict(baseline),
            "matched_decisions": sum(d["same_choice"] for d in decisions), "decisions": decisions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--game-id", help="Audit only this platform game ID")
    parser.add_argument("--output", type=Path, help="Save public-state action comparisons and model scores")
    args = parser.parse_args()
    games = [g for g in read_export(args.export) if not args.game_id or g["gameId"] == args.game_id]
    if not games:
        parser.error("No matching game")
    audits = [audit(g) for g in games]
    for data in audits:
        print(f"{data['game_id']}  {data['steps']} steps, rank order {' '.join(data['ranks'])}, "
              f"own/opponent points {data['result']['myPoints']}/{data['result']['opponentPoints']}, "
              f"policy matched {data['matched_decisions']}/{len(data['decisions'])} own actions")
    totals = sum((Counter(d["baseline"]) for d in audits), Counter())
    if totals:
        print("DEBUG baseline, all turns: finished when legal "
              f"{totals['finish_taken']}/{totals['finish_available']}. "
              "Before first place, passed against us with an ordinary reply "
              f"{totals['ordinary_available_passed']}/{totals['ordinary_available']}, "
              f"with only bombs {totals['bomb_only_passed']}/{totals['bomb_only']}.")
    if args.output:
        hashes = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in
                  ("agent.py", "danlm_policy.py", "danlm_history.py", "endgame.py",
                   "headrace.py", "head_threat.py", "rules.py", "opponent_model.py", "bomb_timing.py",
                   "hand_plan.py", "counter_model.py", "models/counter_choices.json",
                   "initiative.py", "cooperation.py", "hold_belief.py", "bomb_log.py",
                   "head_rollout.py", "chain_risk.py", "reserve_model.py", "models/reserve.json", "pressure.py",
                  "mc_search.py", "mc_rollout.py", "models/debug_opponents.json",
                  "mc_team.py", "rollout_opponent.py", "bomb_belief.py", "support_play.py", "continuation.py", "delivery.py", "handoff.py",
                  "models/rollout_opponent.json","recovery.py",
                  "models/DanLM_v1/dansformer_v1_best_eval.pt")
                  if (ROOT / name).is_file()}
        args.output.write_text(json.dumps({"source_sha256": hashes, "games": audits},
                                          ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
