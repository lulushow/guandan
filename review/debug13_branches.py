"""Separate actual DEBUG 12/13 outcomes from isolated local action substitutions."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import team_branches as sim
from review.replay_export import recorded_action, signature
from rules import classify, validate


EXPORT = ROOT / "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-141609"
FOUR_J = "CJ CJ DJ HJ"
# Each alternative must be legal on the actor's own hand and current table.
CASES = (
    (13, 63, [FOUR_J]),  # Opportunity to cover partner with one card left.
    (13, 51, [FOUR_J]),
    (13, 55, [FOUR_J]),
    (13, 31, [FOUR_J]),
    (13, 3, ["D2 S2 S2 C10 D10", "D2 S2 S2 H4 S4"]),
    (13, 7, ["H4 S5 D6 C7 D8", "H8 S8"]),
    (13, 29, ["H9 H10 SJ SQ SK"]),
    (12, 63, [""]),
    (12, 71, ["CJ CJ DJ SJ"]),
)


def fingerprint():
    files = sim.team.fingerprints()
    for name in ("bomb_belief.py", "review/team_branches.py", "review/mc_debug10_branches.py",
                 "review/debug13_branches.py"):
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def start(game, step):
    state = sim.ReplayState(game["initialHands"])
    if game["firstSeat"] != state.seat or set(game["mySeats"]) != set(sim.SIDE):
        raise ValueError("Wrong opening or team")
    prefix = []
    for row in game["steps"][:step-1]:
        action = recorded_action(row)
        prefix.append((row["seat"], action))
        state.advance(action)
    if state.finished or state.seq != step or state.seat not in sim.SIDE:
        raise ValueError("Expected a decision by our team before first place")
    return state, prefix


def verify_path(initial, prefix, root, path):
    """Independently reapply only the simulated actions after the public prefix."""
    state = sim.ReplayState(initial)
    for _, action in prefix:
        state.advance(action)
    if path["turns"][0]["action"] != root:
        raise ValueError("Wrong intervention")
    for row in path["turns"]:
        if (row["step"], row["seat"], row["owner"]) != (state.seq, state.seat, state.owner):
            raise ValueError("Simulated turn mismatch")
        state.advance(row["action"])
    if state.finished != path["finishers"] or state.score() != (path["points"], path["against"]):
        raise ValueError("Simulated result mismatch")


def summarize(paths):
    return dict(heads=sum(p["head"] for p in paths),
                points=sum(p["points"] for p in paths), against=sum(p["against"] for p in paths),
                control=sum(p["control"]["ours"] for p in paths),
                continued=sum(p["exchange"]["continuation"] for p in paths),
                partner_first=sum(p["exchange"]["partner_first"] for p in paths))


def compare(template, game, step, options):
    state, prefix = start(game, step)
    actual = recorded_action(game["steps"][step-1])
    actions = [actual] + [classify(text.split()).response() if text else {"action": "pass"} for text in options]
    for i, action in enumerate(actions):
        if (validate(state.hands[state.seat], action, state.target)
                or any(signature(action) == signature(x) for x in actions[:i])):
            raise ValueError("Illegal or redundant forced action")
    no = game["gameNo"]
    rows = []
    for i, action in enumerate(actions):
        paths = []
        for opponent in sim.OPPONENTS:
            # Neither branch receives the real suffix. Dealer cards are
            # confined to ReplayState, each policy sees one seat's request.
            path = sim.branch(template, no, game["initialHands"], prefix, state.seat, action, opponent)
            verify_path(game["initialHands"], prefix, action, path)
            paths.append(dict(opponent=opponent, **path))
        row = dict(root=action, recorded_root=i == 0, summary=summarize(paths), simulations=paths)
        if i:
            old = rows[0]["simulations"]
            row["paired_head_gain"] = sum(b["head"] and not a["head"] for a, b in zip(old, paths))
            row["paired_head_loss"] = sum(a["head"] and not b["head"] for a, b in zip(old, paths))
        rows.append(row)
        print(no, step, action.get("cards", "pass"), row["summary"], flush=True)
    return dict(game=no, step=step, seat=state.seat, owner=state.owner,
                public_counts={s:len(h) for s,h in state.hands.items()},
                prefix_sha256=sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest(),
                branches=rows)


def run(directory=EXPORT):
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Use PYTHONHASHSEED=0")
    source = fingerprint()
    digest = sha256((directory / "matches.json").read_bytes()).hexdigest()
    games = {g["gameNo"]:g for g in sim.load_games(directory, [12, 13])}
    import torch
    torch.set_num_threads(1)
    template = sim.Agent(.85, "danlm")
    model = sim.players(template, 12, "danlm")["S"].model
    priors = {k:[n for n, _ in getattr(model, k).games] for k in sim.team.PROFILES}
    cases = [compare(template, games[no], step, moves) for no, step, moves in CASES]
    if sha256((directory / "matches.json").read_bytes()).hexdigest() != digest:
        raise RuntimeError("Recorded input changed")
    results = []
    for no, g in games.items():
        first = next(r for r in g["steps"] if not r["handCountAfter"][r["seat"]])
        results.append(dict(game=no, points=g["result"]["myPoints"], against=g["result"]["opponentPoints"],
                            first=first["seat"], first_exit_step=first["seq"], steps=len(g["steps"]),
                            ranks=g["ranks"], end_reason=g["endReason"]))
    return dict(actual_results=results, simulations=cases, prior_games=priors, budget_seconds=.85,
                calibrated=model.rollout_opponent.calibrate_bombs, hash_seed=0, source_sha256=source,
                files_changed_during_run=[k for k,v in fingerprint().items() if source.get(k) != v],
                matches_sha256=digest, protocol=[
                    "Only actual_results describe final outcomes on the platform. Every branch including the recorded root uses simulated continuations.",
                    "Each intervention uses the real public prefix before that exact step. Other interventions do not carry forward.",
                    "Separate S/N agents use the same team policy. E/W use DanLM without MC, greedy or balanced. The simulation checks every decision against the actor's hand and verifies DanLM's public history.",
                    "Control means our team owns the next free lead or exits earlier. Continued means retaining it through a second exchange.",
                    "The three opponent policies share each deal. These are selected retrospective tests, not independent win-rate estimates."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.export), indent=2, allow_nan=False) + "\n", encoding="utf-8")
