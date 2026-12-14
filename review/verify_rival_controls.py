"""Decompose a paired score margin using old-vs-old controls for changed deals."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review.compare_rival import deal, game, setup


def verify(path):
    data = json.loads(path.read_bytes())
    if (not data["complete"] or data["mirror"] or data["hash_seed"] != os.getenv("PYTHONHASHSEED")
            or any(sha256((ROOT / key).read_bytes()).hexdigest() != value
                   for key, value in data["source_sha256"].items())):
        raise ValueError("Check report completeness, source revision and PYTHONHASHSEED")
    setup()
    score = heads = 0
    changed = []
    for record in data["results"]:
        seed = record["seed"]
        games = record["games"]
        if record["first_difference"] is None and not any(g["overrides"] for g in games):
            if games[0]["finishers"] != games[1]["finishers"]:
                raise ValueError(f"Unexpected control mismatch: {seed}")
            winner = games[0]["first"]
            points = games[0]["points"] + games[0]["baseline_points"]
        else:
            control, _ = game(deal(seed), 1_000_001 + 2 * seed, "SN", True)
            winner = control["first"]
            points = control["points"] + control["baseline_points"]
            if any(not g["overrides"] and g["finishers"] != control["finishers"] for g in games):
                raise ValueError(f"Unmodified trajectory differed from control: {seed}")
            # An override may agree with the old proven-first shortcut.
            changed.append(dict(seed=seed, first_difference=record["first_difference"],
                                control_first=winner, control_points=points,
                                candidate_delta=sum(g["points"] for g in games) - points,
                                opponent_delta=sum(g["baseline_points"] for g in games) - points))
        score += points
        heads += sum(winner in g["side"] for g in games)
    summary = data["summary"]
    return dict(source=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                control_points_per_side=score, control_firsts_per_side=heads,
                candidate_delta=summary["candidate_points"] - score,
                opponent_delta=summary["baseline_points"] - score,
                rechecked_deals=changed)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=directory / "compare_rival_validation.json")
    parser.add_argument("--output", type=Path, default=directory / "rival_controls.json")
    args = parser.parse_args()
    result = verify(args.report)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in result.items() if k != "changed_deals"})
