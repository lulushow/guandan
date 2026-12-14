"""Compare passing and bombing at North's 59th decision in DEBUG game 2."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from contextlib import contextmanager
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

import debug1_branches
from debug1_branches import ReplayState, rollout, ROOT
from rules import DECK, SEATS


BRANCH = 59
CHOICES = {"pass": "", "four_eights": "C8 D8 H8 H8",
           "888QQ": "C8 H8 H8 CQ SQ", "888KK": "C8 H8 H8 DK HK"}
HERE = Path(__file__).resolve().parent
BASELINE = {"agent.py": "3d924d9790ddec613c6c8d95178215b4db629157f9d5a6a3f4047029713746bc",
            "danlm_policy.py": "7013f6035f869eca88ff857296e46c4fc13e058e984c30b7c237c9c97fc68105"}


@contextmanager
def baseline_policy():
    """Use the two deployed source files; validate them before executing either one."""
    if all(sha256((ROOT / name).read_bytes()).hexdigest() == checksum
           for name, checksum in BASELINE.items()):
        yield
        return
    with tarfile.open(ROOT / "guandan-update-20261212.tar.gz") as archive:
        files = {name: archive.extractfile(name).read() for name in BASELINE}
    if any(sha256(files[n]).hexdigest() != h for n, h in BASELINE.items()):
        raise ValueError("Deployment archive does not contain the expected baseline sources")
    modules = {}
    for name, source in files.items():
        module = ModuleType(Path(name).stem)
        module.__file__ = str(ROOT / name)
        exec(compile(source, module.__file__, "exec"), module.__dict__)
        modules[module.__name__] = module
    with patch.dict(sys.modules, modules), patch.object(debug1_branches, "Agent", modules["agent"].Agent):
        yield


def read_position():
    match = json.loads((HERE / "debug2_replay.json").read_text(encoding="utf-8"))
    initial = match["initial_hands"]
    state = ReplayState(initial)
    played = {seat: [] for seat in SEATS}
    prefix = match["actions"][:BRANCH - 1]
    for index, move in enumerate(prefix):
        assert state.seat == match["seats"][index]
        if move:
            played[state.seat].extend(move["cards"])
        state.advance(dict(move, action="play") if move else {"action": "pass"})
    assert (state.seat, state.seq) == ("N", BRANCH)
    # Build North's unknown pool from a public deck and North's own hand. A
    # sampled counterfactual never reads the actual cards held by E, W or S.
    unknown = Counter(DECK)
    unknown.subtract(state.hands["N"])
    for cards in played.values():
        unknown.subtract(cards)
    assert min(unknown.values()) >= 0
    counts = {seat: 27 - len(cards) for seat, cards in played.items()}
    assert counts == {"S": 1, "E": 1, "N": 9, "W": 17}
    return initial, prefix, played, list(unknown.elements()), match["metadata"]["game_id"]


def branches(initial, prefix, opponent, choices=CHOICES):
    fixture = {"initial_hands": initial, "actions": prefix}
    return {key: rollout(fixture, BRANCH, move, "danlm", opponent)
            for key, move in choices.items()}


def exhaustive():
    initial, prefix, played, pool, game_id = read_position()
    counts = Counter(pool)
    choices = {k: CHOICES[k] for k in ("pass", "four_eights")}
    summary = {k: {"SN_first": 0, "SN_net_sum": 0} for k in choices}
    comparisons = {"better": 0, "equal": 0, "worse": 0}
    rows = []
    for south in sorted(counts):
        for east in sorted(counts):
            weight = counts[south] * (counts[east] - (south == east))
            if not weight:
                continue
            west = list((counts - Counter([south, east])).elements())
            deal = {"N": initial["N"], "S": played["S"] + [south],
                    "E": played["E"] + [east], "W": played["W"] + west}
            result = branches(deal, prefix, "danlm", choices)
            scores = {}
            for k, branch in result.items():
                own, opp = branch["score_SN_EW"]
                scores[k] = own - opp
                summary[k]["SN_first"] += weight * (own > 0)
                summary[k]["SN_net_sum"] += weight * (own - opp)
            diff = scores["four_eights"] - scores["pass"]
            comparisons["better" if diff > 0 else "worse" if diff < 0 else "equal"] += weight
            rows.append({"S_single": south, "E_single": east, "weight": weight, "net": scores})
    assert sum(comparisons.values()) == len(pool) * (len(pool) - 1) == 342
    return {"game_id": game_id, "step": BRANCH, "baseline": BASELINE,
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "policy": "All seats use baseline DanLM; enumerate physical allocations consistent "
            "with public cards, North's hand and remaining counts, without choice-likelihood weights.",
            "unique_pairs": len(rows), "physical_allocations": sum(comparisons.values()),
            "summary": summary, "bomb_vs_pass": comparisons, "rows": rows}


def run(samples, seed):
    initial, prefix, played, pool, game_id = read_position()
    actual = {profile: branches(initial, prefix, profile)
              for profile in ("danlm", "balanced", "greedy")}
    rng = random.Random(seed)
    rows = []
    for _ in range(samples):
        # Draw physical cards without replacement within a deal. Each pair of
        # branches shares exactly the same assignment; deals are independent.
        unknown = pool.copy()
        rng.shuffle(unknown)
        deal = {"N": initial["N"], "S": played["S"] + unknown[:1],
                "E": played["E"] + unknown[1:2], "W": played["W"] + unknown[2:]}
        result = branches(deal, prefix, "danlm")
        scores = {k: r["score_SN_EW"][0] - r["score_SN_EW"][1] for k, r in result.items()}
        rows.append({"S_single": unknown[0], "E_single": unknown[1], "net": scores})
    diffs = [r["net"]["four_eights"] - r["net"]["pass"] for r in rows]
    summary = {k: {"SN_first": sum(r["net"][k] > 0 for r in rows),
                   "SN_net_sum": sum(r["net"][k] for r in rows)} for k in CHOICES}
    source_hashes = dict(BASELINE)
    source_hashes.update({p: sha256((ROOT / p).read_bytes()).hexdigest()
                          for p in ("rules.py", "danlm_history.py")})
    return {"game_id": game_id, "step": BRANCH, "samples": samples, "seed": seed,
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "continuation_sources_sha256": source_hashes,
            "fixed_deal": actual, "draw_policy": "Uniform physical unseen cards at step 59, "
            "seat capacities and legal prefix fixed; no likelihood weighting of earlier choices.",
            "sample_continuation": "All four seats use DanLM with private observations",
            "sample_summary": summary, "bomb_vs_pass": {"better": sum(d > 0 for d in diffs),
            "equal": diffs.count(0), "worse": sum(d < 0 for d in diffs)}, "sample_rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exhaustive", action="store_true", help="Compare pass and bomb on every hidden deal")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    with baseline_policy():
        result = exhaustive() if args.exhaustive else run(args.samples, args.seed)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.exhaustive:
        print(json.dumps(result["summary"]), json.dumps(result["bomb_vs_pass"]))
    else:
        print(json.dumps({p: {k: r["score_SN_EW"] for k, r in v.items()}
                          for p, v in result["fixed_deal"].items()}))
        print(json.dumps(result["sample_summary"]), json.dumps(result["bomb_vs_pass"]))
