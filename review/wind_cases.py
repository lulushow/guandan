"""Regression replay of selected v5 first divergences after a partner finished."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_team as team
from review.evaluate_head import deal
from rules import PARTNER


SOURCE = ROOT / "review/team_validation.json"
OUTPUT = ROOT / "review/wind_cases.json"


def eligible(d):
    return bool(d and d["owner"] == PARTNER[d["seat"]] and d["partner_left"] == 0
                and d["baseline"]["action"]["action"] == "pass"
                and d["candidate"]["action"]["action"] == "play")


def prefix_signature(searches, step):
    # The saved v5 report contains search summaries and applied actions only.
    fields = ("step", "seat", "team", "mode", "status", "samples", "candidates", "changed", "applied", "action")
    return [[s.get(k) for k in fields] for s in searches if s["step"] < step]


def replay(record):
    seed, d = record["seed"], record["divergence"]
    step, seat = d["step"], d["seat"]
    saved, = [g for g in record["games"] if seat in g["side"]]
    other, = [g for g in record["games"] if seat not in g["side"]]
    side = saved["side"]
    hands, number = deal(seed), 1_000_001 + seed
    result, turns, details, _ = team.game(hands, number, side, False)
    reverse, rev_turns, rev_details, _ = team.game(hands, number, other["side"], False)
    index = step - 1
    first_difference = next((i + 1 for i, (a, b) in enumerate(zip(details, rev_details))
                             if a["action"] != b["action"] or turns[i].seat != rev_turns[i].seat), None)
    if first_difference is None and len(details) != len(rev_details):
        raise ValueError(f"Different lengths without divergence at {seed}")
    if min(len(details), len(rev_details)) < step:
        raise ValueError(f"Did not reach step {step} at {seed}")
    t = turns[index]
    checks = dict(
        no_earlier_difference=first_difference is None or first_difference >= step,
        saved_context=(seat == t.seat and d["owner"] == t.owner and t.owner_out and not t.mate_left
                       and details[index]["sizes"] == d["candidate"]["sizes"] == d["baseline"]["sizes"]),
        first_wind_opportunity=not any(u.owner == PARTNER[u.seat] and u.owner_out for u in turns[:index]),
        previous_action=rev_details[index]["action"] == d["baseline"]["action"],
        search_prefix=prefix_signature(saved["searches"], step) == prefix_signature(result["searches"], step),
        reverse_search_prefix=prefix_signature(other["searches"], step) == prefix_signature(reverse["searches"], step),
        clean=not result["issues"] and not reverse["issues"])
    # A pass here is not sufficient: another rival may still take the trick.
    k = next(j for j in range(index, len(turns)) if turns[j].played)
    received = checks["saved_context"] and turns[k].seat == seat and turns[k].owner is None
    return dict(seed=seed, side=side, step=step, seat=seat, partner=d["owner"], checks=checks,
                v6_first_divergence=first_difference,
                v5=dict(action=d["candidate"]["action"], points=saved["points"], against=saved["baseline_points"],
                        finishers=saved["finishers"], received=False),
                saved_reverse=dict(action=d["baseline"]["action"], points=other["baseline_points"],
                                    against=other["points"]),
                v6=dict(action=details[index]["action"], reason=details[index]["reason"],
                        points=result["points"], against=result["baseline_points"], finishers=result["finishers"],
                        received=received, next_play=dict(step=k+1, seat=turns[k].seat, free=turns[k].owner is None,
                                                        action=details[k]["action"])),
                reverse=dict(action=rev_details[index]["action"], points=reverse["baseline_points"],
                             against=reverse["points"]))


def run():
    raw = SOURCE.read_bytes()
    source = json.loads(raw)
    if (not source["complete"] or source["mirror"] or source["budget_seconds"] != .85
            or source["hash_seed"] != "0" or os.getenv("PYTHONHASHSEED") != "0"):
        raise ValueError("Expected completed 0.85-second v5 comparison with PYTHONHASHSEED=0")
    hashes = team.fingerprints()
    changed = sorted(k for k in hashes.keys() | source["source_sha256"].keys()
                     if hashes.get(k) != source["source_sha256"].get(k))
    selected = [r for r in source["results"] if eligible(r["divergence"])]
    if not selected:
        raise ValueError("No eligible divergences")
    team.setup(.85)
    rows = []
    for record in selected:
        case = replay(record)
        print(case["seed"], case["checks"], case["v6"], flush=True)
        rows.append(case)
    if hashes != team.fingerprints() or raw != SOURCE.read_bytes():
        raise ValueError("Inputs changed during replay")
    summary = dict(cases=len(rows), verified=sum(all(r["checks"].values()) for r in rows),
                   passes=sum(r["v6"]["action"]["action"] == "pass" for r in rows),
                   received=sum(r["v6"]["received"] for r in rows))
    for policy in ("v5", "v6", "saved_reverse", "reverse"):
        summary[policy] = {key: sum(r[policy][key] for r in rows) for key in ("points", "against")}
    return dict(input=SOURCE.name, input_sha256=sha256(raw).hexdigest(), source_sha256=hashes,
                changed_files=changed, hash_seed=0, budget_seconds=.85, validation_pairs=len(source["results"]),
                protocol=[
                    "Selected from v5 first divergences where a teammate had gone out and baseline passed "
                    "but v5 overcalled. These targeted regressions are not an independent test.",
                    "Both v6 side assignments are replayed. Compare every earlier action between them, "
                    "and compare both available v5 search prefixes and saved turn context. The archive "
                    "does not contain every earlier v5 action.",
                    "All scores use the selected actor's team perspective. Reverse places the baseline on "
                    "that team. Wind requires the very next non-pass action to be that actor's free lead."],
                summary=summary, cases=rows)


if __name__ == "__main__":
    data = run()
    OUTPUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(data["summary"])
