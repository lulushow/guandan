"""Replay only sensitivity vetoes. Force one alternative, then resume the control policy."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import delivery_trials as trials
from review.debug1_branches import ReplayState, observed_action
from rules import PARTNER


SOURCE = Path(__file__).with_name("delivery_test.json")


def vetoes(report):
    chosen = {}
    for row in report["results"]:
        for case in row["cases"]:
            for log in case["delivery"]:
                tr, step = log["trace"], log["step"]
                if tr["reason"] != "sensitive" or step > case["new"]["last_trick_step"]:
                    continue
                key = row["seed"], step
                values = row, case, log
                if key in chosen and chosen[key][2]["trace"]["verification"] != tr["verification"]:
                    raise ValueError("Conflicting veto at the same seed and step")
                chosen[key] = values
    return list(chosen.values())


def evaluate(row, case, log, stats):
    seed, step, actor = row["seed"], log["step"], log["seat"]
    number, tr = seed + 1_000_001, log["trace"]
    prefix, saved = row["baseline_path"][:step-1], row["baseline_path"][step-1:]
    control, forced = [c["action"] for c in tr["verification"]["candidates"]]
    if (control != saved[0]["action"] or control != log["action"] or forced == control
            or case["divergence"] or tr["applied"] or actor != case["seat"]):
        raise ValueError("Expected unchanged control and one distinct rejected alternative")
    agents, state = trials.players(), ReplayState(trials.feed.deal(seed))
    for i, t in enumerate(prefix):
        if state.finished or (t["step"],t["seat"],t["lead"]) != (state.seq,state.seat,state.owner is None):
            raise ValueError("Bad public prefix")
        a = agents[state.seat]
        observed_action(dict(state.request(), game_no=number), a, deepcopy(t["action"]))
        trials.verify(a, prefix[:i], [])
        state.advance(t["action"])
    if state.finished or state.seat != actor or state.seq != step or len(state.hands[PARTNER[actor]]) != 1:
        raise ValueError("Wrong intervention position")
    last, = state.hands[PARTNER[actor]]
    before, logs = trials.branch(state, agents, number, prefix, (), stats)
    if logs or before != saved:
        raise ValueError("The baseline continuation did not reproduce the saved actions")
    observed_action(dict(state.request(), game_no=number), agents[actor], deepcopy(forced))
    trials.verify(agents[actor], prefix, [])
    after = []
    trials.feed.append_turn(state, after, forced)
    while not state.finished:
        action = trials.decision(state, agents, number, prefix, after, stats, logs)
        trials.feed.append_turn(state, after, action)
    if logs:
        raise ValueError("Delivery must be disabled on both continuations")

    def describe(path):
        # A recover veto occurs after the opening. Keep that opening and all intervening turns.
        trick = prefix[case["step"]-1:] + path
        outcome = trials.metrics(trick, last)
        return dict(outcome, path=path)

    old, new = describe(before), describe(after)
    if any(old[k] != v for k,v in case["old"].items()):
        raise ValueError("Control outcome disagrees with the original event")
    return dict(seed=seed, step=step, lead_step=case["step"], actor=actor, mode=tr["mode"],
                prefix_sha256=sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest(),
                original=control, candidate=forced, verification=tr["verification"], old=old, new=new)


def summarize(cases):
    result = dict(events=len(cases), deals=len({c["seed"] for c in cases}))
    for key in ("team_first", "trick_control", "partner_exit", "partner_immediate",
                "partner_first", "rival_exit", "denied", "retook_control"):
        a, b = ([int(c[v][key]) for c in cases] for v in ("old","new"))
        diff = Counter(y-x for x,y in zip(a,b))
        result[key] = dict(old=sum(a), new=sum(b), gained=diff[1], lost=diff[-1], same=diff[0])
    return result


def run():
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Run with PYTHONHASHSEED=0")
    raw = SOURCE.read_bytes()
    data = json.loads(raw)
    if data["source_sha256"] != trials.fingerprints():
        raise ValueError("Holdout fingerprints changed")
    trials.feed.policy.setup(data["budget_seconds"])
    stats = Counter()
    cases = [evaluate(*item, stats) for item in vetoes(data)]
    if Counter(c["mode"] for c in cases) != {"offer":9, "recover":1}:
        raise ValueError("Expected all ten opening-trick vetoes")
    if SOURCE.read_bytes() != raw or data["source_sha256"] != trials.fingerprints():
        raise ValueError("Inputs changed")
    return dict(input_sha256=sha256(raw).hexdigest(), script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                source_sha256=data["source_sha256"], hash_seed=0, budget_seconds=data["budget_seconds"],
                definitions=[
                    "Post-hoc stress check on the original simulated deals. Fixed action labels are not live decisions or platform results.",
                    "Opening-trick sensitivity vetoes only, deduplicated by seed and step. The original path must reproduce exactly.",
                    "Only verification.candidates[1] is forced. Both sides continue with continuation on and delivery off.",
                    "Control means our team exits before the next lead or wins that lead. Partner exit counts the same trick. Partner first covers later tricks too.",
                    "Cases from the same seed overlap. No win-rate inference or change to the original holdout."
                ], stats=stats, summary=summarize(cases),
                by_mode={m:summarize([c for c in cases if c["mode"] == m]) for m in ("offer","recover")},
                cases=cases)


if __name__ == "__main__":
    report = run()
    with Path(__file__).with_suffix(".json").open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["summary"], report["stats"])
