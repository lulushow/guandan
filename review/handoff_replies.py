"""Post-game audit of alternative replies on the same observed V2/V3 prefix."""
import argparse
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

from review import handoff_trials as trial
from review.debug1_branches import ReplayState, observed_action
from review.replay_export import signature
from rules import PARTNER


def select(data):
    unique, excluded = {}, []
    for row in data["results"]:
        for case in row["cases"]:
            start = case["step"] - 1
            control = row["baseline_path"][start:]
            proposed = case["alternative_path"] or control
            for log in case["handoff"]:
                tr, step = log["trace"], log["step"]
                if tr["mode"] != "recover" or len(tr.get("candidates", ())) < 2:
                    continue
                key = row["seed"], step
                idx = step - case["step"]
                if (case["root_changed"] or idx < 1 or control[:idx] != proposed[:idx]
                        or idx >= len(control) or any(t["lead"] for t in control[1:idx+1])):
                    excluded.append(dict(seed=key[0], step=step, reason="different_prefix"))
                    continue
                if key in unique and unique[key][2]["trace"]["candidates"] != tr["candidates"]:
                    raise ValueError("Conflicting alternatives at one decision")
                unique[key] = row, case, log
    return list(unique.values()), excluded


def reconstruct(seed, prefix):
    state = ReplayState(trial.feed.deal(seed))
    agents = trial.players()
    for i, t in enumerate(prefix):
        if state.finished or (state.seq, state.seat, state.owner is None) != (t["step"], t["seat"], t["lead"]):
            raise ValueError(f"Unexpected turn at {state.seq}")
        a = agents[state.seat]
        req = dict(state.request(), game_no=seed+1_000_001)
        observed_action(req, a, deepcopy(t["action"]))
        trial.delivery.verify(a, prefix[:i], [])
        state.advance(t["action"])
    return state, agents


def continue_v2(start, agents, number, prefix, action, stats):
    # The acting agent has observed its request and computed its control action.
    # Replace only the response cache before any other seat is called.
    state = deepcopy(start)
    copies = {s:trial.clone(a) for s,a in agents.items()}
    copies[state.seat]._save(deepcopy(action))
    path = []
    trial.feed.append_turn(state, path, action)
    while not state.finished:
        response, _ = trial.decide(copies[state.seat], state, number, prefix, path, stats)
        trial.feed.append_turn(state, path, response)
    return path


def compare(row, case, log, stats):
    seed, step, actor = row["seed"], log["step"], log["seat"]
    number = seed+1_000_001
    prefix = row["baseline_path"][:step-1]
    state, agents = reconstruct(seed, prefix)
    if (state.finished or state.seq != step or state.seat != actor or actor != case["seat"]
            or state.owner in (None, actor, PARTNER[actor]) or len(state.hands[PARTNER[actor]]) != 1):
        raise ValueError("Not a live response by the original sender")
    action, _ = trial.decide(agents[actor], state, number, prefix, [], stats)
    before = continue_v2(state, agents, number, prefix, action, stats)
    if before != row["baseline_path"][step-1:]:
        raise ValueError("Original V2 path failed to reproduce")
    opener = prefix[case["step"]-1:]
    last, = state.hands[PARTNER[actor]]
    old = trial.delivery.metrics(opener+before, last)
    if old != case["old"]:
        raise ValueError("Replayed control metrics differ from the archive")
    tr = log["trace"]
    options = []
    for candidate in tr["candidates"]:
        proposed = candidate["action"]
        if any(signature(proposed) == signature(a["action"]) for a in options):
            continue
        unchanged = signature(proposed) == signature(action)
        path = before if unchanged else continue_v2(state, agents, number, prefix, proposed, stats)
        outcome = trial.delivery.metrics(opener+path, last)
        options.append(dict(action=proposed, control=unchanged, forecast=candidate, path=path,
                            outcome=outcome, head_delta=int(outcome["team_first"])-int(old["team_first"]),
                            control_delta=int(outcome["trick_control"])-int(old["trick_control"])))
    if len(options) < 2 or sum(a["control"] for a in options) != 1:
        raise ValueError("Need one observed action and at least one unique alternative")
    return dict(seed=seed, step=step, seat=actor, lead_step=case["step"],
                prefix_sha256=sha256(json.dumps(prefix,sort_keys=True).encode()).hexdigest(),
                observed_exchange=opener, counts={s:len(h) for s,h in state.hands.items()},
                actual_partner=last, denied=old["denied"], control=old, action=action,
                decision_reason=tr["reason"], verification=tr.get("verification"), options=options)


def summarize(rows):
    result = dict(events=len(rows), deals=len({r["seed"] for r in rows}),
                  alternatives=sum(len(r["options"])-1 for r in rows))
    for key, delta in (("team_first","head_delta"), ("trick_control","control_delta")):
        result[key] = dict(baseline=sum(r["control"][key] for r in rows),
                           any_gain=sum(any(a[delta]>0 for a in r["options"]) for r in rows),
                           any_loss=sum(any(a[delta]<0 for a in r["options"]) for r in rows))
    for name, condition in (
        ("both_better", lambda h,c:h>0 and c>0),
        ("better_without_tradeoff", lambda h,c:h+c>0 and min(h,c)>=0),
        ("control_gain_but_head_loss", lambda h,c:h<0 and c>0),
        ("head_gain_but_control_loss", lambda h,c:h>0 and c<0),
    ):
        result[name] = [[r["seed"],r["step"]] for r in rows
                        if any(condition(a["head_delta"],a["control_delta"]) for a in r["options"])]
    return result


def run(source):
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0")
    raw = source.read_bytes()
    data = json.loads(raw)
    if data["replay_of"] is not None or trial.fingerprints() != data["source_sha256"]:
        raise ValueError("Expected natural trials with the same runtime")
    trial.feed.policy.setup(data["budget_seconds"])
    selected, excluded = select(data)
    rows, stats = [], Counter()
    for row, case, log in selected:
        try:
            rows.append(compare(row, case, log, stats))
        except (ValueError, RuntimeError) as e:
            excluded.append(dict(seed=row["seed"], step=log["step"], reason=str(e)))
    if source.read_bytes() != raw or trial.fingerprints() != data["source_sha256"]:
        raise ValueError("Inputs changed")
    return dict(source_sha256=data["source_sha256"], script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                input_sha256=sha256(raw).hexdigest(), hash_seed=0, budget_seconds=data["budget_seconds"],
                definitions=[
                    "Selected post-hoc analysis on simulated deals. These results are not win probabilities or a selection policy.",
                    "Only recover consultations with distinct choices on identical public prefixes. Deduplicate by seed and step. Exclude any incomplete reconstruction.",
                    "Each control path must exactly reproduce the archive to first place. Force one alternative, then V2 for every seat. Agents see only their own observations.",
                    "Trick control includes a team exit before the next free lead. Denied requires an offer below the partner card blocked by the intervening opponent.",
                    "Any gain or loss counts a decision at most once per metric, regardless of the number of alternatives. Repeated decisions in one deal are correlated.",
                    "Better without tradeoff considers only current trick control and eventual team first, not points or certainty under hidden allocations."
                ], stats=stats, selected=len(selected), excluded=excluded, all=summarize(rows),
                denied=summarize([r for r in rows if r["denied"]]), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"review/handoff_verified_trials.json")
    parser.add_argument("--output",type=Path,default=ROOT/"review/handoff_verified_replies.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused report path")
    result = run(args.input)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    for key in ("selected","excluded","all","denied","stats"):
        print(key, result[key])
