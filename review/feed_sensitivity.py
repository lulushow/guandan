"""Stress-test recorded one-card offers by legal physical last-card exchanges."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import feed_trials as trials
from review.debug1_branches import ReplayState, observed_action
from review.replay_export import signature
from rules import DECK, PARTNER, SEATS, beats, classify, generate


INPUT = Path(__file__).with_name("feed_holdout.json")
CASES = {(6350075, 47), (6350151, 71)}
VERSIONS = ("baseline", "candidate")


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def verify_history(agent, path):
    history = agent.model.history
    if (not history.complete or len(path) != len(history.events)
            or any(e.seat != t["seat"] or signature(e.response) != signature(t["action"])
                   for e, t in zip(history.events, path))):
        raise ValueError("Agent history disagrees with the public prefix")


def prefix_state(hands, number, prefix, actor, agents=None):
    if (any(len(hands[s]) != 27 for s in SEATS)
            or Counter(c for h in hands.values() for c in h) != Counter(DECK)):
        raise ValueError("Initial hands must form two complete decks")
    state = ReplayState(hands)
    visible = []
    for i, turn in enumerate(prefix):
        if state.finished or (turn["step"], turn["seat"], turn["lead"]) != (
                state.seq, state.seat, state.owner is None):
            raise ValueError("Invalid prefix")
        req = dict(state.request(), game_no=number)
        if state.seat == actor:
            visible.append(req)
        if agents:
            agent = agents[state.seat]
            observed_action(req, agent, deepcopy(turn["action"]))
            verify_history(agent, prefix[:i])
        state.advance(turn["action"])
    if state.finished or state.seat != actor or not trials.eligible(state):
        raise ValueError("Expected a non-closing free lead and a one-card partner")
    visible.append(dict(state.request(), game_no=number))
    return state, digest(visible)


def swaps(initial, state):
    """Every unplayed rival card occupies one slot. Keep duplicates and the no-swap slot."""
    mate = PARTNER[state.seat]
    original, = state.hands[mate]
    yield initial, dict(from_seat=None, slot=None, partner_card=original)
    for rival in SEATS:
        if rival in (state.seat, mate):
            continue
        for slot, card in enumerate(state.hands[rival], 1):
            hands = deepcopy(initial)
            hands[mate].remove(original)
            hands[mate].append(card)
            hands[rival].remove(card)
            hands[rival].append(original)
            yield hands, dict(from_seat=rival, slot=slot, partner_card=card)


def branch(state, agents, number, prefix, root, stats):
    actor = state.seat
    mate = PARTNER[actor]
    last = classify(state.hands[mate])
    path = []
    observed_action(dict(state.request(), game_no=number), agents[actor], deepcopy(root))
    verify_history(agents[actor], prefix)
    trials.append_turn(state, path, root)
    rival = state.seat
    lower = beats(last, state.target)
    rival_size = len(state.hands[rival])
    replies = [m for m in generate(state.hands[rival], variants=None) if beats(m, state.target)]
    # Merely responding need not prevent the partner from going out over the reply.
    can_deny = lower and any(m.n == rival_size or not beats(last, m) for m in replies)
    can_exit = False
    while not state.finished:
        seat = state.seat
        if len(path) == 2:
            if seat != mate:
                raise ValueError("Wrong turn after intervening rival")
            can_exit = beats(last, state.target)
        req = dict(state.request(), game_no=number)
        action, _ = trials.act(agents[seat], req, stats)
        verify_history(agents[seat], prefix + path)
        trials.append_turn(state, path, action)
    out = trials.outcome(path, last.cards[0])
    if (out["partner_immediate"] != can_exit or out["lower_than_partner"] != lower
            or out["denied"] != (lower and not can_exit) or out["denied"] and not can_deny
            or out["next_enemy_played"] and not replies):
        raise ValueError("Interception or immediate exit labels disagree")
    return dict(intervening=rival, can_answer=bool(replies), can_deny=can_deny,
                partner_can_exit=can_exit, **out, path=path)


def summary(rows):
    keys = ("can_answer", "next_enemy_played", "lower_than_partner", "can_deny", "denied",
            "partner_can_exit", "partner_immediate", "rival_exit", "partner_first", "team_first")
    delta = Counter(int(r["candidate"]["team_first"]) - int(r["baseline"]["team_first"]) for r in rows)
    counts = {v: {k: sum(r[v][k] for r in rows) for k in keys} for v in VERSIONS}
    return dict(n=len(rows), **counts, gains=delta[1], losses=delta[-1], unchanged=delta[0])


def compare(seed, saved, case, stats):
    number = seed + 1_000_001
    actor = case["seat"]
    prefix = saved[:case["step"]-1]
    initial = trials.deal(seed)
    real, visible = prefix_state(initial, number, prefix, actor)
    if (real.hands[actor] != case["hand"] or case["counts"] != {s:len(h) for s,h in real.hands.items()}
            or real.hands[PARTNER[actor]] != [case["hindsight_partner"]]):
        raise ValueError("Original deal disagrees with holdout report")
    unique = {}
    for hands, slot in swaps(initial, real):
        agents = trials.players()
        state, observed = prefix_state(hands, number, prefix, actor, agents)
        if (observed != visible or case["counts"] != {s:len(h) for s,h in state.hands.items()}
                or state.hands[PARTNER[actor]] != [slot["partner_card"]]):
            raise ValueError("Changed a root-seat observation, public size or wrong final card")
        key = digest(state.hands)
        if key in unique:
            unique[key]["slots"].append(slot)
            continue
        row = unique[key] = dict(slots=[slot], position_sha256=key, partner_card=slot["partner_card"])
        net = agents[actor].model.net
        for version in VERSIONS:
            frozen = deepcopy(agents, {id(net): net})
            row[version] = branch(deepcopy(state), frozen, number, prefix, case[version], stats)
        if slot["from_seat"] is None and (row["baseline"]["path"] != saved[len(prefix):]
                or row["candidate"]["path"] != case["alternative_path"]):
            raise ValueError("Unchanged holdout deal did not reproduce both original paths")
    rows = list(unique.values())
    physical = [row for row in rows for _ in row["slots"]]
    if len(physical) != sum(n for s, n in case["counts"].items() if s != actor):
        raise ValueError("Not every physical slot was accounted for")
    return dict(seed=seed, step=case["step"], seat=actor, counts=case["counts"],
                actions={v:case[v] for v in VERSIONS}, unchanged_paths_verified=True,
                prefix_sha256=digest(prefix), root_observations_sha256=visible,
                physical=summary(physical), distinct=summary(rows), positions=rows)


def run():
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Run with PYTHONHASHSEED=0")
    start = perf_counter()
    source = trials.fingerprints()
    raw = INPUT.read_bytes()
    data = json.loads(raw)
    if data["source_sha256"] != source:
        raise ValueError("Holdout version has changed")
    trials.policy.setup(data["budget_seconds"])
    stats, cases = Counter(), []
    for match in data["results"]:
        for case in match["cases"]:
            if not case["applied"]:
                continue
            if (match["seed"], case["step"]) not in CASES:
                raise ValueError("Unexpected holdout action")
            result = compare(match["seed"], match["baseline_path"], case, stats)
            cases.append(result)
            print(result["seed"], result["physical"], flush=True)
    if len(cases) != len(CASES) or trials.fingerprints() != source or INPUT.read_bytes() != raw:
        raise ValueError("Missing case or inputs changed during simulation")
    return dict(protocol=[
        "Selected synthetic hands. Each slot leaves the deal intact or swaps the partner's final card for one unplayed rival card.",
        "Every prefix is checked against both decks. The actor sees exactly the original history and hand. Other seats see their own changed hands.",
        "Legal earlier actions are fixed even if choices on the exchanged deal would have differed. Neither saved suffix enters a policy.",
        "Both fixed leads use the same holdout follow-up policy through first place. The original two paths must match exactly.",
        "can_answer is any legal response by the next rival. can_deny requires a beatable offer and a reply blocking the partner or finishing first. denied means that reply was actually chosen.",
        "Physical counts include duplicate cards and the unchanged case. Distinct counts deduplicate identical positions. Neither estimates a win probability."
    ], holdout_sha256=sha256(raw).hexdigest(), source_sha256=source,
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), budget_seconds=data["budget_seconds"],
        hash_seed=0, elapsed_seconds=round(perf_counter()-start, 2), stats=stats, cases=cases)


if __name__ == "__main__":
    result = run()
    with Path(__file__).with_suffix(".json").open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
