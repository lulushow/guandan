"""Evaluate leading our lowest single to a partner holding one card before first place."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from debug1_branches import Agent, ReplayState, observed_action
from rules import DECK, PARTNER, SEATS, card_key, strength, table_target


def feed_candidate(req, model, choice):
    seat = req["seat"]
    events = model.history.events
    if req["finished"] or len(req["hand"]) <= 1 or not model.history.complete:
        return None
    if len(events) != req["seq"] - 1 or table_target(req["current_trick"])[0] is not None:
        return None
    counts = dict.fromkeys(SEATS, 27)
    for event in events:
        counts[event.seat] -= len(event.response.get("cards", ()))
    if counts[PARTNER[seat]] != 1 or min(counts[s] for s in SEATS if s not in (seat, PARTNER[seat])) < 2:
        return None
    hand = req["hand"]
    if len(choice.get("cards", ())) == len(hand):
        return None
    lowest = min(hand, key=card_key)
    cards = choice.get("cards", ())
    if len(cards) == 1 and strength(cards[0]) == strength(lowest):
        return None
    return {"action": "play", "cards": [lowest]}


def deal(seed):
    deck = list(DECK)
    random.Random(seed).shuffle(deck)
    return {s: deck[i*27:(i+1)*27] for i,s in enumerate(SEATS)}


def trial(seed, team, reference=None):
    state = ReplayState(deal(seed))
    agents = {s: Agent(float("inf"), "danlm") for s in SEATS}
    for agent in agents.values():
        agent.model.optimize_head = False
    steps = []
    changes = []
    is_alternative = reference is not None
    while not state.finished:
        seat = state.seat
        req = state.request()
        req["game_no"] = seed
        agent = agents[seat]
        if not is_alternative or changes:
            choice = agent.act(req)
        else:
            choice = reference[state.seq - 1]
            observed_action(req, agent, choice)
        if is_alternative and seat in team:
            modified = feed_candidate(req, agent.model, choice)
            if modified is not None:
                changes.append({"seq": state.seq, "seat": seat, "default": choice, "candidate": modified})
                choice = modified
                agent._save(choice)
        state.advance(choice)
        steps.append(choice)
    return steps, state.finished[0], changes


def evaluate(start, count):
    rows = []
    totals = Counter()
    for seed in range(start, start + count):
        baseline, original, _ = trial(seed, ())
        for team in [("S", "N"), ("E", "W")]:
            _, revised, changes = trial(seed, team, baseline)
            totals["baseline"] += original in team
            totals["candidate"] += revised in team
            totals["changed"] += bool(changes)
            totals["benefit"] += original not in team and revised in team
            totals["harm"] += original in team and revised not in team
            if changes:
                rows.append({"seed": seed, "team": team, "old": original, "new": revised, "changes": changes})
        if (seed - start + 1) % 16 == 0:
            print(seed, dict(totals), flush=True)
    return {"start": start, "deals": count, "opponent": "danlm", "totals": totals, "examples": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4050000)
    parser.add_argument("--deals", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.seed, args.deals)
    print(report["totals"])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
