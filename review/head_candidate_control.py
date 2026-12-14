"""Development trial of two-turn head races over 12 hidden deals consistent with public cards."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import random

from head_candidate_feed import deal
from debug1_branches import Agent, ReplayState, observed_action
from headrace import _public_position, _threats
from rules import PARTNER, SEATS, beats, generate, mask, table_target


def candidate(req, model, original):
    hand = req["hand"]
    if (not 2 <= len(hand) <= 9 or req["finished"] or not model.history.complete
            or len(original.get("cards", ())) == len(hand)):
        return None
    target, owner = table_target(req["current_trick"])
    seat = req["seat"]
    mate = PARTNER[seat]
    if owner == mate:
        return None
    events = model.history.events
    if len(events) != req["seq"] - 1:
        return None
    position = _public_position(req, events)
    if position is None:
        return None
    counts, stock = position
    if counts[mate] <= 1:
        return None
    cards = list(stock.elements())
    me = mask(hand)
    moves = generate(hand)
    finishes = defaultdict(list)
    for move in moves:
        finishes[move.bits].append(move)
    options = [(opening, reserve) for opening in moves if beats(opening, target)
               for reserve in finishes.get(me - opening.bits, [])]
    if not options:
        return None
    # Physical cards of coincident ranks/suits often give the same two plays.
    options = {(o.kind, o.main, o.tier, o.suit, o.n, f.kind, f.main, f.tier, f.suit, f.n): (o,f)
               for o,f in sorted(options, key=lambda pair: pair[0].response() == original)}
    if all(o.response() == original for o,f in options.values()):
        return None
    rng = random.Random(req["seq"] * 4 + SEATS.index(seat))
    enemies = [s for s in SEATS if s not in (seat, mate)]
    scores = Counter()
    for sample in range(12):
        rng.shuffle(cards)
        start = 0
        hands = []
        for foe in enemies:
            size = counts[foe]
            hands.append((size, _threats(Counter(cards[start:start + size]), size)))
            start += size
        for key, (opening, reserve) in options.items():
            if all(not beats(reply, opening) or (reply.n < size and beats(reserve, reply))
                   for size, replies in hands for reply in replies):
                scores[key] += 1
    if not scores:
        return None
    original_score = max((scores[key] for key,(o,f) in options.items() if o.response() == original), default=0)
    highest = max(scores.values())
    # Prefer dumping more cards among equivalent control estimates.
    pick = max((key for key in scores if scores[key] == highest), key=lambda key: (options[key][0].n,options[key][0].main))
    if highest >= 9 and highest - original_score >= 5:
        return options[pick][0].response()
    return None


def trial(seed, team, ref=None):
    state = ReplayState(deal(seed))
    agents = {s: Agent(float("inf"), "danlm") for s in SEATS}
    for agent in agents.values():
        agent.model.optimize_head = True
    steps, changes = [], []
    while not state.finished:
        seat = state.seat
        req = dict(state.request(), game_no=seed)
        agent = agents[seat]
        if ref is None or changes:
            choice = agent.act(req)
        else:
            choice = ref[state.seq - 1]
            observed_action(req, agent, choice)
        if seat in team:
            alt = candidate(req, agent.model, choice)
            if alt is not None:
                changes.append({"seq": state.seq, "seat": seat, "old": choice, "new": alt})
                choice = alt
                agent._save(choice)
        steps.append(choice)
        state.advance(choice)
    return steps, state.finished[0], changes


def evaluate(start, count):
    totals, details = Counter(), []
    for seed in range(start, start + count):
        baseline, old_head, _ = trial(seed, ())
        for team in [("S","N"),("E","W")]:
            _, head, changes = trial(seed, team, baseline)
            totals["baseline"] += old_head in team
            totals["candidate"] += head in team
            totals["changed_games"] += bool(changes)
            totals["gains"] += old_head not in team and head in team
            totals["losses"] += old_head in team and head not in team
            if changes:
                details.append({"seed":seed, "team":team, "original":old_head, "candidate":head, "changes":changes})
        if (seed - start + 1) % 16 == 0:
            print(seed, dict(totals), flush=True)
    return {"seed":start, "deals":count, "totals":totals, "changes":details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4051000)
    parser.add_argument("--deals", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.seed, args.deals)
    print(report["totals"])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
