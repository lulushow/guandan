"""Reconstruct public card counts and solve short two-player endings."""
from collections import Counter
from functools import lru_cache
from time import monotonic

from rules import DECK, PARTNER, SEATS, beats, contains, generate, mask, table_target


def public_remainder(req, events):
    """Check card conservation and reconstruct the union of other live hands."""
    if len(events) != req["seq"] - 1:
        return None
    unseen = Counter(DECK)
    unseen.subtract(req["hand"])
    counts = dict.fromkeys(SEATS, 27)
    for event in events:
        seat = event.seat
        if counts[seat] <= 0:
            return None
        cards = event.response.get("cards") or ()
        counts[seat] -= len(cards)
        if counts[seat] < 0 or (counts[seat] == 0) != event.finished:
            return None
        unseen.subtract(cards)
    finished = {row["seat"] for row in req["finished"]}
    if ({s for s in SEATS if counts[s] == 0} != finished or
            counts[req["seat"]] != len(req["hand"]) or
            min(unseen.values()) < 0 or unseen.total() != sum(counts.values()) - len(req["hand"])):
        return None
    return counts, unseen


def remaining_opponent_hand(req, events, opponent):
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, unseen = position
    if unseen.total() == counts[opponent]:
        return list(unseen.elements())
    return None


def _winning_play(hand, other, own_moves, replies, legal, best, can_pass, cutoff):
    """Exact two-seat search. The player to act may pass only on a live trick."""
    moves = [sorted(group, key=lambda m: (m.n, m.tier, m.main), reverse=True)
             for group in (own_moves, replies)]
    mine, theirs = mask(hand), mask(other)

    node_limit = 4096

    @lru_cache(maxsize=node_limit)
    def wins(turn, current, opponent, target):
        if monotonic() >= cutoff or wins.cache_info().misses > node_limit:
            raise TimeoutError
        for move in moves[turn]:
            if not contains(current, move.bits) or not beats(move, target):
                continue
            if move.bits == current or not wins(1 - turn, opponent, current - move.bits, move):
                return True
        # Only two seats remain. Passing hands the opponent a free lead.
        return target is not None and not wins(1 - turn, opponent, current, None)

    candidates = list(legal)
    if can_pass:
        candidates.append(None)
    options = [(m, m.response() if m else {"action": "pass"}) for m in candidates]
    options.sort(key=lambda item: item[1] != best)
    try:
        for opening, response in options:
            left = mine - opening.bits if opening else mine
            if not wins(1, theirs, left, opening):
                if monotonic() < cutoff and response != best:
                    return response
                break
    except TimeoutError:
        return None
    finally:
        wins.cache_clear()
    return None


def proven_endgame_play(req, events, legal, best, deadline, *, search=False, trace=None):
    """Return a proven finish if the model did not already pick one.

    After the opening play the entire remaining hand must be a legal move.
    If the opponent passes we lead it. For every other reply, they must still
    have cards left and we must be able to beat the reply with our entire hand.
    If that shortcut does not apply, search=True permits a deeper proof using
    the same time budget. A timeout always preserves the original move.
    """
    hand = req["hand"]
    if len(req.get("finished", ())) != 2 or not 2 <= len(hand) <= 10 or "H2" in hand:
        return None
    # Leave most of the request budget to the normal service path. A partial
    # enumeration can never certify that the opponent has no counterplay.
    cutoff = min(deadline, monotonic() + 0.025)
    if monotonic() >= cutoff:
        return None
    live = set(SEATS) - {r["seat"] for r in req["finished"]}
    seat = req["seat"]
    if len(live) != 2 or seat not in live or PARTNER[seat] in live:
        return None
    opponent, = live - {seat}
    _, owner = table_target(req["current_trick"])
    if owner is not None and owner != opponent:
        return None  # A finisher's trick can still hand the lead to their partner.
    other = remaining_opponent_hand(req, events, opponent)
    if not other or len(other) > 10 or "H2" in other:
        return None

    own_moves = generate(hand, cutoff, variants=None)
    finishes = {move.bits: move for move in own_moves}
    state = mask(hand)
    options = [(move, finishes[state - move.bits]) for move in legal
               if state - move.bits in finishes]
    if (not options and not search) or monotonic() >= cutoff:
        return None
    replies = generate(other, cutoff, variants=None)
    # Try the existing choice first so an equally certain finish is preserved.
    options.sort(key=lambda option: option[0].response() != best)
    for opening, finish in options:
        guaranteed = all(not beats(reply, opening) or
                         (reply.n < len(other) and beats(finish, reply)) for reply in replies)
        if monotonic() >= cutoff:
            return None
        if guaranteed:
            response = opening.response()
            return response if response != best else None
    if search and monotonic() < cutoff:
        response = _winning_play(hand, other, own_moves, replies, legal, best, owner is not None, cutoff)
        if response is not None and trace is not None:
            trace["override"] = {"reason": "secure_third", "model_response": best}
        return response
    return None
