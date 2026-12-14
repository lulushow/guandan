"""Prove short finishes from public cards before and after partner takes first."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from time import monotonic

from endgame import public_remainder
from rules import DECK, PARTNER, POWER, RANKS, SEATS, SUITS, WINDOW, beats, generate, mask, rank, table_target


@dataclass(frozen=True, slots=True)
class Threat:
    """Upper bound on an unseen play's strength, with the same shape and size."""
    kind: str
    n: int
    tier: int
    main: int
    suit: int = 0


def _threats(unseen, max_cards):
    # Pool all unseen hands. A possible combination can span seats,
    # this only makes the proof more conservative.
    wild = unseen["H2"]
    natural = Counter()
    for card, copies in unseen.items():
        if card != "H2":
            natural[rank(card)] += copies
    def available(r):
        return natural[r] + (0 if r in ("RJ", "BJ") else wild)

    threats = []
    for size, kind in ((1, "SINGLE"), (2, "PAIR"), (3, "TRIPLET"), (5, "TRIPLET_WITH_PAIR")):
        if size > max_cards:
            continue
        # For a full house, even assume the triple has a pair to attach.
        eligible = [POWER[r] for r in RANKS if available(r) >= min(size, 3)]
        if eligible:
            threats.append(Threat(kind, size, 1, max(eligible)))
    for length, copies, kind in ((5, 1, "STRAIGHT"), (3, 2, "TRIPLE_PAIR"), (2, 3, "STEEL_PLATE")):
        if length * copies <= max_cards:
            tops = [i + length for i in range(len(WINDOW) - length + 1)
                    if sum(max(0, copies - natural[r]) for r in WINDOW[i:i + length]) <= wild]
            if tops:
                threats.append(Threat(kind, length * copies, 1, max(tops)))
    for size in range(4, min(10, max_cards) + 1):
        ranks = [POWER[r] for r in RANKS[:13] if available(r) >= size]
        if ranks:
            tier = 2 if size == 4 else 3 if size == 5 else 5
            threats.append(Threat("BOMB", size, tier, max(ranks)))
    if max_cards >= 5:
        flushes = [(i + 5, 4 - SUITS.index(s)) for s in SUITS
                   for i in range(len(WINDOW) - 4)
                   if sum(not unseen[s + r] or s + r == "H2" for r in WINDOW[i:i + 5]) <= wild]
        if flushes:
            threats.append(Threat("STRAIGHT_FLUSH", 5, 4, *max(flushes)))
    if max_cards >= 4 and unseen["RJ"] == 2 and unseen["BJ"] == 2:
        threats.append(Threat("FOUR_JOKERS", 4, 6, 0))
    return threats


def _public_position(req, events):
    me = req["seat"]
    counts = dict.fromkeys(SEATS, 27)
    unseen = Counter(DECK)
    unseen.subtract(req["hand"])
    # All four seats still play in rotation before the first finisher.
    index = SEATS.index(me) - len(events)
    for event in events:
        if event.finished or event.seat != SEATS[index % 4]:
            return None
        cards = event.response.get("cards") or ()
        counts[event.seat] -= len(cards)
        unseen.subtract(cards)
        index += 1
    if min(counts.values()) < 1 or counts[me] != len(req["hand"]) or min(unseen.values()) < 0:
        return None
    return counts, unseen


def proven_first_play(req, events, legal, best, deadline):
    """Return a legal replacement with a team-first certificate, or None.

    If every player passes our opening, we lead the entire reserve. If anyone
    answers, the highest card type on the table must still lose to that reserve.
    No opponent may finish while answering. Partner finishing is a team win.
    """
    hand = req["hand"]
    if (req.get("finished") or not legal or len(events) != req["seq"] - 1
            or len(hand) > 12 and best["action"] == "pass"):
        return None
    cutoff = min(deadline, monotonic() + 0.018)
    if monotonic() >= cutoff:
        return None
    me = req["seat"]
    mate = PARTNER[me]
    target, owner = table_target(req["current_trick"])
    if len(hand) > 12 and owner != mate:
        return None
    position = _public_position(req, events)
    if position is None:
        return None
    counts, unseen = position
    next_seat = SEATS[(SEATS.index(me) + 1) % 4]
    can_yield = owner == mate and counts[mate] == 1
    if len(hand) > 12 and not can_yield:
        return None
    opponents = [counts[s] for s in SEATS if s not in (me, mate)]
    possible = _threats(unseen, max(*opponents, counts[mate]))
    # Only the player to our left can still answer before partner leads again.
    safe_pass = can_yield and not any(
        reply.n <= counts[next_seat] and beats(reply, target) for reply in possible)
    if (safe_pass and best["action"] == "pass") or monotonic() >= cutoff:
        return None

    if len(hand) <= 12:
        moves = legal if target is None else generate(hand, cutoff)
        winning = _two_turn_finish(hand, legal, moves, possible, opponents, counts[mate], best, cutoff)
        if winning == best:
            return None
        if winning and not safe_pass:
            return winning
    return {"action": "pass"} if safe_pass and monotonic() < cutoff else None


def _two_turn_finish(hand, legal, moves, possible, opponents, mate_count, best, cutoff):
    finishes = defaultdict(list)
    for move in moves:
        finishes[move.bits].append(move)
    state = mask(hand)
    selected = None
    for opening in legal:
        if monotonic() >= cutoff:
            return None
        reserve = finishes.get(state - opening.bits)
        if not reserve:
            continue
        replies = [r for r in possible if beats(r, opening)
                   and (r.n <= max(opponents) or r.n < mate_count)]
        if any(r.n in opponents for r in replies):
            continue
        if any(all(beats(last, reply) for reply in replies) for last in reserve):
            response = opening.response()
            if response == best:
                return best
            if selected is None:
                selected = response
    return selected if monotonic() < cutoff else None


def second_place_play(req, events, legal, best, deadline):
    """Once partner is first, try for second without assuming an opponent's hand."""
    finished = req.get("finished", [])
    if (len(finished) != 1 or finished[0]["seat"] != PARTNER[req["seat"]]
            or finished[0]["rank"] != 1 or not 2 <= len(req["hand"]) <= 12):
        return None
    cutoff = min(deadline, monotonic() + 0.018)
    target, owner = table_target(req["current_trick"])
    if owner == finished[0]["seat"] or monotonic() >= cutoff:
        return None  # A pass may allow a wind handoff from our partner.
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, unseen = position
    opponents = [n for seat, n in counts.items() if seat != req["seat"] and n]
    possible = _threats(unseen, max(opponents))
    hand = req["hand"]
    moves = legal if target is None else generate(hand, cutoff)
    winning = _two_turn_finish(hand, legal, moves, possible, opponents, 0, best, cutoff)
    if winning is not None:
        return ("secure_second", winning) if winning != best else None
    return None
