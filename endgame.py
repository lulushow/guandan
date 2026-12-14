"""Reconstruct public card counts and solve short two-player endings."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from time import monotonic, perf_counter

from rules import (DECK, PARTNER, SEATS, SUITS, WINDOW, beats, classify, contains,
                   generate, mask, rank, table_target)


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


_EXACT_SECONDS = .080
_EXACT_NODES = 45000


def _trick_state(req, events):
    """Replay the public prefix, including passes hidden by a trick reset."""
    seat, owner, target, passes, done = "S", None, None, 0, []
    for event in events:
        if event.seat != seat:
            raise ValueError("Inconsistent turn order")
        response = event.response
        if response["action"] == "play":
            move, _ = table_target([dict(response, seat=seat)])
            if not beats(move, target):
                raise ValueError("Invalid public play")
            owner, target, passes = seat, move, 0
            if event.finished:
                done.append(seat)
        elif response["action"] == "pass" and not event.finished and target is not None:
            passes += 1
        else:
            raise ValueError("Invalid public action")
        if passes >= 4 - len(done) - (owner not in done):
            seat = PARTNER[owner] if owner in done else owner
            owner, target, passes = None, None, 0
        else:
            i = SEATS.index(seat)
            seat = next(s for s in SEATS[i+1:] + SEATS[:i] if s not in done)
    ranks = sorted(req["finished"], key=lambda row: row["rank"])
    if (seat != req["seat"] or [r["rank"] for r in ranks] != [1, 2] or
            done != [r["seat"] for r in ranks] or
            (target, owner) != table_target(req["current_trick"])):
        raise ValueError("Unverified trick or finish order")
    return target, owner, passes


def _all_moves(hand, cutoff):
    """Generate once for the initial hand. All future plays are subsets.

    The shared generator fills missing flush cards. A wild can also replace
    an available card voluntarily, leaving that natural card for another play.
    Keep these alternatives, including the different possible flush suits.
    """
    limit = monotonic() + max(0., cutoff - perf_counter())
    moves = generate(hand, limit, variants=None)
    # generate may return a prefix on timeout. Never use that as a proof.
    if monotonic() >= limit or perf_counter() >= cutoff:
        raise TimeoutError
    wilds = hand.count("H2")
    if wilds:
        faces = set(hand) - {"H2"}
        for suit in SUITS:
            for start in range(len(WINDOW) - 4):
                if perf_counter() >= cutoff:
                    raise TimeoutError
                run = [suit+r for r in WINDOW[start:start+5]]
                missing = [c for c in run if c not in faces]
                present = [c for c in run if c in faces]
                for n in range(max(0, 1-len(missing)), wilds-len(missing)+1):
                    for extra in combinations(present, n):
                        replaced = [c for c in run if c in missing or c in extra]
                        cards = ["H2" if c in replaced else c for c in run]
                        wild = {"H2": ",".join(replaced)} if replaced != ["H2"] else None
                        moves.append(classify(cards, wild))
    # A weaker declaration of the same physical single or straight never
    # improves the outcome: it leaves the same cards and permits more replies.
    return moves


def _shape(m):
    return (m.kind, m.n, m.tier, m.main, m.suit) if m else None


def _menu(hand, moves):
    """Merge interchangeable suits only when they cannot affect any flush."""
    sensitive = {"H2"}
    for m in moves:
        if m.kind == "STRAIGHT_FLUSH":
            sensitive.update(m.cards)
    names = {c: c if c in sensitive else rank(c) for c in hand}
    lanes = {name: 1 << (5 * i) for i, name in enumerate(sorted(set(names.values())))}
    units = {c: lanes[name] for c, name in names.items()}
    # Five bits per lane accommodate all eight physical cards of one rank
    # plus a borrow guard. Different hands may use different local codes.
    guard = sum(lanes.values()) << 4
    groups = {}
    for m in sorted(moves, key=lambda m: (m.n, m.tier, m.main, m.suit), reverse=True):
        bits = sum(units[c] for c in m.cards)
        groups.setdefault((bits, _shape(m)), m)
    return sum(units[c] for c in hand), guard, groups, units


def _exact_play(hand, other, target, passes_to, first_pass, best, cutoff, stats):
    """Win/loss search. A result is usable only after the full proof finishes."""
    menus, shapes = [], {None: None, _shape(target): target}
    for cards in (hand, other):
        menu = _menu(cards, _all_moves(cards, cutoff))
        if perf_counter() >= cutoff:
            raise TimeoutError
        menus.append(menu)
        shapes.update((key, move) for (_, key), move in menu[2].items())
    mine, theirs = menus[0][0], menus[1][0]
    nodes = 0

    @lru_cache(None)
    def replies(side, key):
        return tuple((bits, shape) for (bits, shape), m in menus[side][2].items()
                     if beats(m, shapes[key]))

    @lru_cache(None)
    def wins(side, own, rival, key):
        nonlocal nodes
        nodes += 1
        if nodes > _EXACT_NODES or perf_counter() >= cutoff:
            raise TimeoutError
        guard = menus[side][1]
        for bits, shape in replies(side, key):
            if ((own | guard) - bits) & guard != guard:
                continue
            if own == bits or not wins(1-side, rival, own-bits, shape):
                return True
        return key is not None and not wins(1-side, rival, own, None)

    def passing_wins():
        # If the outstanding play finished a hand and we pass first, the
        # other live player may still cover it before the wind is received.
        if first_pass:
            for bits, shape in replies(1, _shape(target)):
                if theirs == bits or not wins(0, mine, theirs-bits, shape):
                    return False
        return wins(0, mine, theirs, None) if passes_to == 0 else not wins(1, theirs, mine, None)

    try:
        roots = [(bits, shape, menus[0][2][bits, shape].response())
                 for bits, shape in replies(0, _shape(target))]
        if target is not None:
            roots.append((0, None, {"action": "pass"}))
        # Preserve the model's exact suit choice if its compressed play wins.
        if best["action"] == "play":
            chosen = classify(best["cards"], best.get("wildcard"))
            bits = sum(menus[0][3][card] for card in chosen.cards)
            chosen_bits = bits, _shape(chosen)
            if chosen_bits not in menus[0][2] or not beats(chosen, target):
                return None
            roots.insert(0, (*chosen_bits, best))
        else:
            roots.sort(key=lambda x: x[2] != best)
        for bits, shape, response in roots:
            if perf_counter() >= cutoff:
                raise TimeoutError
            won = (bits == mine or not wins(1, theirs, mine-bits, shape)) if bits else passing_wins()
            if won:
                return response if response != best else None
        return None
    finally:
        stats["nodes"] = nodes
        wins.cache_clear()
        replies.cache_clear()


def _enhanced_play(req, events, best, deadline, trace):
    hand = req["hand"]
    if (len(req.get("finished", ())) != 2 or not 2 <= len(hand) <= 12
            or str(req.get("level", "2")) != "2"):
        return None
    start = perf_counter()
    cutoff = start + min(deadline - monotonic(), _EXACT_SECONDS)
    if start + .002 >= cutoff:
        return None
    live = set(SEATS) - {row["seat"] for row in req["finished"]}
    me = req["seat"]
    if len(live) != 2 or me not in live or PARTNER[me] in live:
        return None
    opponent, = live - {me}
    stats = {}
    try:
        other = remaining_opponent_hand(req, events, opponent)
        if not other or len(other) > 12 or len(hand) + len(other) > 22:
            return None
        if trace is not None:
            trace["endgame"] = stats
        target, owner, passes = _trick_state(req, events)
        inherited = owner is not None and owner not in live
        to_me = inherited and PARTNER[owner] == me
        choice = _exact_play(hand, other, target, 0 if to_me else 1,
                             inherited and passes == 0, best, cutoff, stats)
        if perf_counter() >= cutoff or monotonic() >= deadline:
            raise TimeoutError
        stats["status"] = "override" if choice else "unchanged"
        if choice is not None and trace is not None:
            trace["override"] = {"reason": "secure_third", "model_response": best}
        return choice
    except TimeoutError:
        stats["status"] = "timeout"
    except (KeyError, ValueError, TypeError):
        stats["status"] = "unverified"
    finally:
        stats["ms"] = round(1000 * (perf_counter() - start), 3)
    return None


def proven_endgame_play(req, events, legal, best, deadline, *, search=False, trace=None, enhanced=False):
    """Return a proven finish if the model did not already pick one.

    After the opening play the entire remaining hand must be a legal move.
    If the opponent passes we lead it. For every other reply, they must still
    have cards left and we must be able to beat the reply with our entire hand.
    If that shortcut does not apply, search=True permits a deeper proof using
    the same time budget. With search=True, enhanced=True enables the larger
    two-seat solver and verifies the public trick including a finisher's lead.
    A timeout always preserves the original move.
    """
    if enhanced and search:
        return _enhanced_play(req, events, best, deadline, trace)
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
