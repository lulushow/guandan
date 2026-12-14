"""Bounded exact partition of a bomb-free hand into ordinary plays."""
from collections import Counter
from itertools import combinations
from time import monotonic, perf_counter

from endgame import public_remainder
from rules import CODES, PARTNER, RANKS, SEATS, SUITS, WINDOW, contains, rank, strength, table_target


# Once all bombs have been ruled out, no subset can form a straight flush
# and equal natural ranks become interchangeable. Keep H2 in its own slot.
_UNITS = {r: 1 << (3 * i) for i, r in enumerate((*RANKS, "H2"))}
_CARD = {c: _UNITS["H2" if c == "H2" else rank(c)] for c in CODES}
_FLUSHES = tuple(frozenset(s + r for r in WINDOW[start:start + 5])
                 for s in SUITS for start in range(10))


def has_bomb(hand):
    """Check the full hand, including bombs omitted from a scored subset."""
    wild = hand.count("H2")
    natural = Counter(rank(c) for c in hand if c != "H2")
    if natural["RJ"] == natural["BJ"] == 2 or any(natural[r] + wild >= 4 for r in RANKS[:13]):
        return True
    cards = set(hand) - {"H2"}
    return any(len(window - cards) <= wild for window in _FLUSHES)


def ordinary_templates():
    """Legal ordinary groups before H2 substitution, ignoring suit."""
    templates = [(r,) * n for r in RANKS for n in (1, 2)]
    for r in RANKS[:13]:
        templates.append((r,) * 3)
        templates.extend((r,) * 3 + (s,) * 2 for s in RANKS if s != r)
    for length, copies in ((5, 1), (3, 2), (2, 3)):
        for start in range(len(WINDOW) + 1 - length):
            templates.append(WINDOW[start:start + length] * copies)
    return templates


def _patterns():
    """All ordinary physical rank multisets, grouped by number of wilds consumed."""
    groups = [set() for _ in range(3)]
    for template in ordinary_templates():
        total = sum(_UNITS[r] for r in template)
        replaceable = [r for r in template if r not in ("BJ", "RJ")]
        for wild, group in enumerate(groups):
            for replaced in combinations(replaceable, wild):
                bits = total - sum(_UNITS[r] for r in replaced) + wild * _UNITS["H2"]
                group.add((bits, len(template)))
    return tuple(sorted(group, key=lambda pair: (-pair[1], pair[0])) for group in groups)


_PLAYS = _patterns()
_NODE_LIMIT = 1600
_GAP = .06


def _mask(cards):
    return sum(_CARD[c] for c in cards)


def _plans(hand, removals, cutoff):
    """Return exact (turns, singles) per residual hand or abort the whole comparison."""
    whole = _mask(hand)
    by_rank = {u: [] for u in _UNITS.values() if whole & (3 * u)}
    for group in _PLAYS[:hand.count("H2") + 1]:
        for i, (bits, size) in enumerate(group):
            if i % 64 == 0 and perf_counter() >= cutoff:
                raise TimeoutError
            if not contains(whole, bits):
                continue
            for unit in by_rank:
                if bits & (3 * unit):
                    by_rank[unit].append((bits, size))
    pivots = sorted(by_rank, key=lambda unit: len(by_rank[unit]))
    memo = {0: (0, 0)}

    def solve(state, count):
        if state in memo:
            return memo[state]
        if len(memo) >= _NODE_LIMIT or perf_counter() >= cutoff:
            raise TimeoutError
        # Every edge strictly reduces the card count. Reserve a node before
        # descending so unfinished ancestors also count against the limit.
        memo[state] = None
        # Some play must contain this rank. Restricting the first group to
        # that rank removes permuted partitions without dropping any solution.
        pivot = next(u for u in pivots if state & (3 * u))
        best = count, count
        for bits, size in by_rank[pivot]:
            if contains(state, bits):
                turns, singles = solve(state - bits, count - size)
                best = min(best, (turns + 1, singles + (size == 1)))
                if best == ((count + 5) // 6, 0):
                    break
        memo[state] = best
        return best

    try:
        plans = {bits: solve(whole - bits, len(hand) - size) for bits, size in removals.items()}
        if perf_counter() >= cutoff:
            raise TimeoutError
        return plans, len(memo)
    finally:
        memo.clear()


def plan_play(req, events, scored, best, deadline, trace=None):
    """Only change a close model choice when a complete plan saves a turn."""
    # perf_counter also has sub-millisecond resolution on older Windows Python.
    # Leave the next 18 ms proof search room even when the agent is under load.
    remaining = deadline - monotonic()
    if (remaining <= .025 or req.get("finished") or best["action"] != "play"
            or len(events) != req["seq"] - 1 or not scored or len(req["hand"]) < 5):
        return None
    cutoff = perf_counter() + .006
    hand = req["hand"]
    me = req["seat"]
    mate = PARTNER[me]
    original, high = max(scored, key=lambda pair: pair[1])
    if (original is None or original.response() != best or original.n == len(hand)
            or has_bomb(hand) or table_target(req["current_trick"])[1] == mate):
        return None
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, _ = position
    if counts[mate] <= 3 or any(counts[s] <= 6 for s in SEATS if s not in (me, mate)):
        return None

    # Compare only the strongest realization of each distinct remainder.
    chosen = _mask(original.cards)
    options = {chosen: (original, high)}
    for move, q in scored:
        if move is None or high - q > _GAP:
            continue
        if move.tier > 1 or move.n == len(hand):
            return None
        bits = _mask(move.cards)
        if bits not in options or options[bits][1] < q:
            options[bits] = move, q
    if len(options) < 2 or perf_counter() >= cutoff:
        return None
    try:
        plans, nodes = _plans(hand, {b: m.n for b, (m, _) in options.items()}, cutoff)
    except TimeoutError:
        if trace is not None:
            trace["hand_plan"] = {"complete": False}
        return None
    turns, singles = plans[chosen]
    picked = chosen
    value = high
    def control_cost(move):
        return sum(max(strength(c) - 13, 0) for c in move.cards)

    for bits, (move, q) in options.items():
        left, loose = plans[bits]
        if left >= turns or loose > singles:
            continue
        # Avoid spending a higher control card merely to simplify the hand.
        if control_cost(move) > control_cost(original):
            continue
        if left == turns - 1 and loose == singles and high - q > .01:
            continue
        adjusted = q + min(_GAP, .04 * (turns - left))
        if adjusted > value:
            picked, value = bits, adjusted
    if perf_counter() >= cutoff or monotonic() >= deadline:
        return None
    if trace is not None:
        trace["hand_plan"] = dict(complete=True, nodes=nodes, alternatives=len(plans),
                                  turns_before=turns, turns_after=plans[picked][0],
                                  singles_before=singles, singles_after=plans[picked][1],
                                  q_gap=round(high - options[picked][1], 5))
    return options[picked][0].response() if picked != chosen else None
