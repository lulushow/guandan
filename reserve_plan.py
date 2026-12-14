"""Compare ordinary routes with and without committing a physical bomb."""
from collections import Counter
from dataclasses import replace
from itertools import combinations
from time import perf_counter

from chain_risk import can_follow_plain
from counter_model import _COPIES
from hand_plan import ordinary_templates
from rules import RANKS, SUITS, WINDOW, rank, strength


# Four count bits and a borrow guard. The bomb-free planner's narrower
# representation cannot encode eight natural copies of a single rank.
_UNITS = {r: 1 << (5 * i) for i, r in enumerate((*RANKS, "H2"))}
_GUARD = sum(_UNITS.values()) << 4


def _patterns():
    """Multi-rank plays, including physical wildcard substitutions."""
    groups = [dict() for _ in range(3)]
    templates = ordinary_templates()
    templates.extend((r,) * n for r in RANKS[:13] for n in range(4, 11))
    templates.append(("BJ", "BJ", "RJ", "RJ"))
    for play in templates:
        total = sum(_UNITS[r] for r in play)
        natural = [r for r in play if r not in ("BJ", "RJ")]
        distinct = len(set(play))
        run = len(play) if distinct == 5 or (len(play) == 6 and distinct > 1) else 0
        for wild, group in enumerate(groups):
            if wild == len(play) or (not wild and distinct == 1):
                continue  # Pure groups are handled directly by the solver.
            for replaced in combinations(natural, wild):
                bits = total + wild * _UNITS["H2"] - sum(_UNITS[r] for r in replaced)
                group[bits] = max(group.get(bits, 0), run)
    return tuple(tuple(group.items()) for group in groups)


_PATTERNS = _patterns()


def _encode(cards):
    return sum(_UNITS[c if c == "H2" else rank(c)] * n for c, n in cards.items())


def free_cards(cards, bomb):
    """Remove a real realization of the strongest bomb; retain duplicate faces."""
    tier, n, power, suit = bomb
    if not tier:
        return cards.copy()
    if tier == 4:
        # Prefer natural cards. A spare wild remains available to every run.
        faces = [SUITS[4-suit] + r for r in WINDOW[power-5:power]]
        spent = Counter(c if cards[c] else "H2" for c in faces)
    elif tier == 6:
        spent = Counter(RJ=2, BJ=2)
    else:
        spent = Counter({c: count for c, count in cards.items()
                         if c == "H2" or strength(c) == power})
    if spent.total() != n or not spent <= cards:
        raise ValueError("Reserve does not fit remaining cards")
    return cards - spent


def _cover(cards, play):
    # An opponent needs a strictly intermediate main rank. A higher adjacent
    # pair alone cannot regain control after a legal overcall.
    bits = sum(sum(_COPIES[c][:n]) for c, n in cards.items())
    return can_follow_plain(bits, replace(play, main=play.main + 1))


class Routes:
    """Share bounded exact partition work across moves on one hand."""
    def __init__(self, cards, cutoff):
        self.cutoff = cutoff
        self.memo = {0: (0, 0, 0)}
        state = _encode(cards)
        by_rank = {u: [] for u in _UNITS.values() if state & (15 * u)}
        for group in _PATTERNS[:cards["H2"] + 1]:
            for i, (bits, run) in enumerate(group):
                if i % 64 == 0 and perf_counter() >= cutoff:
                    raise TimeoutError
                if ((state | _GUARD) - bits) & _GUARD == _GUARD:
                    for u in by_rank:
                        if bits & (15 * u):
                            by_rank[u].append((bits, run))
        self.pivots = sorted(by_rank.items(), key=lambda pair: len(pair[1]))

    def solve(self, state):
        """Minimize turns, then loose singles, then maximize disjoint run cards."""
        if state in self.memo:
            return self.memo[state]
        if len(self.memo) >= 2400 or perf_counter() >= self.cutoff:
            raise TimeoutError
        unit, options = next(pair for pair in self.pivots if state & (15 * pair[0]))
        # Any partition either uses this rank in a mixed group, or all
        # remaining copies of it can be shed together in one legal play.
        same = state & (15 * unit)
        turns, singles, neg_run = self.solve(state - same)
        best = turns + 1, singles + (same == unit), neg_run
        for bits, run in options:
            if ((state | _GUARD) - bits) & _GUARD == _GUARD:
                turns, singles, neg_run = self.solve(state - bits)
                best = min(best, (turns + 1, singles, neg_run - run))
        self.memo[state] = best
        return best

    def evaluate(self, cards, play, bomb, *, lock):
        free = free_cards(cards, bomb)
        turns, singles, neg_run = self.solve(_encode(free if lock else cards))
        if lock:
            turns += 1
            if bomb[0] == 4:
                neg_run -= 5
        return dict(turns=turns, singles=singles, run_cards=-neg_run,
                    cover=_cover(free, play))


def high_cost(original, move, early):
    """Keep high controls by rank, including a full house's accompanying pair."""
    old = sorted(map(strength, original.cards), reverse=True)
    new = sorted(map(strength, move.cards), reverse=True)
    floor = 10 if early else 12
    return (any(b >= floor and b > a for a, b in zip(old, new))
            or early and move.main > original.main + 2)


def saves_control(original, move):
    """A lower free lead should not spend a higher card elsewhere in the group."""
    if move.main >= original.main:
        return False
    old = sorted(map(strength, original.cards), reverse=True)
    new = sorted(map(strength, move.cards), reverse=True)
    return (all(b <= a for a, b in zip(old, new))
            and any(a >= 10 and b < a for a, b in zip(old, new)))


def route_loss(base, option):
    if option["turns"] > base["turns"] or option["singles"] > base["singles"]:
        return "slow_exit"
    # Each run uses five or six cards. On a residual hand of at most 26
    # cards, integer division by five counts the disjoint groups exactly.
    if option["turns"] == base["turns"] and option["run_cards"] // 5 < base["run_cards"] // 5:
        return "break_chain"
    if base["cover"] and not option["cover"] and option["turns"] >= base["turns"]:
        return "lost_cover"
    return None
