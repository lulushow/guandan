"""Immediate first-place risk when the next opponent holds one to three cards."""
from collections import Counter
from math import comb

from rules import DECK, POWER, RANKS, SEATS, rank, table_target


class NextOpponent:
    def __init__(self, count, stronger, pass_target):
        self.count = count
        self.stronger = stronger
        self.pass_target = pass_target

    def risk(self, move):
        """Probability the next seat can immediately go out on this action."""
        target = self.pass_target if move is None else move
        if target is None:
            return self.stronger[0]
        if target.tier != 1 or target.n != self.count:
            return 0.0
        return self.stronger[target.main]


def _split_five_card_lead(events, following, target, size):
    """Detect a free lead that would have been a full house with a one-move tail.

    Before the first finish, the next opponent acted three events ago. A pair
    played over another pair gives no such information about the last triple.
    """
    if len(events) < 6 or (target.kind, size) not in (("TRIPLET", 2), ("PAIR", 3)):
        return False
    lead = events[-3]
    return (lead.seat == following and lead.response["action"] == "play" and
            len(lead.response["cards"]) == target.n and
            all(e.response["action"] == "pass" for e in events[-6:-3]) and
            all(e.response["action"] == "pass" for e in events[-2:]))


def next_opponent(req, events):
    """Uniform physical allocations conditional on public cards and seat counts."""
    if req.get("finished") or not events or len(events) != req["seq"] - 1:
        return None
    seat = req["seat"]
    following = SEATS[(SEATS.index(seat) + 1) % 4]
    size = 27 - sum(len(e.response.get("cards") or ()) for e in events if e.seat == following)
    if not 1 <= size <= 3:
        return None
    target, owner = table_target(req["current_trick"])
    if owner == following and _split_five_card_lead(events, following, target, size):
        # The baseline normally finishes when possible. Do not boost an
        # expensive block on a uniform tail prior that contradicts its lead.
        # The model and the separate guaranteed-finish search still run.
        return None
    pool = Counter(DECK)
    pool.subtract(req["hand"])
    for event in events:
        pool.subtract(event.response.get("cards") or ())
    if min(pool.values()) < 0 or pool.total() < size:
        return None

    # For each possible set of physical cards, use the strongest legal declaration
    # with the entire hand. Only singles, pairs and triples can finish at this size.
    denominator = comb(pool.total(), size)
    wild = pool.pop("H2", 0)
    counts = Counter()
    for card, count in pool.items():
        counts[rank(card)] += count
    ways = Counter()
    if wild >= size:
        ways[POWER["2"]] = comb(wild, size)
    for r in RANKS:
        use_wild = 0 if r in ("BJ", "RJ") else wild
        for w in range(min(size - 1, use_wild) + 1):
            ways[POWER[r]] += comb(use_wild, w) * comb(counts[r], size - w)
    stronger = [sum(n for power, n in ways.items() if power > target) / denominator
                for target in range(POWER["RJ"] + 1)]
    # With four players still active, our pass returns the lead to the next
    # seat when that seat played the current winning move.
    return NextOpponent(size, stronger, None if owner == following else target)


def reduce_head_threat(threat, scored, best, can_pass):
    """Keep DanLM's ordering unless a scored action sufficiently reduces immediate danger."""
    if threat is None:
        return None
    best_move, best_q = next(((m, q) for m, q in scored
                             if ({"action": "pass"} if m is None else m.response()) == best),
                            (None, None))
    if best_q is None:
        return None
    original_risk = threat.risk(best_move)
    if not original_risk:
        return None

    selected, selected_risk = best_move, original_risk
    value = best_q
    for move, q in scored:
        if move is None and not can_pass:
            continue
        risk = threat.risk(move)
        reduction = original_risk - risk
        if reduction <= 0:
            continue
        # Q scores are on the model's return scale. Losing first place on the
        # very next turn is decisive; let small risks leave a strong Q lead intact.
        adjusted = q + 2.0 * reduction
        if adjusted > value:
            selected, selected_risk, value = move, risk, adjusted
    if selected_risk == original_risk:
        return None
    response = {"action": "pass"} if selected is None else selected.response()
    return response, original_risk, selected_risk
