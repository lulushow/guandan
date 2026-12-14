"""Partner support and wind handoffs, based solely on public plays and our hand."""
from collections import Counter
from math import comb
from time import monotonic, perf_counter

from endgame import public_remainder
from headrace import _threats, _two_turn_finish
from rules import PARTNER, POWER, SEATS, beats, generate, rank, strength, table_target


PASS = {"action": "pass"}


def _waiting(me, owner, counts):
    """Seats still able to answer if we pass, before the trick is closed."""
    i = SEATS.index(me)
    order = SEATS[i + 1:] + SEATS[:i]
    return [s for s in order[:order.index(owner)] if counts[s]]


def _one_lead(n, pool, deadline):
    """Can this seat finish on a free lead for every possible allocation?"""
    if n == 1:
        return True
    if n == pool.total() and n <= 10:
        # Two players left. One complete legal declaration is sufficient.
        return any(m.n == n for m in generate(list(pool.elements()), deadline))
    if n not in (2, 3):
        return False
    # Sufficient condition for every unseen pair or triple to be legal.
    ranks = {rank(card) for card, amount in pool.items() if amount and card != "H2"}
    return len(ranks) == 1 and not ranks.intersection(("RJ", "BJ"))


def _finish_risk(pool, size, target):
    """Physical draw probability of immediately answering with 1–3 cards."""
    if size > 3 or target.tier != 1 or target.n != size:
        return 0.
    natural = Counter()
    for card, n in pool.items():
        if card != "H2" and n:
            natural[rank(card)] += n
    wild = pool["H2"]
    ways = comb(wild, size) if POWER["2"] > target.main else 0
    for r, count in natural.items():
        if POWER[r] > target.main:
            limit = 0 if r in ("BJ", "RJ") else min(wild, size - 1)
            ways += sum(comb(wild, k) * comb(count, size - k) for k in range(limit + 1))
    return ways / comb(pool.total(), size)


def _exposes_third(pool, size):
    """Can the sole rival go out immediately over our partner's last single?"""
    if size == 1:
        return len({strength(c) for c, n in pool.items() if n}) > 1
    if 4 <= size <= 10:
        # One unknown card belongs to partner. Any size-card bomb in the
        # pool can be the rival's whole hand, regardless of partner's rank.
        return any(m.n == size and m.tier > 1 for m in _threats(pool, size))
    return False


def cooperate(req, events, scored, best, deadline, trace=None):
    """Return (reason, response) for a justified change to a live trick.

    Passing preserves an active partner's lead. An *out* partner's lead comes
    to us instead, but only after all remaining seats have declined to answer.
    A new play reopens the trick to opponents who have already passed.
    """
    if (deadline - monotonic() <= .035 or not scored or not events
            or len(events) != req["seq"] - 1 or req.get("stage") == "CHECK"):
        return None
    cutoff = perf_counter() + .006
    me = req["seat"]
    mate = PARTNER[me]
    target, owner = table_target(req["current_trick"])
    if owner == me:
        return None
    done = {row["seat"] for row in req["finished"]}
    following = SEATS[(SEATS.index(me) + 1) % 4]
    if me in done or (owner is None and done != {following}):
        return None
    if owner is not None:
        last = next((e for e in reversed(events) if e.response["action"] == "play"), None)
        if (not last or last.seat != owner or last.finished != (owner in done)
                or table_target([dict(last.response, seat=owner)])[0] != target):
            return None
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, pool = position
    waiting = _waiting(me, owner, counts) if owner else []
    enemies = [s for s in SEATS if s not in (me, mate) and counts[s]]
    if not enemies or (owner in done and owner != mate and PARTNER[owner] not in enemies):
        return None
    if owner is None and counts[mate] != 1:
        return None
    if owner in enemies and not (counts[owner] == 1 and 1 <= counts[mate] <= 3
                                 and target.n > counts[mate]):
        return None
    if owner == mate and counts[mate] > 3 and not any(counts[s] <= 3 for s in waiting):
        return None
    hand = req["hand"]
    if any(m is not None and m.n == len(hand) for m, _ in scored):
        return None  # Never displace a direct finish, including our own first.
    local_deadline = min(deadline, monotonic() + max(0., cutoff - perf_counter()))
    ranking = sorted(scored, key=lambda item: -item[1])
    top, high = ranking[0]
    if (top.response() if top else PASS) != best:
        return None  # An earlier selection already superseded the raw model.
    pass_q = next((q for m, q in ranking if m is None), None)
    if perf_counter() >= cutoff:
        return None

    def change(reason, action, basis, **details):
        if action == best or perf_counter() >= cutoff or monotonic() >= deadline:
            return None
        if trace is not None:
            trace["cooperation"] = dict(reason=reason, basis=basis, owner=owner,
                                        owner_out=owner in done, waiting=waiting,
                                        partner_left=counts[mate], **details)
        return reason, action

    if owner is None:
        # The intervening opponent is out. Give our partner the very next
        # turn on a single that every allocation of their last card beats.
        # Once the rival owns first place we need *both* second and third.
        # Preserve a two-play exit followed by a low single for our partner.
        if _exposes_third(pool, counts[enemies[0]]):
            return None
        lowest = min(strength(c) for c, n in pool.items() if n)
        if top.n == len(hand) - 1:
            last = next((Counter(hand) - Counter(top.cards)).elements())
            if strength(last) < lowest:
                return None
        for m, _ in ranking:
            if m is not None and m.n == 1 and m.main < lowest:
                return change("feed_partner", m.response(), "all_remaining_singles_beat",
                              receiver=mate, lowest_unseen=lowest)
        return None
    if pass_q is None:
        return None
    threats = _threats(pool, max(counts[s] for s in enemies))
    sizes = {counts[s] for s in enemies}

    def safe(move):
        # Exclude a one-move finish by either opponent, even the one who
        # passed before us and would be entitled to respond again.
        return not any(r.n in sizes and beats(r, move) for r in threats)

    if owner in enemies:
        # The owner can lead their last card if the other rival passes.
        # Our short partner has too few cards for this shape or a bomb.
        if top is None:
            for m, _ in ranking:
                if m is not None and safe(m):
                    return change("cover_partner", m.response(), "partner_cannot_block",
                                  opponent=owner, opponent_left=1, target_size=target.n)
        return None

    if owner != mate:
        # The other side's finisher is still winning this trick. Intercept if
        # their partner can finish on a free lead. If our teammate can still
        # intervene, only block an immediate finish ahead of that teammate.
        receiver = PARTNER[owner]
        if not _one_lead(counts[receiver], pool, local_deadline):
            return None
        if mate in waiting and (waiting[0] != receiver or
                                 _finish_risk(pool, counts[receiver], target) < .5):
            return None
        if top is not None and safe(top):
            return None
        for m, _ in ranking:
            if m is not None and safe(m):
                return change("deny_wind", m.response(), "receiver_can_finish",
                              receiver=receiver, receiver_left=counts[receiver])
        return None

    # Opposite seats: at most one rival has yet to respond to our partner.
    can_answer = any(r.n <= counts[s] and beats(r, target) for s in waiting for r in threats)
    if owner in done and not can_answer and len(done) == 1:
        # Our partner is first and the wind is guaranteed. On the free lead
        # second_place_play can still use any two-turn finish available now.
        return change("receive_wind", PASS, "safe_free_lead")
    if owner in done and len(hand) <= 12 and perf_counter() < cutoff:
        # Passing is optional. Beating a finished partner can secure a higher
        # placement if our remaining cards are a single unbeatable last play.
        moves = generate(hand, local_deadline)
        if perf_counter() >= cutoff:
            return None
        legal = [m for m, _ in ranking if m is not None]
        finish = _two_turn_finish(hand, legal, moves, threats, [counts[s] for s in enemies],
                                  0, best, local_deadline)
        if finish is not None:
            return change("receive_wind", finish, "guaranteed_two_turn_finish")
    if perf_counter() >= cutoff:
        return None
    if not can_answer:
        if owner in done:
            # With no possible reply we get a free lead and retain the option
            # to play exactly the same cards, or any other legal opening.
            return change("receive_wind", PASS, "safe_free_lead")
        if _one_lead(counts[mate], pool, local_deadline):
            if done and counts[mate] == 1 and _exposes_third(pool, counts[enemies[0]]):
                return None
            return change("yield_partner", PASS, "partner_can_finish")
        if not done and counts[mate] <= 3 and len(hand) > 12 and high - pass_q <= .04:
            return change("yield_partner", PASS, "short_partner_safe_lead",
                          q_gap=round(high - pass_q, 5))
        return None

    # Passing on a teammate is dangerous when the intervening enemy could
    # respond with their entire hand. A close score permits a cautious block,
    # large overrides require an immediate threat under most allocations.
    following = waiting[0]
    risk = _finish_risk(pool, counts[following], top or target)
    if 4 <= counts[following] == pool.total() <= 10:
        risk = float(any(m.n == counts[following] and beats(m, top or target)
                         for m in generate(list(pool.elements()), local_deadline)))
    if risk <= 0:
        return None
    for m, q in ranking:
        if m is not None and safe(m) and (risk >= .5 or high - q <= .35 * risk):
            return change("cover_partner", m.response(), "block_immediate_finish",
                          opponent=following, opponent_left=counts[following],
                          finish_risk=round(risk, 5), q_gap=round(high - q, 5))
    return None
