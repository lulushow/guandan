"""Protect a strong bomb from being split by an ordinary play before first place."""
from collections import Counter
from math import comb, prod
from time import monotonic, perf_counter

from counter_model import _COPIES, _minimal_counters, _strongest, strength as bomb_strength
from endgame import public_remainder
from reserve_plan import Routes, high_cost, route_loss, saves_control
from rules import INDEX, PARTNER, RANKS, SEATS, WINDOW, rank, strength, table_target, validate


def _reserve(hand):
    # The counter model uses two 54-bit decks. A duplicate is a second physical
    # copy, so spending one of two identical cards need not break a flush.
    bits = 0
    for card in hand:
        bit = 1 << INDEX[card]
        bits |= bit << 54 if bits & bit else bit
    return _strongest(bits)


def cover_last_bomb(req, events, target, deadline, trace=None):
    """The preceding rival just bombed down to one. Can partner plausibly cover?

    Each minimal beating subset has inclusion probability C(hand,k)/C(pool,k).
    Their sum is an upper bound under a uniform deal; stop as soon as this
    screen can no longer justify a mandatory counter.
    """
    if target.tier <= 1 or deadline - monotonic() <= .005:
        return False
    cutoff = perf_counter() + .003
    position = public_remainder(req, events)
    if not position:
        return False
    counts, pool = position
    previous = SEATS[SEATS.index(req["seat"]) - 1]
    if counts[previous] != 1 or not events or events[-1].seat != previous:
        return False
    last, _ = table_target([dict(events[-1].response, seat=previous)])
    if last != target:
        return False
    size = counts[PARTNER[req["seat"]]]
    n = pool.total()
    physical = {c: copies[:pool[c]] for c, copies in _COPIES.items()}
    upper = 0.
    for bits in _minimal_counters(physical, target, size):
        k = bits.bit_count()
        upper += comb(size, k) / comb(n, k)
        if upper > .05 or perf_counter() >= cutoff:
            return False
    if perf_counter() >= cutoff or monotonic() >= deadline:
        return False
    if trace is not None:
        trace["last_bomb"] = dict(owner=previous, partner_left=size,
                                  partner_counter_upper_uniform=round(upper, 7))
    return True


def _exit_risk(pool, size):
    """Uniform physical-deal risk screen, not a posterior on the leader's hand."""
    if size < 6 or pool.total() < size or pool["H2"]:
        return None
    groups = Counter(rank(c) for c in pool.elements())
    ways = sum(comb(groups[r], size) for r in RANKS[:13])
    if size == 6:
        # With no unlocated wildcards the natural rank patterns are disjoint.
        for span, copies in ((2, 3), (3, 2)):
            for i in range(len(WINDOW) + 1 - span):
                ways += prod(comb(groups[r], copies) for r in WINDOW[i:i+span])
    return ways / comb(pool.total(), size)


def _cost(groups, move):
    taken = Counter(map(rank, move.cards))
    return (move.wild_used, sum(max(0, strength(c) - 13) for c in move.cards),
            sum(0 < n < groups[r] for r, n in taken.items()),
            sum(groups[r] - n == 1 for r, n in taken.items()))


def _direct_info(trace, cards, direct, base_q):
    """Reuse existing bomb diagnoses. No second search, and no new bomb choice."""
    if direct is None:
        return None
    move, q = direct
    response = move.response()
    left = cards - Counter(move.cards)
    prior = next((c for c in trace.get("bomb_candidates", ()) if c["action"] == response), {})
    turns = (prior.get("follow") or {}).get("turns")
    # Unpaired jokers must be singles. If no existing search evaluated this
    # bomb, report only what is certain and leave ambiguous tails unknown.
    singles = sum(left[j] == 1 for j in ("BJ", "RJ"))
    short = None
    if turns is not None:
        short = turns <= 2
    elif left.total() <= 2:
        short = True
    elif (singles == 2 or left.total() > 20 or
          (prior.get("follow") or {}).get("route") == "no_short_line"):
        short = False
    return dict(action=response, q=round(q, 6), q_gap=round(base_q - q, 6),
                left=left.total(), short_tail=short, turns=turns,
                timing_gain=prior.get("gain"))


def protect_reserve(req, events, scored, best, deadline, trace=None, *, plan=True, committed=False):
    """Return only a scored legal replacement. Proof searches retain priority."""
    hand = req["hand"]
    if (best.get("action") != "play" or req.get("finished") or req.get("stage") == "CHECK"
            or len(events) != req["seq"] - 1 or len(hand) <= len(best["cards"]) + 2
            or deadline - monotonic() <= .010):
        return None
    cutoff = perf_counter() + (.008 if plan else .004)
    before = _reserve(hand)
    if before[0] not in (3, 4, 5):
        return None
    cards = Counter(hand)
    after = _reserve((cards - Counter(best["cards"])).elements())
    if after[:2] >= before[:2]:
        return None
    original = None
    pass_q = None
    direct = None
    target, owner = table_target(req["current_trick"])
    for i, (move, q) in enumerate(scored):
        if i % 64 == 0 and perf_counter() >= cutoff:
            return None
        if move is None:
            pass_q = q
        elif move.n == len(hand):
            return None
        elif (move.tier > 1 and bomb_strength(move) == before and
              (direct is None or q > direct[1]) and not validate(hand, move.response(), target)):
            direct = move, q
        elif move.response() == best:
            original, base_q = move, q
    if original is None or original.tier != 1:
        return None
    me = req["seat"]
    mate = PARTNER[me]
    if owner == mate or validate(hand, best, target):
        return None
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, pool = position
    enemies = [s for s in SEATS if s not in (me, mate)]
    detail = dict(original=best, selected=best, changed=False, before=before, after=after,
                  reason="no_safe_alternative", q_gap=None)
    if trace is not None:
        detail.update(original_q=round(base_q, 6), pass_q=pass_q,
                      direct=_direct_info(trace, cards, direct, base_q))
        trace["reserve_guard"] = detail
    if counts[mate] <= 3 or min(counts[s] for s in enemies) <= 5:
        detail["reason"] = "short_hand"
        return None

    if plan:
        detail["plan"] = dict(rejected={}, checked=0)
        if committed:
            # Do not erase a move already selected by a tactical comparison.
            detail["plan"]["rejected"]["prior_choice"] = 1
            detail["reason"] = "prior_choice"
            return None
    try:
        response = _choose(req, scored, original, base_q, pass_q, position, detail, cutoff)
        if perf_counter() >= cutoff or monotonic() >= deadline:
            raise TimeoutError
        return response
    except TimeoutError:
        detail.update(reason="budget", changed=False, selected=best, q_gap=None)
        if plan:
            detail["plan"]["rejected"]["budget"] = 1
            detail["plan"].pop("selected", None)
            detail["plan"].pop("kind", None)
        return None


def _choose(req, scored, original, base_q, pass_q, position, detail, cutoff):
    # First try a different physical realization or a close ordinary response.
    # Never split extra groups, spend more control, or weaken a reply.
    hand = req["hand"]
    cards = Counter(hand)
    target, owner = table_target(req["current_trick"])
    me, mate = req["seat"], PARTNER[req["seat"]]
    counts, pool = position
    before, after = detail["before"], detail["after"]
    groups = Counter(map(rank, hand))
    cost = _cost(groups, original)
    picked, value = None, float("-inf")
    plan = detail.get("plan")
    routes = None
    early = len(hand) > 12

    def reject(reason, move, option=None):
        blocked = plan["rejected"]
        blocked[reason] = blocked.get(reason, 0) + 1
        if "veto" not in plan:
            plan["veto"] = dict(reason=reason, action=move.response() if move else {"action":"pass"},
                                route=option)

    def compare_route(move, left, reserve):
        nonlocal routes
        if routes is None:
            routes = Routes(cards, cutoff)
            rest = cards - Counter(original.cards)
            plan["base"] = routes.evaluate(rest, original, after, lock=False)
        return routes.evaluate(left, move or original, reserve, lock=True)

    for move, q in scored:
        if perf_counter() >= cutoff:
            raise TimeoutError
        if (move is None or move.kind != original.kind or move.bits == original.bits
                or q <= value or base_q - q > .08 or (target and move.main < original.main)
                or any(a > b for a, b in zip(_cost(groups, move), cost))):
            continue
        if validate(hand, move.response(), target):
            continue
        left = cards - Counter(move.cards)
        reserve = _reserve(left.elements())
        if reserve[:2] < before[:2]:
            continue
        if plan is not None:
            plan["checked"] += 1
            if high_cost(original, move, early):
                reject("high_cost", move)
                continue
            same_ranks = (Counter(map(rank, move.cards)) == Counter(map(rank, original.cards))
                          and move.wild_used == original.wild_used)
            option = compare_route(move, left, reserve)
            loss = route_loss(plan["base"], option)
            flexible = None
            # On an equally strong reply we may preserve the option of a
            # counter without committing to spend it. If the trick continues
            # we can still unlock those cards for an ordinary sequence.
            equal_reply = (target is not None and move.main == original.main
                           and plan["base"]["turns"] > 3
                           and (same_ranks or move.wild_used < original.wild_used))
            # A strictly cheaper lead can save control cards and keep a
            # full-speed fallback. Do not disturb an existing two-play exit.
            cheaper_lead = (target is None and plan["base"]["turns"] > 2
                            and saves_control(original, move))
            if loss and (equal_reply or cheaper_lead):
                flexible = routes.evaluate(left, move, reserve, lock=False)
                loss = route_loss(plan["base"], flexible)
            if loss:
                reject(loss, move, option)
                continue
            plan["selected"] = option
            plan["kind"] = "suit" if same_ranks else "rank"
            plan["flexible"] = flexible
            plan["saves_control"] = cheaper_lead
        picked, value = move.response(), q
    reason = "keep_shape"
    if picked is None:
        if plan is not None and plan["rejected"]:
            # A veto of an expensive alternative must not silently become a pass.
            detail["reason"] = plan["veto"]["reason"]
            return None
        # Yield only a recent ordinary combination when a high reserve can
        # cover a subsequent bomb. Never give a short rival a free last play.
        if (owner != SEATS[SEATS.index(me) - 1] or pass_q is None or base_q - pass_q > .35
                or original.n < 5 or len(hand) - original.n <= 6 or before[0] < 4
                or after[0] >= 3 or not 6 <= counts[owner] <= 10
                or counts[mate] > 9 or counts[PARTNER[owner]] <= 6):
            return None
        risk = _exit_risk(pool, counts[owner])
        detail.update(owner_left=counts[owner], owner_exit_uniform=risk)
        if risk is None or risk > .001:
            detail["reason"] = "possible_exit"
            return None
        if plan is not None:
            # A pass is an option to counter an imminent bomb, not a promise
            # to play it. Preserve a short finish or an ordinary retake.
            plan["checked"] += 1
            option = compare_route(None, cards, before)
            base = plan["base"]
            if (base["turns"] <= 3 or base["cover"] or base["run_cards"] >= 10
                    or counts[mate] > counts[owner]):
                detail["reason"] = ("lost_cover" if base["cover"] else
                                    "yield_lead" if counts[mate] > counts[owner] else "break_chain")
                reject(detail["reason"], None, option)
                return None
            plan.update(kind="pass", selected=option)
        picked, value, reason = {"action": "pass"}, pass_q, "keep_counter"
    detail.update(changed=True, selected=picked, reason=reason, q_gap=round(base_q - value, 6))
    return picked
