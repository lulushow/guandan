"""Look for consecutive leads after a bomb, without seeing any other hand."""
from collections import Counter
from time import monotonic, perf_counter

from chain_risk import ReserveRisk, make_risk, ordinary_reply, response_risk
from counter_model import CounterRisk, strength
from endgame import public_remainder
from head_rollout import paired_head
from headrace import _threats
from hold_belief import HoldBelief
from rules import beats, contains, generate, mask, rank, table_target


def _survives(lead, bomb, model):
    """Conditional fraction with no enemy reply to lead, assuming the bomb held.

    Use the same hidden assignments for both rounds. Even an opponent who
    declined to counter the bomb can still hold a bomb on the next round.
    """
    total = safe = 0.
    if bomb is not None:
        rate, _ = model.choices.willingness(model.own - bomb.n)
        threshold = strength(bomb)
    for i, ((x,y), (a,b,w)) in enumerate(model.scenarios()):
        if i % 16 == 0 and perf_counter() >= model.cutoff:
            raise TimeoutError
        # With an actual regained lead the passes are already in HoldBelief.
        weight = w if bomb is None else w * (1. - rate) ** (int(x > threshold) + int(y > threshold))
        total += weight
        if lead.tier > 1:
            blocked = max(x,y) > strength(lead)
        else:
            blocked = (x[0] > 1 or y[0] > 1 or ordinary_reply(a, lead) or ordinary_reply(b, lead))
        if not blocked:
            safe += weight
    return safe / total if total else 0.


def _routes(moves, state, cutoff):
    """Distinct opening groups leaving one legal play, or two if needed."""
    by_bits = {}
    for move in moves:
        if move.bits not in by_bits or strength(move) > strength(by_bits[move.bits]):
            by_bits[move.bits] = move
    if state in by_bits:
        return 1, [(by_bits[state],)]
    direct = [(m, by_bits[state-m.bits]) for m in moves if state-m.bits in by_bits]
    if direct:
        return 2, direct
    ordered = sorted(by_bits.values(), key=lambda m: (m.tier, m.n, m.main), reverse=True)
    routes = []
    for first in ordered[:32]:
        if perf_counter() >= cutoff:
            raise TimeoutError
        tail = state - first.bits
        for second in ordered:
            if contains(tail, second.bits) and tail-second.bits in by_bits:
                routes.append((first, second, by_bits[tail-second.bits]))
                break
    return (3, routes) if routes else (None, [])


def follow_up(req, bomb, prediction, model, threats, deadline):
    """Estimate the value of a free lead followed by a second free lead or exit."""
    rest = list((Counter(req["hand"]) - Counter(bomb.cards)).elements())
    lead_prob = 1. - prediction["counter_risk"]
    result = dict(left=len(rest), lead=lead_prob, continuation=None, turns=None,
                  next_play=None, route="long_tail", bonus=0.)
    if not 1 <= len(rest) <= 14:
        return result
    if perf_counter() >= model.cutoff or monotonic() >= deadline:
        raise TimeoutError
    moves = generate(rest, deadline)
    turns, lines = _routes(moves, mask(rest), model.cutoff)
    if not lines:
        result["route"] = "no_short_line"
        return result
    # Only the first of these moves needs to draw no reply for the second
    # lead. The remaining moves are a partition, not a guaranteed win.
    options = {}
    for line in lines:
        move = line[0]
        shape = move.kind, move.n
        if turns == 3 and isinstance(model, ReserveRisk):
            shape += (line[1].kind, strength(line[1]))
        if shape not in options or strength(move) > strength(options[shape][0]):
            options[shape] = line
    probability, selected = -1., None
    best_path = None
    for line in sorted(options.values(), key=lambda l: strength(l[0]), reverse=True)[:6]:
        if perf_counter() >= model.cutoff or monotonic() >= deadline:
            raise TimeoutError
        move = line[0]
        if isinstance(model, ReserveRisk):
            path = response_risk(model, move, bomb, line[1] if turns == 3 else None)
            # A three-play exit requires two consecutive uncontested leads.
            if best_path is None or (path["through"], path["survive"]) > (
                    best_path["through"], best_path["survive"]):
                best_path, probability, selected = path, path["survive"], line
            if path["through"] >= 1.:
                break
            continue
        safe = turns == 1 or not any(beats(reply, move) for reply in threats)
        rate = 1. if safe else _survives(move, bomb, model)
        if rate > probability:
            probability, selected = rate, line
        if safe:
            break
    chance = lead_prob * probability
    result.update(continuation=chance, turns=turns, next_play=selected[0].response(),
                  route="finish" if turns == 1 else "two_plays" if turns == 2 else "three_plays")
    if best_path is not None:
        result["interruption"] = best_path
        result["uncontested_exit"] = lead_prob * best_path["through"]
        result["line"] = [m.response() for m in selected]
        # Holding a lead alone earns no bonus. Score by paired races instead.
        return result
    # Single-turn tails already get the existing P0 finish bonus. Only
    # reward a short multi-play plan when the second lead is well supported.
    if turns in (2, 3) and chance >= .70:
        result["bonus"] = (.07 if turns == 2 else .035) * chance
    return result


def _two_play_lead(req, events, scored, best, deadline, trace, choices, counts, stock):
    """Re-evaluate a short finish after the actual passes, without committing to a stale plan."""
    me = req["seat"]
    if choices is None or any(n <= 3 for s, n in counts.items() if s != me):
        return None
    whole = mask(req["hand"])
    groups = {m.bits: m for m, _ in scored if m}
    high = max(q for _, q in scored)
    options = [(m, q) for m, q in scored if m and high - q <= .07 and whole - m.bits in groups]
    if not options or all(m.response() == best for m, _ in options):
        return None
    cutoff = perf_counter() + .012
    model = CounterRisk(choices, req, counts, stock, cutoff, belief=HoldBelief(req, events))
    selected, value = None, high
    rates = {}
    try:
        for m, q in sorted(options, key=lambda pair: -pair[1]):
            if monotonic() >= deadline or perf_counter() >= cutoff:
                return None
            shape = (m.kind, strength(m))
            if shape not in rates:
                if len(rates) >= 8:
                    return None
                rates[shape] = _survives(m, None, model)
            chance = rates[shape]
            if chance >= .70 and q + .07 * chance > value:
                selected, value = m, q + .07 * chance
    except TimeoutError:
        return None
    if (selected is None or selected.response() == best
            or monotonic() >= deadline or perf_counter() >= cutoff):
        return None
    if trace is not None:
        trace["initiative"] = dict(turns=2, second=groups[whole - selected.bits].response(),
                                   safe_rate=round(rates[selected.kind, strength(selected)], 5))
    return selected.response()


def _preserves_groups(hand, opening, other):
    """Do not spend a bomb or split more groups merely to avoid a plain reply."""
    if (opening.tier > 1 or other.tier > 1 or opening.wild_used > other.wild_used
            or opening.n < other.n):
        return False
    full = Counter(map(rank, hand))
    def cost(move):
        taken = Counter(map(rank, move.cards))
        return sum(full[r] for r, n in taken.items() if n < full[r])
    return cost(opening) <= cost(other)


def _review_lead(req, events, scored, best, deadline, trace, choices, profile, counts, stock):
    """Re-rank near-tied leads after the actual passes, accounting for both types of cut."""
    cutoff = perf_counter() + .045
    risk = make_risk(choices, req, counts, stock, events, profile, cutoff)
    high = max(q for m, q in scored)
    options = [(m, q) for m, q in sorted(scored, key=lambda p: -p[1]) if m and high - q <= .08]
    if not options or options[0][0].response() != best:
        return None
    selected = None
    values = {}
    try:
        paths = {}
        if len(req["hand"]) <= 14:
            turns, lines = _routes([m for m, _ in scored if m], mask(req["hand"]), cutoff)
            for line in lines:
                paths[line[0].bits] = line
        seen = set()
        for move, q in options:
            if monotonic() >= deadline or perf_counter() >= cutoff:
                raise TimeoutError
            line = paths.get(move.bits)
            second = line[1] if line and len(line) == 3 else None
            key = (move.kind, strength(move), bool(line), (second.kind, strength(second)) if second else None)
            if key in seen:
                continue
            seen.add(key)
            detail = response_risk(risk, move, second=second)
            # Reward a finish in sight. Spend very little on holding initiative
            # alone, especially if this means breaking a group.
            finish = detail["through"] if line else 0.
            score = q + .06 * finish + .055 * detail["survive"] - .12 * detail["immediate_exit"]
            values[move] = (score, detail, len(line) if line else None)
            if len(seen) >= 6:
                break
        if monotonic() >= deadline or perf_counter() >= cutoff:
            raise TimeoutError
        original = options[0][0]
        selected = max(values, key=lambda m: values[m][0])
        change = (selected != original and values[selected][0] - values[original][0] >= .005
                  and all(n > 3 for s,n in counts.items() if s != req["seat"]))
        if change and not values[selected][2]:
            change = (values[selected][1]["survive"] - values[original][1]["survive"] >= .25
                      and _preserves_groups(req["hand"], selected, original))
        trial = None
        proposed = selected
        if change:
            risk.cutoff = perf_counter() + .175
            trial = paired_head(req, risk, selected, original, None, deadline)
            # Veto an apparently safe lead that sacrifices our team's head
            # race. For long tails require positive paired support as well.
            change = trial["adjustment"] >= 0 if values[selected][2] else trial["adjustment"] > 0
        if not change:
            selected = original
        if trace is not None:
            trace["post_bomb"] = dict(original=best, selected=selected.response(),
                                     interruption=values[selected][1], original_risk=values[original][1],
                                     turns=values[selected][2], options=len(values))
            if trial:
                trace["post_bomb"].update(trial=trial, proposed=proposed.response())
        return selected.response() if change else None
    except TimeoutError:
        if trace is not None:
            trace["post_bomb"] = {"timeout": True}
        return None


def continue_lead(req, events, scored, best, deadline, trace=None, *, choices=None, profile=None):
    """On regaining the lead, prefer a proven route over a likely two-play finish."""
    if (req["finished"] or (profile is None and not 3 <= len(req["hand"]) <= 14) or len(events) < 4
            or table_target(req["current_trick"])[0] is not None or monotonic() >= deadline):
        return None
    if events[-4].seat != req["seat"] or any(e.response["action"] != "pass" for e in events[-3:]):
        return None
    previous, _ = table_target([dict(events[-4].response, seat=req["seat"])])
    if previous is None or previous.tier < 2:
        return None
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, stock = position
    if profile is not None and not 3 <= len(req["hand"]) <= 14:
        return _review_lead(req, events, scored, best, deadline, trace, choices, profile, counts, stock)
    possible = _threats(stock, max(n for s,n in counts.items() if s != req["seat"]))
    cutoff = perf_counter() + .004
    whole = mask(req["hand"])
    moves = {m.bits for m,q in scored if m}
    controls = [m for m,q in sorted(scored,key=lambda item: -item[1])
                if m and not any(beats(other, m) for other in possible)]
    for move in controls:
        if whole - move.bits in moves:
            if len(req["hand"]) <= 12 or move.response() == best:
                return None  # Existing two-turn proof has priority.
            if trace is not None:
                last = next(m for m, _ in scored if m and m.bits == whole - move.bits)
                trace["initiative"] = dict(turns=2, second=last.response(), safe_rate=1.)
            return move.response()
    for first in controls:
        tail = whole-first.bits
        if perf_counter() >= cutoff or monotonic() >= deadline:
            return None
        for second in controls:
            if contains(tail, second.bits) and tail-second.bits in moves:
                if first.response() == best:
                    return None
                if trace is not None:
                    trace["initiative"] = dict(turns=3, second=second.response())
                return first.response()
    if profile is not None:
        return _review_lead(req, events, scored, best, deadline, trace, choices, profile, counts, stock)
    return _two_play_lead(req, events, scored, best, deadline, trace, choices, counts, stock)
