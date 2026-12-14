"""Small, bounded changes to close DanLM bomb vs. non-bomb decisions."""
from time import monotonic, perf_counter

from counter_model import CounterRisk
from chain_risk import make_risk
from endgame import public_remainder
from head_rollout import paired_head
from headrace import _threats
from hold_belief import HoldBelief
from initiative import follow_up
from rules import PARTNER, SEATS, beats, classify, contains, generate, mask


def _late_counter(follow, threats, enemy_sizes):
    """A smaller retained bomb may catch the next lead and leave at most one card."""
    if not follow["bonus"] and not (follow.get("interruption") and follow["turns"] in (2, 3)):
        return False
    reply = follow["next_play"]
    lead = classify(reply["cards"], reply.get("wildcard"))
    return any(t.tier > 1 and beats(t, lead) and any(0 <= size - t.n <= 1 for size in enemy_sizes)
               for t in threats)


def _counter_risk(model, seat, counts, move, threats):
    """Estimate an uncontested reply at each enemy seat, conditional on our play."""
    after = dict(counts)
    after[seat] -= move.n
    stay = 1.
    evidence = 0
    for enemy in SEATS:
        if enemy in (seat, PARTNER[seat]):
            continue
        p = model.stats.predict(enemy, after, seat, move)
        evidence = p.similar
        kinds = {r.kind for r in threats if r.n <= after[enemy] and beats(r, move)}
        # Unknown cards are pooled, so impossible counters are excluded but
        # possible ones need not be present. This is an independence proxy.
        stay *= 1. - sum(p.probabilities.get(k, 0.) for k in kinds)
    return min(1., max(0., 1. - stay)), evidence


def _reserve_cost(risk, similar, plain_risk):
    if risk < .30:
        return 0.
    confidence = similar / (similar + 6)
    return (.14 * risk + (.025 if plain_risk is not None and plain_risk <= risk else 0.)) * confidence


def _trial_adjustment(req, model, move, ordinary, follow, deadline, trace, prior=0.):
    """Value a full race separately from the local protection of a reserve."""
    next_play = follow["next_play"]
    opening = classify(next_play["cards"], next_play.get("wildcard"))
    model.cutoff = perf_counter() + .175
    try:
        trial = paired_head(req, model, move, ordinary, opening, deadline)
    except TimeoutError:
        if trace is not None:
            trace["head_trial"] = {"timeout": True}
        return 0.
    change = trial["adjustment"]
    recovery = 0.
    # A counter need not cost the team first place. For an exit in one
    # further play, credit recoveries by either teammate. With a longer
    # tail, discount the reserve cost only for a partner finishing after a
    # counter. Shrink both credits; never add them to a positive race bonus.
    supported = trial.get("unique_deals", 0) >= 10 and change >= 0.
    if supported and follow.get("turns") == 1 and prior > 0.:
        recovery = min(.08 - prior, .08 * trial["countered_wins"] / (trial["pairs"] + 8))
    elif supported and prior < 0.:
        recovery = -prior * trial["countered_mate_first"] / (trial["countered"] + 8)
    if "guard" in follow:
        change = 0.  # Keep the paired comparison visible even for protected reserves.
    elif follow.get("turns") == 1:
        change = recovery
    elif change > 0 and (follow["continuation"] < .5 or follow["uncontested_exit"] < .3):
        follow["guard"] = "fragile_chain"
        change = 0.
    elif not change:
        change = recovery
        if not change:
            follow["guard"] = "head_inconclusive"
    elif change < 0:
        follow["guard"] = "head_loss"
        # The existing reserve cost and a negative race comparison can both
        # reflect the very same counters. Do not charge that loss twice.
        change = min(0., change - min(0., prior))
    if trace is not None:
        trace["head_trial"] = dict(trial, action=move.response(), applied=change, recovery=recovery,
                                   alternative=ordinary.response() if ordinary else {"action":"pass"})
    follow["bonus"] = change
    return change


def bomb_timing(req, events, model, scored, best, deadline, trace=None, *, choices=None, control=False,
                profile=None):
    """Compare bombs before first place, preserving mandatory defensive plays."""
    seat = req["seat"]
    owner = model.owner
    leading = owner is None
    if ((leading and not control) or owner == PARTNER[seat] or req.get("finished") or not scored or
            (not leading and model.counts[owner] <= 1) or monotonic() >= deadline):
        return None
    # Keep the best physical realization and wildcard declaration for each
    # bomb strength. The Q scale is the native model's, not a probability.
    bombs = {}
    ordinary, q_plain = None, float("-inf")
    for move, q in scored:
        if move is None or move.tier == 1:
            if q > q_plain:
                ordinary, q_plain = move, q
        else:
            key = (move.tier, move.n, move.main, move.suit)
            if key not in bombs or bombs[key][1] < q:
                bombs[key] = (move, q)
    if not bombs or q_plain == float("-inf"):
        return None
    high, q_bomb = max(bombs.values(), key=lambda item: item[1])
    close = abs(q_bomb - q_plain) <= .10
    # For short tails also diagnose the top bomb outside the selection band.
    # Keep this branch independent of logging, including its decision deadline.
    if not close and (not control or len(req["hand"]) - high.n > 14):
        return None
    # The agent's absolute deadline uses monotonic(). On Windows 3.12 the
    # clock can advance by 15.625 ms, more than the original 8 ms allowance.
    # Use a high-resolution elapsed-time clock for the local budget only.
    chain = profile is not None and control and choices is not None
    precise = perf_counter() + (.090 if chain else .035 if control else .020 if choices is not None else .008)
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, unseen = position
    if counts != model.counts:
        return None
    mate = PARTNER[seat]
    enemy_sizes = [counts[s] for s in SEATS if s not in (seat, mate)]
    threats = _threats(unseen, max(enemy_sizes))
    if chain:
        risk_model = make_risk(choices, req, counts, unseen, events, profile, precise)
        belief = risk_model.belief
    else:
        belief = HoldBelief(req, events) if control else None
        risk_model = (CounterRisk(choices, req, counts, unseen, precise, belief=belief)
                      if choices is not None else None)
    if trace is not None and belief is not None:
        trace["belief"] = belief.summary()
    candidates, options = [], []
    # A reserve playable in a single turn makes retaining initiative valuable.
    hand = req["hand"]
    whole = mask(hand)
    reserves = ({m.bits for m in generate(hand, min(deadline, monotonic() + .032))}
                if len(hand) <= 12 else set())
    best_value, choice = q_plain, ordinary
    top_bomb = None
    plain_risk = None
    if ordinary:
        plain_risk, _ = _counter_risk(model, seat, counts, ordinary, threats)
    for move, q in sorted(bombs.values(), key=lambda pair: -pair[1])[:8 if close else 1]:
        if perf_counter() >= precise or monotonic() >= deadline:
            if trace is not None:
                trace["counter_timeout"] = True
            return None
        prediction = None
        if risk_model is not None:
            try:
                prediction = risk_model.estimate(move)
            except TimeoutError:
                if trace is not None:
                    trace["counter_timeout"] = True
                return None
            risk, similar = prediction["counter_risk"], prediction["similar"]
        else:
            risk, similar = _counter_risk(model, seat, counts, move, threats)
        reserve = whole - move.bits in reserves
        # Never spend on a short opponent alone. With no one-move reserve
        # protect defensive bombs, support for partner and short endgames.
        delta = 0.
        reserve_guard = False
        if leading:
            pass  # A free lead doesn't call for the normal defensive penalty.
        elif reserve and risk < .25 and ordinary is None:
            delta = .08 * (1. - risk)
        elif (not reserve and min(enemy_sizes) > 5 and counts[mate] > 3
              and len(hand) - move.n > 5 and move.tier == 2):
            delta = -_reserve_cost(risk, similar, plain_risk)
            # A uniform sample can miss intentionally retained bombs. Do not
            # relax the previous hold decision solely on that sample. This
            # cost guard is separate from the two-stage probability estimate.
            if prediction and prediction.get("uniform_method", prediction["method"]) == "sample":
                prior, count = _counter_risk(model, seat, counts, move, threats)
                guard = -_reserve_cost(prior, count, plain_risk)
                if guard < delta:
                    reserve_guard, delta = True, guard
        follow = None
        if control and prediction is not None:
            try:
                follow = follow_up(req, move, prediction, risk_model, threats, deadline)
            except TimeoutError:
                if trace is not None:
                    trace["counter_timeout"] = True
                return None
            # In a tight race, do not value a possible chain above a
            # certain immediate block or a partner about to go out.
            # A speculative chain can destroy a much stronger counter, e.g.
            # when H2 is taken from four twos to turn three threes into a bomb.
            # Compare the physical cards of the highest-Q variants.
            if not close:
                follow["guard"] = "q_gap"
            elif reserve_guard:
                follow["guard"] = "reserve_guard"
            elif counts[mate] <= 3 or min(enemy_sizes) <= 3:
                follow["guard"] = "short_seat"
            elif ordinary is not None and not leading:
                follow["guard"] = "ordinary_reply"
            elif (follow["bonus"] or (chain and follow["turns"] in (2, 3))) and any(
                    beats(other, move) and not contains(whole - move.bits, other.bits)
                    for other, _ in bombs.values()):
                follow["guard"] = "stronger_reserve"
            elif _late_counter(follow, threats, enemy_sizes):
                # Deliberately saved bombs are rare in random deals of 4–5
                # cards. Do not override DanLM for the chain bonus alone.
                follow["guard"] = "late_counter"
            else:
                delta += follow["bonus"]
        if not close:
            delta = 0.
        options.append((move, q, risk, similar, reserve, delta, prediction, reserve_guard, follow))
    if perf_counter() >= precise or monotonic() >= deadline:
        if trace is not None:
            trace["counter_timeout"] = True
        return None
    # Complete all reserve checks first. A rollout timeout must not undo an
    # already computed defensive adjustment or promote an unscored bomb.
    for move, q, risk, similar, reserve, delta, prediction, reserve_guard, follow in options:
        if chain and close and move == high and (follow["turns"] in (2, 3) or
                                                (follow["turns"] == 1 and delta > 0)):
            delta += _trial_adjustment(req, risk_model, move, ordinary, follow, deadline, trace, delta)
        value = q + delta
        if trace is not None and control:
            candidates.append(dict(action=move.response(), q=q, adjustment=delta,
                                   gain=value-q_plain, risk=risk, follow=follow,
                                   reserve_guard=reserve_guard))
            if prediction:
                candidates[-1].update({k: prediction[k] for k in
                                       ("capacity", "uniform_capacity", "willingness", "method", "samples")
                                       if k in prediction})
        if top_bomb is None or value > top_bomb[0]:
            top_bomb = (value, risk, similar, reserve, delta, q, prediction, move, reserve_guard, follow)
        if value > best_value or (value == best_value and move.response() == best):
            choice, best_value = move, value
    _, risk, similar, reserve, adjustment, evaluated_q, prediction, evaluated, guarded, follow = top_bomb
    if trace is not None:
        trace["bomb_timing"] = dict(prior_games=model.prior_games, similar=similar,
                                    counter_risk=round(risk, 5), owner_left=counts.get(owner),
                                    single_turn_tail=reserve, adjustment=round(adjustment, 5),
                                    q_bomb=round(evaluated_q, 5), q_other=round(q_plain, 5))
        if prediction is not None:
            trace["bomb_timing"].update(prediction, candidate=evaluated.response(), reserve_guard=guarded)
        if control:
            trace["bomb_timing"].update(follow=follow, comparison_allowed=close)
            trace["bomb_candidates"] = candidates
    if not close:
        return None
    response = choice.response() if choice else {"action": "pass"}
    if response == best:
        return None
    if choice is None or choice.tier == 1:
        reason = "hold_bomb"
    else:
        reason = "choose_bomb" if high.response() == best else "play_bomb"
    return reason, response
