"""Compare ordinary plays, preserving the resources needed to win the next exchange."""
from collections import Counter
from dataclasses import replace
from time import monotonic, perf_counter

from chain_risk import _responses, can_follow_plain, make_risk
from counter_model import strength
from endgame import public_remainder
from head_rollout import paired_pressure
from initiative import follow_up
from rules import PARTNER, beats, contains, generate, mask, rank, table_target


def _post_bomb(events, seat):
    if (len(events) < 4 or events[-4].seat != seat or
            any(e.response["action"] != "pass" for e in events[-3:])):
        return False
    last, _ = table_target([dict(events[-4].response, seat=seat)])
    return last is not None and last.tier > 1


def _split_cost(freq, move):
    # Count newly broken groups, including triplets reduced to a pair.
    used = Counter(rank(c) for c in move.cards)
    return sum(freq[r] for r, n in used.items() if n < freq[r])


def _intact(state, bombs):
    return next((m for m in bombs if contains(state, m.bits)), None)


def _cover(state, opening, plain, reserve):
    """An ordinary reply made from cards still available after the opening."""
    free = state - reserve.bits if reserve else state
    return max((m for m in plain if m.kind == opening.kind and m.main > opening.main
                and contains(free, m.bits)), key=lambda m: m.main, default=None)


def _assessment(risk, move, reply, reserve):
    """Distinguish retaining the lead, ordinary recovery and a covered bomb.

    Only count an ordinary answer if *both* opponents are below it. The same
    sampled deals supply the reply probabilities and the reserve comparisons.
    A cover is an option, not an assumption that we will win this trick.
    """
    left = risk.own - move.n
    replies = _responses(risk, move, left)
    floor = replace(reply, main=reply.main - 1) if reply else None
    limit = strength(reserve) if reserve else None
    total = keep = ordinary = bomb = exit_now = plain_cover = bomb_cover = near_exit = 0.
    for i, ((x, y), (a, b, w)) in enumerate(risk.scenarios()):
        if i % 16 == 0 and perf_counter() >= risk.cutoff:
            raise TimeoutError
        _, p, q, immediate, survive = replies[i]
        total += w
        keep += w * survive
        ordinary += w * q
        bomb += w * p
        exit_now += w * immediate
        if (q and floor and not immediate and not can_follow_plain(a, floor)
                and not can_follow_plain(b, floor)):
            plain_cover += w * q
        if p and limit and not immediate and max(x, y) < limit:
            bomb_cover += w * p
        if p and (x[1] >= risk.sizes[0] - 1 or y[1] >= risk.sizes[1] - 1):
            # Conservative upper bound. The seat with the long bomb may pass.
            near_exit += w * p
    return dict(keep=keep/total, plain_cut=ordinary/total, bomb_cut=bomb/total,
                exit_now=exit_now/total, plain_cover=plain_cover/total, bomb_cover=bomb_cover/total,
                bomb_near_exit=near_exit/total)


def _advantage(new, old, mode, left, opponents):
    """Compare the opportunity with its cost when an opponent does respond."""
    if new["exit_now"] > old["exit_now"] + 1e-9:
        return None
    extra_bombs = new["bomb_cut"] - old["bomb_cut"]
    extra_covered = new["bomb_cover"] - old["bomb_cover"]
    hold = new["keep"] - old["keep"]
    recover = new["plain_cover"] - old["plain_cover"]
    uncovered = extra_bombs - extra_covered
    # Only seek an early bomb before spending ours. An opponent who can
    # finish or be left with a singleton is a poor target for this plan.
    if (mode != "post_bomb" and 4 <= left <= 16 and min(opponents) >= 7
            and extra_bombs >= .06 and extra_covered >= .06 and uncovered <= .05
            and new["bomb_cover"] >= .70 * new["bomb_cut"] and new["bomb_near_exit"] <= .025):
        return "draw_bomb", extra_covered + .45 * hold + .15 * recover
    # Losing the opening to a smaller group we can beat is less damaging
    # than needing a bomb. Never deliberately draw a bomb just after ours.
    if extra_bombs > (1e-9 if mode == "post_bomb" else .05) or uncovered > .04:
        return None
    # When a smaller opening avoids an uncovered bomb, require the trial
    # below to show that the team can actually win the ensuing exchange.
    gain = hold + .55 * recover - .9 * uncovered
    if mode == "post_bomb" and extra_bombs <= -.12:
        # An ordinary interruption can be cheaper to answer. Only nominate
        # here. The paired test must still confirm control and team outcomes.
        gain = max(gain, -extra_bombs + .25 * recover)
    if gain < .08:
        return None
    return "pressure", gain


def _select(reason, trial, gap, mode, cards_delayed=0):
    """Demand evidence of a useful exchange, including team first, in paired play."""
    n = trial["pairs"]
    a, b = trial["candidate"], trial["alternative"]
    head = trial["gained"] - trial["lost"]
    control = a["team_lead"] - b["team_lead"]
    if trial["unique_deals"] < n // 2 or head < 0 or a["early_loss"] > b["early_loss"]:
        return "head_risk"
    # Reducing a long combination to a single or pair can win this trick
    # but leave us further from going out. Require a gain in the head race.
    if cards_delayed > 0 and head < 2:
        return "slow_exit"
    if reason == "draw_bomb":
        more = a["first_bomb"] - b["first_bomb"]
        recovered = a["first_bomb_retake"] - b["first_bomb_retake"]
        # A real DanLM seat may pass despite holding a larger bomb. Require
        # a robust head race when neither partner commits to countering.
        held = trial["held_gained"] - trial["held_lost"]
        if held < 0 or (a["team_bomb"] > b["team_bomb"] and max(head, held) < 2):
            return "depends_on_bomb"
        if (more < 2 or recovered < 1 or a["first_bomb_exit"] or control < 0
                or 2 * a["first_bomb_retake"] < a["first_bomb"]):
            return "no_recovery"
        if head < 1 and control < 2:
            return "no_team_gain"
        value = (.18 * head + .12 * control + .10 * recovered) / n
    else:
        if mode == "post_bomb" and (a["first_bomb"] > b["first_bomb"] or
                                    a["enemy_bomb"] > b["enemy_bomb"]):
            return "post_bomb_risk"
        if a["team_bomb"] > b["team_bomb"] + 2 and head < 3:
            return "depends_on_bomb"
        clean = (a["free_lead"] + a["plain_retake"]) - (b["free_lead"] + b["plain_retake"])
        if control < 0 or (head < 1 and (control < 2 or clean < 1)):
            return "no_team_gain"
        value = (.18 * head + .15 * control + .05 * max(0,clean)) / n
        if mode == "post_bomb" and clean >= 0 and head >= 1:
            value += .08 * (b["first_bomb"] - a["first_bomb"]) / n
    return reason if value >= gap else "q_cost"


def _summary(move, gap, metrics, cover=None, reserve=None):
    return dict(action=move.response() if move else {"action":"pass"}, q_gap=round(gap, 5),
                plain_reply=cover.response() if cover else None,
                reserve=reserve.response() if reserve else None,
                **{k:round(v, 5) for k,v in metrics.items()})


def _reclaim(req, events, scored, target, high, risk, info, deadline):
    """Reconsider a pass only over a direct rival response to our last ordinary play."""
    if len(events) < 4 or events[-4].seat != req["seat"]:
        return None
    previous, _ = table_target([dict(events[-4].response, seat=req["seat"])])
    if previous is None or previous.tier != 1 or not beats(target, previous):
        return None
    responses = [e.seat for e in events[-3:] if e.response["action"] == "play"]
    if len(responses) != 1 or responses[0] not in risk.enemies:
        return None
    is_bomb = target.tier > 1
    gap_limit = .12 if is_bomb else .085
    whole = mask(req["hand"])
    bombs = sorted((m for m,_ in scored if m and m.tier > 1), key=strength, reverse=True)
    options = [(m,high-q) for m,q in scored if m and (m.tier > 1) == is_bomb and high-q <= gap_limit]
    if is_bomb:
        # Over long tails control of this trick alone cannot justify
        # spending our reserve. Leave early counter-bombs to bomb_timing.
        options = [(m,g) for m,g in options if 0 < len(req["hand"]) - m.n <= 12]
    elif bombs:
        options = [(m,g) for m,g in options if contains(whole - m.bits, bombs[0].bits)]
    if not options:
        return None
    move, gap = min(options, key=lambda p:p[1])
    detail = _assessment(risk,move,None,None)
    info.update(original=_summary(None,0.,{}), proposal=_summary(move,gap,detail),
                intent="reclaim_bomb" if is_bomb else "pressure", reclaim=True)
    if detail["exit_now"] or detail["keep"] < (.80 if is_bomb else .45):
        info["reason"] = "unsafe_retake"
        return None
    if is_bomb:
        path = follow_up(req, move, {"counter_risk": detail["bomb_cut"]}, risk, (), deadline)
        info["follow_up"] = path
        if (not path["turns"] or path["interruption"]["bomb_cut"] > .20
                or path["interruption"]["immediate_exit"] > .01):
            info["reason"] = "fragile_chain"
            return None
    risk.cutoff = perf_counter() + .185
    trial = paired_pressure(req, risk, move, None, deadline)
    if perf_counter() >= risk.cutoff or monotonic() >= deadline:
        raise TimeoutError
    info["trial"] = trial
    a,b = trial["candidate"],trial["alternative"]
    net = trial["gained"] - trial["lost"]
    gain = a["team_lead"] - b["team_lead"]
    # Do not spend a bomb if passing could win via partner.
    if (trial["unique_deals"] < trial["pairs"]//2 or a["early_loss"] > b["early_loss"]
            or net < (4 if is_bomb else 2) or gain < 2):
        info["reason"] = "no_team_gain"
        return None
    if gap > (.20*net + .10*gain)/trial["pairs"]:
        info["reason"] = "q_cost"
        return None
    info["reason"] = info["selected"] = info["intent"]
    return info["selected"],move.response()


def compare_ordinary(req, events, scored, best, deadline, choices, profile, trace=None):
    """Only live, fully scored, pre-first ordinary choices are eligible."""
    if (not scored or req.get("finished") or req.get("stage") == "CHECK" or
            len(events) != req["seq"]-1 or not 4 <= len(req["hand"]) <= 21 or
            deadline - monotonic() < .25):
        return None
    seat = req["seat"]
    target, owner = table_target(req["current_trick"])
    if owner == PARTNER[seat]:
        return None
    original, high = max(scored, key=lambda pair:pair[1])
    if original is None:
        if (target is None or best.get("action") != "pass" or len(events) < 4
                or events[-4].response["action"] != "play"):
            return None
    elif original.tier != 1 or original.response() != best or original.n >= len(req["hand"])-1:
        return None
    # Equal declarations in different suits do not by themselves put any
    # additional pressure on the other side.
    ordinary = [m for m, q in scored if m and m.tier == 1]
    alternatives = [(m, high-q) for m, q in scored if original and m and m.tier == 1 and
                    (m.kind, m.main) != (original.kind, original.main) and high-q <= .15]
    if original and not alternatives:
        return None
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, stock = position
    if any(counts[s] <= 3 for s in counts if s != seat):
        return None
    mode = "follow" if target else "post_bomb" if _post_bomb(events, seat) else "lead"
    cutoff = perf_counter() + .065
    info = dict(mode=mode, selected="keep", timeout=False, reason="no_gain")
    if trace is not None:
        trace["pressure"] = info
    try:
        if original is None:
            risk = make_risk(choices, req, counts, stock, events, profile, cutoff)
            return _reclaim(req, events, scored, target, high, risk, info, deadline)
        hand = req["hand"]
        whole = mask(hand)
        freq = Counter(map(rank, hand))
        cost = _split_cost(freq, original)
        bombs = sorted((m for m, _ in scored if m and m.tier > 1), key=strength, reverse=True)
        base_state = whole - original.bits
        base_reserve = _intact(base_state, bombs)
        finish_bits = {m.bits for m, _ in scored if m}
        if target and len(hand) - original.n <= 10:
            finish_bits.update(m.bits for m in generate(hand, deadline))
        options = {}
        for m, gap in sorted(alternatives, key=lambda item: item[1]):
            state = whole - m.bits
            if (m.wild_used > original.wild_used or _split_cost(freq, m) > cost
                    or (base_state in finish_bits and state not in finish_bits)):
                continue
            # Keep the highest singles and pairs available for later exchanges
            # when a long hand still needs multiple rounds of control.
            if len(hand) - m.n > 12 and m.n <= 2:
                if m.n < original.n or (m.main > original.main and
                                        any(rank(c) in ("BJ","RJ","2") for c in m.cards)):
                    continue
            reserve = _intact(state,bombs)
            if base_reserve and (not reserve or beats(base_reserve, reserve)):
                continue
            options.setdefault((m.kind, m.main), (m, gap, reserve))
            if len(options) >= 5:
                break
        if not options:
            info["reason"] = "preserve_hand"
            return None
        risk = make_risk(choices, req, counts, stock, events, profile, cutoff)
        base_reply = _cover(base_state, original, ordinary, base_reserve)
        base = _assessment(risk, original, base_reply, base_reserve)
        info["original"] = _summary(original, 0., base, base_reply, base_reserve)
        top = None
        for move, gap, reserve in options.values():
            reply = _cover(whole-move.bits, move, ordinary, reserve)
            detail = _assessment(risk, move, reply, reserve)
            advantage = _advantage(detail, base, mode, len(hand)-move.n, risk.sizes)
            if advantage:
                reason, gain = advantage
                score = gain - gap
                if score > .025 and (not top or score > top[0]):
                    top = score, reason, move, gap, detail, reply, reserve
        if perf_counter() >= cutoff or monotonic() >= deadline:
            raise TimeoutError
        info["evaluated"] = len(options) + 1
        if not top:
            return None
        _, reason, move, gap, detail, reply, reserve = top
        info.update(proposal=_summary(move, gap, detail, reply, reserve), intent=reason)
        risk.cutoff = perf_counter() + .185
        trial = paired_pressure(req, risk, move, original, deadline, hold_test=reason == "draw_bomb")
        if perf_counter() >= risk.cutoff or monotonic() >= deadline:
            raise TimeoutError
        verdict = _select(reason, trial, gap, mode, original.n - move.n)
        info.update(trial=trial,reason=verdict)
        if verdict == reason:
            info["selected"] = reason
            return reason, move.response()
    except TimeoutError:
        info.update(timeout=True,reason="timeout")
    return None
