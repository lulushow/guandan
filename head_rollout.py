"""Paired, bounded simulations to the first exit from the acting seat's information."""
from collections import Counter
from random import Random
from time import monotonic, perf_counter

from rules import CODES, PARTNER, SEATS, beats, contains, generate, mask, table_target


PAIRS = 20


def cards(bits):
    result = []
    while bits:
        bit = bits & -bits
        result.append(CODES[(bit.bit_length() - 1) % len(CODES)])
        bits ^= bit
    return result


def _draws(model):
    """Systematic weighted resampling. Both actions see exactly the same hidden deal."""
    if model.allocations is None:
        model._sample()
    step = sum(w for _, _, w in model.allocations) / PAIRS
    cursor = 0.
    i = 0
    for a, b, weight in model.allocations:
        cursor += weight
        while i < PAIRS and (i + .5) * step <= cursor:
            yield a, b
            i += 1


def _policy(moves, hand, seat, target, owner, counts, model=None, draw=None):
    """Cheap continuation policy using only own cards, public counts and target."""
    available = [m for m in moves if contains(hand, m.bits)]
    choices = [m for m in available if beats(m, target)]
    if not choices:
        return None
    for move in choices:
        if move.bits == hand:
            return move
    if owner == PARTNER[seat]:
        return None
    ordinary = [m for m in choices if m.tier == 1]
    if target and model is not None and seat in model.enemies:
        # Model a rival's legal choice, including intentionally declining a
        # counter. Finishes were already taken above. Never pool ally passes.
        bombs = [m for m in choices if m.tier > 1]
        left = counts[owner]
        p = 0.
        if bombs:
            p = (model.choices.willingness(left)[0] if target.tier > 1
                 else model.profile.willingness(left, bool(ordinary))[0])
            if draw < p:
                return min(bombs, key=lambda m:(m.tier, m.n, m.main, m.suit))
        if not ordinary or draw >= p + (1. - p) * model.profile.plain_rate(left, bool(bombs))[0]:
            return None
        choices = ordinary
    groups = {m.bits for m in available}
    exits = [m for m in choices if hand - m.bits in groups]
    if exits:
        return max(exits, key=lambda m: (m.tier, m.main, m.n))
    if target:
        if ordinary:
            return min(ordinary, key=lambda m: (m.main, m.wild_used))
        # Spend to block a short rival or press our own finish. Unlike a
        # minimax search, this policy never reads another seat's hand.
        if counts[owner] > 6 and counts[seat] > 9:
            return None
        return min(choices, key=lambda m: (m.tier, m.n, m.main))
    return max(ordinary or choices, key=lambda m: (m.n, -m.wild_used, -m.main))


def _trick_stats(totals, seat, choice, replies, free, winner):
    """Count the current trick only, plus the first finisher of the whole race."""
    team = (seat, PARTNER[seat])
    won = winner in team
    early_win = free is None and won
    early_loss = free is None and not won
    recovered = free in team or early_win
    totals["next_free"] += free in team
    totals["early_win"] += early_win
    totals["early_loss"] += early_loss
    totals["team_lead"] += recovered
    totals["mate_first"] += winner == PARTNER[seat]

    # A pass can hand the trick back to a previous owner. No intervening
    # action counts as an answer to the acting seat's own card in that case.
    plain = choice is not None and choice.tier == 1
    first_bomb = first_plain = first_partner = False
    if plain and replies:
        responder, response = replies[0]
        first_bomb = responder not in team and response.tier > 1
        first_plain = responder not in team and response.tier == 1
        first_partner = responder == PARTNER[seat]
    totals["first_partner"] += first_partner
    totals["free_lead"] += plain and not replies and free == seat
    totals["first_bomb"] += first_bomb
    totals["first_plain"] += first_plain
    totals["first_bomb_first"] += first_bomb and won
    totals["first_bomb_retake"] += first_bomb and recovered
    totals["first_bomb_exit"] += first_bomb and early_loss and len(replies) == 1

    enemy_bomb = False
    team_bomb = choice is not None and choice.tier > 1
    for actor, reply in replies:
        if reply.tier > 1:
            if actor in team:
                team_bomb = True
            else:
                enemy_bomb = True
    totals["enemy_bomb"] += enemy_bomb
    totals["team_bomb"] += team_bomb
    totals["bomb_exit"] += enemy_bomb and early_loss
    totals["bomb_first"] += enemy_bomb and won
    totals["bomb_retake"] += enemy_bomb and recovered
    totals["plain_retake"] += first_plain and not team_bomb and not enemy_bomb and recovered


def _race(seat, hands, menus, target, owner, choice, cutoff, next_play=None,
          *, model=None, draws=(), stats=None, pressure=None, hold_test=False):
    """Apply one intervention and play to the first finisher. All four seats are still live."""
    counts = {s: len(h) for s, h in hands.items()}
    state = {s: mask(h) for s, h in hands.items()}
    position = SEATS.index(seat)
    lead_after_bomb = False
    countered = False
    if pressure is not None:
        replies, free = [], None
    for step in range(4 * sum(counts.values())):
        if step % 4 == 0 and perf_counter() >= cutoff:
            raise TimeoutError
        actor = SEATS[(position + step) % 4]
        if hold_test and step and actor == owner:
            hold_test = False  # The intervention ends before the first new lead.
        if pressure is not None and free is None and step and actor == owner:
            free = actor  # Freeze trick attribution *before* the new lead.
        if step == 0:
            move = choice
        elif step == 4 and actor == owner and next_play is not None:
            move = next_play
            lead_after_bomb = True
        else:
            if actor == owner:
                owner = target = None  # Three passes, including any before this decision.
            move = _policy(menus[actor], state[actor], actor, target, owner, counts,
                           model if step < len(draws) else None, draws[step] if step < len(draws) else None)
            if (hold_test and move is not None and target is not None and target.tier > 1
                    and actor in (seat, PARTNER[seat]) and owner not in (seat, PARTNER[seat])
                    and move.bits != state[actor]):
                move = None  # Preserve a winning exit, but decline a non-final counter.
        if move is None:
            if owner is None:
                raise ValueError("Missing legal lead")
            continue
        if pressure is not None and free is None and step:
            replies.append((actor, move))
        if (step in (1, 2, 3) and owner == seat and actor != PARTNER[seat]
                and choice is not None and choice.tier > 1):
            countered = True
        state[actor] -= move.bits
        counts[actor] -= move.n
        if not state[actor]:
            won = actor in (seat, PARTNER[seat])
            if pressure is not None:
                _trick_stats(pressure, seat, choice, replies, free, actor)
            if stats is not None:
                stats.update(countered=int(countered), countered_wins=int(countered and won),
                             countered_mate_first=int(countered and actor == PARTNER[seat]),
                             mate_first=int(actor == PARTNER[seat]))
            return won, lead_after_bomb
        target, owner = move, actor
    raise TimeoutError


def paired_head(req, model, candidate, alternative, next_play, deadline):
    """Estimate incremental team-first value, with no action when evidence is weak.

    The candidate branch tries the proposed free lead only if the bomb holds.
    Simulations are approximate. The live agent reconsiders after actual passes.
    """
    return _paired(req, model, candidate, alternative, next_play, deadline, pressure=False)


def paired_pressure(req, model, candidate, alternative, deadline, *, hold_test=False):
    """Paired first-place trials for an ordinary lead or reply, including pass as an alternative.

    Each branch reports counts over PAIRS draws. first_* are the first reply
    to the proposed ordinary play, free_lead is an uncontested repeat lead,
    and team_lead includes a team member going out before the next free lead.
    enemy_bomb counts draws with a rival bomb anywhere in this trick, once
    per draw. bomb_first counts eventual team wins among those draws.
    hold_test also compares both roots when our side declines non-finishing
    counter-bombs for the rest of this trick. Later tricks run as usual.
    """
    return _paired(req, model, candidate, alternative, None, deadline, pressure=True, hold_test=hold_test)


def _paired(req, model, candidate, alternative, next_play, deadline, *, pressure, hold_test=False):
    cutoff = min(model.cutoff, perf_counter() + .175)
    target, owner = table_target(req["current_trick"])
    seat = req["seat"]
    stock = sum(model.stock)
    own = generate(req["hand"], deadline, variants=3)
    gained = lost = win = other_win = leads = 0
    held_win = held_other = held_gained = held_lost = 0
    cache = {}
    unique = set()
    stats = None if pressure else Counter()
    new, old = (Counter(), Counter()) if pressure else (None, None)
    random = Random(stock ^ (len(req["hand"]) << 112))
    for a, b in _draws(model):
        unique.add((a, b))
        if perf_counter() >= cutoff or monotonic() >= deadline:
            raise TimeoutError
        hands = {seat: req["hand"]}
        menus = {seat: own}
        for s, bits in zip((*model.enemies, model.mate), (a, b, stock ^ a ^ b)):
            if bits not in cache:
                hand = cards(bits)
                cache[bits] = hand, generate(hand, deadline, variants=3)
            hands[s], menus[s] = cache[bits]
        # All four seats rotate until first place. A shared random number per
        # turn lets each pair differ only through the action being tested.
        draws = tuple(random.random() for _ in range(4 * sum(map(len, hands.values()))))
        if hold_test:
            before_new, before_old = new["team_bomb"], old["team_bomb"]
        first, led = _race(seat, hands, menus, target, owner, candidate, cutoff, next_play,
                           model=model, draws=draws, stats=stats, pressure=new)
        other, _ = _race(seat, hands, menus, target, owner, alternative, cutoff,
                         model=model, draws=draws, pressure=old)
        if hold_test:
            # With no team bomb in the current trick the entire branch is
            # unchanged. Otherwise replay it on the same deal and draws.
            left, right = first, other
            if new["team_bomb"] > before_new:
                left, _ = _race(seat, hands, menus, target, owner, candidate, cutoff,
                                model=model, draws=draws, hold_test=True)
            if old["team_bomb"] > before_old:
                right, _ = _race(seat, hands, menus, target, owner, alternative, cutoff,
                                 model=model, draws=draws, hold_test=True)
            held_win += left
            held_other += right
            held_gained += left and not right
            held_lost += right and not left
        win += first
        other_win += other
        gained += first and not other
        lost += other and not first
        leads += led
    if perf_counter() >= cutoff or monotonic() >= deadline:
        raise TimeoutError
    # Account for the number of changed outcomes, and shrink towards DanLM.
    # These are paired votes, not independently calibrated win probabilities.
    margin = gained - lost
    supported = len(unique) >= PAIRS // 2 and abs(margin) >= 3
    delta = max(-.07, min(.07, .18 * margin / (PAIRS + 8))) if supported else 0.
    result = dict(pairs=PAIRS, unique_deals=len(unique), candidate_first=win, alternative_first=other_win,
                  gained=gained, lost=lost, head_delta=margin / PAIRS, adjustment=delta)
    if pressure:
        result.update(candidate=dict(new), alternative=dict(old))
        if hold_test:
            result.update(held_candidate_first=held_win, held_alternative_first=held_other,
                          held_gained=held_gained, held_lost=held_lost)
    else:
        result.update(free_leads=leads, **stats)
    return result
