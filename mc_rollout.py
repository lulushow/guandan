"""Common-random-number rollouts to the competition's team score."""
from itertools import combinations, product
from random import Random
from time import monotonic, perf_counter
from types import SimpleNamespace

from bomb_belief import retained_allocations
from head_rollout import _policy, cards
from mc_team import Exchange, Plan, TEAM_FIELDS
from rules import (CODES, GUARD, PARTNER, SEATS, WINDOW, beats, classify, contains,
                   generate, mask, rank, table_target)


_NEXT = dict(zip(SEATS, SEATS[1:] + SEATS[:1]))
_TAIL = 8
_SINGLE = {c: classify((c,)) for c in CODES}
_RUNS = tuple((WINDOW[i:i+k], copies) for k, copies in ((5, 1), (3, 2), (2, 3))
              for i in range(len(WINDOW) - k + 1))
_FIELDS = ("head", "sweep", "swept", "points", "against", "bomb_cut", "plain_cut",
           "enemy_exit", "control", "head_gained", "head_lost", "points_better", "points_worse")


def _deals(model, samples, rng, cutoff, *, reshuffle=False, calibrated=False, delivery=None):
    """One systematic sample of the weighted joint distribution, without splitting a deal."""
    if model.allocations is None:
        original = model.cutoff
        try:
            model.cutoff = cutoff  # The sampler itself checks the performance clock.
            model._sample()
        finally:
            model.cutoff = original
    if reshuffle and getattr(model, "unretained", None) is not None:
        # Pressure checks deliberately omit the DEBUG hold adjustment.
        allocations = model.unretained
    elif calibrated and not getattr(model, "settings", None):
        allocations = retained_allocations(model,cutoff)  # legacy control
    else:
        allocations = model.allocations
    if delivery is not None:
        allocations = delivery.condition(model,allocations,cutoff)
    if reshuffle:
        allocations = list(allocations)
        rng.shuffle(allocations)
    mass = sum(weight for _, _, weight in allocations)
    if not mass > 0:
        raise ValueError("Missing hidden-deal mass")
    spacing = mass / samples
    offset = rng.random()
    cursor = 0.
    i = 0
    for a, b, weight in allocations:
        cursor += weight
        while i < samples and (i + offset) * spacing < cursor:
            yield a, b
            i += 1
    if i != samples:
        raise ValueError("Incomplete hidden-deal sample")


def _short(hand, deadline):
    """Enumerate every realization in a short hand. Leave wildcard rules to generate."""
    if "H2" in hand:
        return generate(hand, deadline, variants=None)
    # Avoid scanning all 13 x 14 full-house templates for every small tail.
    groups = {}
    for card in hand:
        groups.setdefault(rank(card), []).append(card)
    moves = [_SINGLE[c] for c in set(hand)]
    subsets = {}
    for r, cards_at_rank in groups.items():
        for n in range(1, len(cards_at_rank) + 1):
            block = set(combinations(cards_at_rank, n))
            subsets[r, n] = block
            if n > 1:
                moves.extend(classify(t) for t in block)
    if ("BJ", 2) in subsets and ("RJ", 2) in subsets:
        moves.append(classify(("BJ", "BJ", "RJ", "RJ")))
    if len(hand) >= 5:
        for r in groups:
            for three in subsets.get((r, 3), ()):
                for q in groups:
                    if q != r:
                        moves.extend(classify(three + two) for two in subsets.get((q, 2), ()))
        for run, n in _RUNS:
            if (run[0], n) not in subsets or any((r, n) not in subsets for r in run[1:]):
                continue
            for groups_in_run in product(*(subsets[r, n] for r in run)):
                moves.append(classify(sum(groups_in_run, ())))
    return moves


class _Menu:
    """Only this actor's physical cards, with reusable reply menus across branches."""

    def __init__(self, hand, deadline):
        self.hand = mask(hand)
        self.deadline = deadline
        # One realization per template bounds early-game cost. Singles remain
        # available for every face, including after a group has been split.
        full = len(hand) <= _TAIL
        moves = _short(hand, deadline) if full else generate(hand, deadline, variants=1)
        moves.sort(key=lambda m: m.bits)
        self.moves = moves
        self.max_size = max((m.n for m in moves), default=0)
        self.bombs = [m for m in moves if m.tier > 1]
        self.replies = {}
        for move in moves:
            if move.tier == 1:
                self.replies.setdefault(move.kind, []).append(move)
        for group in self.replies.values():
            group.extend(self.bombs)
        self.live = {self.hand: moves}
        self.leads = {}
        self.plans = {}
        self.tails = [(self.hand, moves)] if full else []

    def tail(self, hand):
        # The rank template for a pair may originally have used a suit
        # consumed by the root. Enumerate a short tail fully once, then
        # reuse all its physical realizations for each smaller subset.
        for bits, menu in self.tails:
            if contains(bits, hand):
                return [m for m in menu if contains(hand, m.bits)]
        remaining = []
        bits = hand
        while bits:
            index = ((bits & -bits).bit_length() - 1) // 3
            remaining.extend([CODES[index]] * ((bits >> (3 * index)) & 3))
            bits &= ~(3 << (3 * index))
        moves = sorted(_short(remaining, self.deadline), key=lambda m: m.bits)
        if monotonic() >= self.deadline:
            raise TimeoutError
        self.tails.append((hand, moves))
        return moves

    def choose(self, hand, seat, target, owner, counts, model, draw):
        if model is not None and getattr(model,"team_model",None) is not None:
            # Only cache hand facts. Covering a one-card opponent or feeding
            # a partner is contextual even for the very same physical hand.
            plan = self.plans.get(hand)
            if plan is None:
                if counts[seat] <= _TAIL:
                    moves = self.tail(hand)
                else:
                    guarded = hand | GUARD
                    moves = [m for m in self.moves if (guarded - m.bits) & GUARD == GUARD]
                plan = self.plans[hand] = Plan(hand,moves)
            opponent = model.team_model if seat in model.enemies else None
            return plan.choose(seat,target,owner,counts,opponent,draw,
                               counter_choices=getattr(model, "counter_choices", None))
        # No two-move exit is possible above twice the longest play. In
        # that case unrelated shapes cannot influence _policy's exit check.
        if target is None and hand in self.leads:
            return self.leads[hand]
        if owner == PARTNER[seat] and counts[seat] > self.max_size:
            return None
        if counts[seat] <= _TAIL:
            moves = self.live.get(hand)
            if moves is None:
                moves = self.tail(hand)
                self.live[hand] = moves
        elif target and counts[seat] > 2 * self.max_size:
            moves = self.replies.get(target.kind, self.bombs)
        else:
            moves = self.live.get(hand)
            if moves is None:
                # As in rules.contains, hoist the invariant part of the
                # packed-count test outside the loop over the starting menu.
                guarded = hand | GUARD
                moves = [m for m in self.moves if (guarded - m.bits) & GUARD == GUARD]
                self.live[hand] = moves
        move = _policy(moves, hand, seat, target, owner, counts, model, draw)
        if target is None:
            self.leads[hand] = move
        return move


def _play(seat, menus, sizes, finished, target, owner, choice, model, draws, cutoff, *,
          track=None, next_lead=None):
    """Return the signed score and the root trick's attributed observations."""
    team = (seat, PARTNER[seat])
    hands = {s: menu.hand for s, menu in menus.items()}
    counts = sizes.copy()
    done = list(finished)
    actor = seat
    current = True
    direct = choice is not None
    bomb_cut = plain_cut = enemy_exit = False
    control = None
    for step, draw in enumerate(draws):
        if perf_counter() >= cutoff:
            raise TimeoutError
        if step == 0:
            move = choice
        elif step==4 and next_lead is not None and actor==seat and target is None and not done:
            # Fixed before any deals are sampled. Only after three immediate passes.
            move = next_lead
        else:
            move = menus[actor].choose(hands[actor], actor, target, owner, counts, model, draw)
            if direct and move is not None:
                if actor not in team:
                    bomb_cut = move.tier > 1
                    plain_cut = move.tier == 1
                direct = False
        if move is not None:
            if track and track.round < 2:
                track.play(actor,move,owner,target,move.n == counts[actor])
            target, owner = move, actor
            hands[actor] -= move.bits
            counts[actor] -= move.n
            if not hands[actor]:
                if current:
                    if control is None:
                        control = actor in team
                    enemy_exit |= actor not in team
                done.append(actor)
                if PARTNER[actor] in done or len(done) == 3:
                    first = done[0]
                    # Second is worth three, third two, fourth one.
                    mate = PARTNER[first]
                    points = 4 - done.index(mate) if mate in done else 1
                    if track:
                        track.totals["partner_first"] += first == PARTNER[seat]
                    return (points if first in team else -points,
                            bomb_cut, plain_cut, enemy_exit, control)
        elif owner is None:
            raise ValueError("Missing legal lead")

        # Passing back around the owner's position closes this trick, even
        # if that seat finished before the root. This also counts passes
        # already present in the public snapshot, without counting empty seats.
        actor = _NEXT[actor]
        while actor != owner and not counts[actor]:
            actor = _NEXT[actor]
        if actor == owner:
            if not counts[owner]:
                actor = PARTNER[owner]
            if control is None:
                control = actor in team
            if track and track.round < 2:
                track.close(actor)
            current = direct = False
            target = owner = None
    raise RuntimeError("Turn bound exhausted")


def _sample_order(samples, seed):
    """Nested systematic samples, each covering the entire posterior CDF."""
    stride = 1
    while samples % (2 * stride) == 0 and samples // (2 * stride) >= 8:
        stride *= 2
    # Randomize the starting residue independently of the systematic offset.
    # Always taking the first half would bias the search towards weaker bombs.
    phase = Random(seed ^ (1 << 151)).randrange(stride)
    yield range(phase, samples, stride)
    while stride > 1:
        yield range((phase + stride // 2) % stride, samples, stride)
        stride //= 2


def _extend_batch(elapsed, completed, remaining, width):
    # Doubling reuses the same hand menus. Budget for the extra deals plus
    # a fresh comparison of the top two actions under the stress policy.
    verify = max(.045, elapsed * 2 / width * min(16, completed) / completed)
    return remaining >= 1.15 * elapsed + verify


def simulate(req, model, choices, deadline, samples, *, stress=False, team_model=None,
             delivery=None, recovery_leads=None, adaptive=None):
    """Compare legal roots on identical deals and random sequences, or raise TimeoutError.

    All metrics are counts or summed team points. Paired improvements use
    choices[0] as baseline. A pass has no direct interruption attributed to it.
    Control is the team of the first new exit or free lead after the root.
    In the stress test both sides use the same tactical rules: take an
    available ordinary reply, conserve bombs until a short hand is at stake.
    """
    start = perf_counter()
    remaining = deadline - monotonic()
    cutoff = min(model.cutoff, start + remaining)
    if start >= cutoff:
        raise TimeoutError
    if not choices or samples < 1:
        raise ValueError("At least one action and one sample required")
    seat = req["seat"]
    target, owner = table_target(req["current_trick"])
    finished = tuple(row["seat"] for row in sorted(req.get("finished", ()), key=lambda r: r.get("rank", 0)))
    sizes = {seat: len(req["hand"]), **dict(zip(model.enemies, model.sizes)),
             model.mate: len(model.stock) - sum(model.sizes)}
    if (len(sizes) != 4 or seat in finished or len(finished) > 2 or
            any((sizes[s] == 0) != (s in finished) for s in SEATS) or
            any(PARTNER[s] in finished for s in finished)):
        raise ValueError("Invalid live seats")
    own = mask(req["hand"])
    paired = recovery_leads is not None
    if paired:
        if (finished or target is None or team_model is None or delivery is None
                or len(choices)!=len(recovery_leads)):
            raise ValueError("Expected one continuation per live recovery action")
        for move,lead in zip(choices,recovery_leads):
            if lead is not None and (not move or not contains(own-move.bits,lead.bits)):
                raise ValueError("Invalid planned continuation")
    for move in choices:
        if (target is None if move is None else not contains(own, move.bits) or not beats(move, target)):
            raise ValueError("Illegal simulation root")
    stock = sum(model.stock)
    policy = None if stress else SimpleNamespace(enemies=model.enemies, profile=model.profile, choices=model.choices)
    if policy is not None and getattr(model, "settings", None):
        policy.counter_choices = model.choices
    if team_model is not None and not stress:
        team_model.prepare(req["stage"],req["game_no"])
        policy.team_model = team_model
    # Public position seed, independent of the candidate set and its order.
    seed = stock ^ (sizes[seat] << 112) ^ (model.sizes[0] << 120) ^ (model.sizes[1] << 128)
    rng = Random(seed ^ (int(stress) << 140))
    fields = _FIELDS if team_model is None else _FIELDS + TEAM_FIELDS
    outcomes = [dict.fromkeys(fields, 0) for _ in choices]
    if paired:
        for row in outcomes:
            row.update(control_head_gained=0,control_head_lost=0,control_no_head=0,head_after_control=0)
    unique = set()
    menus, cache = {}, {}
    stop = min(deadline, monotonic() + (cutoff - perf_counter()))
    menus[seat] = _Menu(req["hand"], stop)
    if perf_counter() >= cutoff or monotonic() >= deadline:
        raise TimeoutError
    # Confirm with the original posterior as well as a different response
    # policy, so one overconfident reserve estimate cannot authorize a switch.
    calibrate = bool(not stress and team_model and team_model.calibrate_bombs and req["stage"] == "DEBUG")
    source = _deals(model, samples, rng, cutoff, reshuffle=stress, calibrated=calibrate,
                    delivery=None if stress and not paired else delivery)
    draw_count = 4 * (1 + sum(sizes.values()))
    if adaptive is not None:
        # Bind randomness to the original deal index before changing order.
        # A fully evaluated search is identical to the single-batch run.
        indexed = [(a, b, tuple(rng.random() for _ in range(draw_count))) for a, b in source]
        batches = list(_sample_order(samples, seed))
        deals = (indexed[i] for batch in batches for i in batch)
        boundary = len(batches[0])
        adaptive.update(batches=[], reduced=False)
    else:
        deals = ((a, b, tuple(rng.random() for _ in range(draw_count))) for a, b in source)
    for completed, (a, b, draws) in enumerate(deals, 1):
        if perf_counter() >= cutoff or monotonic() >= deadline:
            raise TimeoutError
        if a & b or (a | b) & ~stock or (a.bit_count(), b.bit_count()) != model.sizes:
            raise ValueError("Invalid physical allocation")
        for s, bits in zip((*model.enemies, model.mate), (a, b, stock ^ a ^ b)):
            if bits not in cache:
                # Distinguish the two physical copies when dealing. Collapse
                # interchangeable copies only after assigning every card.
                cache[bits] = _Menu(cards(bits), stop)
                if perf_counter() >= cutoff or monotonic() >= deadline:
                    raise TimeoutError
            menus[s] = cache[bits]
        unique.add(tuple(menus[s].hand for s in model.enemies))
        for i, move in enumerate(choices):
            args = (seat, menus, sizes, finished, target, owner, move, policy, draws, cutoff)
            if team_model is None:
                outcome = _play(*args)
            else:
                # Track outcomes separately from each actor's decision inputs.
                tracker = (Exchange(seat,outcomes[i],sizes) if delivery is None else
                           delivery.exchange(seat,outcomes[i],sizes,move,menus[model.mate]))
                if delivery is not None:
                    tracker.observe_menu(menus[_NEXT[seat]])
                if paired:
                    # Stress changes the responding policy, never the proposed
                    # two-play route or the public conditional distribution.
                    outcome = _play(*args,track=tracker,next_lead=recovery_leads[i])
                else:
                    outcome = _play(*args,track=tracker)
            score, bomb, plain, exit_, control = outcome
            if i == 0:
                base = score
                base_control = control
            result = outcomes[i]
            if paired:
                result["head_after_control"] += control and score>0
                if control and not base_control:
                    result["control_head_gained"] += score>0>base
                    result["control_head_lost"] += score<0<base
                    result["control_no_head"] += (score>0)==(base>0)
            if team_model is not None:
                result["control_gained"] = result.get("control_gained", 0) + (control and not base_control)
                result["control_lost"] = result.get("control_lost", 0) + (base_control and not control)
            result["head"] += score > 0
            result["sweep"] += score == 3
            result["swept"] += score == -3
            result["points"] += max(0, score)
            result["against"] += max(0, -score)
            result["bomb_cut"] += bomb
            result["plain_cut"] += plain
            result["enemy_exit"] += exit_
            result["control"] += control
            result["head_gained"] += score > 0 > base
            result["head_lost"] += score < 0 < base
            result["points_better"] += score > base
            result["points_worse"] += score < base
        if adaptive is not None and completed == boundary:
            now = perf_counter()
            if now >= cutoff or monotonic() >= deadline:
                raise TimeoutError
            adaptive["batches"].append(completed)
            if completed < samples and not _extend_batch(
                    now - start, completed, cutoff - now, len(choices)):
                adaptive["reduced"] = True
                samples = completed
                break
            boundary *= 2
    if perf_counter() >= cutoff or monotonic() >= deadline:
        raise TimeoutError
    return dict(samples=samples, unique_deals=len(unique), outcomes=outcomes)
