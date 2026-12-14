"""Risk of losing the lead after a bomb. No seat's private observations are shared."""
from time import perf_counter

from bomb_belief import retained_allocations
from counter_model import CounterRisk, _COPIES, _RANKS, _WILD, _strongest, strength
from hold_belief import HoldBelief
from rules import POWER, SEATS, SUITS, WINDOW


# For ordinary runs one wildcard cannot fill two gaps. Use natural counts
# here, separate from the same-rank masks used for bomb comparisons.
_NATURAL = tuple((power, bits & ~_WILD) for power, bits in _RANKS)
_SINGLES = (*_NATURAL, (16, sum(_COPIES["BJ"])), (17, sum(_COPIES["RJ"])))
_SEQUENCES = {"STRAIGHT": (5, 1), "TRIPLE_PAIR": (3, 2), "STEEL_PLATE": (2, 3)}


def ordinary_reply(bits, move):
    """Can a sampled opponent beat this ordinary lead without a bomb?"""
    wild = (bits & _WILD).bit_count()
    if move.kind in _SEQUENCES:
        length, copies = _SEQUENCES[move.kind]
        counts = {p: (bits & m).bit_count() for p, m in _NATURAL}
        for end in range(move.main + 1, len(WINDOW) + 1):
            if sum(max(0, copies-counts[POWER[r]]) for r in WINDOW[end-length:end]) <= wild:
                return True
        return False
    if move.kind == "TRIPLET_WITH_PAIR":
        ranks = [(p, (bits & m).bit_count()) for p, m in _SINGLES]
        for p, n in ranks[:13]:
            left = wild - max(0, 3-n)
            if p > move.main and left >= 0 and any(
                    q != p and k + (left if q <= 15 else 0) >= 2 for q, k in ranks):
                return True
        return False
    size = move.n
    return any(p > move.main and (bits & m).bit_count() +
               (wild if p <= 15 and (size > 1 or p == 15) else 0) >= size
               for p, m in (_SINGLES if size <= 2 else _NATURAL))


_SUIT_OPTIONS = {r: tuple(sum(_COPIES[s + r]) for s in SUITS) for r in set(WINDOW)}


def can_follow_plain(bits, lead):
    # In the old capability test a same-suit straight was already counted
    # as a bomb. Here it must not also count as an ordinary alternative.
    if lead.kind != "STRAIGHT":
        return ordinary_reply(bits, lead)
    wild = (bits & _WILD).bit_count()
    natural = bits & ~_WILD
    for end in range(lead.main + 1, len(WINDOW) + 1):
        missing = suits = 0
        for rank in WINDOW[end-5:end]:
            present = 0
            for i, pair in enumerate(_SUIT_OPTIONS[rank]):
                if pair & natural:
                    present |= 1 << i
            if not present:
                missing += 1
                if missing > wild:
                    break
            suits |= present
        else:
            if wild or suits.bit_count() > 1:
                return True
    return False


class ReserveRisk(CounterRisk):
    """Reweight joint enemy deals, keeping the original physical prior and exact exclusions."""

    def __init__(self, choices, req, counts, pool, events, profile, cutoff):
        profile.prepare(req["stage"], req["game_no"])
        belief = HoldBelief(req, events, protect_groups=True)
        super().__init__(choices, req, counts, pool, cutoff, belief=belief)
        self.profile = profile
        self.lifts = tuple(profile.odds(n) for n in self.sizes)
        self.first = self.enemies.index(SEATS[(SEATS.index(req["seat"]) + 1) % 4])
        self.responses = {}

    def has_weights(self):
        return super().has_weights() or any(lift != 1 for lift, _ in self.lifts)

    def _adjust(self):
        # Only increase the odds of deals that physically contain a bomb.
        # Do not attribute the absence of a counter to all possible holdings.
        (left, _), (right, _) = self.lifts
        self.allocations = [(a, b, w * (left if x[0] else 1.) * (right if y[0] else 1.))
                            for (x, y), (a, b, w) in zip(self.draws, self.allocations)]
        if self.settings and self.settings.calibrate:
            self.unretained = self.allocations
            combined = retained_allocations(self, self.cutoff)
            if combined is not self.allocations:
                extra = [(_strongest(a), _strongest(b))
                         for a,b,_ in combined[len(self.draws):]]
                self.draws = self.draws + extra
                self.allocations = combined

    def estimate(self, move):
        p = super().estimate(move)
        p["reserve_odds"] = {s: round(lift, 4) for s, (lift, n) in zip(self.enemies, self.lifts)}
        p["reserve_samples"] = {s: n for s, (lift, n) in zip(self.enemies, self.lifts)}
        return p


def make_risk(choices, req, counts, pool, events, profile, cutoff=float("inf")):
    return ReserveRisk(choices, req, counts, pool, events, profile, cutoff)


def _rates(model, lead, left):
    """P(bomb), P(plain) for each exact combination of legal replies."""
    if lead.tier > 1:
        rate = model.choices.willingness(left)[0]
        return ((0., 0.), (0., 0.), (rate, 0.), (rate, 0.))
    profile = model.profile
    only = profile.willingness(left, False)[0]
    both = profile.willingness(left, True)[0]
    return ((0., 0.), (0., profile.plain_rate(left, False)[0]),
            (only, 0.), (both, (1. - both) * profile.plain_rate(left, True)[0]))


def _responses(model, lead, left):
    """Enemy replies in seat order, ignoring a partner's voluntary intervention."""
    key = (lead.kind, strength(lead), left)
    if key in model.responses:
        return model.responses[key]
    rates = _rates(model, lead, left)
    result = []
    threshold = strength(lead)
    order = (model.first, 1 - model.first)
    for i, (bombs, cards) in enumerate(model.scenarios()):
        if i % 16 == 0 and perf_counter() >= model.cutoff:
            raise TimeoutError
        available = 0
        bomb_cut = plain_cut = exit_risk = 0.
        stay = 1.
        for j in order:
            bomb = bombs[j] > threshold
            ordinary = lead.tier == 1 and can_follow_plain(cards[j], lead)
            legal = 2 * bomb + ordinary
            available |= legal
            if not legal:
                continue
            n = model.sizes[j]
            # A legal move that empties a hand takes precedence over holding.
            if bomb and bombs[j][1] == n:
                p, q = 1., 0.
                exit_risk += stay
            elif ordinary and lead.n == n:
                p, q = 0., 1.
                exit_risk += stay
            else:
                p, q = rates[legal]
            bomb_cut += stay * p
            plain_cut += stay * q
            stay *= max(0., 1. - p - q)
        result.append((available, bomb_cut, plain_cut, exit_risk, stay))
    model.responses[key] = result
    return result


def response_risk(model, lead, bomb=None, second=None):
    """Conditional on getting a free lead, estimate its first interruption.

    For a prospective line apply the counter-decline likelihood once. After
    actual passes the caller passes bomb=None and uses the updated history.
    For three-play tails the two intermediate leads must hold in the SAME
    physical deal. A final play needs no protection after going out.
    """
    remaining = model.own - (bomb.n if bomb else 0)
    left = remaining - lead.n
    if left < 0:
        raise ValueError("Lead exceeds remaining hand")
    if not left:
        return dict(ability=0., bomb_capacity=0., plain_capacity=0., bomb_cut=0., plain_cut=0.,
                    immediate_exit=0., survive=1., through=1.)
    if bomb:
        rate = model.choices.willingness(remaining)[0]
        threshold = strength(bomb)
    replies = _responses(model, lead, left)
    later = _responses(model, second, left - second.n) if second and second.n < left else None
    total = able = capacity = plain = bomb_cut = plain_cut = exit_risk = survive = through = 0.
    for i, ((x, y), (_, _, w)) in enumerate(model.scenarios()):
        if bomb:
            w *= model.decline(x, y, threshold, rate)
        available, p, q, immediate, stay = replies[i]
        total += w
        if available:
            able += w
        if available & 2:
            capacity += w
        if available & 1:
            plain += w
        bomb_cut += w * p
        plain_cut += w * q
        exit_risk += w * immediate
        survive += w * stay
        through += w * stay * (later[i][-1] if later else 1.)
    if perf_counter() >= model.cutoff:
        raise TimeoutError
    if not total:
        # Every sampled deal ends before the hypothetical follow-up.
        return dict(ability=0., bomb_capacity=0., plain_capacity=0., bomb_cut=0., plain_cut=0.,
                    immediate_exit=0., survive=0., through=0.)
    return dict(ability=able/total, bomb_capacity=capacity/total, plain_capacity=plain/total,
                bomb_cut=bomb_cut/total, plain_cut=plain_cut/total, immediate_exit=exit_risk/total,
                survive=survive/total, through=through/total)
