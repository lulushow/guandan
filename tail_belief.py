"""Decision-local prior for a baseline opponent holding exactly five cards."""
from dataclasses import dataclass
from math import comb, prod

from rules import CODES, RANKS, WINDOW, rank


def applies(stage):
    return isinstance(stage, str) and (stage in ("DEBUG", "R1") or stage.startswith("R1P"))


@dataclass(frozen=True)
class Settings:
    calibrate: bool
    trace: dict | None


def for_decision(req, enabled, trace=None, *, calibrate=True):
    """Do not mutate a platform request or share a mutable flag between agents."""
    active = enabled and applies(req.get("stage"))
    settings = Settings(calibrate and req["stage"] == "DEBUG", trace) if active else None
    return dict(req, _belief=settings)


def schedule(sizes, samples):
    """Group strata; if both seats qualify, give each equal first access."""
    seats = tuple(i for i, n in enumerate(sizes) if n == 5)
    if not seats:
        return None
    forced = samples * 3 // 4
    return ([()] * (samples - forced) + [seats] * ((forced + 1) // 2)
            + [seats[::-1]] * (forced // 2))


class FiveCardHands:
    """Templates over physical copies. Wildcards cover missing natural ranks.

    Keep 80/12/8 shape weights among feasible options. Within a shape, weight
    each rank template by its number of minimum-wildcard realizations.
    """
    def __init__(self, stock):
        groups = {r: [] for r in RANKS}
        wild = []
        for bit in stock:
            c = CODES[(bit.bit_length()-1) % len(CODES)]
            (wild if c == "H2" else groups[rank(c)]).append(bit)
        self.wild = wild
        self.shapes = []
        self.weights = []
        n = len(wild)

        def options(size, ranks):
            result = {}
            for r in ranks:
                group = groups[r]
                k = min(size, len(group))
                if size-k <= (0 if r in ("BJ","RJ") else n):
                    result[r] = (group, k)
            return result

        def add(weight, templates):
            choices, weights = [], []
            for parts in templates:
                missing = 5 - sum(k for _,k in parts)
                if missing <= n:
                    choices.append((parts, missing))
                    weights.append(comb(n, missing) * prod(comb(len(g),k) for g,k in parts))
            if choices:
                self.shapes.append((choices, weights))
                self.weights.append(weight)

        triples, pairs = options(3, RANKS[:13]), options(2, RANKS)
        add(80, ((v,w) for r,v in triples.items() for s,w in pairs.items() if r != s))
        add(12, (tuple((groups[r], min(1,len(groups[r]))) for r in WINDOW[i:i+5])
                 for i in range(len(WINDOW)-4)))
        add(8, ((v,) for v in options(5,RANKS[:13]).values()))

    def draw(self, rng):
        if not self.shapes:
            return 0
        choices, weights = rng.choices(self.shapes, weights=self.weights)[0]
        parts, missing = rng.choices(choices, weights=weights)[0]
        bits = sum(rng.sample(self.wild, missing)) if missing else 0
        for group, k in parts:
            bits += sum(group if k == len(group) else rng.sample(group, k))
        return bits


def allocate(menu, stock, sizes, order, rng):
    """Draw complete hands first, then fill all other seats without replacement."""
    hands = [0, 0]
    rest = stock
    for i, seat in enumerate(order):
        hand = (menu if not i else FiveCardHands(rest)).draw(rng)
        if not hand:
            break
        hands[seat] = hand
        rest = [b for b in rest if not hand & b]
    offset = 0
    for seat, size in enumerate(sizes):
        if not hands[seat]:
            hands[seat] = sum(rest[offset:offset + size])
            offset += size
    return hands
