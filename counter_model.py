"""Two-stage counter-bomb risk from public card capacity and eligible replies."""
from collections import Counter
from itertools import combinations, product
from math import comb
from pathlib import Path
from random import Random
from time import perf_counter

import tail_belief
from opponent_model import BOMBS, load_profile
from rules import CODES, INDEX, PARTNER, POWER, RANKS, SEATS, SUITS, WINDOW


CHOICES = Path(__file__).resolve().parent / "models" / "counter_choices.json"
_COPIES = {c: (1 << i, 1 << (i + 54)) for c, i in INDEX.items()}
_WILD = sum(_COPIES["H2"])
_JOKERS = sum(_COPIES["RJ"] + _COPIES["BJ"])
_RANKS = [(POWER[r], sum(sum(_COPIES[s + r]) for s in SUITS) | _WILD) for r in RANKS[:13]]
_FLUSHES = []
for i in range(9, -1, -1):
    for s in SUITS:
        cards = tuple(s + r for r in WINDOW[i:i+5])
        faces = sum(1 << INDEX[c] for c in cards if c != "H2")
        _FLUSHES.append(((4, 5, i+5, 4-SUITS.index(s)), faces, cards))


def strength(move):
    return move.tier, move.n, move.main, move.suit


def _strongest(bits):
    """Maximum bomb key in one allocation, including natural/wild H2 and four jokers."""
    if bits & _JOKERS == _JOKERS:
        return (6, 4, 0, 0)
    length, high = max(((bits & mask).bit_count(), power) for power, mask in _RANKS)
    if length >= 6:
        return (5, length, high, 0)
    natural = bits | (bits >> 54)
    required = 5 - (bits & _WILD).bit_count()
    for key, faces, _ in _FLUSHES:
        if (natural & faces).bit_count() >= required:
            return key
    return (length - 2, length, high, 0) if length >= 4 else (0, 0, 0, 0)


def _minimal_counters(physical, move, limit):
    """Physical subsets sufficient to beat the target, in increasing rank cost."""
    if move.tier == 6 or limit < 4:
        return
    if len(physical["RJ"]) + len(physical["BJ"]) == 4:
        yield _JOKERS
    wild = physical["H2"]
    for rank in RANKS[:13]:
        need = 6 if move.tier == 4 else move.n + int(POWER[rank] <= move.main)
        available = [v for s in SUITS if s+rank != "H2" for v in physical[s+rank]]
        if need <= limit:
            for subset in combinations(available + list(wild), need):
                yield sum(subset)
    if limit < 5 or move.tier > 4:
        return
    for key, _, cards in _FLUSHES:
        if key <= strength(move):
            break
        groups = [physical[c] for c in cards if c != "H2" and physical[c]]
        for w in range(5-len(groups), len(wild)+1):
            for selected in combinations(groups, 5-w):
                for copies in product(*selected):
                    for replacements in combinations(wild, w):
                        yield sum(copies) + sum(replacements)


def _exact(physical, n, a, b, move, cutoff):
    """Inclusion-exclusion for sparse positions. Return P(A), P(B), P(A and B)."""
    limit = max(a, b)
    terms = {}
    for event in _minimal_counters(physical, move, limit):
        if len(terms) > 48:
            return None
        if perf_counter() >= cutoff:
            raise TimeoutError
        changes = Counter({event: 1})
        for mask, sign in terms.items():
            merged = mask | event
            if merged.bit_count() <= limit:
                changes[merged] -= sign
        for mask, amount in changes.items():
            terms[mask] = terms.get(mask, 0) + amount
            if not terms[mask]:
                del terms[mask]
    if len(terms) > 48:
        return None
    def marginal(size):
        return sum(c * comb(n-m.bit_count(), size-m.bit_count())
                   for m,c in terms.items() if m.bit_count() <= size) / comb(n, size)
    pairs = Counter()
    for x, cx in terms.items():
        i = x.bit_count()
        if i <= a:
            for y, cy in terms.items():
                j = y.bit_count()
                if j <= b and not x & y:
                    pairs[i, j] += cx * cy
    both = sum(c * comb(n-i-j, a-i) * comb(n-a-j, b-j)
               for (i,j), c in pairs.items()) / (comb(n, a) * comb(n-a, b))
    return marginal(a), marginal(b), both


class CounterChoices:
    """The denominator includes only past decisions with a legal counter-bomb."""

    def __init__(self, path=CHOICES):
        self.games = load_profile(path)
        self.key = None

    def prepare(self, stage, game_no):
        if self.key == (stage, game_no):
            return
        self.key = stage, game_no
        self.bins = {False: Counter(), True: Counter()}
        if stage == "DEBUG":
            for no, rows in self.games:
                if no < game_no:
                    for mode, _, kind, _, remaining, phase, reply, n in rows:
                        if (mode == "rival" and kind in BOMBS and remaining != "-"
                                and phase == "race" and reply in (*BOMBS, "PASS")):
                            self.bins[int(remaining) <= 12][reply != "PASS"] += n

    def willingness(self, left):
        # Keep the two previously observed game phases separate. With very
        # few eligible replies, use one prior success and one prior pass.
        group = self.bins[left <= 12]
        return (group[True] + 1) / (group.total() + 2), group.total()


class CounterRisk:
    """One consistent, disjoint draw of both enemy hands per Monte Carlo sample."""
    SAMPLES = 128

    def __init__(self, choices, req, counts, pool, cutoff=float("inf"), *, belief=None):
        self.choices = choices
        choices.prepare(req["stage"], req["game_no"])
        seat = req["seat"]
        self.own = counts[seat]
        self.enemies = tuple(s for s in SEATS if s not in (seat, PARTNER[seat]))
        self.sizes = tuple(counts[s] for s in self.enemies)
        self.mate = PARTNER[seat]
        self.belief = belief
        self.physical = {c: _COPIES[c][:pool[c]] for c in CODES}
        self.stock = [bit for copies in self.physical.values() for bit in copies]
        self.cutoff = cutoff
        self.draws = None
        self.allocations = None
        self.settings = req.get("_belief")
        self.plan = tail_belief.schedule(self.sizes, self.SAMPLES) if self.settings else None
        self.unretained = None
        self.uniform_draws = None
        self.shaped = False

    def _adjust(self):
        """ReserveRisk also applies reserve odds and optional retained-bomb deals."""

    def _sample(self):
        stock = self.stock.copy()
        a,b = self.sizes
        whole = sum(stock)
        seed = whole ^ (a << 112) ^ (b << 120)
        rng = Random(seed)
        # Separate streams preserve the genuine uniform reference even if
        # making a particular proposal consumes extra random numbers.
        menu = tail_belief.FiveCardHands(stock) if self.plan else None
        forced = bool(menu and menu.shapes)
        if forced:
            proposal = Random(seed ^ (1 << 140))
        uniform = []
        pairs, allocations = [], []
        for i in range(self.SAMPLES):
            if i % 8 == 0 and perf_counter() >= self.cutoff:
                raise TimeoutError
            rng.shuffle(stock)
            x, y = sum(stock[:a]), sum(stock[a:a+b])
            if forced and self.plan[i]:
                uniform.append((_strongest(x), _strongest(y)))
                x, y = tail_belief.allocate(menu, stock, self.sizes, self.plan[i], proposal)
            w = 1.
            if self.belief is not None and self.belief.evidence:
                w = self.belief.weight({self.enemies[0]: x, self.enemies[1]: y,
                                        self.mate: whole ^ x ^ y})
            pairs.append((_strongest(x), _strongest(y)))
            if not forced or not self.plan[i]:
                uniform.append(pairs[-1])
            allocations.append((x, y, w))
        self.draws, self.allocations = pairs, allocations
        try:
            self._adjust()
            self.shaped = forced or len(self.allocations) != len(pairs)
            if self.shaped:
                # A threshold on the strongest counter is a single interval.
                # Systematic resampling then differs by <1 hit from its
                # weighted expectation, even when the stride is exactly 4.
                rows = list(zip(self.draws, self.allocations, strict=True))
                Random(seed ^ (1 << 141)).shuffle(rows)
                rows.sort(key=lambda row: max(row[0]))
                self.draws = [row[0] for row in rows]
                self.allocations = [row[1] for row in rows]
            if perf_counter() >= self.cutoff:
                raise TimeoutError
        except Exception:
            # No partial posterior may be reused by another candidate.
            self.draws = self.allocations = self.unretained = None
            self.__dict__.pop("_retained", None)
            raise
        self.uniform_draws = uniform
        if forced and self.settings.trace is not None:
            trace = self.settings.trace
            trace["five_card_samples"] = trace.get("five_card_samples", 0) + 1

    def scenarios(self):
        if self.draws is None:
            self._sample()
        return zip(self.draws, self.allocations)

    def has_weights(self):
        return self.belief is not None and self.belief.evidence > 0

    def decline(self, x, y, key, rate):
        """Probability neither opponent counters on this particular deal."""
        if self.settings and ((x > key and x[1] == self.sizes[0])
                              or (y > key and y[1] == self.sizes[1])):
            return 0.  # A legal immediate exit also takes priority in rollouts.
        return (1. - rate) ** (int(x > key) + int(y > key))

    def _joint_estimate(self, move, rate):
        total = capable = counter = 0.
        key = strength(move)
        for (x,y), (_,_,w) in self.scenarios():
            total += w
            if x > key or y > key:
                capable += w
                counter += w * (1. - self.decline(x,y,key,rate))
        if total <= 0:
            raise ValueError("Missing hidden-deal mass")
        return capable / total, counter / capable if capable else 0.

    def _posterior(self, move, joint):
        """Reweight four mutually exclusive capability events, keeping rare exact mass."""
        pa, pb, both = joint
        prior = (1 - pa - pb + both, pa - both, pb - both, both)
        hits, weights = [0]*4, [0.]*4
        key = strength(move)
        for (x, y), (_, _, w) in self.scenarios():
            index = int(x > key) + 2 * (y > key)
            hits[index] += 1
            weights[index] += w
        # Shrink each conditional mean weight towards the overall mean. A
        # rare event missed in the samples retains its analytic prior weight.
        mean = sum(weights) / self.SAMPLES
        mass = [max(0., p) * (w + 4 * mean) / (n + 4)
                for p, w, n in zip(prior, weights, hits)]
        total = sum(mass)
        return ((mass[1] + mass[3]) / total, (mass[2] + mass[3]) / total, mass[3] / total)

    def estimate(self, move):
        if perf_counter() >= self.cutoff:
            raise TimeoutError
        a, b = self.sizes
        joint = _exact(self.physical, len(self.stock), a, b, move, self.cutoff)
        method = "exact"
        if joint is None:
            if self.draws is None:
                self._sample()
            key = strength(move)
            joint = (sum(x > key for x, _ in self.uniform_draws) / self.SAMPLES,
                     sum(y > key for _, y in self.uniform_draws) / self.SAMPLES,
                     sum(x > key and y > key for x,y in self.uniform_draws) / self.SAMPLES)
            method = "sample"
        base = min(1., max(0., joint[0] + joint[1] - joint[2]))
        evidence = self.belief.evidence if self.belief is not None else 0
        left = self.own - move.n
        rate, support = self.choices.willingness(left)
        if self.settings:
            # The exact combinatorial result is a *uniform* diagnostic. Do
            # not impose its marginal probabilities on a non-uniform prior.
            able, willing = self._joint_estimate(move, rate)
            if perf_counter() >= self.cutoff:
                raise TimeoutError
            return dict(capacity=able, willingness=willing if able else None,
                        counter_risk=able*willing, similar=support, method="joint",
                        samples=len(self.allocations), uniform_method=method,
                        uniform_capacity=base, evidence=evidence)
        if self.has_weights() and base > 0.:
            joint = self._posterior(move, joint)
        if perf_counter() >= self.cutoff:
            raise TimeoutError
        pa, pb, both = joint
        able = min(1., max(0., pa + pb - both))
        # Replies are sequential. If both can counter, the second has to
        # act on our bomb only when the first declines.
        risk = (pa + pb) * rate - both * rate * rate
        willing = min(1., max(0., risk / able)) if able else 0.
        return dict(capacity=able, willingness=willing if able else None,
                    counter_risk=able * willing, similar=support, method=method,
                    samples=self.SAMPLES if self.draws is not None else 0,
                    uniform_capacity=base, evidence=evidence)
