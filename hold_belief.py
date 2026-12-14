"""Bounded importance weights for physical deals consistent with public play."""
from rules import INDEX, PARTNER, POWER, SEATS, rank, table_target


_LOW = (1 << 54) - 1
_FACE = {c: 1 << i for c, i in INDEX.items()}
_RANK = {power: sum(bit | (bit << 54) for c, bit in _FACE.items() if POWER[rank(c)] == power)
         for power in POWER.values()}
_HIGHER = {power: sum(mask for high, mask in _RANK.items() if high > power) for power in _RANK}
_WILD = _FACE["H2"] | (_FACE["H2"] << 54)
_GROUPS = {(n, main): tuple(mask | (_WILD if power <= POWER["2"] else 0)
                            for power, mask in _RANK.items()
                            if power > main and (n == 2 or power <= POWER["2"]))
           for n in (2, 3) for main in _RANK}


def _restore(bits, played):
    """Restore a seat's later plays without conflating the two copies of a face."""
    low, high = bits & _LOW, bits >> 54
    present = low | high
    # played has its first copy in the low half. A sampled single copy can
    # occupy either half, even when the same face was subsequently played.
    doubled = (low & high) | (present & played) | (played >> 54)
    return present | played | (doubled << 54)


def _bomb_key(bits):
    # Share the exact physical-card ordering with the sampler. Resolve at
    # runtime so importing the sampler can itself import HoldBelief.
    from counter_model import _strongest
    return _strongest(bits)


class HoldBelief:
    """Soft evidence from the two opponents, never a card exclusion.

    The caller validates the public history and deals the unseen cards without
    replacement. Each factor is a conservative heuristic, not a fitted rate.
    Repeated passes on the same shape are correlated, so retain one per seat.
    """

    def __init__(self, req, events, *, protect_groups=False):
        self.protect_groups = protect_groups
        self.spent = {}
        self.singles, self.groups, self.bombs, self.plays = [], [], [], []
        if req.get("seq", len(events) + 1) == len(events) + 1:
            if protect_groups:
                for event in events:
                    if event.seat in (req["seat"],PARTNER[req["seat"]]) or len(event.response.get("cards") or ()) < 4:
                        continue
                    move,_ = table_target([dict(event.response,seat=event.seat)])
                    if move and move.tier > 1:
                        self.spent[event.seat] = self.spent.get(event.seat,0) + 1
            self._collect(req["seat"], events)
        self.evidence = len(self.singles) + len(self.groups) + len(self.bombs) + len(self.plays)

    def _collect(self, me, events):
        later = {s: 0 for s in SEATS if s not in (me, PARTNER[me])}
        used = set()
        for age, i in enumerate(range(len(events) - 1, max(-1, len(events) - 41), -1)):
            event = events[i]
            seat = event.seat
            if seat not in later:
                continue
            known = later[seat]
            decay = 24 / (24 + age)
            if event.response["action"] == "play":
                move, _ = table_target([dict(event.response, seat=seat)])
                if (move.kind in ("SINGLE", "PAIR", "TRIPLET", "TRIPLET_WITH_PAIR")
                        and not move.targets and move.main <= POWER["2"]
                        and (seat, move.main) not in used and len(self.plays) < 4):
                    mask = _RANK[move.main]
                    same = (known & mask).bit_count()
                    need = 4 - min(move.n, 3) - same
                    if need > 0:
                        # Low weight for splitting a natural bomb, very slight
                        # discount for splitting a smaller group. If a later
                        # play already shows a split, do not penalize it twice.
                        self.plays.append((seat, mask, need, 1 - .26 * decay,
                                           1. if same else 1 - .07 * decay))
                        used.add((seat, move.main))
                for card in move.cards:
                    bit = _FACE[card]
                    known |= bit << 54 if known & bit else bit
                later[seat] = known
                continue

            # A live target is at most three actions behind this pass. Never
            # infer weakness from leaving an opponent's own partner in control.
            lead = next((e for e in reversed(events[max(0, i - 3):i])
                         if e.response["action"] == "play"), None)
            if lead is None or lead.seat in later:
                continue
            target, _ = table_target([dict(lead.response, seat=lead.seat)])
            shape = "bomb" if target.tier > 1 else target.kind
            if (seat, shape) in used:
                continue
            # A later play may already explain that an earlier pass was a
            # choice. Such an event cannot distinguish the remaining deals.
            if shape == "SINGLE":
                higher = _HIGHER[target.main]
                if not higher or known & higher:
                    continue
                self.singles.append((seat, higher, 1 - .16 * decay))
            elif shape in ("PAIR", "TRIPLET"):
                needs = tuple((mask, target.n - (mask & known).bit_count())
                              for mask in _GROUPS[target.n, target.main])
                if not needs or any(n <= 0 for _, n in needs):
                    continue
                self.groups.append((seat, needs, 1 - .18 * decay))
            elif shape == "bomb" and target.tier != 6:
                key = target.tier, target.n, target.main, target.suit
                if known and _bomb_key(known) > key:
                    continue
                self.bombs.append((seat, known, key, 1 - .13 * decay))
            else:
                continue
            used.add((seat, shape))

    def weight(self, hands):
        """Return an unnormalised weight in [0.2, 1] for a joint allocation."""
        weight = 1.
        # A higher single/pair locked in a four-of-a-kind is a poor signal
        # of voluntary weakness. Only soften this evidence for natural groups
        # still intact now. Never infer ownership just from having passed.
        defended = {}
        if self.protect_groups and (self.singles or self.groups):
            for seat, bits in hands.items():
                defended[seat] = sum(m for m in _RANK.values() if (bits & m).bit_count() >= 4)
        for seat, higher, factor in self.singles:
            if hands[seat] & higher & ~defended.get(seat, 0):
                weight *= factor
        for seat, needs, factor in self.groups:
            bits = hands[seat] & ~defended.get(seat, 0)
            for mask, n in needs:
                if (bits & mask).bit_count() >= n:
                    weight *= factor
                    break
        for seat, known, key, factor in self.bombs:
            if _bomb_key(_restore(hands[seat], known)) > key:
                weight *= factor
        for seat, mask, need, bomb_factor, split_factor in self.plays:
            n = (hands[seat] & mask).bit_count()
            if n:
                weight *= bomb_factor if n >= need else split_factor
        return .2 + .8 * weight

    def summary(self):
        return dict(evidence=self.evidence, ordinary_passes=len(self.singles) + len(self.groups),
                    bomb_passes=len(self.bombs), group_plays=len(self.plays))
