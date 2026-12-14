"""Local rollout decisions and two-trick credit. No other seat's hand is accessible."""
from support_play import prefer_natural
from rules import PARTNER, SEATS, beats, contains


_RIVALS = {s: tuple(x for x in SEATS if x not in (s, PARTNER[s])) for s in SEATS}
_AFTER = {s: SEATS[i+1:] + SEATS[:i] for i,s in enumerate(SEATS)}
TEAM_FIELDS = ("plain_retake", "continuation", "plain_chain", "partner_control",
               "partner_first", "early_win", "single_exit")


def _bomb_order(m):
    return m.tier, m.n, m.main, m.suit


class Plan:
    """Reusable facts about one seat's current hand, independent of turn context."""

    def __init__(self, hand, moves):
        self.hand = hand
        self.moves = moves
        self.groups = {m.bits for m in moves}
        self.bombs = sorted((m for m in moves if m.tier > 1), key=_bomb_order)
        self.free = hand - self.bombs[-1].bits if self.bombs else hand
        self.width = {}
        self.ordinary = []
        self.by_kind = {}
        self.finishes = []
        self.exits = set()
        for m in moves:
            if m.bits == hand:
                self.finishes.append(m)
            elif hand - m.bits in self.groups:
                self.exits.add(m.bits)
            if m.tier == 1:
                self.ordinary.append(m)
                self.by_kind.setdefault(m.kind, []).append(m)
                if m.n <= 3 and not m.wild_used:
                    self.width[m.main] = max(self.width.get(m.main, 0), m.n)

    def split(self, m):
        if self.bombs and not contains(self.free, m.bits):
            return 12.
        return (3.5 if m.n <= 2 and self.width.get(m.main,0) > m.n else 0.) + 2.*m.wild_used

    def lead(self, n, ally, shortest, first_rival, opponent):
        # Take an exit that leaves a single legal declaration. Do not let
        # a one-card rival take a low single while a group is available.
        exits = [m for m in self.moves if m.bits in self.exits]
        if exits:
            return max(exits, key=lambda m: (m.n != shortest, m.tier, m.main, m.n))
        if not self.ordinary:
            return self.bombs[0]
        # Offer a small compatible shape when the partner can plausibly go
        # out. If the next rival can finish on that shape, do not feed it.
        feed = 1 <= ally <= 2 and ally != shortest and first_rival != ally
        def utility(m):
            value = .56*m.n - .15*m.main - self.split(m)
            if shortest == m.n and shortest <= 3:
                value -= 6. if m.main < 15 else 1.5
            if feed and m.n == ally and m.main <= 9:
                value += 3.
            if opponent is not None:
                value += 2.5 * (opponent.lead_weight(n,m.kind) - 1.)
            return value
        return max(self.ordinary,key=utility)

    def choose(self, seat, target, owner, counts, opponent, draw, *, counter_choices=None):
        if self.finishes:
            finishing = next((m for m in self.finishes if beats(m,target)), None)
            if finishing:
                return finishing
        mate = PARTNER[seat]
        next_seat = next(s for s in _AFTER[seat] if counts[s])
        next_count = counts[next_seat] if next_seat != mate else 0
        n = counts[seat]
        if target is None:
            shortest = min(counts[x] for x in _RIVALS[seat] if counts[x])
            return self.lead(n, counts[mate], shortest, next_count, opponent)

        # A partner's lead is normally protected. Cover it only when the
        # intervening rival could finish before the lead returns to partner.
        cover = owner == mate
        if cover and not (next_count == target.n and target.tier == 1 and target.main < 15):
            return None
        ordinary = [m for m in self.by_kind.get(target.kind, ()) if beats(m,target)]
        bomb = next((m for m in self.bombs if beats(m,target)),None)
        if not ordinary and not bomb:
            return None
        if cover:
            high = max(ordinary, key=lambda m:m.main, default=None)
            if high and (high.main >= 14 or target.n >= 5):
                return high
            return bomb if counts[mate] <= 2 else None

        left = counts[owner]
        if opponent is not None and left:
            # Immediate exits and partner leads have already been resolved.
            # A voluntary counter uses the same conditional law as bomb_timing.
            if target.tier > 1 and counter_choices is not None:
                return bomb if draw < counter_choices.willingness(left)[0] else None
            if (next_count == 1 and target.kind == "SINGLE" and
                    getattr(opponent,"delivery",False) is True):
                return opponent.intercept(self,ordinary,bomb,draw)
            if getattr(opponent,"support",False) is True:
                if opponent.active:
                    bomb = prefer_natural(bomb,self.bombs,target,ordinary,self.hand)
                _,chance,explosive = opponent.response_rates(n,left,target,ordinary,bomb,self.hand)
            else:
                _, chance, explosive = opponent.rates(n,left,target,bool(ordinary),bool(bomb))
            if draw < explosive:
                return bomb
            if not ordinary or draw >= explosive + chance:
                return None
            # Choice of class is already sampled. Do not spend a bomb
            # after sampling an ordinary response.
            bomb = None
        if self.exits:
            exits = [m for m in ordinary if m.bits in self.exits]
            if bomb and bomb.bits in self.exits:
                exits.append(bomb)
            if exits:
                return max(exits, key=lambda m: (m.tier,m.main))
        if ordinary:
            if next_count == target.n and next_count <= 3:
                return max(ordinary,key=lambda m:m.main)
            choice = min(ordinary,key=lambda m: m.main + self.split(m))
            if (opponent is None and left > 4 and self.bombs and
                    not contains(self.free,choice.bits) and n > 6):
                return None
            return choice
        # Don't waste a late interception because a finisher has zero cards.
        urgency = left or counts[PARTNER[owner]]
        return bomb if urgency <= 5 or n <= 8 else None


class Exchange:
    """Credit the first two contests only. One seat may hand the lead to its partner."""

    __slots__ = ("team", "totals", "round", "ordinary", "recovered", "bomb", "single")

    def __init__(self, seat, totals, counts):
        self.team = (seat,PARTNER[seat])
        self.totals = totals
        self.round = 0
        self.ordinary = self.recovered = self.bomb = False
        self.single = {s for s in _RIVALS[seat] if counts[s] == 1}

    def play(self, actor, move, owner, target, out):
        if self.round == 0:
            if move.tier > 1:
                self.bomb = True
            elif actor in self.team and target is not None and owner not in self.team:
                self.ordinary = True
            if out and actor in self.single:
                self.totals["single_exit"] += 1
        if out:
            self.close(actor, True)

    def close(self, actor, out=False):
        ours = actor in self.team
        if self.round == 0:
            self.recovered = ours and self.ordinary and not self.bomb
            self.totals["plain_retake"] += self.recovered
            self.totals["partner_control"] += actor == self.team[1]
            self.totals["early_win"] += ours and out
            self.round = 1 if ours and not out else 2
        elif self.round == 1:
            self.totals["continuation"] += ours
            self.totals["plain_chain"] += ours and self.recovered
            self.round = 2
