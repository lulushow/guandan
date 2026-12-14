"""Prior-game estimates of retained bombs and responses to ordinary leads.

These tables are optional. They describe the fixed DEBUG opponent only.
No hands or seat identities are needed by the live policy.
"""
from collections import Counter
import json
from math import isfinite
from pathlib import Path


PROFILE = Path(__file__).resolve().parent / "models" / "reserve.json"
SCHEMA = "guandan-reserve/1"
BANDS = (6, 12, 18, 27)


def hold_band(size):
    """The first three cards cannot contain a bomb of any kind."""
    return next((b for b in BANDS if 4 <= size <= b), None)


def _valid(game):
    seen = set()
    for upper, count, held, expected in game["hold"]:
        if (type(upper) is not int or upper not in BANDS or upper in seen
                or type(count) is not int or not 1 <= count <= 2
                or type(held) is not int or not 0 <= held <= count
                or type(expected) not in (int, float) or not 0 <= expected <= count
                or not isfinite(expected)):
            return False
        seen.add(upper)
    seen.clear()
    for urgent, bomb, plain, passes, follows, bombs, kept in game["choices"]:
        if (any(type(v) is not bool for v in (urgent, bomb, plain)) or not (bomb or plain)
                or (urgent, bomb, plain) in seen
                or any(type(n) is not int or n < 0 for n in (passes, follows, bombs, kept))
                or not 1 <= passes + follows + bombs <= 432
                or (not plain and follows) or (not bomb and (bombs or kept))
                or (bomb and not passes <= kept <= passes + follows)):
            return False
        seen.add((urgent, bomb, plain))
    return True


def load_reserve(path=PROFILE):
    """Ignore missing, invalid or ambiguously numbered optional data."""
    try:
        data = json.loads(Path(path).read_bytes())
        if data["schema"] != SCHEMA:
            return ()
        games, seen, numbers = [], set(), set()
        for game in data["games"]:
            key, no = game["id"], game["no"]
            if (not isinstance(key, str) or not key or key in seen or type(no) is not int
                    or no <= 0 or no in numbers or not _valid(game)):
                return ()
            seen.add(key)
            numbers.add(no)
            games.append((no, game))
        return tuple(sorted(games))
    except (OSError, ValueError, KeyError, TypeError):
        return ()


class ReserveModel:
    """Queries return (estimate, number of eligible historical observations)."""

    def __init__(self, path=PROFILE):
        self.games = load_reserve(path)
        self.key = None
        self._odds = {}
        self._bomb = {}
        self._plain = {}

    def prepare(self, stage, game_no):
        if self.key == (stage, game_no):
            return
        held, total, expected = Counter(), Counter(), Counter()
        bomb_bins, plain_bins = Counter(), Counter()
        if stage == "DEBUG":
            for no, game in self.games:
                if no >= game_no:
                    continue
                for upper, n, actual, random in game["hold"]:
                    held[upper] += actual
                    total[upper] += n
                    expected[upper] += random
                for urgent, has_bomb, ordinary, passes, follows, bombs, _ in game["choices"]:
                    if has_bomb:
                        bomb_bins[urgent, ordinary, True] += bombs
                        bomb_bins[urgent, ordinary, False] += passes + follows
                    if ordinary:
                        plain_bins[urgent, has_bomb, True] += follows
                        plain_bins[urgent, has_bomb, False] += passes
        self._odds = {}
        for band, n in total.items():
            # Shrink towards random allocations observed in the same public
            # positions. The cap limits small-bin corrections for rare bombs.
            base = expected[band] / n
            p = (held[band] + 12 * base) / (n + 12)
            ratio = p * (1 - base) / (base * (1 - p)) if 0 < base < 1 else 1.
            self._odds[band] = (max(1 / 3, min(3., ratio)), n)
        self._bomb = self._rates(bomb_bins)
        self._plain = self._rates(plain_bins)
        self.key = stage, game_no

    @staticmethod
    def _rates(bins):
        rates = {}
        for urgent in (True, False):
            for flag in (True, False):
                yes = bins[urgent, flag, True]
                n = yes + bins[urgent, flag, False]
                rates[urgent, flag] = ((yes + 1) / (n + 2), n)
        return rates

    def odds(self, size):
        """Odds multiplier for having at least one bomb at the current size."""
        return self._odds.get(hold_band(size), (1., 0))

    def willingness(self, left, ordinary):
        """P(use a bomb | bomb available, ordinary reply available or absent)."""
        return self._bomb.get((left <= 12, ordinary), (.5, 0))

    def plain_rate(self, left, has_bomb):
        """P(ordinary reply | ordinary reply available, no bomb played)."""
        return self._plain.get((left <= 12, has_bomb), (.5, 0))
