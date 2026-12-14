"""Conditional play frequencies of the fixed DEBUG rival for simulated turns."""
from collections import defaultdict
import json
from pathlib import Path

from opponent_model import BOMBS, MIN_CARDS


PROFILE = Path(__file__).resolve().parent / "models" / "rollout_opponent.json"
SCHEMA = "guandan-rollout-opponent/1"


def size_band(n):
    return 0 if n <= 6 else 1 if n <= 12 else 2 if n <= 18 else 3


def context(remaining, owner_left, target, has_plain, has_bomb):
    # Separate counter-bombs from bombs used to interrupt an ordinary play.
    menu = 4 if target.tier > 1 else int(bool(has_plain)) + 2 * int(bool(has_bomb))
    threat = 0 if owner_left <= 3 else 1 if owner_left <= 6 else 2 if owner_left <= 12 else 3
    level = 2 if target.main >= 13 else 1 if target.main >= 9 else 0
    return menu, size_band(remaining), threat, target.kind, level


def _valid(game):
    seen = set()
    for menu, size, threat, kind, level, p, a, b in game["replies"]:
        key = menu, size, threat, kind, level
        if (any(type(x) is not int for x in (menu, size, threat, level, p, a, b))
                or menu not in (1, 2, 3, 4) or size not in range(4) or threat not in range(4)
                or kind not in MIN_CARDS or level not in range(3) or (kind in BOMBS) != (menu == 4)
                or min(p, a, b) < 0 or not 1 <= p + a + b <= 432 or key in seen
                or (a and menu not in (1, 3)) or (b and menu == 1)):
            return False
        seen.add(key)
    seen.clear()
    for size, kind, width, offers, hits in game["leads"]:
        key = size, kind, width
        if (any(type(x) is not int for x in (size, width, offers, hits))
                or size not in range(4) or kind not in MIN_CARDS or not 2 <= width <= len(MIN_CARDS)
                or not 1 <= offers <= 432 or not 0 <= hits <= offers or key in seen):
            return False
        seen.add(key)
    return True


def load_profile(path=PROFILE):
    try:
        data = json.loads(Path(path).read_bytes())
        if data["schema"] != SCHEMA:
            return ()
        games, ids = {}, set()
        for game in data["games"]:
            no, identity = game["no"], game["id"]
            if (type(no) is not int or no <= 0 or no in games or not isinstance(identity, str)
                    or not identity or identity in ids or not _valid(game)):
                return ()
            games[no] = game
            ids.add(identity)
        return tuple(sorted(games.items()))
    except (OSError, TypeError, ValueError, KeyError):
        return ()


def _features(menu, size, threat, kind, level):
    # Similarity weights sum to one. A matching prior turn contributes at most
    # one observation, even if it matches every marginal and interaction.
    urgent = threat < 3
    return ((menu, 0), (menu, 1, urgent), (menu, 2, threat), (menu, 3, size),
            (menu, 4, level), (menu, 5, kind), (menu, 6, kind, urgent))


_WEIGHTS = (.05, .25, .15, .10, .10, .20, .15)


def _prior(menu, size, threat):
    # Generic simulation assumptions, also used when no DEBUG history applies.
    # A legal ordinary reply is usually cheaper than committing a bomb.
    if menu == 1:
        return (.10, .90, 0.)
    if menu == 3:
        bomb = (.10, .07, .045, .025)[threat]
        return (.12, .88 - bomb, bomb)
    bomb = (.65, .48, .30, .12)[threat] + (.10 if size == 0 else 0.)
    return (1. - bomb, 0., bomb)


class RolloutOpponent:
    """One cache per policy. Input is a simulated legal menu, never an actual rival hand."""

    def __init__(self, path=PROFILE, *, calibrate_bombs=True):
        self.calibrate_bombs = calibrate_bombs
        self.games = load_profile(path)
        self.key = None
        self._tables, self._leads, self._cache = {}, {}, {}
        self._bomb_only = (.5, .5)
        self._urgent = {}

    def prepare(self, stage, game_no):
        if self.key == (stage, game_no):
            return
        tables = defaultdict(lambda: [0., 0., 0.])
        leads = defaultdict(lambda: [0., 0.])
        # Coarse estimate for ordinary targets with no legal ordinary reply.
        # One pass and one bomb per urgency group implement a Beta(1, 1) prior.
        totals = [[1, 1], [1, 1]]
        urgent = defaultdict(lambda: [0, 0])
        if stage == "DEBUG":
            for no, game in self.games:
                if no >= game_no:
                    continue
                for *key, p, a, b in game["replies"]:
                    if key[0] in (2,4):
                        group = urgent[key[0],key[2] < 3]
                        group[0] += p
                        group[1] += b
                    if key[0] == 2:
                        group = totals[key[2] < 3]
                        group[0] += p
                        group[1] += b
                    for feature, w in zip(_features(*key), _WEIGHTS):
                        counts = tables[feature]
                        counts[0] += w * p
                        counts[1] += w * a
                        counts[2] += w * b
                for size, kind, width, offers, hits in game["leads"]:
                    # Compare to equal weight per distinct legal shape, not
                    # the number of physical realizations or all lead turns.
                    for s in range(4):
                        w = 1. if size == s else .25
                        item = leads[s, kind]
                        item[0] += w * hits
                        item[1] += w * offers / width
        self._tables = dict(tables)
        self._urgent = dict(urgent)
        self._bomb_only = tuple(b / (p + b) for p, b in totals)
        self._cache = {}
        self._leads = {k: min(1.55, max(.65, (hits + 3.) / (expected + 3.)))
                       for k, (hits, expected) in leads.items()}
        self.key = stage, game_no

    def rates(self, remaining, owner_left, target, has_plain, has_bomb):
        """Return pass, ordinary and bomb probabilities conditional on legal options."""
        if target is None or (not has_bomb and (not has_plain or target.tier > 1)):
            return (1., 0., 0.)
        key = context(remaining, owner_left, target, has_plain, has_bomb)
        adjust = (self.calibrate_bombs and self.key and self.key[0] == "DEBUG"
                  and key[0] in (2,4) and (remaining <= 18 or owner_left <= 12))
        cache_key = (key, bool(adjust), bool(adjust and remaining <= 5))
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        result = self._unblended(key)
        if key[0] == 2:
            # Do not transfer these labels to counter-bombs or ordinary alternatives.
            bomb = .5 * (result[2] + self._bomb_only[key[2] < 3])
            result = (1. - bomb, 0., bomb)
        if adjust:
            # Only bombs can respond. Short runs to a finish and urgent
            # interruptions are more attractive than a generic early bomb.
            passes, used = self._urgent.get((key[0],owner_left<=12),(0,0))
            urgency = (.90,.80,.70,.15)[key[2]]
            if key[1] == 0:
                urgency = max(urgency,.80)
            elif key[1] == 1:
                urgency = max(urgency,.55)
            p = (used + 6*urgency) / (passes + used + 6)
            # A single seat's narrowly matched historical opportunities are
            # sparse. Pool across shapes for a short opposing owner, keeping
            # counter-bombs separate from bombs over ordinary plays.
            bomb = max(result[2], p if owner_left <= 12 else .7*p + .3*result[2])
            # A legal bomb leaves at most one card with five in hand.
            # Full-hand finishes already take priority in the rollout.
            if remaining <= 6:
                bomb = max(bomb, .90 if remaining <= 5 else .75)
            elif remaining <= 12 and owner_left <= 6:
                bomb = max(bomb, .75)
            result = (1.-bomb,0.,bomb)
        self._cache[cache_key] = result
        return result

    def _unblended(self, key):
        p, a, b = _prior(*key[:3])
        # Four pseudo-observations keep rare legal choices from becoming certainties.
        p, a, b = 4 * p, 4 * a, 4 * b
        for feature in _features(*key):
            counts = self._tables.get(feature)
            if counts:
                p += counts[0]
                a += counts[1]
                b += counts[2]
        total = p + a + b
        return p / total, a / total, b / total

    def lead_weight(self, remaining, kind):
        return self._leads.get((size_band(remaining), kind), 1.)
