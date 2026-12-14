"""Opponent actions conditioned on public information, with per-seat live updates."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from rules import PARTNER, SEATS, table_target


PROFILE = Path(__file__).resolve().parent / "models" / "debug_opponents.json"
BOMBS = ("BOMB", "STRAIGHT_FLUSH", "FOUR_JOKERS")
MIN_CARDS = {"SINGLE": 1, "PAIR": 2, "TRIPLET": 3, "TRIPLET_WITH_PAIR": 5,
             "TRIPLE_PAIR": 6, "STEEL_PLATE": 6, "STRAIGHT": 5,
             "BOMB": 4, "STRAIGHT_FLUSH": 5, "FOUR_JOKERS": 4}


def band(n):
    return "out" if n == 0 else "1-3" if n <= 3 else "4-6" if n <= 6 else "7-12" if n <= 12 else "13+"


def context(seat, counts, owner, target):
    """Counts are measured immediately before the observed player acts."""
    mode = "lead" if target is None else "ally" if owner == PARTNER[seat] else "rival"
    phase = "race" if min(counts.values()) > 0 else "placement"
    shape = target.kind if target else "LEAD"
    strength = ("-" if not target else str(target.n) if target.tier > 1 else
                "high" if target.main >= 13 else "mid" if target.main >= 9 else "low")
    return (mode, str(counts[seat]), shape, strength, str(counts[owner]) if owner else "-", phase)


def observe_key(seat, counts, owner, target, move):
    return (*context(seat, counts, owner, target), move.kind if move else "PASS")


def _levels(key):
    mode, remaining, shape, strength, owner_left, phase = key
    # Never pool passes on a teammate with responses to the other team.
    kind = "lead" if mode == "lead" else "bomb" if shape in BOMBS else "ordinary"
    root = (mode, kind)
    situation = (*root, band(int(owner_left)) if owner_left != "-" else phase)
    detail = (*situation, shape, band(int(remaining)))
    return root, situation, detail, (*detail, strength, phase)


@dataclass(frozen=True)
class Prediction:
    probabilities: dict
    observations: int
    similar: int

    @property
    def bomb(self):
        return sum(self.probabilities.get(k, 0.) for k in BOMBS)

    @property
    def passed(self):
        return self.probabilities.get("PASS", 0.)

    @property
    def ordinary(self):
        return max(0., 1. - self.passed - self.bomb)


class Frequencies:
    def __init__(self):
        self.tables = defaultdict(Counter)

    def add(self, row, count=1):
        for level in _levels(row[:-1]):
            self.tables[level][row[-1]] += count

    def predict(self, seat, counts, owner, target):
        """Smoothed unconditional response rates, including forced passes.

        Coarse rates serve as pseudo-counts for progressively finer cells.
        Ordinary replies must match the target shape. Rule out sizes which
        cannot fit, without assuming an opponent can actually beat the play.
        """
        levels = _levels(context(seat, counts, owner, target))
        n = counts[seat]
        if target is None:
            weights = {k: 1. for k, required in MIN_CARDS.items() if required <= n}
        else:
            weights = {"PASS": 5.}
            if target.tier == 1 and target.n <= n:
                weights[target.kind] = 4.
            if target.tier < 6 and n >= 4:
                weights["FOUR_JOKERS"] = .01
                if n >= {1: 4, 2: 4, 3: 5, 4: 6, 5: target.n}[target.tier]:
                    weights["BOMB"] = .8
                if target.tier <= 4 and n >= 5:
                    weights["STRAIGHT_FLUSH"] = .19
        total = sum(weights.values())
        probs = {k: v / total for k, v in weights.items()}
        sizes = []
        for level, prior in zip(levels, (10, 12, 10, 8)):
            bucket = self.tables.get(level, {})
            sizes.append(sum(bucket.values()))
            if not bucket:
                continue
            observed = Counter()
            for outcome, hits in bucket.items():
                # Pool ordinary responses to different ordinary targets.
                if target and outcome != "PASS" and outcome not in BOMBS:
                    outcome = target.kind
                if outcome in probs:
                    observed[outcome] += hits
            normalizer = prior + sum(observed.values())
            probs = {k: (v * prior + observed[k]) / normalizer for k, v in probs.items()}
        return Prediction(probs, sizes[0], sizes[1])


def load_profile(path=PROFILE):
    """A bad or absent optional file cannot prevent an agent from starting."""
    try:
        data = json.loads(path.read_bytes())
        games, seen = [], set()
        if data["schema"] != 1:
            return ()
        for game in data["games"]:
            if game["id"] in seen or type(game["no"]) is not int:
                return ()
            seen.add(game["id"])
            for row in game["rows"]:
                mode, n, shape, strength, left, phase, outcome, count = row
                if (not all(isinstance(v, str) for v in row[:-1]) or
                        mode not in ("lead", "ally", "rival") or not 1 <= int(n) <= 27 or
                        (shape != "LEAD" and shape not in MIN_CARDS) or
                        (outcome != "PASS" and outcome not in MIN_CARDS) or
                        (left != "-" and not 0 <= int(left) <= 27) or
                        phase not in ("race", "placement") or type(count) is not int or not 1 <= count <= 432):
                    return ()
            games.append((game["no"], game["rows"]))
        return tuple(games)
    except (OSError, ValueError, KeyError, TypeError):
        return ()


class OpponentModel:
    """Each policy instance only learns from its own confirmed public actions."""

    def __init__(self, profile=PROFILE):
        self.games = load_profile(profile)
        self.key = None
        # Enabled by the HTTP server only. Offline benchmark deals are independent.
        self.carry_debug = False
        self.recent = {}
        self.valid = False

    def _reset(self, key):
        if (self.carry_debug and self.valid and self.key[:2] == key[:2] and
                key[1] == "DEBUG" and self.key[2] < key[2] and self.observed):
            # Store only contextual frequencies, never cards or a game transcript.
            self.recent[self.key[2]] = self.observed
            if len(self.recent) > 32:
                del self.recent[min(self.recent)]
        self.key = key
        self.observed = Counter()
        self.valid = True
        self.used = self.passes = self.prior_games = 0
        self.owner = self.target = None
        self.counts = dict.fromkeys(SEATS, 27)
        self.stats = Frequencies()
        _, stage, game_no, _ = key
        if stage == "DEBUG":
            imported = set()
            for no, rows in self.games:
                # Replaying game k must not give it access to its future.
                if no < game_no:
                    imported.add(no)
                    self.prior_games += 1
                    for row in rows:
                        self.stats.add(row[:-1], row[-1])
            for no, rows in self.recent.items():
                if no < game_no and no not in imported:
                    self.prior_games += 1
                    for row, count in rows.items():
                        self.stats.add(row, count)

    def update(self, req, events, complete=True):
        if req["stage"] == "CHECK":
            return False
        me = req["seat"]
        key = (req["round"], req["stage"], req["game_no"], me)
        if key != self.key or self.used > len(events):
            self._reset(key)
        if not self.valid or not complete or len(events) != req["seq"] - 1:
            self.valid = False
            return False
        for event in events[self.used:]:
            seat = event.seat
            move, _ = table_target([dict(event.response, seat=seat)])
            after = self.counts[seat] - (move.n if move else 0)
            if after < 0 or (after == 0) != event.finished or (not move and self.target is None):
                self.valid = False
                return False
            if seat not in (me, PARTNER[me]):
                row = observe_key(seat, self.counts, self.owner, self.target, move)
                self.stats.add(row)
                self.observed[row] += 1
            self.counts[seat] = after
            if move:
                self.owner, self.target, self.passes = seat, move, 0
            else:
                self.passes += 1
                if self.passes >= sum(c > 0 for c in self.counts.values()) - (self.counts[self.owner] > 0):
                    self.owner = self.target = None
                    self.passes = 0
            self.used += 1
        self.valid = (self.counts[me] == len(req["hand"]) and
                      (self.target, self.owner) == table_target(req["current_trick"]))
        return self.valid
