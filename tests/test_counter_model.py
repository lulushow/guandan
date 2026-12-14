"""Cross-check the probability engine against legal plays on physical hands."""
from collections import Counter
from itertools import combinations
from math import comb
from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bomb_timing import bomb_timing
from counter_model import CounterChoices, CounterRisk, _strongest, strength
from opponent_model import Frequencies
from rules import DECK, beats, classify, generate


FOUR = classify("C9 D9 H9 S9".split())
ACE = classify("CA DA DA SA".split())
FLUSH = classify("H8 H9 H10 HJ HQ".split())
JOKERS = classify("BJ BJ RJ RJ".split())


def estimator(pool, a, b, stage="R1", choices=None):
    req = dict(seat="N", stage=stage, game_no=10)
    counts = dict(N=10, W=a, E=b, S=len(pool)-a-b)
    return CounterRisk(choices or CounterChoices(), req, counts, Counter(pool))


def brute(pool, a, b, bomb):
    # Indices distinguish duplicate cards in the two physical decks.
    idx = set(range(len(pool)))
    winning = {}
    for size in {a,b}:
        winning[size] = {hand for hand in combinations(sorted(idx), size)
                         if any(beats(m, bomb) for m in generate([pool[i] for i in hand], variants=None))}
    counts = Counter((x in winning[a], y in winning[b])
                     for x in combinations(sorted(idx), a) for y in combinations(sorted(idx-set(x)), b))
    either = 1 - counts[False,False]/counts.total()
    # R1 receives the neutral 1/2 prior at each capable seat.
    risk = .5 * either + .25 * counts[True,True]/counts.total()
    return either, risk


class CounterModelTests(unittest.TestCase):
    def test_debug9_step79_exact_and_disjoint(self):
        pool = "S7 D7 C7 C10 SJ SQ HQ HQ DQ CQ SK HK DK CK CK RJ".split()
        p = estimator(pool, 4, 6).estimate(ACE)
        self.assertEqual(p["method"], "exact")
        self.assertAlmostEqual(p["capacity"], 22/comb(16,6))
        self.assertAlmostEqual(p["willingness"], .5)
        self.assertAlmostEqual(p["counter_risk"], p["capacity"] * p["willingness"])
        self.assertEqual(estimator(pool, 4, 4).estimate(ACE)["capacity"], 0.)

    def test_physical_counters_with_wildcards_and_overlap(self):
        for text, a, b, bomb in [
                ("CK HK SK H2 D3 D4 D5 D6 SA", 4, 5, FOUR),
                ("BJ RJ BJ RJ D4 D4 C4 H4 S4 H2 S8", 5, 6, FLUSH),
                ("H2 H2 S9 S10 SJ SQ SK C5 C6 C7", 5, 5, FLUSH),
                ("S3 D3 H3 C3 S3 C3 DK H4 C7 DJ", 6, 4, ACE),
                ("SK HK CK DK SA DA CA HA C4 C6", 4, 4, FOUR),
                ("S3 D3 H3 C3 S3 D3 H3 C3 H2 H2", 5, 5, JOKERS)]:
            with self.subTest(pool=text):
                pool = text.split()
                p = estimator(pool,a,b).estimate(bomb)
                capable, risk = brute(pool, a, b, bomb)
                self.assertEqual(p["method"], "exact")
                self.assertAlmostEqual(p["capacity"], capable)
                self.assertAlmostEqual(p["counter_risk"], risk)

    def test_sample_reusable_deterministic_and_matches_rule_order(self):
        rng = Random(47466)
        for cards in [rng.sample(DECK, rng.randint(4,18)) for _ in range(65)] + [
                "S10 SJ SQ SK H2".split(), "SA D2 C3 H2 H2 D4 H5 C5".split(),
                "H2 H2 H3 H4 H5".split(), list(JOKERS.cards)]:
            bits = sum(estimator(cards, 0, 0).stock)
            legal = [strength(m) for m in generate(cards) if m.tier > 1]
            self.assertEqual(_strongest(bits), max(legal, default=(0,0,0,0)))
        pool = rng.sample(DECK, 61)
        model = estimator(pool, 23, 18)
        first = model.estimate(FOUR)
        self.assertEqual(first["method"], "sample")
        self.assertEqual(first, estimator(list(reversed(pool)), 23, 18).estimate(FOUR))
        self.assertLessEqual(model.estimate(ACE)["capacity"], first["capacity"])
        model.cutoff = 0.
        with self.assertRaises(TimeoutError):
            model.estimate(FOUR)

    def test_willingness_has_no_future_or_official_leakage(self):
        choices = CounterChoices()
        row = ["rival", "10", "BOMB", "4", "7", "race", "PASS", 3]
        choices.games = ((1,[row]), (3,[[*row[:-2], "BOMB", 30]]))
        choices.prepare("DEBUG",3)
        self.assertEqual(choices.willingness(7), (.2, 3))
        self.assertEqual(choices.willingness(18), (.5, 0))
        choices.prepare("R1",4)
        self.assertEqual(choices.willingness(7), (.5, 0))

    def test_timeout_never_uses_an_incomplete_estimate(self):
        req = dict(hand=[*FOUR.cards, "H5", "D5"], seat="S", stage="R1", game_no=1)
        sizes = dict(S=6, E=5, N=2, W=4)
        model = SimpleNamespace(counts=sizes, owner="W", stats=Frequencies())
        pool = Counter("D5 C6 D7 C8 H6 SK HK CK DK H8 H9".split())
        trace = {}
        with patch("bomb_timing.public_remainder", return_value=(sizes, pool)), \
                patch.object(CounterRisk,"estimate",side_effect=TimeoutError):
            result = bomb_timing(req, [], model, [(None, .2), (FOUR, .19)], {"action":"pass"},
                                 float("inf"), trace, choices=CounterChoices())
        self.assertIsNone(result)
        self.assertTrue(trace["counter_timeout"])
