from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bomb_timing import _counter_risk, bomb_timing
from headrace import _threats
from opponent_model import Frequencies, observe_key
from rules import classify


PASS = {"action": "pass"}
FOUR = classify("D4 C4 H4 S4".split())
COUNTER = classify("H9 D9 S9 C9".split())


class BombTests(unittest.TestCase):
    def fixture(self, hand, n, counter):
        counts = dict(S=len(hand), E=n, N=12, W=10)
        req = dict(hand=hand, seat="S", finished=[])
        model = SimpleNamespace(stats=Frequencies(), owner="W", counts=counts, prior_games=6)
        model.stats.add(observe_key("W", dict(counts, S=len(hand)-4), "S", FOUR, counter), 15)
        return req, model

    def decide(self, req, model, scores, best, deadline=float("inf")):
        trace = {}
        with patch("bomb_timing.public_remainder",
                   return_value=(model.counts, Counter(COUNTER.cards))):
            choice = bomb_timing(req, [], model, scores, best, deadline, trace)
        return choice, trace

    def test_context_changes_only_close_four_card_decisions(self):
        hand = [*FOUR.cards, *"D6 C7 H8 H9 SA SJ".split()]
        scores = [(None, .19), (FOUR, .2)]
        req, model = self.fixture(hand, 10, COUNTER)
        result, trace = self.decide(req, model, scores, FOUR.response())
        self.assertEqual(result, ("hold_bomb", PASS))
        self.assertGreater(trace["bomb_timing"]["counter_risk"], .3)
        self.assertIsNone(self.decide(req, model, [(None, -.3), (FOUR, .2)], FOUR.response())[0])
        self.assertIsNone(self.decide(req, model, scores, FOUR.response(), 0)[0])
        model.counts["E"] = 3
        self.assertIsNone(self.decide(req, model, scores, FOUR.response())[0])
        model.owner = "N"
        self.assertIsNone(self.decide(req, model, scores, FOUR.response())[0])
        req, model = self.fixture(hand, 10, None)
        self.assertIsNone(self.decide(req, model, scores, FOUR.response())[0])

    def test_keep_stronger_bombs_and_avoid_forcing_on_short_opponent(self):
        flush = classify("D5 D6 D7 D8 D9".split())
        req, model = self.fixture([*flush.cards, *"S3 D10 HJ H9 H4 C6".split()], 11, COUNTER)
        with patch("bomb_timing._counter_risk", return_value=(.9, 20)):
            self.assertIsNone(self.decide(req, model, [(None, .19), (flush, .2)], flush.response())[0])
        req, model = self.fixture([*FOUR.cards, "S6", "HJ"], 10, None)
        model.counts["W"] = 3
        self.assertIsNone(self.decide(req, model, [(None, .21), (FOUR, .2)], PASS)[0])

    def test_spend_with_one_turn_reserve_and_low_counter_risk(self):
        hand = [*FOUR.cards, "S6", "C6"]
        req, model = self.fixture(hand, 10, None)
        scores = [(None, .21), (FOUR, .2)]
        result, trace = self.decide(req, model, scores, PASS)
        self.assertEqual(result, ("play_bomb", FOUR.response()))
        self.assertTrue(trace["bomb_timing"]["single_turn_tail"])
        req, model = self.fixture(hand, 10, COUNTER)
        self.assertIsNone(self.decide(req, model, scores, PASS)[0])
        req["finished"] = [{"seat": "N", "rank": 1}]
        self.assertIsNone(self.decide(req, model, scores, PASS)[0])

    def test_impossible_counter_has_zero_risk_even_for_aggressive_opponents(self):
        _, model = self.fixture([*FOUR.cards, "C6"], 10, COUNTER)
        small = _threats(Counter("D3 C3 H3 S3".split()), 10)
        risk, count = _counter_risk(model, "S", model.counts, FOUR, small)
        self.assertEqual(risk, 0.)
        self.assertEqual(count, 15)


if __name__ == "__main__":
    unittest.main()
