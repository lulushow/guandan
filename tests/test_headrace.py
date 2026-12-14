from collections import Counter
import random
import unittest
from unittest.mock import patch

from danlm_history import Event
from headrace import _public_position, _threats, proven_first_play
from rules import DECK, SEATS, beats, classify, generate


PASS = {"action": "pass"}


def choose(hand, unseen, sizes, best, table=None, finished=()):
    req = {"seat": "S", "hand": hand.split(), "finished": finished, "seq": 1,
           "current_trick": [table] if table else []}
    target = classify(table["cards"]) if table else None
    legal = [move for move in generate(req["hand"]) if beats(move, target)]
    with patch("headrace._public_position", return_value=(dict(zip(SEATS, sizes)), Counter(unseen.split()))):
        return proven_first_play(req, [], legal, best, float("inf"))


class HeadRaceTests(unittest.TestCase):
    def test_keep_top_single_to_finish_with_pair(self):
        # E holds one unknown single. A low single can give E first place.
        hand, pool, sizes = "RJ C3 D3", "CQ DQ H6 S7 C9", (3, 1, 2, 2)
        wrong = classify(["C3"]).response()
        result = choose(hand, pool, sizes, wrong)
        # Pair first is also a certificate. Any answer to the pair must either
        # lose to the reserve, or be impossible; here there is a higher pair.
        self.assertEqual(result, classify(["RJ"]).response())
        self.assertIsNone(choose(hand, pool, sizes, result))

    def test_an_unknown_single_can_finish_before_our_bomb(self):
        hand, pool, sizes = "C3 C8 S8 H8 D8", "S9 H10 DJ CQ SK", (5, 1, 2, 2)
        # We could beat the opposing single with the reserve bomb, but E could
        # already be out. Bombing now instead forces everyone to pass.
        self.assertEqual(choose(hand, pool, sizes, classify(["C3"]).response()),
                         classify(["C8", "D8", "H8", "S8"]).response())

    def test_yield_to_partner_only_when_the_intervening_opponent_cannot_beat(self):
        target = dict(classify(["S6", "C6"]).response(), seat="N")
        hand = "C7 H7 C8 H9 H10 DJ S3 D4"
        best = classify(["C7", "H7"]).response()
        pool = "SA HK DK CQ SQ"
        self.assertEqual(choose(hand, pool, (8, 1, 1, 3), best, target), PASS)
        self.assertIsNone(choose(hand, pool, (8, 2, 1, 2), best, target))
        self.assertIsNone(choose(hand, pool, (8, 1, 1, 3), best, target,
                                 finished=[{"seat": "W", "rank": 1}]))

    def test_trump_bound_allows_wild_straight_flush_and_four_jokers(self):
        for hand in ("S5 S6 S7 H2 S9", "RJ RJ BJ BJ", "SJ HJ DJ H2 H2"):
            cards = hand.split()
            dangers = _threats(Counter(cards), len(cards))
            for m in generate(cards, variants=100):
                self.assertTrue(any(r.kind == m.kind and r.n == m.n and
                                    (r.main, r.suit) >= (m.main, m.suit) for r in dangers), m)

    def test_strength_bounds_dominate_actual_plays_in_random_hands(self):
        rng = random.Random(3297)
        for _ in range(50):
            hand = rng.sample(DECK, rng.randrange(5, 16))
            threats = _threats(Counter(hand), len(hand))
            for m in generate(hand, variants=2):
                self.assertTrue(any(r.kind == m.kind and r.n == m.n and
                                    (r.main, r.suit) >= (m.main, m.suit) for r in threats), m)

    def test_incomplete_or_inconsistent_public_history(self):
        hand = list(DECK[:27])
        req = {"seat": "S", "seq": 1, "finished": [], "hand": hand, "current_trick": []}
        self.assertEqual(_public_position(req, []), (dict.fromkeys(SEATS, 27), Counter(DECK[27:])))
        self.assertIsNone(proven_first_play(dict(req, seq=4), [], [classify(hand[:1])], PASS, float("inf")))
        self.assertIsNone(_public_position(req, [Event("N", PASS, False)]))  # previous seat must be W
        self.assertIsNone(_public_position(req, [Event("W", dict(action="play", cards=hand[:2]), False)]))
        self.assertIsNone(proven_first_play(req, [], [classify(hand[:1])], PASS, 0))
