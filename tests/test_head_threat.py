import unittest
from itertools import combinations
from unittest.mock import patch

from danlm_history import Event
from head_threat import _split_five_card_lead, next_opponent, reduce_head_threat
from rules import beats, classify, generate


PASS = {"action": "pass"}


class NextOpponentTests(unittest.TestCase):
    def test_free_lead_inference_does_not_apply_to_a_response(self):
        for cards, size in [("C8 H8 S8", 2), ("CA DA", 3)]:
            target = classify(cards.split())
            events = [Event(s, PASS, False) for s in "SEN"]
            events += [Event("W", target.response(), False), Event("S", PASS, False),
                       Event("E", PASS, False)]
            self.assertTrue(_split_five_card_lead(events, "W", target, size))
            self.assertFalse(_split_five_card_lead(events[1:], "W", target, size))
            self.assertFalse(_split_five_card_lead(events, "W", target, 1))
            # A player following an ordinary pair or triple could not play
            # their full house on that turn, so the tail remains dangerous.
            low = classify("C3 D3 S3".split()[:target.n])
            events[2] = Event("N", low.response(), False)
            self.assertFalse(_split_five_card_lead(events, "W", target, size))

    def position(self, size, pool, owner="W", finished=()):
        # Only the public-card accounting is exercised here. Replace the deck
        # with this small unseen pool plus all the known physical cards.
        table = [dict(PASS, seat=s) for s in ("E", "N", "W")]
        row = table[("E", "N", "W").index(owner)]
        row.update(action="play", cards=["C9"])
        hand = ["CA", "C4"]
        seen = ["S3"] * (27 - size)
        req = dict(hand=hand, seat="S", seq=2, finished=finished, current_trick=table)
        with patch("head_threat.DECK", [*pool, *hand, *seen]):
            return next_opponent(req, [Event("E", {"action": "play", "cards": seen}, False)])

    def test_full_hand_response_probabilities_match_physical_enumeration(self):
        pool = "H2 H2 CA DA CJ CJ SK BJ BJ RJ".split()
        for size in (1, 2, 3):
            threat = self.position(size, pool, owner="E")
            allocations = [generate(list(cards)) for cards in combinations(pool, size)]
            for target in (None, classify(["SK"] * size), classify(["C2"] * size),
                           classify(["S3", "D3", "C3", "H3"])):
                wins = sum(any(m.n == size and beats(m, target) for m in moves)
                           for moves in allocations)
                self.assertAlmostEqual(threat.risk(target), wins / len(allocations))

    def test_passing_preserves_target_unless_next_seat_regains_lead(self):
        pool = ["S3", "HA", "BJ"]
        self.assertAlmostEqual(self.position(1, pool, "W").risk(None), 2 / 3)
        self.assertEqual(self.position(1, pool, "E").risk(None), 1)
        self.assertIsNone(self.position(1, pool, finished=[{"seat": "W", "rank": 1}]))
        self.assertIsNone(self.position(4, pool))

    def test_only_scored_legal_alternatives_can_replace_the_model_pick(self):
        threat = self.position(1, ["S3", "S3", "CA"], "W")
        low, high = classify(["S4"]), classify(["C2"])
        pair = classify(["H5", "C5"])
        self.assertIsNone(reduce_head_threat(threat, [(low, 1), (high, 0)], low.response(), True))
        response, before, after = reduce_head_threat(
            threat, [(low, 1), (pair, 0.8)], low.response(), False)
        self.assertEqual((response, before, after), (pair.response(), 1 / 3, 0))
        # Passing would beat the adjusted Q, but an existing mandatory block
        # cannot be undone. Here a pair on the table cannot feed a singleton.
        threat.pass_target = pair
        self.assertIsNone(reduce_head_threat(threat, [(low, 1), (None, 1)], low.response(), False))


if __name__ == "__main__":
    unittest.main()
