"""Manual 4.4.2 (2026-12-14 revision): a straight is sent in ascending order.

"Return the cards of a straight in increasing order; a wild H2 is sorted by
the card it is declared as. For the heart straight 45678 with H2 standing
for H8: "cards": ["H4","H5","H6","H7","H2"], "wildcard": {"H2": "H8"}. A
wrong order is an illegal play." Positions, not strengths, decide the order:
the ace is 1 in A2345 and 14 in 10JQKA, the two is always 2.
"""
from random import Random
import unittest

from rules import DECK, classify, expand, generate, rank, validate

POSITION = {r: i for i, r in enumerate(("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"), 2)}


def positions(response):
    """Sequence positions of the declared cards, or None if they are not five in a row going up."""
    wild = response.get("wildcard")
    ranks = [rank(card) for card in expand(tuple(response["cards"]), wild)]
    for ace in (1, 14):
        spots = [ace if r == "A" else POSITION.get(r) for r in ranks]
        if None not in spots and spots == list(range(spots[0], spots[0] + 5)):
            return spots
    return None


def straights(hand):
    return [move for move in generate(hand, variants=None if "H2" not in hand else 12)
            if move.kind in ("STRAIGHT", "STRAIGHT_FLUSH")]


class StraightOrderTests(unittest.TestCase):
    def test_the_manuals_example(self):
        hand = ["H4", "H5", "H6", "H7", "H2", "S9", "CK"]
        flush = [m.response() for m in straights(hand) if m.kind == "STRAIGHT_FLUSH" and m.main == 8]
        self.assertEqual(flush, [{"action": "play", "cards": ["H4", "H5", "H6", "H7", "H2"],
                                  "wildcard": {"H2": "H8"}}])
        self.assertIsNone(validate(hand, flush[0], None))

    def test_every_generated_straight_goes_up_by_position(self):
        rng = Random(20261214)
        seen = wild = low_ace = high_ace = two_wild = 0
        for _ in range(400):
            hand = rng.sample(DECK, 25) + rng.choice((["H2", "H2"], ["H2"], []))
            for move in straights(hand):
                response = move.response()
                spots = positions(response)
                self.assertIsNotNone(spots, response)
                self.assertEqual(spots[-1], move.main, response)
                seen += 1
                wild += "wildcard" in response
                two_wild += response["cards"].count("H2") == 2 and "wildcard" in response
                low_ace += spots[0] == 1
                high_ace += spots[-1] == 14
                self.assertIsNone(validate(hand, response, None))
        # The sample has to reach the cases the rule is about.
        self.assertGreater(seen, 2000)
        self.assertGreater(wild, 300)
        self.assertGreater(two_wild, 20)
        self.assertGreater(low_ace, 50)
        self.assertGreater(high_ace, 50)

    def test_ace_low_and_ace_high(self):
        low = [m.response()["cards"] for m in straights(["SA", "C2", "D3", "S4", "C5", "S9"]) if m.main == 5]
        high = [m.response()["cards"] for m in straights(["S10", "CJ", "DQ", "SK", "CA", "S3"]) if m.main == 14]
        self.assertEqual((low, high), ([["SA", "C2", "D3", "S4", "C5"]], [["S10", "CJ", "DQ", "SK", "CA"]]))

    def test_the_heart_two_as_itself_needs_no_declaration(self):
        plain = [m.response() for m in straights(["SA", "H2", "D3", "S4", "C5"]) if m.main == 5]
        self.assertIn({"action": "play", "cards": ["SA", "H2", "D3", "S4", "C5"]}, plain)

    def test_two_wild_cards_are_declared_in_the_order_they_appear(self):
        hand = ["S8", "S9", "S10", "H2", "H2", "C3"]
        top = [m.response() for m in straights(hand) if m.kind == "STRAIGHT_FLUSH" and m.main == 12]
        self.assertEqual(top, [{"action": "play", "cards": ["S8", "S9", "S10", "H2", "H2"],
                                "wildcard": {"H2": "SJ,SQ"}}])
        middle = [m.response() for m in straights(hand) if m.kind == "STRAIGHT_FLUSH" and m.main == 11]
        self.assertEqual(middle, [{"action": "play", "cards": ["H2", "S8", "S9", "S10", "H2"],
                                   "wildcard": {"H2": "S7,SJ"}}])

    def test_a_wrong_order_never_leaves_the_agent(self):
        hand = ["H4", "H5", "H6", "H7", "H8", "H2", "S9"]
        for cards, wild in [(["H5", "H4", "H6", "H7", "H8"], None),            # natural cards out of order
                            (["H8", "H7", "H6", "H5", "H4"], None),            # descending
                            (["H2", "H4", "H5", "H6", "H7"], {"H2": "H8"}),    # wild card not where its card belongs
                            (["H4", "H5", "H2", "H6", "H7"], {"H2": "H8"})]:
            response = {"action": "play", "cards": cards}
            if wild:
                response["wildcard"] = wild
            with self.subTest(cards=cards):
                self.assertIsNone(positions(response))
                self.assertEqual(validate(hand, response, None), "INVALID_COMBINATION")
                with self.assertRaises(ValueError):
                    classify(cards, wild)


if __name__ == "__main__":
    unittest.main()
