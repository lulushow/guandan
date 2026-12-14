"""Post-first score regressions from paired games and the platform sample."""
from collections import Counter
import unittest
from unittest.mock import patch

from endgame import _winning_play, proven_endgame_play
from headrace import second_place_play
from rules import beats, classify, generate


class PlacementTests(unittest.TestCase):
    def test_secure_second_without_assigning_the_two_opponents_cards(self):
        # Deal 6313175. A triple lead may meet three sevens. No allocation
        # of the unseen cards can beat the small joker, so lead it first.
        hand = "BJ D5 C5 C5".split()
        req = {"hand": hand, "seat": "W", "finished": [{"rank": 1, "seat": "E"}],
               "current_trick": []}
        pool = Counter("S2 BJ HQ CQ S10 D10 S9 D9 C9 H7 D7 C7 H6 D6 C6".split())
        sizes = {"S": 1, "E": 0, "N": 14, "W": 4}
        legal = generate(hand)
        triple = classify(hand[1:]).response()
        joker = classify(["BJ"]).response()
        with patch("headrace.public_remainder", return_value=(sizes, pool)):
            self.assertEqual(second_place_play(req, [], legal, triple, float("inf")),
                             ("secure_second", joker))
            self.assertIsNone(second_place_play(req, [], legal, joker, float("inf")))
            self.assertIsNone(second_place_play(req, [], legal, triple, 0))
            for finished in ([], [{"rank": 1, "seat": "N"}]):
                self.assertIsNone(second_place_play(dict(req, finished=finished), [], legal,
                                                    triple, float("inf")))
            pool["RJ"] += 1
            pool["S2"] -= 1
            self.assertIsNone(second_place_play(req, [], legal, triple, float("inf")))

    def test_game_seven_keeps_the_winning_joker_lead(self):
        req = {"seat": "N", "finished": [{"rank": 1, "seat": "S"}],
               "current_trick": [], "hand": ["BJ", "DK"]}
        counts = {"S": 0, "E": 2, "N": 2, "W": 5}
        unseen = Counter("S8 H4 CQ HQ HQ S10 D10".split())
        legal = generate(req["hand"])
        with patch("headrace.public_remainder", return_value=(counts, unseen)):
            for lead in legal:
                self.assertIsNone(second_place_play(req, [], legal, lead.response(), float("inf")))
        req["seq"] = 73
        self.assertIsNone(second_place_play(req, [], legal, legal[0].response(), float("inf")))

    def test_two_players_keep_the_bomb_to_avoid_giving_up_a_single(self):
        # Deal 6313037. The opponent is out if we reply with Q to their 3.
        hand = "CQ S10 H10 D10 C10 S9 H9".split()
        req = {"hand": hand, "seat": "S", "finished": [{"seat": "N"}, {"seat": "E"}],
               "current_trick": [{"seat": "W", "action": "play", "cards": ["D3"]}]}
        legal = [m for m in generate(hand) if beats(m, classify(["D3"]))]
        queen = classify(["CQ"]).response()
        trace = {}
        with patch("endgame.remaining_opponent_hand", return_value=["RJ"]):
            self.assertIsNone(proven_endgame_play(req, [], legal, queen, float("inf")))
            result = proven_endgame_play(req, [], legal, queen, float("inf"), search=True, trace=trace)
            self.assertCountEqual(result["cards"], hand[1:5])
            self.assertEqual(trace["override"], {"reason": "secure_third", "model_response": queen})
            self.assertIsNone(proven_endgame_play(req, [], legal, result, float("inf"), search=True))
            self.assertIsNone(proven_endgame_play(req, [], legal, queen, 0, search=True))
        with patch("endgame.remaining_opponent_hand", return_value=["H2"]):
            self.assertIsNone(proven_endgame_play(req, [], legal, queen, float("inf"), search=True))

    def test_deeper_search_can_split_a_pair_and_abandons_partial_search(self):
        # Deal 6313106. Leading either pair lets the opponent finish with KK.
        hand = "BJ H7 C7 S3 D3".split()
        other = ["SK", "HK"]
        legal = generate(hand, variants=None)
        replies = generate(other, variants=None)
        best = classify(hand[1:3]).response()
        result = _winning_play(hand, other, legal, replies, legal, best, False, float("inf"))
        self.assertEqual(len(result["cards"]), 1)
        self.assertNotEqual(result["cards"], ["BJ"])
        self.assertIsNone(_winning_play(hand, other, legal, replies, legal, best, False, 0))


if __name__ == "__main__":
    unittest.main()
