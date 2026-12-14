"""Public-history regressions for two-player finishes after two players go out."""
import unittest
from unittest.mock import patch

from danlm_history import Event
from endgame import proven_endgame_play
from rules import SEATS, beats, classify, generate, table_target


PASS = {"action": "pass"}

# Actual public plays through step 68 in DEBUG 3. The last four actors are
# S, E, N, E because W and then S went out. No opponent hand is supplied.
PUBLIC = """
H4,S4,C5,D5,C6,H6 - H6,S6,D7,H7,C8,H8 -
- - C2,C3,D4,H5,D6 S9,H10,CJ,H2,SK:CQ
- - D10,CJ,HQ,CK,SA -
- - D4,H4 DA,HA
- - - S3,D3,C3
CK,DK,SK - - C2,D2,D2
C7,C7,D7,S7 - - -
HA,S2,H3,S4,C5 S2,D3,C4,D5,C6 - -
- H3,S3 S5,S5 D6,S6
C9,H9 CQ,HQ - -
- H5 SJ HK
CA BJ - RJ
CQ,DQ,DQ,SQ - - DJ,HJ,HJ,SJ,H2:CJ
- - - C8,H8,S8
- - - C4
H10 - CA BJ
RJ C10,C10,S10,S10 - SA,DA
"""


def position(seq=69, changes=None, hand="HK C9 D9 H9 S9"):
    plays = PUBLIC.split()[:seq - 1]
    for step, play in (changes or {}).items():
        plays[step - 1] = play
    seats = SEATS * 16 + ("S", "E", "N", "E")
    events = []
    for step, (seat, play) in enumerate(zip(seats, plays), 1):
        response = PASS
        if play != "-":
            physical, _, wildcard = play.partition(":")
            response = {"action": "play", "cards": physical.split(",")}
            if wildcard:
                response["wildcard"] = {"H2": wildcard}
        events.append(Event(seat, response, step in (64, 65)))
    req = {"round": 0, "stage": "DEBUG", "game_no": 3, "level": "2", "seq": seq,
           "seat": "N", "hand": hand.split(),
           "finished": [{"seat": "W", "rank": 1}, {"seat": "S", "rank": 2}],
           "current_trick": [dict(PASS, seat="W"), dict(PASS, seat="S"),
                             dict(events[-1].response, seat="E")]}
    if seq == 67:
        req["current_trick"][0] = dict(events[63].response, seat="W")
        req["current_trick"][1] = dict(events[64].response, seat="S")
    target, _ = table_target(req["current_trick"])
    legal = [move for move in generate(req["hand"]) if beats(move, target)]
    return req, events, legal


class EndgameTests(unittest.TestCase):
    def test_real_bomb_then_king(self):
        req, events, legal = position()
        self.assertEqual(len(legal), 1)
        selected = proven_endgame_play(req, events, legal, PASS, float("inf"))
        self.assertEqual(selected, legal[0].response())
        self.assertIsNone(proven_endgame_play(req, events, legal, selected, float("inf")))
        req, events, legal = position(67)
        self.assertFalse(legal)
        self.assertIsNone(proven_endgame_play(req, events, legal, PASS, float("inf")))

    def test_only_verified_two_player_positions_with_budget(self):
        req, events, legal = position()
        for altered, history, deadline in [(req, events, 0),
                                          (req, events[1:], float("inf")),
                                          (dict(req, finished=[]), events, float("inf"))]:
            self.assertIsNone(proven_endgame_play(altered, history, legal, PASS, deadline))
        # E still has the wild card that W previously used as a Q. W played
        # a natural SQ instead, leaving the same visible straight at step 8.
        req, events, legal = position(changes={8: "S9,H10,CJ,SQ,SK"})
        self.assertIsNone(proven_endgame_play(req, events, legal, PASS, float("inf")))

    def test_reserve_finishes_over_every_reply_to_a_single(self):
        # E used all five tens and now leads a single 7. E can beat HK with
        # an ace, but cannot go out on a single or overtake the four nines.
        req, events, legal = position(changes={66: "C10,C10,D10,S10,S10", 68: "S7"})
        king = classify(["HK"])
        self.assertIn(king, legal)
        self.assertEqual(proven_endgame_play(req, events, [king], PASS, float("inf")),
                         king.response())

    def test_an_opponent_finishing_on_their_reply_stops_the_proof(self):
        req, events, _ = position(hand="S5 C9 D9 H9 S9")
        req["current_trick"] = [dict(PASS, seat=s) for s in ("W", "S", "E")]
        opening = classify(["S5"])
        # Our remaining bomb could beat SK, but E has already gone out by then.
        with patch("endgame.remaining_opponent_hand", return_value=["SK"]):
            self.assertIsNone(proven_endgame_play(req, events, [opening], PASS, float("inf")))
