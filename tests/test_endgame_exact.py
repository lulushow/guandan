"""Two-seat proof checks, using public actions and our cards only at the root."""
from collections import Counter
from functools import lru_cache
from time import perf_counter
import unittest
from unittest.mock import patch

from danlm_history import Event
from endgame import _all_moves, _exact_play, proven_endgame_play, remaining_opponent_hand
from rules import beats, classify, generate, table_target, validate

PASS = {"action": "pass"}

# DEBUG 17, South's observed public prefix. North goes out on 55, East on 81.
PUBLIC = """
S:D7,H8,C9,D10,HJ E:- N:- W:H9,H10,DJ,CQ,DK
S:- E:- N:- W:H7
S:HQ E:SA N:BJ W:-
S:- E:RJ N:- W:-
S:- E:S3 N:D9 W:-
S:- E:CK N:SA W:-
S:- E:BJ N:RJ W:-
S:- E:- N:D5,S5,C6,D6,S7,S7 W:-
S:- E:- N:CJ,CJ,HJ,C4,H4 W:-
S:- E:- N:S10,S10 W:DJ,SJ
S:D2,S2 E:- N:- W:-
S:H6,S6,S6,D5,S5 E:S9,D9,H9,C10,C10 N:CK,DK,HK,CA,DA W:-
S:- E:- N:S2 W:-
S:- E:- N:DQ,DQ,HQ,SQ W:-
S:- E:- S:C9,D10,SJ,SQ,SK E:D8,D8,S8,H8
W:- S:- E:C2,D2 W:-
S:- E:C7,C7,H7,D6,H6 W:- S:-
E:S4 W:H10 S:- E:HK
W:C2 S:- E:- W:C5,C6,D7,C8,S9
S:- E:- W:CQ S:-
E:C5,H5,H5,H2:C5 W:-
"""


def position():
    events = []
    for seq, token in enumerate(PUBLIC.split(), 1):
        seat, cards, *wild = token.split(":")
        action = PASS if cards == "-" else dict(action="play", cards=cards.split(","))
        if wild:
            action["wildcard"] = {"H2": wild[0]}
        events.append(Event(seat, action, seq in (55, 81)))
    req = dict(seq=83, seat="S", hand="HA DA D4 C4 S3 H3 H3 D3 C3".split(),
               finished=[dict(rank=1, seat="N"), dict(rank=2, seat="E")],
               current_trick=[dict(events[-2].response, seat="E"), dict(PASS, seat="N"),
                              dict(PASS, seat="W")])
    return req, events


def decide(req, history, best, *, enhanced=True, deadline=float("inf"), trace=None):
    target, _ = table_target(req["current_trick"])
    legal = [m for m in generate(req["hand"]) if beats(m, target)]
    return proven_endgame_play(req, history, legal, best, deadline,
                               search=True, trace=trace, enhanced=enhanced)


def remove(hand, cards):
    return tuple((Counter(hand) - Counter(cards)).elements())


class ExactEndgameTests(unittest.TestCase):
    def test_finished_bomb_crosses_to_west_only_after_south_passes(self):
        req, history = position()
        bomb = classify(req["hand"][-5:]).response()
        self.assertIsNone(decide(req, history, bomb, enhanced=False))
        trace = {}
        self.assertEqual(decide(req, history, bomb, trace=trace), PASS)
        self.assertEqual(trace["override"]["reason"], "secure_third")
        self.assertEqual(set(trace["endgame"]), {"status", "nodes", "ms"})
        self.assertIsNone(decide(req, history, PASS))

    def test_followup_preserves_third_against_every_west_lead(self):
        # Independent oracle retains every physical suit and does no move compression.
        @lru_cache(None)
        def options(hand):
            return [(m, remove(hand, m.cards)) for m in
                    sorted(generate(hand, variants=None), key=lambda m: -m.n)]

        @lru_cache(None)
        def win(own, other, target):
            for m, left in options(own):
                if beats(m, target) and (not left or not win(other, left, m)):
                    return True
            return target is not None and not win(other, own, None)

        req, history = position()
        south = tuple(req["hand"])
        west = tuple(remaining_opponent_hand(req, history, "W"))
        self.assertEqual(len(west), 11)
        self.assertEqual(len(options(west)), 70)
        try:
            for lead, rest in options(west):
                action = lead.response()
                events = history + [Event("S", PASS, False), Event("W", action, False)]
                q = dict(req, seq=85, current_trick=[dict(PASS, seat="E"), dict(PASS, seat="N"),
                                                    dict(action, seat="W")])
                trace = {}
                selected = decide(q, events, PASS, trace=trace) or PASS
                self.assertIn(trace["endgame"]["status"], ("override", "unchanged"))
                self.assertIsNone(validate(south, selected, lead))
                cards = selected.get("cards", [])
                target = classify(cards, selected.get("wildcard")) if cards else None
                self.assertFalse(win(rest, remove(south, cards), target), (action, selected))
        finally:
            win.cache_clear()
            options.cache_clear()

    def test_partner_wind_is_not_an_immediate_lead_if_opponent_can_still_play(self):
        args = (["SA", "H5"], ["HK"], classify(["S3"]))
        # With a prior pass, our partner's outstanding single gives us a free
        # lead. Without it, West can go out on K, so we must beat the 3 now.
        self.assertIsNone(_exact_play(*args, 0, False, PASS, float("inf"), {}))
        for recipient, first in [(0, True), (1, False)]:
            self.assertEqual(_exact_play(*args, recipient, first, PASS, float("inf"), {}),
                             classify(["SA"]).response())

    def test_full_wild_flush_generation_can_preserve_a_natural_suit_card(self):
        for n in (1, 2):
            hand = "S3 S4 S5 S6 S7".split() + ["H2"] * n
            moves = _all_moves(hand, float("inf"))
            flushes = {m.bits for m in moves if m.kind == "STRAIGHT_FLUSH" and m.main == 7}
            self.assertEqual(len(flushes), 6 if n == 1 else 16)
            self.assertTrue(all(validate(hand, m.response(), None) is None for m in moves))

    def test_missing_events_conflicting_trick_and_exhausted_budget_keep_model_action(self):
        req, history = position()
        bomb = classify(req["hand"][-5:]).response()
        self.assertIsNone(decide(req, history[1:], bomb))
        self.assertIsNone(decide(req, history[:-1] + [Event("S", PASS, False)], bomb))
        self.assertIsNone(decide(dict(req, current_trick=[]), history, bomb))
        self.assertIsNone(decide(req, history, bomb, deadline=0))
        with patch("endgame._EXACT_NODES", 1):
            trace = {}
            self.assertIsNone(decide(req, history, bomb, trace=trace))
            self.assertEqual(trace["endgame"]["status"], "timeout")
            self.assertNotIn("override", trace)
        # Simulate a partial reply generator that hit its time limit.
        clock = [perf_counter()]
        def truncated(hand, deadline, variants):
            self.assertIsNone(variants)
            if len(hand) == 11:
                clock[0] += .2
                return []
            return generate(hand, deadline, variants=variants)
        with patch("endgame.generate", side_effect=truncated), \
                patch("endgame.perf_counter", side_effect=lambda: clock[0]):
            trace = {}
            self.assertIsNone(decide(req, history, bomb, trace=trace))
            self.assertEqual(trace["endgame"]["status"], "timeout")
            self.assertNotIn("override", trace)


if __name__ == "__main__":
    unittest.main()
