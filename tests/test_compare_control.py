"""Outcome attribution is based on the actual trick, not the policy's intent."""
import unittest

from review.compare_control import Turn, outcomes, rates


class ControlMetricsTests(unittest.TestCase):
    def test_bomb_must_hold_and_relead(self):
        first = Turn("S", "W", 8, bomb=True)
        post = [Turn("E", "S", 12, played=False), Turn("N", "S", 4, played=False),
                Turn("W", "S", 4, played=False)]
        for tail, leads, two in [
            ([Turn("S", None, 8, out=True)], 1, 1),
            ([Turn("S", None, 8), *post, Turn("S", None, 8)], 1, 1),
            ([Turn("S", None, 8), Turn("E", "S", 4)], 1, 0),
            ([Turn("E", "S", 4, bomb=True), Turn("S", "E", 8, bomb=True, out=True)], 0, 0),
        ]:
            counts = outcomes([first, *([] if not leads else post), *tail])["S"]
            self.assertEqual((counts["bombs"], counts["bomb_lead"], counts["two_leads"]), (1, leads, two))

    def test_yield_requires_a_choice_and_a_live_partner(self):
        turns = [Turn("S", "N", 3, played=False, can_reply=True),
                 Turn("E", "N", 10, played=False), Turn("N", None, 9, out=True),
                 Turn("W", "N", 8, owner_out=True, played=False),
                 Turn("S", "N", 0, owner_out=True, played=False, can_reply=True),
                 Turn("E", "N", 8, owner_out=True, played=False), Turn("S", None, 0)]
        counts = outcomes(turns)
        self.assertEqual(counts["S"]["yield_chances"], 1)
        self.assertEqual(counts["S"]["short_yield_lead"], 1)
        self.assertEqual(counts["N"]["receive_wind"], 1)
        self.assertEqual(counts["E"]["yield_pass"], 0)
        self.assertEqual(rates(counts["S"])["yield_lead"]["rate"], 1.)
        self.assertIsNone(rates(counts["E"])["yield_lead"]["rate"])

    def test_counter_breaks_a_yield_or_handoff(self):
        counts = outcomes([Turn("S", "N", 1, played=False, can_reply=True),
                           Turn("E", "N", 10), Turn("N", "E", 9, out=True),
                           Turn("W", "N", 9, owner_out=True, can_reply=True),
                           Turn("S", "W", 0, out=True, over=True)])
        self.assertEqual(counts["S"]["short_yields"], 1)
        self.assertEqual(counts["S"]["short_yield_lead"], 0)
        self.assertEqual(counts["N"]["wind_chances"], 1)
        self.assertEqual(counts["N"]["receive_wind"], 0)
        self.assertEqual(counts["W"]["deny_wind"], 1)
        self.assertEqual(counts["S"]["wind_chances"], 0)

    def test_cover_counts_partner_finishing_first_on_next_action_only(self):
        reply = Turn("S", "W", 2, can_reply=True)
        for after, successful in [
            ([Turn("E", "S", 9, played=False), Turn("N", "S", 7, out=True)], 1),
            ([Turn("E", "S", 9, out=True), Turn("N", "E", 7, out=True, before_first=False)], 0),
            ([Turn("E", "S", 9, played=False), Turn("N", "S", 7, played=False),
              Turn("N", "W", 5, out=True)], 0),
        ]:
            c = outcomes([reply, *after])["S"]
            self.assertEqual((c["cover_chances"], c["cover"], c["cover_first"]), (1, 1, successful))
        self.assertEqual(outcomes([Turn("S", "W", 1, can_reply=True, out=True)])["S"]["cover"], 0)

    def test_partner_feed_needs_a_direct_following_turn(self):
        lead = Turn("S", None, 1, before_first=False)
        finish = Turn("N", "S", 7, out=True, before_first=False)
        self.assertEqual(outcomes([lead, finish])["S"]["feed_exit"], 1)
        intervening = Turn("E", "S", 0, played=False, before_first=False)
        self.assertEqual(outcomes([lead, intervening, finish])["S"]["feed_chances"], 0)
