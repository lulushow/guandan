"""Ordinary play must not needlessly destroy the last strong counter."""
from collections import Counter
from math import comb
import unittest
from unittest.mock import patch

from danlm_history import Event
from danlm_policy import must_block_last_card
from reserve_guard import _exit_risk, _reserve, cover_last_bomb, protect_reserve
from rules import classify, validate


def decide(hand, original, alternative, *, gap=.02, enemy=12, mate=8, owner=None,
           deadline=float("inf"), extra=(), plan=True, committed=False):
    first = classify(original.split())
    other = classify(alternative.split())
    trick = [] if not owner else [dict(classify(["D3"]).response(), seat=owner)]
    req = dict(seq=1, seat="S", hand=hand.split(), current_trick=trick, finished=[])
    scored = [(first, 1.), (other, 1.-gap), *extra]
    trace = {}
    sizes = dict(S=len(req["hand"]), E=enemy, W=10, N=mate)
    with patch("reserve_guard.public_remainder", return_value=(sizes, Counter())):
        result = protect_reserve(req, [], scored, first.response(), deadline, trace,
                                 plan=plan, committed=committed)
    return result, trace.get("reserve_guard", {})


def position38():
    # Only East's current cards and public plays, no opponent deal or later plays.
    public = {1:"D7 H8 C9 D10 HJ", 4:"C8 S9 H10 DJ CQ", 5:"C9 D10 SJ HQ SK",
              6:"D8 D8 H8 S8", 10:"SA D2 S3 S4 H5", 12:"D4 C5 C6 H7 S8",
              16:"D7 C8 H9 H10 DJ", 20:"C3 D3", 21:"C4 D4", 22:"C10 C10",
              25:"HA DA", 28:"C2 H2", 32:"H4 S4", 33:"D2 S2",
              37:"H6 S6 S6 D5 S5"}
    events = []
    for i in range(1, 38):
        action = classify(public[i].split()).response() if i in public else {"action":"pass"}
        events.append(Event("SENW"[(i-1) % 4], action, False))
    req = dict(seq=38, seat="E", finished=[], current_trick=[dict(events[-1].response, seat="S")],
               hand="RJ BJ H2 C2 HK CK S9 H9 D9 H7 C7 C7 H6 D6 H5 C5".split())
    first = classify("C7 C7 H7 D6 H6".split())
    alternate = classify("D9 H9 S9 C5 H5".split())
    flush = classify("H5 H6 H7 H2 H9".split(), {"H2":"H8"})
    scored = [(None, .14489), (first, .46896), (alternate, .46646), (flush, -.70761)]
    return req, events, scored, first.response()


class ReserveGuardTests(unittest.TestCase):
    def test_lower_lead_keeps_high_pairs_and_the_same_three_play_route(self):
        hand = "SA SA HA HA S5 S5 S4 S4 S2 H2 C2 DA SQ SJ DJ S10 H10 D6 C6 D3 C3".split()
        high = classify("H10 S10 DJ SJ SQ H2".split(), {"H2": "CQ"})
        low = classify("S4 S4 S5 S5 C6 D6".split())
        req = dict(seq=1, hand=hand, seat="S", current_trick=[], finished=[])
        trace = {}
        with patch("reserve_guard.public_remainder", return_value=(dict(S=21,E=20,N=22,W=19), Counter())):
            action = protect_reserve(req, [], [(high, 1.), (low, .98)], high.response(), float("inf"), trace)
        self.assertEqual(action, low.response())
        plan = trace["reserve_guard"]["plan"]
        self.assertTrue(plan["saves_control"])
        self.assertEqual(plan["base"], plan["flexible"])
        self.assertEqual(plan["base"]["turns"], 3)
        self.assertEqual(plan["base"]["singles"], 0)
        self.assertEqual(plan["selected"]["turns"], 6)

    def test_equivalent_reply_keeps_the_option_to_use_two_straights(self):
        case = ("S5 S6 S7 S8 S9 C7 H3 D4 H6 C7 C10 DK DA", "S7", "C7")
        # Keeping the flush intact forever strands four cards, so do not
        # change an opening. Following a single may keep both choices open.
        self.assertEqual(decide(*case)[1]["reason"], "slow_exit")
        move, info = decide(*case, owner="W")
        self.assertEqual(move, classify(["C7"]).response())
        plan = info["plan"]
        self.assertEqual(plan["kind"], "suit")
        self.assertEqual(plan["base"], plan["flexible"])
        self.assertEqual(plan["flexible"]["run_cards"], 10)
        self.assertEqual((plan["selected"]["turns"], plan["flexible"]["turns"]), (8, 4))

    def test_same_rank_reply_cannot_override_a_short_route(self):
        case = ("S5 S6 S7 S8 S9 C7 H3 D4 H6 C7 C10", "S7", "C7")
        move, info = decide(*case, owner="W")
        self.assertIsNone(move)
        self.assertEqual(info["plan"]["base"]["turns"], 2)
        self.assertEqual(info["reason"], "slow_exit")

    def test_dont_spend_high_cards_to_protect_flush(self):
        case = ("BJ H2 SA HA DA CA HJ HJ CJ C10 D9 C9 C9 H8 D8 S7 S6 C6 H5 D5 S4 D4 S3",
                "S3", "C10")
        self.assertEqual(decide(*case, plan=False)[0], classify(["C10"]).response())
        action, info = decide(*case)
        self.assertIsNone(action)
        self.assertEqual(info["reason"], "high_cost")
        self.assertEqual(info["plan"]["rejected"], {"high_cost": 1})

    def test_suit_change_can_cost_two_turns(self):
        case = ("H2 SA CA S10 D10 D9 C9 S7 S7 H7 C7 S6 S5 H5 C5 S4 H3", "H5 S5", "C5 H5")
        self.assertIsNotNone(decide(*case, plan=False)[0])
        action, info = decide(*case)
        self.assertIsNone(action)
        self.assertEqual(info["reason"], "slow_exit")
        self.assertEqual(info["plan"]["base"]["turns"], 3)
        self.assertEqual(info["plan"]["veto"]["route"]["turns"], 5)

    def test_keep_disjoint_runs_and_counter_even_when_turns_are_equal(self):
        cases = [("HK CK CK DQ CQ SJ SJ HJ S10 H10 C10 S9 D9 C9 S8 S7 D7 S6 D6 D5 C5 S4 H4 S3 H3 H3 C3",
                  "C9 S9 C10 H10 HJ SJ", "C9 D9 C10 H10 HJ SJ", "break_chain"),
                 ("S5 S6 S7 S8 S9 C7 D4 H4 C3", "S7", "C7", "lost_cover")]
        for hand, old, new, reason in cases:
            action, info = decide(hand, old, new)
            self.assertIsNone(action)
            self.assertEqual(info["reason"], reason)
            self.assertEqual(info["plan"]["base"]["turns"], info["plan"]["veto"]["route"]["turns"])

    def test_protected_choice_is_not_turned_into_pass_or_overridden_after_timeout(self):
        case = ("S5 S6 S7 S8 S9 C7 DQ HJ", "S7", "C7")
        self.assertEqual(decide(*case, committed=True)[1]["reason"], "prior_choice")
        with patch("reserve_guard.Routes", side_effect=TimeoutError):
            move, info = decide(*case, owner="W", extra=[(None, .95)])
        self.assertIsNone(move)
        self.assertFalse(info["changed"])
        self.assertEqual(info["reason"], "budget")

    def test_yield_requires_partner_to_be_at_least_as_close_as_the_owner(self):
        req, events, scored, best = position38()
        from endgame import public_remainder
        counts, pool = public_remainder(req, events)
        counts["W"] += 1
        counts["N"] -= 1
        trace = {}
        with patch("reserve_guard.public_remainder", return_value=(counts, pool)):
            self.assertIsNone(protect_reserve(req, events, scored, best, float("inf"), trace))
        self.assertEqual(trace["reserve_guard"]["reason"], "yield_lead")

    def test_use_saved_flush_when_leader_bombs_down_to_one(self):
        req, events, scored, _ = position38()
        events.extend(Event(seat, {"action": "pass"}, False) for seat in "ENW")
        bomb = classify("C3 D3 H3 H3 S3".split())
        events.append(Event("S", bomb.response(), False))
        req.update(seq=42, current_trick=[dict(bomb.response(), seat="S")])
        trace = {}
        self.assertFalse(must_block_last_card(req, events))
        self.assertTrue(must_block_last_card(req, events, protect_bomb=True, trace=trace))
        self.assertLess(trace["last_bomb"]["partner_counter_upper_uniform"], .001)
        self.assertIsNone(validate(req["hand"], scored[-1][0].response(), bomb))
        self.assertFalse(must_block_last_card(req, events, protect_bomb=True, deadline=0))
        self.assertFalse(must_block_last_card(req, events[1:], protect_bomb=True))
        self.assertFalse(cover_last_bomb(req, events, classify(["S3"]), float("inf")))
        self.assertFalse(cover_last_bomb(req, events, scored[-1][0], float("inf")))
        # If partner could very plausibly cover, retain the normal search.
        counts = dict(S=1, E=16, N=1, W=6)
        pool = Counter("CK DK HK SK CK DA CJ C5".split())
        with patch("reserve_guard.public_remainder", return_value=(counts, pool)):
            self.assertFalse(cover_last_bomb(req, events, bomb, float("inf")))

    def test_duplicate_and_wildcard_flushes(self):
        for hand in ("S5 S6 S7 S8 S9 C7 DQ HJ", "S5 S6 S7 H2 S9 C7 DQ HJ",
                     "S5 H2 S7 H2 S9 C7 DQ HJ", "SA S2 S3 S4 S5 C5 DQ HJ"):
            old, new = ("S7", "C7") if "S7" in hand else ("S5", "C5")
            chosen, info = decide(hand, old, new, owner="W")
            self.assertEqual(chosen, classify([new]).response())
            self.assertEqual(info["reason"], "keep_shape")
            self.assertEqual(info["before"][0], 4)
        # Spending an extra physical copy need not destroy a flush.
        chosen, info = decide("S5 S6 S7 S7 S8 S9 C7 DQ", "S7", "C7")
        self.assertIsNone(chosen)
        self.assertFalse(info)

    def test_strong_bomb_and_control_cost(self):
        for hand in ("C5 D5 H5 S5 S5 C6 DJ HQ H9", "C5 D5 H5 S5 H2 C6 DJ HQ H9",
                     "C5 D5 H5 S5 S5 C5 C6 DJ HQ H9"):
            self.assertEqual(decide(hand, "C5", "C6")[0], classify(["C6"]).response())
        self.assertIsNone(decide("C5 D5 H5 S5 C6 DJ HQ H9", "C5", "C6")[0])
        self.assertIsNone(decide("C5 D5 H5 S5 S5 SA DJ HQ H9", "C5", "SA")[0])
        self.assertIsNone(decide("S5 S6 S7 S8 S9 C4 D4 HJ", "S7", "C4")[0])

    def test_direct_finish_and_short_seats_have_priority(self):
        hand = "C5 D5 H5 S5 S5 C5"
        self.assertIsNone(decide(hand, "C5", "C6", extra=[(classify(hand.split()), .1)])[0])
        case = ("S5 S6 S7 S8 S9 C7 DQ HJ", "S7", "C7")
        for kwargs in (dict(owner="N"), dict(enemy=5), dict(mate=2), dict(gap=.12), dict(deadline=0)):
            self.assertIsNone(decide(*case, **kwargs)[0])
        self.assertIsNone(decide(case[0], "S7", "H7")[0])  # absent card
        self.assertIsNone(decide(case[0]+" C6", "S7", "C6", owner="W")[0])  # weakens reply
        self.assertIsNone(decide("S5 S6 S7 S8 S9 C7 DQ HJ", "S7", "C7", gap=.5,
                                 extra=[(None, .99)])[0])  # never lead with pass

    def test_public_prefix_38(self):
        req, events, scored, best = position38()
        trace = {}
        got = protect_reserve(req, events, scored, best, float("inf"), trace)
        self.assertEqual(got, {"action":"pass"})
        self.assertIsNone(validate(req["hand"], got, classify(events[-1].response["cards"])))
        info = trace["reserve_guard"]
        self.assertEqual(info["reason"], "keep_counter")
        self.assertEqual(info["before"], (4, 5, 9, 3))
        self.assertLess(info["after"][0], 3)
        self.assertAlmostEqual(info["owner_exit_uniform"], 2883 / comb(39, 6))
        self.assertAlmostEqual(info["q_gap"], .32407)
        self.assertEqual(info["direct"]["action"], scored[-1][0].response())
        self.assertAlmostEqual(info["direct"]["q_gap"], 1.17657)
        self.assertFalse(info["direct"]["short_tail"])
        self.assertEqual(protect_reserve(req, events, scored, best, float("inf")), got)

    def test_no_forced_pass_or_bomb_override(self):
        req, events, scored, best = position38()
        for opts in (scored[1:], [(None, .0)]+scored[1:]):
            self.assertIsNone(protect_reserve(req, events, opts, best, float("inf")))
        for choice in ({"action":"pass"}, scored[-1][0].response()):
            self.assertIsNone(protect_reserve(req, events, scored, choice, float("inf")))
        self.assertIsNone(protect_reserve(req, events[:-1], scored, best, float("inf")))
        with patch("reserve_guard._exit_risk", return_value=.12):
            self.assertIsNone(protect_reserve(req, events, scored, best, float("inf")))
        with patch("reserve_guard.perf_counter", side_effect=[0., .02]):
            self.assertIsNone(protect_reserve(req, events, scored, best, float("inf")))

    def test_full_six_card_danger_including_sequences(self):
        for hand in ("S3 H3 D3 C4 H4 D4", "S3 H3 S4 H4 S5 H5", "S5 H5 C5 D5 S5 D5",
                     "SA HA S2 D2 D3 C3", "SQ HQ CK DK CA DA"):
            self.assertEqual(_exit_risk(Counter(hand.split()), 6), 1.)
        self.assertIsNone(_exit_risk(Counter("S3 H3 S4 H4 D5 H2".split()), 6))
        self.assertEqual(_reserve("S7 S8 S9 S10 SJ".split()), (4, 5, 11, 4))


if __name__ == "__main__":
    unittest.main()
