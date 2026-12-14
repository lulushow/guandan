"""Protect the head race while improving repeat leads and one-card offers."""
from math import inf
from unittest import TestCase
from unittest.mock import patch

from analyze_game import continuation_details
from continuation import _guard, _last_pass, _options, review_lead
from danlm_history import Event
from rollout_opponent import RolloutOpponent
from rules import classify


def move(text):
    return classify(text.split())


def options(hand, plays, mode="feed", sizes=(6,8), ceiling=17):
    scored = [(move(s),1-i*.05) for i,s in enumerate(plays)]
    return [m.cards for m,_ in _options(hand.split(),scored,scored[0][0].response(),mode,sizes,ceiling)]


def row(**changes):
    baseline = dict(head=8, points=16, against=9, swept=1, control=9, continuation=5,
                    partner_control=0, partner_first=2, bomb_cut=0, enemy_exit=1, single_exit=0)
    return {**baseline,**changes}


class CandidateTests(TestCase):
    def test_low_pair_needs_disjoint_reentry(self):
        self.assertFalse(options("C3 H4 S4 H6 C7",["C3","H4 S4"],"retake"))
        self.assertIn(("H4","S4"),options("C3 H4 S4 HK SK C7",["C3","H4 S4","HK SK"],"retake"))

    def test_does_not_spend_a_bomb_as_pair_reentry(self):
        hand = "C3 H4 S4 HK SK DK CK C7"
        plays = ["C3","H4 S4","HK SK","HK SK DK CK"]
        self.assertFalse(options(hand,plays,"retake"))

    def test_debug9_three_with_pair_keeps_four_aces(self):
        hand = "C2 SA DA DA CA C6 H5 C5 C4 S3 S3 H3"
        plays = ["H3 S3","H3 S3 S3 C5 H5","SA DA DA H5 C5","SA DA DA CA"]
        self.assertEqual(len(options(hand,plays,"retake")),2)
        self.assertIn(tuple(plays[1].split()),options(hand,plays,"retake"))

    def test_protects_pair_triplet_and_straight(self):
        self.assertFalse(options("D4 C4 SJ H6 H6 D6 CA",["SJ","D4","H6"]))
        self.assertFalse(options("D4 C5 S6 H7 H8 C9 CJ",["D4 C5 S6 H7 H8","D4"]))
        self.assertFalse(options("C8 C8 H2 S9 D10",["C8 C8","H2"]))

    def test_preserves_two_turn_finish_and_bomb_lead(self):
        self.assertFalse(options("D4 C4 C6",["D4 C4","C6"]))
        self.assertFalse(options("D4 C4 C4 H4 D6 D7",["D4 C4 C4 H4","D6"]))

    def test_feed_stops_at_public_bound(self):
        plays = ["C7 S7","D4","H9"]
        self.assertFalse(options("C7 S7 D4 H9 CJ",plays,ceiling=4))
        self.assertIn(("D4",),options("C7 S7 D4 H9 CJ",plays,ceiling=5))

    def test_cap_only_uses_passes_since_last_play(self):
        passed = Event("N",{"action":"pass"},False)
        played = Event("N",move("S7 D7").response(),False)
        events = [Event("E",move("D4").response(),False),passed,played]
        self.assertEqual(_last_pass(events,"N"),17)
        events.extend([Event("E",move("C9").response(),False),passed])
        self.assertEqual(_last_pass(events,"N"),9)

    def test_never_switches_to_a_single_if_either_rival_has_one(self):
        for sizes in [(1,4),(8,1),(1,1)]:
            items = options("S9 D4 H5 D5 CK",["S9","D4","H5 D5"],sizes=sizes)
            self.assertEqual(items,[("S9",),("H5","D5")])
            self.assertFalse(options("S9 D4 H5 D5 CK",["S9","H5 D5"],sizes=sizes,ceiling=9))


class TrialTests(TestCase):
    def test_control_alone_never_compensates_for_lost_heads(self):
        self.assertEqual(_guard("retake",row(),row(control=16,head=7),16,.1),"head_or_points")
        self.assertEqual(_guard("retake",row(),row(control=16,enemy_exit=2),16,.1),"exit_risk")
        self.assertEqual(_guard("retake",row(),row(control=16,bomb_cut=2),16,.1),"bomb_risk")

    def test_credit_immediate_partner_exit_even_when_own_control_falls(self):
        self.assertIsNone(_guard("feed",row(),row(control=6,partner_control=6,partner_first=7,
                                                  head=11,points=19),16,.2))
        self.assertEqual(_guard("feed",row(),row(control=15,partner_first=3,head=12),16,.2),"weak_feed")

    def test_defensive_block_requires_both_fewer_immediate_exits_and_more_heads(self):
        a = row(single_exit=1)
        self.assertEqual(_guard("deny",a,row(),16,.1),"weak_block")
        self.assertEqual(_guard("deny",a,row(head=10,single_exit=1),16,.1),"weak_block")
        self.assertIsNone(_guard("deny",a,row(head=11),16,.1))

    def trial(self, effects, **kwargs):
        events = [Event("S",move("C8").response(),False)]
        events += [Event(s,{"action":"pass"},False) for s in "ENW"]
        req = dict(seat="S",stage="DEBUG",seq=5,hand="C7 D7 D4 D9 HJ".split(),
                   current_trick=[],finished=[])
        opts = [(move("C7 D7"),1.),(move("D4"),.95)]
        position = dict(S=5,E=7,N=1,W=6),{"D5":1,"CJ":1}
        trace = {}
        with patch("continuation.public_remainder",return_value=position), \
                patch("continuation.make_risk"),patch("continuation.simulate",side_effect=effects) as fn:
            response = review_lead(dict(req,**kwargs),events,opts,opts[0][0].response(),
                                   inf,inf,None,None,RolloutOpponent(None),trace)
        return response,trace.get("continuation"),fn

    def test_partial_batch_and_timeout_cannot_override(self):
        for effect in [dict(samples=1,outcomes=[]),TimeoutError()]:
            action,trace,_ = self.trial([effect])
            self.assertIsNone(action)
            self.assertFalse(trace["changed"])
            self.assertEqual(trace["reason"],"budget")

    def test_missing_history_check_and_finished_are_skipped(self):
        for changes in [dict(seq=6),dict(stage="CHECK"),dict(finished=[{"seat":"W"}])]:
            action,trace,fn = self.trial([],**changes)
            self.assertIsNone(action)
            self.assertIsNone(trace)
            fn.assert_not_called()

    def test_second_policy_has_veto_and_logs_only_aggregate_counts(self):
        b = row(head=11,points=21,partner_first=7,partner_control=6)
        proposal = dict(samples=24,outcomes=[row(),b])
        for second,accepted in [(row(),False),(b,True)]:
            action,trace,fn = self.trial([proposal,dict(samples=12,outcomes=[row(),second])])
            self.assertTrue(fn.call_args.kwargs["stress"])
            self.assertEqual(trace["changed"],accepted)
            self.assertEqual(action,move("D4").response() if accepted else None)
            text = " ".join(continuation_details(trace))
            self.assertIn("搭档剩一张",text)
            self.assertIn("复核",text)
            self.assertNotIn("CJ",text)
