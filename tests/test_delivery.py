"""Public inference, interception attribution and recovery safeguards."""
from collections import Counter
from math import inf
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from analyze_game import delivery_details
from counter_model import _COPIES, CounterChoices
from danlm_history import Event
from delivery import (BlockingOpponent, DeliveryBelief, DeliveryExchange, _evaluate, _judge,
                      candidates, failed_offer, last_card_weights, rank_mass, review_delivery)
from mc_rollout import _Menu
from mc_team import Plan
from reserve_model import ReserveModel
from rollout_opponent import RolloutOpponent
from rules import classify, generate, mask


def play(s):
    return classify(s.split())


def turn(seat,text=""):
    return Event(seat,play(text).response() if text else {"action":"pass"},False)


class LastCardTests(TestCase):
    def test_physical_copies_preserved_and_rare_card_prior_bounded(self):
        pool = Counter("H7 H7 D7 SJ BJ RJ C2".split())
        weights = last_card_weights({"seat":"S"},[],pool)
        self.assertGreater(weights["RJ"],weights["C2"])
        self.assertGreater(weights["C2"],weights["H7"])
        mass = rank_mass({c:n*weights[c] for c,n in pool.items()})
        self.assertAlmostEqual(sum(mass.values()),1.,places=5)
        self.assertAlmostEqual(mass["7"],3*mass["J"],places=5)

    def test_pass_after_reaching_one_and_direct_finish_evidence(self):
        pool = Counter("H7 D9 D10 BJ".split())
        events = [turn("N","D7 S7"),turn("W"),turn("S","H9"),turn("E"),turn("N")]
        weights = last_card_weights({"seat":"S"},events,pool)
        self.assertTrue(0 < weights["H7"] < weights["D9"])
        self.assertTrue(0 < weights["D10"] < weights["D9"])
        self.assertTrue(0 < weights["BJ"] < weights["D9"])
        # A third 7 cannot be added when following a pair.
        other = last_card_weights({"seat":"S"},[turn("E","S5 H5"),turn("N","D7 S7")],pool)
        self.assertEqual(other["H7"],other["D9"])
        with self.assertRaises(TimeoutError):
            last_card_weights({"seat":"S"},events,pool,0.)

    def test_posterior_changes_weights_only_and_handles_two_copies(self):
        lo,hi = _COPIES["H7"]
        joker = _COPIES["RJ"][0]
        model = SimpleNamespace(stock=[lo,hi,joker])
        belief = DeliveryBelief({"H7":1.,"RJ":3.})
        draws = [(lo,hi,1.),(joker,lo,1.),(joker,hi,1.)]
        rows = belief.condition(model,draws,inf)
        self.assertEqual([x[:2] for x in draws],[x[:2] for x in rows])
        self.assertEqual(belief.posterior,{"RJ":.6,"7":.4})
        self.assertEqual(draws[0][-1],1.)
        with self.assertRaises(TimeoutError):
            belief.condition(model,draws,0.)
        with self.assertRaises(ValueError):
            belief.condition(model,[(lo,0,1.)],inf)


class InterceptionTests(TestCase):
    def trace(self, hand="C9 D10 H4", partner=10):
        opening = play("S5")
        counts = dict(S=7,E=len(hand.split()),N=1,W=10)
        row = Counter()
        x = DeliveryExchange("S",row,counts,opening,partner)
        x.observe_menu(_Menu(hand.split(),inf))
        x.play("S",opening,None,None,False)
        return x,row

    def test_below_partner_is_not_an_interception(self):
        t,r = self.trace()
        t.play("E",play("C9"),"S",play("S5"),False)
        t.play("N",play("H10"),"E",play("C9"),True)
        self.assertEqual((r["reachable"],r["can_block"],r["answered"],r["blocked"],r["delivered"]),
                         (1,1,1,0,1))

    def test_equal_rank_blocks_and_a_later_retake_counts_once(self):
        t,r = self.trace()
        t.play("E",play("D10"),"S",play("S5"),False)
        t.play("S",play("HK"),"E",play("D10"),False)
        t.close("S")
        t.close("S")
        self.assertEqual((r["blocked"],r["reclaimed"],r["plain_reclaimed"],r["delivered"]),(1,1,1,0))

    def test_first_exit_or_bomb_can_stop_an_otherwise_high_card(self):
        for text,out in [("C6",True),("C4 C4 D4 H4",False)]:
            t,r = self.trace(text if out else text+" D3",17)
            t.play("E",play(text),"S",play("S5"),out)
            self.assertEqual((r["can_block"],r["blocked"]),(1,1))

    def test_middle_pass_followed_by_later_reply_is_not_initial_cut(self):
        t,r = self.trace(partner=4)
        t.play("W",play("C6"),"S",play("S5"),False)
        t.play("S",play("H7"),"W",play("C6"),False)
        t.play("E",play("D10"),"S",play("H7"),False)
        self.assertEqual((r["reachable"],r["answered"],r["blocked"]),(0,0,0))
        self.assertEqual(r["can_block"],0)

    def test_intervening_actor_only_needs_own_hand_and_public_counts(self):
        hand = "S5 HK D6".split()
        plan = Plan(mask(hand),generate(hand))
        policy = BlockingOpponent(RolloutOpponent(None),dict(stage="DEBUG"))
        counts = dict(S=4,E=3,N=1,W=9)
        self.assertEqual(plan.choose("E",play("C4"),"S",counts,policy,.99).main,13)
        self.assertIsNone(plan.choose("E",play("C4"),"S",counts,policy,.01))
        final = Plan(mask(["S5"]),[play("S5")])
        self.assertEqual(final.choose("E",play("C4"),"S",dict(counts,E=1),policy,0.),play("S5"))


class RecoveryTests(TestCase):
    def test_only_after_our_single_was_cut_and_partner_passed(self):
        events = [turn("S","C3"),turn("E","D7"),turn("N"),turn("W")]
        self.assertTrue(failed_offer(events,"S","E"))
        self.assertTrue(failed_offer([turn("S","C3"),turn("E"),turn("N"),turn("W","D7")],"S","W"))
        self.assertFalse(failed_offer([turn("S","C3"),turn("E"),turn("N"),turn("W")],"S","W"))
        self.assertFalse(failed_offer([turn("W","D3")]+events,"S","E"))
        self.assertFalse(failed_offer(events[:2]+[turn("N","DK"),turn("W")],"S","N"))
        self.assertFalse(failed_offer([turn("S","C3 D3")]+events[1:],"S","E"))

    def test_recovery_compares_reserve_and_two_singles_without_restoring_pass(self):
        hand = "C8 S9 HA D2 H5 H5 S5 D5".split()
        scores = [(None,1.),(play("C8"),.9),(play("HA"),.8),
                  (play("D2"),.7),(play("H5 H5 S5 D5"),.6)]
        opts = candidates(hand,scores,{"action":"pass"},"recover",[4,6],17)
        self.assertEqual([m.main if m else None for m,q in opts],[None,8,15,5])
        safe = candidates(hand,scores,play("C8").response(),"recover",[1,6],15)
        self.assertTrue(all(m for m,q in safe))
        self.assertFalse(any(m.kind=="SINGLE" and m.main<15 for m,q in safe[1:]))

    def test_keep_proven_tail_and_natural_pairs(self):
        hand = "D4 C4 S9".split()
        opts = [(play("D4 C4"),1.),(play("D4"),.8),(play("S9"),.7)]
        self.assertFalse(candidates(hand,opts,play("D4 C4").response(),"offer",[4,6],17))
        out = candidates(hand+["SA"],opts,play("S9").response(),"offer",[4,6],17)
        self.assertNotIn(play("D4"),[m for m,q in out])

    def test_do_not_spend_bomb_for_control_if_head_does_not_improve(self):
        a = Counter(head=12,control=2,points=15)
        b = Counter(head=12,control=14,points=16)
        self.assertEqual(_judge("recover",a,b,16,play("D5 S5 C5 H5"),0.),"reserve")
        self.assertEqual(_judge("recover",a,Counter(head=15,enemy_exit=1),16,play("DA"),0.),"exit_risk")

    def test_save_a_bomb_if_next_lead_and_score_are_preserved(self):
        a = Counter(head=20,control=22,continuation=18,points=38,against=4)
        b = Counter(head=20,control=22,continuation=18,points=42,against=4)
        self.assertIsNone(_judge("recover",a,b,24,play("DA"),.1,original=play("C5 S5 D5 H5")))
        b["continuation"] -= 2
        self.assertIsNotNone(_judge("recover",a,b,24,play("DA"),.1,original=play("C5 S5 D5 H5")))

    def test_potential_interception_and_chosen_interception_separate(self):
        result = dict(samples=20,outcomes=[Counter(reachable=10,can_block=8,blocked=6,
                                                  delivered=4,reclaimed=3,plain_reclaimed=1)])
        row, = _evaluate([(play("S3"),1.)],result,"offer",False)
        self.assertEqual(row["capacity_given_reach"],.8)
        self.assertEqual(row["block_given_capacity"],.75)
        self.assertEqual(row["block_given_reach"],.6)
        self.assertEqual(row["delivery_rate"],.2)
        self.assertEqual(row["regain_given_block"],.5)
        self.assertEqual(row["reachable"],row["delivered"]+row["blocked"])

    def test_undefined_conditional_rate_not_reported_as_zero(self):
        result = dict(samples=8,outcomes=[Counter()])
        rows = _evaluate([(play("S3"),.2)],result,"offer",False)
        self.assertIsNone(rows[0]["block_given_reach"])
        self.assertIsNone(rows[0]["regain_given_block"])
        log = delivery_details(dict(mode="offer",reason="no_candidate",posterior={"K":.9,"secret":.1},
                                    samples=8,candidates=rows))
        self.assertIn("无样本","".join(log))
        self.assertNotIn("secret","".join(log))

    def test_no_search_after_budget_or_with_incomplete_history(self):
        req = dict(stage="DEBUG",seq=5,hand=["C6","H7"],seat="S",finished=[],current_trick=[])
        with patch("delivery.public_remainder") as position:
            for events,limit in [([],inf),([turn(s) for s in "SENW"],0.)]:
                self.assertIsNone(review_delivery(req,events,[],{},inf,limit,CounterChoices(),
                                                  ReserveModel(),RolloutOpponent(None)))
            position.assert_not_called()
