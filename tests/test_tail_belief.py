"""Regression cases from the two-tree review, including the 128/32 alias."""
from collections import Counter
from math import inf
from random import Random
from unittest import TestCase
from unittest.mock import Mock, patch

from chain_risk import make_risk, response_risk
from counter_model import CounterChoices, _COPIES, _strongest, strength
from head_rollout import cards, _draws
from mc_rollout import _deals
from mc_team import Plan
from reserve_model import ReserveModel
from rules import classify, generate, mask
from tail_belief import FiveCardHands, applies, for_decision


POOL = "S10 H10 D10 C10 S10 C3 H4 D6 S8 CK DA"
TARGET = classify("S5 H5 D5 C5 S5".split())


def risk(pool=POOL, own=8, east=5, west=3, stage="R1", enabled=True, trace=None):
    req = for_decision(dict(stage=stage, game_no=1, seat="S"), enabled, trace)
    counts = dict(S=own, N=len(pool.split())-east-west, E=east, W=west)
    return make_risk(CounterChoices(), req, counts, Counter(pool.split()), [], ReserveModel(None))


def capable(a, b, target=TARGET):
    return max(_strongest(a), _strongest(b)) > strength(target)


class JointBeliefTests(TestCase):
    def test_only_baseline_stages_and_internal_configuration(self):
        for stage in ("DEBUG", "R1", "R1P1", "R1P2"):
            self.assertTrue(applies(stage))
        for stage in ("R16", "R2", "CHECK", None, "SF", "QF", "F"):
            self.assertFalse(applies(stage))
        original = dict(stage="R1", _belief={"enabled":True})
        self.assertIsNone(for_decision(original,False)["_belief"])
        self.assertEqual(original["_belief"], {"enabled":True})
        self.assertEqual(list(risk(stage="R2").scenarios()), list(risk(enabled=False).scenarios()))

    def test_off_preserves_original_random_stream_even_when_interleaved(self):
        trace = {}
        old = risk(enabled=False, trace=trace)
        new = risk()
        new.estimate(TARGET)
        stock = old.stock.copy()
        rng = Random(sum(stock) ^ (5 << 112) ^ (3 << 120))
        expected = []
        for _ in range(128):
            rng.shuffle(stock)
            expected.append((sum(stock[:5]),sum(stock[5:8]),1.))
        self.assertAlmostEqual(old.estimate(TARGET)["capacity"],1/462)
        self.assertEqual([h for _,h in old.scenarios()], expected)
        self.assertEqual(old.draws, new.uniform_draws)
        self.assertEqual(trace, {})

    def test_all_search_widths_use_the_same_counter_mass(self):
        for own in (8,9):
            trace = {}
            model = risk(own=own, trace=trace)
            result = model.estimate(TARGET)
            self.assertEqual(result["method"], "joint")
            self.assertAlmostEqual(result["uniform_capacity"],1/462)
            self.assertEqual(result["capacity"], .75)
            self.assertEqual(result["willingness"], 1.)  # five tens finish the hand
            self.assertEqual(result["counter_risk"],.75)
            self.assertEqual(sum(capable(a,b) for a,b in _draws(model)),15)
            seed = sum(model.stock) ^ (own<<112) ^ (5<<120) ^ (3<<128)
            for n in (8,12,16,24,32):
                for k in (0,1,seed):
                    deals = list(_deals(model,n,Random(k),inf))
                    self.assertEqual(sum(capable(*d) for d in deals),3*n//4)
            self.assertEqual(model.estimate(TARGET),result)
            self.assertEqual(trace["five_card_samples"],1)

    def test_seats_competing_for_the_only_full_house_are_balanced(self):
        model = risk("S3 H3 D3 S4 H4 H5 S7 D9 HJ DA RJ",west=5)
        complete = [0,0]
        for _,(a,b,_) in model.scenarios():
            self.assertFalse(a & b)
            self.assertFalse((a | b) & ~sum(model.stock))
            for seat,hand in enumerate((a,b)):
                self.assertEqual(hand.bit_count(),5)
                complete[seat] += any(m.n==5 for m in generate(cards(hand),variants=None))
        self.assertEqual(complete,[48,48])

    def test_legal_wildcard_bomb_joker_pair_and_double_wild_run(self):
        for text in ("D10 D10 H10 H2 S10", "S3 H3 D3 BJ BJ", "H2 H2 C6 D8 H10",
                     "SA H2 H3 D4 S5", "D10 H2 H2 BJ BJ", "SJ S10 SQ SK SA"):
            stock = [b for c,n in Counter(text.split()).items() for b in _COPIES[c][:n]]
            selected = FiveCardHands(stock).draw(Random(0))
            self.assertEqual(selected,sum(stock),text)
            self.assertTrue(any(m.n==5 for m in generate(cards(selected),variants=None)))
        dead = "S3 H5 D7 C9 SJ HK BJ RJ"
        self.assertEqual(list(risk(dead).scenarios()),list(risk(dead,enabled=False).scenarios()))

    def test_debug_retention_used_once_for_capacity_and_rollout(self):
        target = classify("C3 H3 S3 D3".split())
        model = risk("C9 H9 S9 D9 C4 S5 D6 C7 D8 H3 D10 CJ DQ SK HA C2 BJ RJ",
                     stage="DEBUG",west=6)
        pred = model.estimate(target)
        self.assertGreater(pred["samples"],128)
        total = sum(w for a,b,w in model.allocations)
        ref = sum(w for a,b,w in model.allocations if capable(a,b,target))/total
        self.assertAlmostEqual(pred["capacity"],ref)
        self.assertAlmostEqual(pred["willingness"],.5)
        self.assertAlmostEqual(pred["counter_risk"],ref*.5)
        for k in range(10):
            deals = list(_deals(model,32,Random(k),inf,calibrated=True))
            self.assertLess(abs(sum(capable(a,b,target) for a,b in deals) - 32*ref),1)
        self.assertEqual(len(model.unretained),128)
        self.assertEqual(len(model.draws),len(model.allocations))
        self.assertEqual(model.estimate(target),pred)

    def test_joint_event_and_opportunity_to_decline(self):
        # Both opponents hold higher bombs in the same physical deal.
        target = classify("S3 C3 D3 H3".split())
        model = risk("C8 S8 H8 D8 SJ H9 S9 D9 C9 DA", east=5,west=5)
        stock = {c: _COPIES[c][0] for c in "C8 S8 H8 D8 SJ H9 S9 D9 C9 DA".split()}
        a = sum(stock[c] for c in "C8 S8 H8 D8 SJ".split())
        b = sum(stock.values()) ^ a
        model.allocations = [(a,b,1.)]
        model.draws = [(_strongest(a),_strongest(b))]
        p = model.estimate(target)
        self.assertEqual((p["capacity"],p["willingness"],p["counter_risk"]),(1.,.75,.75))

    def test_impossible_followup_and_unbeatable_target(self):
        model = risk("S10 H10 D10 C10 S10",west=0)
        self.assertEqual(model.estimate(TARGET)["counter_risk"],1.)
        self.assertEqual(response_risk(model,classify(["S3"]),TARGET)["through"],0.)
        self.assertEqual(model.estimate(classify(["BJ","BJ","RJ","RJ"]))["capacity"],0.)

    def test_mc_uses_the_same_conditional_choice_for_nonfinishing_counters(self):
        hand = "S9 H9 C9 D9 D7".split()
        plan = Plan(mask(hand),generate(hand))
        sizes = dict(S=3,E=5,N=4,W=7)
        target = classify("C3 D3 H3 S3".split())
        choice = Mock()
        choice.willingness.return_value = (.23,19)
        self.assertIsNone(plan.choose("E",target,"S",sizes,object(),.25,counter_choices=choice))
        self.assertEqual(plan.choose("E",target,"S",sizes,object(),.20,counter_choices=choice).kind, "BOMB")
        choice.willingness.assert_called_with(3)

    def test_timeout_during_calibration_does_not_publish_partial_arrays(self):
        model = risk(stage="DEBUG")
        with patch("chain_risk.retained_allocations",side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                model.estimate(TARGET)
        self.assertIsNone(model.draws)
        self.assertIsNone(model.allocations)
        self.assertIsNone(model.unretained)
        self.assertEqual(model.estimate(TARGET)["capacity"],.75)
