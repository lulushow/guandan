"""Public-only last-card inference, interception and response accounting."""
from collections import Counter
import json
from math import inf
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from analyze_game import detail_text, handoff_details
from counter_model import _COPIES
from danlm_history import Event
from handoff import (COEFFICIENTS, CounterTrace, MiddleSeat, StratifiedBelief,
                     _face, _guard, _integrate, _routes, last_single, last_weights,
                     review_handoff)
from mc_rollout import _Menu
from mc_team import Plan
from rollout_opponent import RolloutOpponent
from rules import classify, generate, mask


def play(text):
    return classify(text.split())


def turn(seat,text=""):
    return Event(seat,play(text).response() if text else {"action":"pass"},False)


class LastCardModel(TestCase):
    def test_coefficients_match_offline_model(self):
        path = Path(__file__).resolve().parents[1]/"review/fit_handoff.json"
        self.assertEqual(tuple(json.loads(path.read_text(encoding="utf8"))["coefficients"]),COEFFICIENTS)

    def test_leading_and_following_are_distinct_and_do_not_depend_on_private_labels(self):
        pool = Counter(["H3","H7","D8","RJ"])
        lead = [turn("N","D4"),turn("W"),turn("S"),turn("E"),turn("N","S7")]
        follow = [turn("E","D6"),turn("N","S7")]
        self.assertEqual(last_single(lead,"N"),(7,True))
        self.assertEqual(last_single(follow,"N"),(7,False))
        self.assertEqual(last_single(lead+[turn("N","C3 C3")],"N"),(None,False))
        high = last_weights({"seat":"S"},lead,pool)
        low = last_weights({"seat":"S"},follow,pool)
        self.assertGreater(high["D8"]/high["H3"],low["D8"]/low["H3"])
        self.assertTrue(0 < high["H7"] < high["H3"])
        self.assertEqual(high,last_weights(dict(seat="S",hindsight_partner="H3"),lead,pool))
        with self.assertRaises(TimeoutError):
            last_weights(dict(seat="S"),lead,pool,0.)

    def test_missing_rank_restored_without_copying_cards(self):
        x,y = _COPIES["D3"]
        z = _COPIES["RJ"][0]
        def weight(seats):
            self.assertEqual(sum(seats.values()),x+y+z)
            self.assertEqual(seats["N"],z)
            return .5
        model = SimpleNamespace(stock=[x,y,z],enemies=("E","W"),mate="N",sizes=(1,1),
                                belief=SimpleNamespace(weight=weight))
        belief = StratifiedBelief({"D3":1.,"RJ":3.})
        rows = belief.condition(model,[(z,x,100.),(y,z,1.)],inf)
        self.assertEqual(belief.posterior,{"3":.4,"RJ":.6})
        self.assertAlmostEqual(sum(w for a,b,w in rows),5.)
        self.assertAlmostEqual(sum(w for a,b,w in rows if not (a|b)&z),3.)
        for a,b,w in rows:
            self.assertFalse(a&b)
            self.assertEqual((a.bit_count(),b.bit_count()),(1,1))
            self.assertIn(_face((x+y+z)^a^b),belief.weights)
        self.assertIs(belief.condition(model,[],inf),rows)
        with self.assertRaises(TimeoutError):
            StratifiedBelief(belief.weights).condition(model,[],0.)
        with self.assertRaises(ValueError):
            _face(x+y)

    def test_same_rank_suits_preserve_conditional_likelihood(self):
        a,b,c = (_COPIES[f][0] for f in ("D4","S4","HA"))
        model = SimpleNamespace(stock=[a,b,c])
        belief = StratifiedBelief({"D4":2.,"S4":1.,"HA":3.})
        joint = belief.condition(model,[(b,c,2.),(a,c,1.),(a,b,50.)],inf)
        self.assertEqual(belief.posterior,{"4":.5,"A":.5})
        weights = {a+b+c-x-y:w for x,y,w in joint}
        self.assertAlmostEqual(weights[a]/weights[b],4.)

    def test_enemy_evidence_is_shrunk_and_rare_ranks_survive(self):
        lo,hi = _COPIES["D3"]
        joker = _COPIES["RJ"][0]
        model = SimpleNamespace(stock=[lo,hi,joker])
        belief = StratifiedBelief({"D3":1.,"RJ":2.},base={"D3":1.,"RJ":1.})
        joint = belief.condition(model,[(joker,lo,8.),(joker,hi,1.),(lo,hi,1.)],inf)
        # Prior 1/2, original joint likelihood 1/10. Mix once at rank level.
        self.assertAlmostEqual(belief.posterior["RJ"],1.1/3,places=6)
        self.assertAlmostEqual(sum(w for a,b,w in joint if (a|b)&joker)/sum(w for a,b,w in joint),
                               1.-1.1/3)


class MiddleSeatTests(TestCase):
    def probabilities(self,hand,mate,lead="D5",index=0):
        # Exactly one joint deal. Hold out the label from the acting player.
        held = [_COPIES[c][0] for c in hand.split()]
        other = _COPIES["C3"][0]
        stock = held+[other,_COPIES[mate][1]]
        pair = (sum(held),other) if index==0 else (other,sum(held))
        risk = SimpleNamespace(first=index,allocations=[(*pair,1.)],stock=stock)
        belief = SimpleNamespace(condition=lambda model,draws,deadline: draws)
        return _integrate(risk,belief,[play(lead)],inf,False)[play(lead).main]

    def test_equal_blocks_but_a_lower_response_does_not(self):
        row = self.probabilities("S6 H7","D7",index=1)
        self.assertEqual(row["can_block"],1.)
        self.assertAlmostEqual(row["blocked"],.98*.91)
        self.assertAlmostEqual(row["delivered"]+row["blocked"],row["reachable"])
        lower = self.probabilities("S6 H7","D8")
        self.assertEqual(lower["blocked"],0.)
        self.assertAlmostEqual(lower["answered"],.98)
        self.assertEqual(lower["delivered"],1.)
        impossible = self.probabilities("S6 H7","D4")
        self.assertEqual(impossible["reachable"]+impossible["can_block"]+impossible["delivered"],0.)

    def test_middle_exit_and_bomb_only_cases(self):
        for hand in ("S6","H4 S4 D4 C4"):
            row = self.probabilities(hand,"RJ")
            self.assertEqual(row["blocked"],1.)
            self.assertEqual(row["delivered"],0.)
        self.assertAlmostEqual(self.probabilities("H4 S4 D4 C4 D3","RJ")["blocked"],.86)
        self.assertEqual(self.probabilities("D4 S4","H7")["answered"],0.)

    def test_blind_actor_matches_analytic_mixture_when_saving_a_joker(self):
        text = "H4 S4 D4 C4 S6 HK RJ"
        hand = text.split()
        plan = Plan(mask(hand),generate(hand))
        policy = MiddleSeat(RolloutOpponent(None),dict(stage="DEBUG"))
        def act(x):
            return plan.choose("E",play("D5"),"S",dict(S=4,E=len(hand),N=1,W=6),policy,x)
        self.assertEqual(act(.30).main,13)
        self.assertEqual(act(.98).main,17)
        replies = [act((i+.5)/1000) for i in range(1000)]
        for mate,power in [("SK",13),("SA",14),("BJ",16)]:
            row = self.probabilities(text,mate)
            observed = sum(1 for m in replies if m and (m.tier>1 or m.main>=power))/1000
            self.assertAlmostEqual(row["blocked"],observed,places=3)
            self.assertAlmostEqual(row["answered"],sum(m is not None for m in replies)/1000)


class CounterTests(TestCase):
    def test_recovery_is_not_counted_as_a_second_offer(self):
        totals = Counter()
        b = StratifiedBelief({},recover=True)
        trace = b.exchange("S",totals,dict(S=4,E=5,N=1,W=3),play("DK"),_Menu(["RJ"],inf))
        trace.play("S",play("DK"),"E",play("C9"),False)
        trace.close("S")
        self.assertEqual(totals["reachable"],0)
        self.assertEqual((totals["attempted_return"],totals["returned"],totals["ordinary_return"]),(1,1,1))

    def test_fourth_seat_and_repeated_counters_count_once(self):
        totals = Counter()
        trace = CounterTrace("S",totals,dict(S=7,E=3,N=1,W=6),play("S6"),5)
        trace.play("S",play("S6"),None,None,False)
        trace.play("W",play("S9"),"S",play("S6"),False)
        trace.play("S",play("HQ"),"W",play("S9"),False)
        trace.play("E",play("HK"),"S",play("HQ"),False)
        trace.play("S",play("H7 D7 S7 C7"),"E",play("HK"),False)
        trace.close("S")
        self.assertEqual((totals["blocked"],totals["reclaimed"]),(0,0))
        self.assertEqual((totals["attempted_return"],totals["returned"],totals["used_reserve"],
                          totals["ordinary_return"]),(1,1,1,0))

    def test_tail_is_a_legal_partition_and_is_not_a_promise_of_control(self):
        for cards,turns in [("C3 D3",1),("C3 D3 D6",2),("C3 D3 D6 D8",None)]:
            rows = _routes(cards.split()+["RJ"],[(play("RJ"),0.),(None,0.)],"recover",{"BJ":1},inf)
            self.assertEqual(rows[0]["tail_turns"],turns)
            self.assertTrue(rows[0]["ordinary_stop"])
            self.assertIsNone(rows[1]["tail_turns"])

    def test_conserve_bomb_if_tail_is_long_and_gain_is_marginal(self):
        a = Counter(head=12,control=5,points=19,continuation=4)
        b = Counter(head=13,control=18,points=21,continuation=7)
        bomb = play("C4 H4 S4 D4")
        self.assertEqual(_guard("recover",a,b,20,bomb,.05,None),"reserve")
        b["tail_turns"] = 2
        self.assertIsNone(_guard("recover",a,b,20,bomb,.05,None))
        b["enemy_exit"] = 1
        self.assertEqual(_guard("recover",a,b,20,bomb,.05,None,True),"exit_risk")

    def test_small_head_gain_does_not_justify_losing_a_protected_trick(self):
        a = Counter(head=35,control=39,points=94)
        b = Counter(head=36,control=30,points=96,forecast=dict(delivered=.7,blocked=.2))
        self.assertEqual(_guard("offer",a,b,40,play("D3"),.1,play("C8 D8")),"lost_control")

    def test_stress_rechecks_direction_after_strong_primary_evidence(self):
        a = Counter(head=10,control=1,points=25,against=10)
        b = Counter(head=11,control=14,points=24,against=8,continuation=4)
        bomb = play("S8 C8 D8 H8")
        self.assertIsNotNone(_guard("recover",a,b,16,bomb,.1,None))
        self.assertIsNone(_guard("recover",a,b,16,bomb,.1,None,True))
        b["against"] = 11
        self.assertEqual(_guard("recover",a,b,16,bomb,.1,None,True),"head_or_points")

    def test_safe_unmodified_choice_with_expired_budget_or_missing_prefix(self):
        req = dict(stage="DEBUG",seat="S",seq=5,hand=["C7","DJ"],current_trick=[])
        with patch("handoff.public_remainder") as state:
            for events,stop in [([],inf),([turn(s) for s in "SENW"],0.)]:
                self.assertIsNone(review_handoff(req,events,[],{},inf,stop,None,None,None))
            state.assert_not_called()

    def test_trace_probabilities_and_route_are_distinct(self):
        row = dict(action=play("S9").response(),attempted_return=3,returned=2,ordinary_return=1,
                   used_reserve=1,tail_turns=2)
        line = "".join(handoff_details(dict(row,forecast=dict(reachable=.6,answered=.8,can_block=.4,
                                                             blocked=.3,delivered=.3)),8))
        self.assertIn("75.0%",line)
        self.assertIn("反压 3/8",line)
        self.assertIn("余牌可分 2 手",line)
        info = dict(mode="recover",middle_played=False,cut_by="W",samples=8,candidates=[row])
        text = "".join(detail_text({},dict(handoff=info)))
        self.assertIn("中间家已过牌",text)
        self.assertNotIn("直接送达",text)
