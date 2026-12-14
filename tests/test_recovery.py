"""Paired first-place reasoning, with no access to any other seat's request."""
from collections import Counter
from itertools import combinations
from math import inf
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from analyze_game import delivery_details
from counter_model import _COPIES
from handoff import StratifiedBelief
from head_rollout import cards
from mc_rollout import simulate
from recovery import (compare_returns, condition_exit, finish_population, guard_pass, judge,
                      plan_leads, with_pass)
from rollout_opponent import RolloutOpponent
from rules import classify, generate, mask, validate


def play(text):
    return classify(text.split())


def physical(text):
    return [bit for c,n in Counter(text.split()).items() for bit in _COPIES[c][:n]]


class ExitEvidenceTests(TestCase):
    def test_distinct_physical_subsets_include_wilds_and_joker_pairs(self):
        stock = physical("H2 H2 D3 D3 S4 C5 C6 D7 BJ BJ")
        for n in (2,3,5):
            _,groups = finish_population(stock,n)
            expected = sum(any(m.n==n for m in generate(cards(sum(held)),variants=None))
                           for held in combinations(stock,n))
            self.assertEqual(sum(groups.values()),expected)

    def test_structurally_impossible_exit_stays_zero(self):
        risk = SimpleNamespace(stock=physical("S5 H6 D7 DJ DK RJ"),enemies=("E","W"),sizes=(3,2))
        info = {}
        condition_exit(risk,None,play("BJ"),"E",info)
        self.assertEqual(info["owner_exit"]["estimate"],0.)
        for low in (play("C9"),play("H6 S6 C6 D6")):
            tr = {}
            condition_exit(risk,None,low,"E",tr)
            self.assertEqual(tr,{})

    def test_missing_finishing_deals_are_legal_and_not_counted_twice(self):
        stock = physical("S4 D5 C6 S7 H8 HQ SK SA")
        risk = SimpleNamespace(stock=stock,enemies=("E","W"),sizes=(2,5),mate="N",cutoff=inf,
                               belief=SimpleNamespace(weight=lambda hands:1.))
        belief = StratifiedBelief({c:1. for c in cards(sum(stock))},recover=True)
        belief.joint = [(sum(stock[:2]),sum(stock[2:7]),2.)]
        info = {}
        condition_exit(risk,belief,play("BJ"),"W",info)
        mass = 0.
        for a,b,w in belief.joint:
            last = sum(stock)^a^b
            self.assertFalse(a&b)
            self.assertEqual((a.bit_count(),b.bit_count(),last.bit_count()),(2,5,1))
            if any(m.n==5 for m in generate(cards(b),variants=None)):
                mass += w
        self.assertGreater(mass,0.)
        self.assertAlmostEqual(sum(p for a,b,p in belief.joint),2.)
        self.assertAlmostEqual(mass/2,info["owner_exit"]["after"],places=6)
        self.assertAlmostEqual(sum(belief.posterior.values()),1.,places=5)
        risk.cutoff = 0.
        belief.joint = belief.joint[:1]
        with self.assertRaises(TimeoutError):
            condition_exit(risk,belief,play("BJ"),"W",{})

    def test_prefer_a_harder_to_beat_two_play_order(self):
        hand = "CQ DQ HQ SQ SQ C9 D9 S9 D5 H5 CJ CJ".split()
        bomb = play("CQ DQ HQ SQ SQ")
        a,b = sum(physical("HK DK H6")),sum(physical("S3 S4 C5 C6 D7"))
        routes = [dict(tail_turns=None),dict(tail_turns=2)]
        leads = plan_leads(hand,[(None,1.),(bomb,0.)],routes,[(a,b,1.)],inf)
        self.assertIsNone(leads[0])
        self.assertEqual(leads[1].kind,"TRIPLET_WITH_PAIR")
        self.assertIsNone(validate(hand,routes[1]["next_lead"],None))
        self.assertTrue(any(m.bits==mask(hand)-bomb.bits-leads[1].bits for m in generate(hand)))


class PairedTests(TestCase):
    def test_crossover_classifies_extra_tricks_individually(self):
        # The same four deals generate one useful retake, one trap, one
        # unchanged winner, and one count without a change of control.
        req = dict(seat="S",hand=["RJ","C3"],stage="DEBUG",game_no=101,
                   current_trick=[dict(play("DK").response(),seat="E")])
        risk = SimpleNamespace(cutoff=inf,enemies=("E","W"),mate="N",sizes=(1,1),
                               stock=physical("D3 C7 D8"),allocations=None)
        a,b,_ = risk.stock
        delivery = StratifiedBelief({},recover=True)
        pairs = [(-1,False,2,True),(1,False,-1,True),(2,False,1,True),(-1,False,-2,False)]
        fake = [(score,False,False,False,control)
                for x,y,z,w in pairs for score,control in [(x,y),(z,w)]]
        with patch("mc_rollout._deals",return_value=[(a,b)]*4),patch("mc_rollout._play",side_effect=fake):
            data = simulate(req,risk,[None,play("RJ")],inf,4,stress=True,
                            team_model=RolloutOpponent(None),delivery=delivery,recovery_leads=[None,None])
        base,row = data["outcomes"]
        self.assertEqual((base["head"],row["head"],row["control_gained"]),(2,2,3))
        self.assertEqual((row["control_head_gained"],row["control_head_lost"],row["control_no_head"]),(1,1,1))
        with self.assertRaises(ValueError):
            simulate(req,risk,[play("RJ")],inf,1,team_model=RolloutOpponent(None),
                     delivery=delivery,recovery_leads=[play("RJ")])

    def test_more_control_is_not_itself_a_head_gain(self):
        before = Counter(points=35,control=0)
        after = Counter(control=40,continuation=28,points=46,head_gained=1,head_lost=2,
                        control_head_gained=1,control_head_lost=2)
        self.assertEqual(judge(None,play("RJ"),before,after,40,6,False),"control_trap")
        after.update(head_gained=1,control_head_gained=1)
        self.assertEqual(judge(None,play("RJ"),before,after,40,6,False),"uncertain_head")

    def test_short_enemy_and_no_compact_tail_protects_last_resource(self):
        move = play("DJ HJ SJ SJ")
        row = Counter(control=40,continuation=8,head_gained=3,head_lost=3)
        self.assertEqual(judge(None,move,Counter(),row,40,3,False),"exposed_tail")
        row.update(head_gained=7,continuation=25)
        row["tail_turns"]=2
        self.assertEqual(judge(None,move,Counter(),row,40,3,False),"supported")
        row["enemy_exit"]=1
        self.assertEqual(judge(None,move,Counter(),row,40,3,True),"exit_risk")

    def test_new_pass_cannot_override_a_last_card_guard_or_missing_legal_score(self):
        root = [(play("RJ"),.6)]
        scored = root+[(None,.45)]
        self.assertEqual(with_pass(root,scored,[5,9]),scored)
        self.assertEqual(with_pass(root,root,[5,9]),root)
        self.assertEqual(with_pass(root,scored,[5,2]),root)
        self.assertEqual(with_pass([],scored,[5,6]),[])
        self.assertEqual(with_pass(root,root+[(None,float("-inf"))],[5,6]),root)

    def test_incomplete_rollout_never_selects(self):
        info = dict(changed=False,selected={"action":"pass"})
        risk,belief = SimpleNamespace(sizes=(5,7)),SimpleNamespace(joint=[])
        with patch("recovery.simulate",return_value=dict(samples=1,outcomes=[])):
            with self.assertRaises(TimeoutError):
                compare_returns({"hand":["RJ","DJ"]},risk,belief,None,[(None,.4),(play("RJ"),.2)],
                                [dict(tail_turns=None),dict(tail_turns=1)],inf,8,info)
        self.assertFalse(info["changed"])

    def test_pass_competes_with_all_legal_replies(self):
        base = dict(head=31,points=61,against=13,action=play("C2").response(),reason="incumbent")
        alt = dict(head=38,points=93,against=5,action=play("C9 C9 H9 S9 D9").response(),reason="supported")
        skip = dict(head=39,points=76,against=2,action={"action":"pass"},reason="supported")
        guard_pass([base,alt,skip],42)
        self.assertEqual(skip["reason"],"pass_margin")
        self.assertEqual(alt["reason"],"supported")
        skip.update(points=100,reason="supported")
        guard_pass([base,alt,skip],42)
        self.assertEqual(skip["reason"],"pass_margin")
        skip.update(head=42,reason="supported")
        guard_pass([base,alt,skip],42)
        self.assertEqual(skip["reason"],"supported")

    def test_danger_of_counter_bomb_overrides_optimistic_tail(self):
        bomb = play("C8 S8 H8 D8")
        row = Counter(head_gained=11,head_lost=5,bomb_cut=24,control=18,continuation=9,
                      points=76,tail_turns=2,control_head_gained=4,control_head_lost=2)
        self.assertEqual(judge(None,bomb,Counter(),row,42,7,False),"fragile_counter")
        row.update(head_gained=5)
        self.assertEqual(judge(None,bomb,Counter(),row,42,7,False),"supported")

    def test_log_separates_converted_and_lost_heads(self):
        row = dict(action=play("RJ").response(),reason="control_trap",head_gained=1,head_lost=3,
                   control_gained=7,control_head_gained=1,control_head_lost=2,control_no_head=4)
        tr = dict(mode="recover",cut_by="E",middle_played=True,samples=20,candidates=[row],
                  owner_exit=dict(left=5,uniform=.01,estimate=.18,after=.2))
        text = "".join(delivery_details(tr))
        self.assertIn("反丢头客 2 次",text)
        self.assertIn("头客归属不变 4 次",text)
        self.assertIn("模拟采用 20.0%",text)
