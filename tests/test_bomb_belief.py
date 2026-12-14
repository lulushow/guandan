"""Posteriors use legal physical cards and preserve the previous comparison arm."""
from collections import Counter
from math import inf
from unittest import TestCase

from bomb_belief import retained_allocations, _templates, _sample_group, _stratum_weights
from chain_risk import make_risk
from counter_model import CounterChoices, _strongest
from danlm_history import Event
from head_rollout import cards
from mc_rollout import _deals
from random import Random
from reserve_model import ReserveModel
from rollout_opponent import RolloutOpponent
from rules import classify, generate


def risk(stage="DEBUG", pool=None, events=()):
    stock = (pool or "C3 H3 S3 D3 C4 S5 D6 C7 D8 H9 D10 CJ DQ SK HA C2 BJ RJ").split()
    req = dict(stage=stage, game_no=2, seat="S", seq=len(events)+1)
    model = make_risk(CounterChoices(), req, dict(S=5,E=5,N=len(stock)-11,W=6),
                      Counter(stock), events, ReserveModel(None))
    model._sample()
    return model


class RetainedBombTests(TestCase):
    def test_physical_support_and_mass_are_preserved(self):
        m = risk()
        before = list(m.allocations)
        deals = retained_allocations(m,inf)
        self.assertEqual(m.allocations,before)
        self.assertIs(deals,retained_allocations(m,inf))
        self.assertAlmostEqual(sum(w for a,b,w in deals),sum(w for a,b,w in before))
        self.assertGreater(len(deals),128)
        for a,b,w in deals:
            self.assertGreater(w,0.)
            self.assertEqual(a & b,0)
            self.assertEqual((a.bit_count(),b.bit_count()),m.sizes)
            self.assertFalse((a | b) & ~sum(m.stock))
        for a,b,w in deals[128:]:
            self.assertTrue(_strongest(a)[0] or _strongest(b)[0])

    def test_only_legal_wildcards_and_runs(self):
        for text in ("H2 C3 C3 D3 S4 D6 C7 D8 H9 D10 CJ DQ SK HA C2 BJ RJ",
                     "S3 S4 S5 H2 S7 D8 H9 D10 CJ DQ SK HA C2 BJ RJ",
                     "BJ BJ RJ RJ C3 C4 C5 H2 H2 D8 D9 SJ SQ SA"):
            m = risk(pool=text)
            templates = _templates(sum(m.stock),5)
            self.assertTrue(templates)
            for template in templates:
                bits = _sample_group(template,Random(11))
                self.assertEqual(bits.bit_count(),template[0])
                self.assertTrue(any(x.tier > 1 for x in generate(cards(bits),variants=None)))

    def test_flush_weight_is_proportional_to_physical_completions(self):
        weights = _stratum_weights([(4,None,5),(5,None,2)],5,45,33)
        self.assertAlmostEqual(weights[0]*17,5*41)
        self.assertAlmostEqual(weights[1]*16,2)

    def test_no_fictitious_bomb_or_offline_leak(self):
        for m in (risk("R1"),risk("CHECK"),risk(pool="C3 D4 H5 S6 C7 D8 H9 S10 CJ DQ HK SA")):
            self.assertIs(retained_allocations(m,inf),m.allocations)

    def test_deadline_drops_partial_strata(self):
        m = risk()
        with self.assertRaises(TimeoutError):
            retained_allocations(m,0.)
        self.assertFalse(hasattr(m,"_retained"))
        self.assertEqual(len(m.allocations),128)

    def test_known_lead_and_companion_plays_never_count_as_enemy_bombs(self):
        bomb = classify("C9 H9 S9 D9".split()).response()
        events = [Event(s,bomb,False) for s in ("S","E","N")]
        self.assertEqual(risk(events=events).belief.spent,{"E":1})

    def test_reproducible_shared_deals(self):
        for flag in (False,True):
            run = lambda: list(_deals(risk(),32,Random(19),inf,calibrated=flag))
            self.assertEqual(run(),run())
            self.assertEqual(len(run()),32)

    def test_five_and_six_remaining_have_distinct_cache_entries(self):
        target = classify(["S9"])
        for order in ((5,6),(6,5)):
            model = RolloutOpponent(None)
            model.prepare("DEBUG",1)
            values = {n:model.rates(n,18,target,False,True)[2] for n in order}
            self.assertEqual(values,{5:.90,6:.75})
            model.calibrate_bombs = False
            self.assertLess(model.rates(5,18,target,False,True)[2],.75)

    def test_no_boost_when_plain_reply_exists_or_outside_debug(self):
        on, off = RolloutOpponent(None),RolloutOpponent(None,calibrate_bombs=False)
        for stage in ("R1","DEBUG","CHECK"):
            for x in (on,off):
                x.prepare(stage,3)
            for plain,bomb in ((True,True),(False,False),(True,False),(False,True)):
                args = (6,2,classify(["S5"]),plain,bomb)
                rates = on.rates(*args)
                self.assertAlmostEqual(sum(rates),1.)
                if plain or not bomb or stage!="DEBUG":
                    self.assertEqual(rates,off.rates(*args))
