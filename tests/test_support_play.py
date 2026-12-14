"""Strategy regressions from the two latest fixed-baseline games."""
from math import inf
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from review.pass_ablation import PassAblation
from analyze_game import mc_details
from counter_model import _COPIES
from danlm_history import Event
from mc_search import monte_carlo_move
from mc_team import Plan
from rollout_opponent import RolloutOpponent
from rules import beats, classify, generate, mask
from support_play import (SupportOpponent, can_save_joker, cheap_reply,
                          cover_guard, support_mode)


PASS = {"action":"pass"}


def play(cards):
    return classify(cards.split())


def history():
    result = []
    for cards in ("C3 D3 S3 C4 D4 S4", "C5 D5 H5 C6 D6 S6", "RJ"):
        result.append(Event("S",play(cards).response(),False))
        result.extend(Event(s,PASS,False) for s in "ENW")
    return result


def wrapper(events=(),stage="DEBUG",**opts):
    req = dict(dict(seq=len(events)+1,stage=stage,finished=[],seat="S"),**opts)
    base = RolloutOpponent(None)
    model = PassAblation(base,req,events) if events else SupportOpponent(base,req)
    model.prepare(stage,1)
    return model


class PublicEvidenceTests(TestCase):
    def test_prior_passes_reduce_only_physically_possible_bombs(self):
        opponent = wrapper(history())
        self.assertEqual(set(opponent.evidence),{"E","W"})
        danger = sum(_COPIES[c][0] for c in "C7 S7 D7 H7".split())
        weak = sum(_COPIES[c][0] for c in "C9 D4 H8 D10".split())
        rows = [(danger,weak,1.), (weak,danger,2.), (weak,_COPIES["H7"][0],1.)]
        model = SimpleNamespace(enemies=("E","W"))
        out = opponent.reweight(model,rows,inf)
        self.assertLess(out[0][2],1.)
        self.assertGreater(out[0][2],0.)
        self.assertLess(out[1][2],2.)
        self.assertEqual(out[2],rows[2])
        self.assertEqual(rows[0][2],1.)
        self.assertEqual([r[:2] for r in out],[r[:2] for r in rows])
        with self.assertRaises(TimeoutError):
            opponent.reweight(model,rows,0.)

    def test_ally_passes_finished_and_missing_prefixes_are_not_evidence(self):
        events = history()
        self.assertFalse(wrapper(events,stage="R1").evidence)
        self.assertFalse(wrapper(events,seq=1).evidence)
        self.assertFalse(wrapper(events,finished=[{"seat":"N"}]).evidence)
        self.assertFalse(wrapper(events,seat="E").evidence)
        self.assertFalse(wrapper(events[:8]).evidence)

    def test_a_later_public_response_may_explain_an_earlier_pass(self):
        events = history()
        events[8] = Event("S",play("D9").response(),False)
        events.extend([Event("S",play("C7").response(),False),
                       Event("E",play("DA").response(),False)])
        evidence = wrapper(events).evidence
        self.assertNotIn("E",evidence)
        self.assertIn("W",evidence)

    def test_restored_cards_are_not_counted_as_still_held(self):
        events = history()
        events.extend([Event("S",play("C8").response(),False),
                       Event("E",play("C7 H7 D7 S7").response(),False)])
        self.assertNotIn("E",wrapper(events).evidence)


class ReplyTests(TestCase):
    def test_an_intact_four_of_a_kind_matters(self):
        hand = mask("C7 D7 S7 H7 D8 C9".split())
        self.assertFalse(cheap_reply([play("C7")],hand))
        self.assertTrue(cheap_reply([play("C7"),play("D8")],hand))
        self.assertTrue(cheap_reply([play("C7")],hand+mask(["C7"])))
        self.assertTrue(cheap_reply([play("D2")],mask("D2 C2 S2 H2".split())))
        self.assertFalse(cheap_reply([play("D2")],mask("D2 C2 S2 S2 H2".split())))

    def test_adjustment_does_not_cross_into_counter_bombs(self):
        target = play("S6 H6 D6 C6")
        bomb = play("S7 D7 H7 C7")
        m = wrapper()
        for left in (10,11,12,13):
            self.assertEqual(m.response_rates(15,left,target,[],bomb,0),
                             m.base.rates(15,left,target,False,True))

    def test_debug13_two_wildcards_and_broken_nines(self):
        cards = "H2 H2 SA HA CA D3 S10 HJ C9 C9 S9 S9 D8 D7 S6 S6 H6 C6 C5 C5".split()
        target = play("H7 S7 C8 C8 D9 D9")
        moves = generate(cards,variants=None)
        ordinary = [m for m in moves if m.tier==1 and beats(m,target)]
        self.assertTrue(ordinary)
        self.assertFalse(cheap_reply(ordinary,mask(cards)))
        self.assertTrue(all(m.wild_used==2 for m in ordinary))
        bomb = play("H6 S6 C6 S6")
        model = wrapper()
        base = model.base.rates(len(cards),9,target,True,True)
        rated = model.response_rates(len(cards),9,target,ordinary,bomb,mask(cards))
        self.assertAlmostEqual(sum(rated),1.)
        self.assertGreater(rated[0],base[0])
        self.assertGreater(rated[2],base[2])
        self.assertLess(rated[1],base[1])
        # Materially different from the old draw, while still returning a legal move.
        p = Plan(mask(cards),moves)
        choice = p.choose("E",target,"S",dict(S=9,E=20,N=21,W=22),model,.05)
        self.assertEqual(choice.bits,bomb.bits)
        self.assertTrue(beats(choice,target))

    def test_no_imaginary_bombs_and_no_formal_opponent_assumptions(self):
        hand = mask("C7 D7 S7 H7".split())
        for stage in ("R1","CHECK","DEBUG"):
            m = wrapper(stage=stage)
            for ordinary,bomb in (([play("C7")],None),([],None),([] ,play("C7 D7 S7 H7"))):
                target = play("C6")
                est = m.response_rates(4,11,target,ordinary,bomb,hand)
                self.assertEqual(est,m.base.rates(4,11,target,bool(ordinary),bool(bomb)))
                if not bomb:
                    self.assertEqual(est[2],0.)

    def test_urgency_changes_smoothly_at_twelve(self):
        m = wrapper()
        p = [m.response_rates(21,left,play("RJ"),[],play("C7 S7 H7 D7"),0)[2]
             for left in (10,11,12,13)]
        self.assertTrue(all(x>y for x,y in zip(p,p[1:])))


class PartnerTests(TestCase):
    def test_relay_retains_original_model_and_search_budget(self):
        base = RolloutOpponent(None)
        action = play("C3").response()
        req = dict(stage="DEBUG",game_no=14,finished=[],seat="S",seq=2,
                   current_trick=[dict(action,seat="N")],hand="S4 C5 H6 D7".split())
        opts = [(play(c),1-i/10) for i,c in enumerate(req["hand"])] + [(None,0.)]
        trace = {}
        position = (dict(S=4,E=24,N=21,W=22),{"RJ":1})
        with patch("mc_search.public_remainder",return_value=position), \
                patch("mc_search.make_risk"), patch("mc_search.simulate",side_effect=TimeoutError) as run:
            choice = monte_carlo_move(req,[Event("N",action,False)],opts,opts[0][0].response(),
                                      inf,None,None,trace,team_model=base,support=True)
        self.assertIsNone(choice)
        self.assertIs(run.call_args.kwargs["team_model"],base)
        self.assertNotIn("support",trace)
        info = trace["monte_carlo"]
        self.assertEqual((info["mode"],info["width"],info["requested"]),("relay",5,12))

    def test_debug13_opportunity_not_missed_for_long_hands(self):
        counts = dict(S=1,E=5,N=19,W=14)
        target = play("D5 D5 H5 S5")
        options = [(None,.8),(play("CJ CJ DJ HJ"),.28)]
        req = dict(seat="N",finished=[])
        self.assertTrue(support_mode(req,counts,target,"W",PASS,options))
        self.assertFalse(support_mode(req,counts,target,"S",PASS,options))
        self.assertFalse(support_mode(req,dict(counts,S=8),target,"W",PASS,options))
        self.assertFalse(support_mode(req,dict(counts,E=1),target,"W",PASS,options))
        self.assertFalse(support_mode(dict(req,finished=[{}]),counts,target,"W",PASS,options))

    def test_no_forced_bomb_when_only_control_improves(self):
        a = dict(control=.1,head=.60,points=1.2,enemy_exit=0.,partner_first=.3)
        b = dict(a,control=.80,bomb_cut=.2)
        self.assertEqual(cover_guard(a,b),"no_head_gain")
        self.assertEqual(cover_guard(a,dict(b,head=.7,bomb_cut=.6)),"exposed_cover")
        self.assertEqual(cover_guard(a,dict(b,head=.7,partner_first=.2)),"weak_relay")
        self.assertIsNone(cover_guard(a,dict(b,head=.7)))

    def test_save_joker_only_when_voluntary_and_safe_to_consider(self):
        req = dict(seat="S",finished=[])
        counts = dict(S=7,E=14,N=19,W=18)
        joker = play("BJ")
        opts = [(joker,.8),(None,.5)]
        args = (req,counts,play("D2"),"W",joker.response(),opts)
        self.assertTrue(can_save_joker(*args,16))
        self.assertFalse(can_save_joker(*args,17))
        self.assertFalse(can_save_joker(req,dict(counts,W=1),*args[2:],16))
        self.assertFalse(can_save_joker(req,counts,play("D2"),"N",joker.response(),opts,16))

    def test_logging_is_limited_to_approved_fields(self):
        lines = mc_details(dict(mode="cover",status="complete",samples=16,
                                secret="hidden",
                                candidates=[dict(action=PASS,reason="no_head_gain")]))
        text = " ".join(lines)
        self.assertIn("掩护",text)
        self.assertIn("掩护未提高本队头客率",text)
        self.assertNotIn("secret",text)
        self.assertNotIn("hidden",text)

    def test_cover_log_distinguishes_interception_from_a_handoff(self):
        lines = mc_details(dict(mode="cover",status="complete",samples=24,
                                candidates=[dict(action=play("CJ CJ DJ HJ").response(),reason="weak_relay")]))
        self.assertIn("掩护后搭档抢头客机会下降"," ".join(lines))
