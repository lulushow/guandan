"""Simulated play sees only its own hand and public information."""
import unittest
from unittest.mock import Mock

from analyze_game import mc_details
from danlm_history import Event
from mc_rollout import _Menu, simulate
from mc_search import (_after_retake, _chain_support, _confirm, _guard,
                       _shortlist, _team_mode, _tempo_guard)
from mc_team import Exchange, Plan, TEAM_FIELDS
from rollout_opponent import RolloutOpponent
from rules import classify, generate, mask

if __package__:
    from .test_mc_rollout import fixed, fixture
else:
    from test_mc_rollout import fixed, fixture


def play(cards):
    return classify(cards.split())


def plan(text):
    cards = text.split()
    return Plan(mask(cards), generate(cards, variants=None))


def sizes(**changes):
    return dict(dict(S=12, E=15, N=13, W=16), **changes)


class LocalPolicyTests(unittest.TestCase):
    def test_preserves_a_pair_when_a_nearby_single_is_available(self):
        p = plan("D7 C7 C8 H4 D4 C9 DQ")
        chosen = p.choose("S", play("C6"), "W", sizes(S=7), None, .2)
        self.assertEqual(chosen.main, 8)

    def test_finisher_over_partner_has_priority(self):
        p = plan("D7 C7")
        move = p.choose("S", play("C6 S6"), "N", sizes(S=2), None, .2)
        self.assertEqual(move.bits, p.hand)

    def test_voluntary_pass_or_cover_depends_on_intervening_enemy(self):
        p = plan("C8 CA S5")
        self.assertIsNone(p.choose("S", play("C7"), "N", sizes(S=3, W=1), None, .2))
        self.assertEqual(p.choose("S", play("C7"), "N", sizes(S=3,E=1), None, .2).main, 14)
        p = plan("D7 H7 S7 D8 H8 C4")
        move = p.choose("S", play("C5 S5 D5 S3 C3"), "N", sizes(S=6,E=5), None, .2)
        self.assertEqual((move.main, move.n), (7,5))

    def test_same_hand_different_counts_do_not_share_lead_decisions(self):
        menu = _Menu("S3 C4 H4 D6 C7 D9 C10".split(), float("inf"))
        model = Mock(team_model=RolloutOpponent(), enemies=("E","W"))
        for enemy, expected in ((8,1), (1,2), (8,1)):
            chosen = menu.choose(menu.hand,"S",None,None,sizes(S=7,N=1,E=enemy),model,.5)
            self.assertEqual(chosen.n, expected)
        self.assertEqual(len(menu.plans),1)

    def test_class_sampling_respects_the_real_menu(self):
        p = plan("S7 D7 H7 C7 D8 D4 D5")
        profile = Mock()
        profile.rates.return_value = (.25,.5,.25)
        counts = sizes(S=7)
        target = play("C6")
        for draw, kind in ((.1,"BOMB"),(.6,"SINGLE"),(.9,None)):
            m = p.choose("S", target, "W", counts, profile, draw)
            self.assertEqual(m.kind if m else None,kind)
        profile.rates.assert_called_with(7,16,target,True,True)

    def test_direct_exit_is_not_a_profile_vote(self):
        profile = Mock()
        self.assertEqual(plan("RJ").choose("S",play("C6"),"W",sizes(S=1),profile,.99).main,17)
        profile.rates.assert_not_called()


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        self.total = dict.fromkeys(TEAM_FIELDS,0)
        self.track = Exchange("S",self.total,sizes(E=1))

    def test_transfer_counts_as_a_team_continuation(self):
        self.track.play("S",play("D9"),"W",play("C8"),False)
        self.track.close("S")
        self.track.play("S",play("D5"),None,None,False)
        self.track.play("N",play("HA"),"S",play("D5"),True)
        self.assertEqual({k for k,v in self.total.items() if v},
                         {"continuation","plain_retake","plain_chain"})

    def test_a_bomb_in_the_same_contest_excludes_ordinary_credit(self):
        self.track.play("S",play("D9"),"W",play("C8"),False)
        self.track.play("N",play("S3 H3 C3 D3"),"S",play("D9"),False)
        self.track.close("N")
        self.track.close("S")
        self.assertEqual({k for k,v in self.total.items() if v},
                         {"continuation","partner_control"})

    def test_first_exit_ends_measurement_before_the_wind(self):
        self.track.play("N",play("D9"),"W",play("C8"),True)
        self.track.close("S")
        self.assertEqual({k for k,v in self.total.items() if v},
                         {"plain_retake","early_win","partner_control"})

    def test_end_to_end_paired_control_on_identical_deals(self):
        req, risk = fixed(fixture(("RJ C3","SA","D3","S4")))
        req.update(stage="DEBUG",game_no=1)
        actions = [play("C3"),play("RJ")]
        for stress in (True,False):
            def run(roots):
                return simulate(req,risk,roots,float("inf"),4,stress=stress,
                                team_model=RolloutOpponent())["outcomes"]
            low, high = run(actions)
            self.assertEqual((low["single_exit"],high["single_exit"]), (4,0))
            self.assertEqual((high["control_gained"],high["control_lost"]), (4,0))
            self.assertEqual((high["head"],high["continuation"]), (4,4))
            high2, low2 = run(actions[::-1])
            self.assertEqual((low2["control_gained"],low2["control_lost"]), (0,4))
            for k in TEAM_FIELDS:
                self.assertEqual((high[k],low[k]),(high2[k],low2[k]))


class RootTests(unittest.TestCase):
    req = dict(seat="S",finished=[])

    def test_return_lead_requires_an_ordinary_counter_to_an_enemy(self):
        events = [Event(s,play(card).response() if card else dict(action="pass"),False)
                  for s,card in zip("WSENW",["H3","H5","","",""])]
        self.assertTrue(_after_retake(self.req, events, None))
        self.assertEqual(_team_mode(self.req,events,sizes(),None,None,{},[])[0], "return_lead")
        self.assertFalse(_after_retake(self.req,events,"N"))
        self.assertFalse(_after_retake(dict(self.req,finished=[{}]),events,None))
        self.assertFalse(_after_retake(self.req,events[1:],None))
        events[1] = Event("S",play("C5 D5 S5 H5").response(),False)
        self.assertFalse(_after_retake(self.req,events,None))
        self.assertEqual(_team_mode(self.req,events,sizes(),None,None,{},[])[0], "post_bomb")

    def test_do_not_remove_cover_on_full_house_when_next_has_five(self):
        counts = sizes(E=5)
        target = play("C5 D5 S5 C4 D4")
        passing = dict(kind="PASS",action="pass")
        self.assertEqual(_team_mode(self.req,[],counts,target,"N",passing,[])[0],"relay")
        self.assertEqual(_guard(self.req,counts,target,"N",dict(kind=target.kind),passing),
                         "keep_cover")

    def test_preserve_pass_to_receive_the_wind_even_with_a_bomb(self):
        target = play("C5 D5 S5 C4 D4")
        passing = dict(action="pass")
        finished = dict(self.req,finished=[dict(seat="N",rank=1)])
        options = [(None,.4),(play("C8 D8 S8 H8"),.2)]
        self.assertIsNone(_team_mode(finished,[],sizes(N=0,E=5),target,"N",passing,options))
        self.assertEqual(_team_mode(finished,[],sizes(N=0),target,"N",
                                    options[1][0].response(),options)[0],"placement")
        self.assertEqual(_team_mode(finished,[],sizes(N=0,E=2,W=3),target,"W",
                                    passing,options)[0],"placement")

    def test_weak_retake_and_expensive_bomb_keep_voluntary_pass(self):
        base = dict(kind="PASS",q=.9)
        row = dict(kind="PAIR",control=.2)
        self.assertEqual(_guard(self.req,sizes(),play("D5 S5"),"W",base,row),"weak_retake")
        bomb = dict(kind="BOMB",control=.9,continuation=.4,q=.1)
        self.assertEqual(_guard(self.req,sizes(),play("C5"),"W",base,bomb),"slow_bomb")
        self.assertIsNone(_guard(self.req,sizes(W=1),play("C5"),"W",base,bomb))

    def test_shortlist_keeps_prior_and_forcing_group_within_width(self):
        hand = "S3 D3 C4 S4 H4 C9 D9 SA DA".split()
        options = [(play(s),q) for s,q in (("S3 D3",.9),("C4",.89),("C4 S4 H4",.88),
                                           ("SA DA",.7),("C9 D9",.68))]
        result = _shortlist(options,options[0][0].response(),hand,post=False,one=False,highest=17,
                            allow_pass=False,limit=3,partner=2,retake=True)
        self.assertEqual(result[0],options[0])
        self.assertEqual(len(result),3)
        self.assertIn(options[3],result)

    def test_chain_tie_break_requires_net_paired_support_and_safe_tail(self):
        a = dict(kind="PAIR",q=.6,against=.8,swept=.1,continuation=.3,bomb_cut=.1)
        b = dict(a,q=.5)
        votes = dict(control_gained=7,control_lost=2)
        self.assertTrue(_chain_support(a,b,votes,20))
        for changes in (dict(continuation=.2),dict(q=.2),dict(kind="BOMB"),dict(against=.9)):
            self.assertFalse(_chain_support(a,dict(b,**changes),votes,20))
        self.assertFalse(_chain_support(a,b,dict(votes,control_lost=4),20))

    def test_guard_preserves_last_bomb_but_allows_equal_cards_from_another_copy(self):
        a = dict(control=.25,continuation=.2,q=.7,bomb_cut=.1)
        b = dict(a,control=.75,continuation=.6)
        original = play("C2")
        free = mask(["C2","D8","H8"])
        for txt in ("CQ DQ HQ SQ","CQ DQ"):
            self.assertEqual(_tempo_guard("return_lead",self.req,sizes(),"W",a,b,
                                           original,play(txt),{free}), "keep_reserve")
        self.assertIsNone(_tempo_guard("return_lead",self.req,sizes(),"W",a,b,
                                       original,play("CQ"),{free + mask(["CQ"])}))
        self.assertIsNone(_tempo_guard("return_lead",self.req,sizes(),"W",a,b,
                                       original,play("D8 H8"),{free}))

    def test_refuse_false_handoff_against_short_enemy(self):
        a = dict(control=1.,continuation=.65,partner_first=.4,partner_control=0.)
        b = dict(a,control=0.,continuation=0.,partner_first=.6)
        self.assertEqual(_tempo_guard("relay",self.req,sizes(W=2,N=2),"W",a,b,
                                      play("C5 D5 S5 H5"),None,set()), "keep_cover")
        self.assertIsNone(_tempo_guard("relay",self.req,sizes(N=2),"W",a,
                                       dict(b,control=.8,partner_control=.7),play("C7"),None,set()))

    def test_retake_needs_a_useful_second_turn(self):
        a = dict(control=.25,continuation=.1,q=.5,bomb_cut=.1)
        b = dict(a,control=.8,continuation=.2)
        self.assertEqual(_tempo_guard("return_lead",self.req,sizes(),"W",a,b,None,
                                      play("CA HA"),set()),"weak_retake")
        self.assertEqual(_tempo_guard("return_lead",self.req,sizes(),"W",a,
                                      dict(b,continuation=.4,bomb_cut=.5),None,play("CA HA"),set()),
                         "weak_retake")

    def test_second_policy_must_confirm_control_and_continuation(self):
        a = dict(head=6,points=9,against=10,swept=2,enemy_exit=1,control=6,
                 continuation=3,bomb_cut=1)
        def check(b,**flags):
            return _confirm(dict(samples=12,outcomes=[a,dict(a,**b)]),False,False,**flags)
        self.assertTrue(check(dict(control=9),retake=True))
        self.assertFalse(check(dict(control=9,points=8),retake=True))
        self.assertFalse(check(dict(control=4,points=12),retake=True))
        self.assertFalse(check(dict(control=0,head=7,points=11),preserve_tempo=True))
        self.assertFalse(check(dict(continuation=0,head=8,points=11),preserve_tempo=True))
        self.assertTrue(check(dict(control=9,head=8,points=11),preserve_tempo=True))

    def test_trace_decodes_team_fields_without_exposing_unknown_keys(self):
        row = dict.fromkeys(TEAM_FIELDS,.25)
        row.update(action=dict(action="pass"),reason="keep_cover",control_gained=2,
                   control_lost=1,private="DO_NOT_PRINT")
        log = mc_details(dict(mode="relay",after_retake=True,status="complete",samples=12,
                              candidates=[row]))
        text = " ".join(log)
        for phrase in ("搭档接应","反压夺权后首出","防下家","反压后续控","2 / 1"):
            self.assertIn(phrase,text)
        self.assertNotIn("DO_NOT_PRINT",text)
