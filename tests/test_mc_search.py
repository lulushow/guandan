"""Candidate coverage, short-seat guards and atomic budget behavior."""
from collections import Counter
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from analyze_game import mc_details
from counter_model import CounterChoices
from danlm_history import Event
from mc_search import _compare, _confirm, _mode, _short_tail, _shortlist, monte_carlo_move
from reserve_model import ReserveModel
from rules import classify


def play(text):
    return classify(text.split())


def row(**overrides):
    r = dict(head=.25, sweep=.1, swept=.25, points=.5, against=1.4, bomb_cut=.1,
             plain_cut=.7, enemy_exit=0., control=.3, kind="PAIR", q=.8, main=9,
             next_exit=0., head_gained=0, head_lost=0, points_better=0, points_worse=0)
    return {**r, **overrides}


def compare(a,b, **overrides):
    options = dict(mode="endgame",one=False,post=False,high=17,threat=None,samples=20)
    options.update(overrides)
    return _compare([a,b],[a,b],**options)


class ShortlistTests(TestCase):
    def test_ranked_diversity_before_other_suits_and_kickers(self):
        hand = "C3 D3 H3 S3 C5 S5 S7 H7 D7 SJ".split()
        parsed = [play(s) for s in ("C5 S5","H7 S7","D7 S7","SJ","C3 D3 H3 S3",
                                   "H7 D7 S7","H7 D7 S7 C5 S5")]
        scored = [(p,1-i*.06) for i,p in enumerate(parsed)]
        for n in (3,4,5):
            result = _shortlist(scored,parsed[0].response(),hand,post=False,one=False,
                                highest=17,allow_pass=False,limit=n)
            self.assertEqual(len({m.kind for m,q in result}),n)
            self.assertEqual(result[0],scored[0])

    def test_post_bomb_is_not_restricted_by_the_previous_q_window(self):
        hand = "D8 S8 C8 D9 S9 C9 SJ CA HA H5".split()
        opening = play("D8 S8 C8 D9 S9 C9")
        scored = [(opening,.95),(play("SJ"),.91),(play("C8 S8 D8"),.5),
                  (play("CA HA"),.4),(play("D9 S9 C9 HA CA"),.3),(None,1.)]
        result = _shortlist(scored,opening.response(),hand,post=True,one=True,
                            highest=15,allow_pass=False,limit=5)
        self.assertEqual([m.n for m,q in result],[6,3,2,5])

    def test_second_bomb_only_when_the_rest_can_finish(self):
        pair,bomb,single = play("S3 H3"),play("CJ HJ DJ SJ"),play("D5")
        ranked = [(pair,.9),(bomb,.8),(single,.7)]
        def options(tail):
            hand = list(pair.cards + bomb.cards + tail)
            return [m for m,q in _shortlist(ranked if tail else ranked[:2],pair.response(),hand,
                                             post=True,one=False,highest=15,allow_pass=False,limit=4)]
        self.assertIn(bomb,options(()))
        self.assertNotIn(bomb,options(single.cards))
        self.assertTrue(_short_tail(list(bomb.cards + pair.cards + single.cards),bomb,float("inf")))
        self.assertFalse(_short_tail(list(bomb.cards) + ["C3","D7","SJ"],bomb,float("inf")))

    def test_mode_skips_opening_and_partner_and_detects_both_seats(self):
        req = dict(seat="S",finished=[])
        sizes = dict(S=21,N=12,E=18,W=17)
        self.assertIsNone(_mode(req,[],sizes,None))
        for short in ("E","W"):
            counts = {**sizes,short:1}
            self.assertEqual(_mode(req,[],counts,None),("single_enemy",True,False))
            self.assertIsNone(_mode(req,[],counts,"N"))
            events = [Event("S",play("C4 H4 S4 D4").response(),False)]
            events += [Event(s,dict(action="pass"),False) for s in "ENW"]
            self.assertEqual(_mode(req,events,counts,None),("post_bomb",True,True))
        self.assertEqual(_mode(req,[],dict(S=6,N=5,E=3,W=4),None)[0],"endgame")


class SelectionTests(TestCase):
    def test_confirmation_must_support_gain_under_a_second_policy(self):
        base = dict(head=4,points=7,against=21,swept=4,control=6,bomb_cut=3,enemy_exit=1)
        def supported(placement=False,post=True,**values):
            new = {**base,**values}
            return _confirm(dict(outcomes=[base,new],samples=16),placement,post)
        self.assertFalse(supported())
        self.assertTrue(supported(head=5,points=8))
        self.assertTrue(supported(placement=True,against=19))
        self.assertFalse(supported(head=3,points=10))
        self.assertFalse(supported(head=5,points=10,bomb_cut=6))
        self.assertFalse(supported(head=5,points=10,swept=6))
        self.assertFalse(supported(head=5,points=10,control=4))
        self.assertFalse(supported(head=5,points=10,enemy_exit=4))

    def test_pairing_and_incumbent_head_advantage_are_preserved(self):
        first = row()
        good = row(head=.6,points=1.1,head_gained=7,control=.55)
        self.assertEqual(compare(first,good),1)
        for changes,reason in ((dict(head_lost=8),"head_or_points"),
                               (dict(head_gained=1),"weak_votes"),
                               (dict(enemy_exit=.2),"exit_risk"),
                               (dict(short_tail=False),"slow_bomb"),
                               (dict(q=-2),"q_cost")):
            other = {**good,**changes}
            self.assertEqual(compare(first,other),0)
            self.assertEqual(other["reason"],reason)

    def test_after_first_can_prevent_zero_three_with_no_head_change(self):
        first = row(head=0,sweep=0,swept=.7,points=0,against=2.6)
        second = row(head=0,sweep=0,swept=.2,points=0,against=1.6,points_better=14,points_worse=4)
        self.assertEqual(compare(first,second,mode="placement"),1)

    def test_cannot_feed_a_short_rival_or_increase_post_bomb_risk(self):
        first = row()
        second = row(head=.75,points=1.4,head_gained=10,kind="SINGLE",main=14)
        self.assertEqual(compare(first,second,one=True),0)
        self.assertEqual(second["reason"],"last_card")
        self.assertEqual(compare(first,{**second,"next_exit":.02},threat=True),0)
        self.assertEqual(compare(first,{**second,"bomb_cut":.3},post=True),0)


class BudgetTests(TestCase):
    def run_search(self, deadline, **context):
        hand = "C4 S4 D5 H5 C7".split()
        req = dict(stage="DEBUG",game_no=10,seq=1,seat="S",hand=hand,current_trick=[],finished=[])
        options = [(play("C4 S4"),.8),(play("D5 H5"),.7),(play("C7"),.6)]
        trace = {}
        counts = dict(S=5,E=4,N=3,W=4)
        stock = Counter("D6 S6 H6 C6 CA DJ D8 D9 H9 S10 H10".split())
        with patch("mc_search.public_remainder",return_value=(counts,stock)):
            result = monte_carlo_move({**req,**context}, [], options, options[0][0].response(),
                                      deadline,CounterChoices(),ReserveModel(),trace)
        return result, trace.get("monte_carlo")

    def test_insufficient_budget_before_any_sampling(self):
        with patch("mc_search.simulate") as run:
            action,info = self.run_search(monotonic()+.085)
            self.assertIsNone(action)
            self.assertEqual(info["status"],"budget")
            self.assertEqual(self.run_search(float("inf"),seq=3),(None,None))
            self.assertEqual(self.run_search(float("inf"),stage="CHECK"),(None,None))
            run.assert_not_called()

    def test_partial_or_timed_out_samples_never_override(self):
        with patch("mc_search.simulate",side_effect=[TimeoutError(),dict(samples=1,outcomes=[row()])]):
            for _ in range(2):
                action,info = self.run_search(float("inf"))
                self.assertIsNone(action)
                self.assertEqual(info["status"],"timeout")
                self.assertFalse(info["candidates"])
                self.assertEqual(info["samples"],0)
                self.assertEqual(info["original"],info["selected"])

    def test_trace_reports_averages_without_sampled_hands(self):
        action,info = self.run_search(float("inf"))
        self.assertEqual(info["status"],"complete")
        self.assertEqual((len(info["candidates"]),info["samples"]),(3,32))
        for r in info["candidates"]:
            self.assertLessEqual(r["sweep"],r["head"])
            self.assertLessEqual(r["head"]+r["swept"],1)
            self.assertLessEqual(r["head"],r["points"])
            self.assertLessEqual(r["points"],3*r["head"]+.00001)
        text = "\n".join(mc_details({**info,"private":"secret"}))
        self.assertIn("预期积分",text)
        self.assertIn("被双下",text)
        self.assertNotIn("secret",text)
        self.assertNotIn("S10",text)

    def test_secondary_timeout_discards_primary_winner(self):
        with patch("mc_search._compare",return_value=1), \
                patch("mc_search.simulate",side_effect=[self._first_batch(),TimeoutError()]) as run:
            action,info = self.run_search(float("inf"))
        self.assertIsNone(action)
        self.assertEqual((info["status"],info["changed"],info["samples"]),("timeout",False,0))
        self.assertEqual(info["candidates"],[])
        self.assertEqual(run.call_count,2)
        self.assertTrue(run.call_args.kwargs["stress"])
        self.assertEqual(run.call_args.args[2],run.call_args_list[0].args[2][:2])
        self.assertEqual(run.call_args.args[3],run.call_args_list[0].args[3])

    @staticmethod
    def _first_batch():
        stats = dict(head=16,points=30,against=30,sweep=4,swept=4,bomb_cut=0,plain_cut=8,
                     enemy_exit=0,control=21,head_gained=0,head_lost=0,points_better=0,points_worse=0)
        return dict(samples=32,unique_deals=32,outcomes=[dict(stats) for _ in range(3)])

    def test_confirmation_tie_is_visible_in_log_and_keeps_the_network(self):
        confirmation = dict(samples=16,unique_deals=16,outcomes=[
            dict(head=4,points=4,against=24,swept=4,enemy_exit=0,control=16,bomb_cut=0) for _ in range(2)])
        with patch("mc_search._compare",return_value=1), \
                patch("mc_search.simulate",side_effect=[self._first_batch(),confirmation]):
            action,info = self.run_search(float("inf"))
        self.assertIsNone(action)
        self.assertFalse(info["confirmation"]["supported"])
        self.assertEqual(info["selected"],info["original"])
        self.assertEqual(info["candidates"][1]["reason"],"sensitive")
        self.assertIn("保炸打法复核","\n".join(mc_details(info)))
