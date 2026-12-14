"""Atomic, nested rollout batches and independent evidence for changing moves."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from chain_risk import make_risk
from counter_model import CounterChoices
from mc_rollout import _extend_batch, _sample_order, simulate
from mc_search import _compare, _confirm, _paired_tail, _verify_choices, monte_carlo_move
from reserve_model import ReserveModel
from review.replay_mc import complete_batch
from rollout_opponent import RolloutOpponent
from rules import classify


def position():
    req = dict(stage="DEBUG", game_no=17, seat="S", hand="C4 S4 D5 H5 C7".split(),
               current_trick=[], seq=1, finished=[])
    counts = dict(S=5, E=4, N=3, W=4)
    pool = Counter("D6 S6 H6 C6 CA DJ D8 D9 H9 S10 H10".split())
    moves = [classify(cards.split()) for cards in ("C4 S4", "D5 H5", "C7")]
    return req, counts, pool, moves


class Batches(TestCase):
    def test_early_stop_spans_the_whole_distribution(self):
        for n, sizes in ((8, [8]), (12, [12]), (16, [8, 16]), (24, [12, 24]), (32, [8, 16, 32])):
            for seed in range(16):
                seen = []
                batches = list(_sample_order(n, seed))
                self.assertEqual(len(batches), len(sizes))
                for batch, size in zip(batches, sizes):
                    seen.extend(batch)
                    self.assertEqual(len(seen), size)
                    self.assertEqual(sorted(i // (n // size) for i in seen), list(range(size)))

    def test_full_run_matches_legacy_with_same_random_draws(self):
        req, counts, pool, moves = position()
        model = make_risk(CounterChoices(), req, counts, pool, [], ReserveModel())
        for n in (8, 12, 16, 24, 32):
            budget = {}
            a = simulate(req, model, moves, float("inf"), n, team_model=RolloutOpponent())
            b = simulate(req, model, moves, float("inf"), n, team_model=RolloutOpponent(),
                         adaptive=budget)
            self.assertEqual(a, b)
            self.assertTrue(complete_batch(dict(b, requested=n, adaptive=budget)))

    def test_downshift_before_deadline_keeps_equal_action_counts(self):
        self.assertTrue(_extend_batch(.03, 8, .2, 3))
        self.assertFalse(_extend_batch(.09, 8, .14, 3))
        req, counts, pool, moves = position()
        model = make_risk(CounterChoices(), req, counts, pool, [], ReserveModel())
        budget = {}
        with patch("mc_rollout._extend_batch", return_value=False), \
             patch("mc_rollout._play", return_value=(2, False, False, False, True)) as play:
            result = simulate(req, model, moves, float("inf"), 32, adaptive=budget)
        self.assertEqual(play.call_count, len(moves)*8)
        self.assertEqual([x["points"] for x in result["outcomes"]], [16]*len(moves))
        self.assertEqual(budget, dict(reduced=True, batches=[8]))
        report = dict(result, requested=32, adaptive=budget)
        self.assertTrue(complete_batch(report))
        self.assertFalse(complete_batch(dict(report, samples=7)))
        self.assertFalse(complete_batch(dict(report, adaptive={})))

    def search(self):
        req, counts, pool, moves = position()
        trace = {}
        with patch("mc_search.public_remainder", return_value=(counts, pool)):
            choice = monte_carlo_move(req, [], list(zip(moves, (.9, .8, .7))), moves[0].response(),
                                      float("inf"), CounterChoices(), ReserveModel(), trace,
                                      team_model=RolloutOpponent(), enhanced=True)
        return choice, trace["monte_carlo"]

    def test_search_accepts_complete_early_batch_only(self):
        with patch("mc_rollout._extend_batch", return_value=False):
            _, trace = self.search()
        self.assertEqual((trace["status"], trace["samples"], trace["requested"]), ("complete", 8, 32))
        self.assertEqual(trace["adaptive"]["cap_ms"], 280)
        self.assertTrue(complete_batch(trace))
        with patch("mc_search.simulate", return_value=dict(samples=8, outcomes=[{}]*3)):
            move, trace = self.search()
        self.assertIsNone(move)
        self.assertEqual(trace["status"], "timeout")

    def test_incomplete_second_batch_and_failed_verification_never_change_move(self):
        with patch("mc_rollout._play", side_effect=[(1, False, False, False, True)]*25 + [TimeoutError]):
            move, info = self.search()
        self.assertIsNone(move)
        self.assertEqual(info["adaptive"]["batches"], [8])
        self.assertEqual((info["samples"], info["status"]), (0, "timeout"))
        with patch("mc_search._compare", return_value=1), \
             patch("mc_search.simulate", side_effect=lambda *a, **kw: self.verify(*a, **kw)):
            move, info = self.search()
        self.assertIsNone(move)
        self.assertNotIn("confirmation", info)
        self.assertEqual(info["status"], "timeout")

    @staticmethod
    def verify(*args, **kwargs):
        if kwargs.get("stress"):
            raise TimeoutError
        return simulate(*args, **kwargs)


class PairedEvidence(TestCase):
    def choose(self, enhanced=True, unique=32, **change):
        a = dict(q=.8, kind="PAIR", main=7, head=.25, points=.5, against=1.5, sweep=.1,
                 swept=.25, control=.4, bomb_cut=.1, enemy_exit=0., head_gained=0,
                 head_lost=0, points_better=0, points_worse=0, continuation=.3,
                 plain_chain=.2, plain_retake=.1, single_exit=0., next_exit=0.)
        b = dict(a, q=.05, head=.4375, head_gained=6, points=.6875, against=1.3125,
                 points_better=6)
        b.update(change)
        return _compare([a, b], [a, b], mode="endgame", one=False, post=False, high=15,
                        threat=None, samples=32, enhanced=enhanced, unique_deals=unique)

    def test_strong_finish_reduces_q_penalty_but_not_public_threat_guards(self):
        self.assertEqual(_paired_tail(5, 0), 1/32)
        self.assertEqual(_paired_tail(0, 0), 1.)
        self.assertEqual(self.choose(enhanced=False), 0)
        self.assertEqual(self.choose(), 1)
        self.assertEqual(self.choose(unique=1), 0)
        self.assertEqual(self.choose(guard="weak_retake"), 1)
        for why in ("keep_reserve", "keep_partner", "keep_cover", "break_chain", "slow_bomb"):
            self.assertEqual(self.choose(guard=why), 0)
        self.assertEqual(self.choose(short_tail=False), 0)
        self.assertEqual(self.choose(single_exit=.05), 0)
        self.assertEqual(self.choose(against=1.9, q=.8), 0)

    def test_confirm_tie_needs_strong_prior_and_safe_independent_sample(self):
        a = dict(head=6, points=10, against=13, swept=2, control=7, continuation=5,
                 bomb_cut=2, enemy_exit=0, single_exit=0)
        def check(strong=True, unique=14, **change):
            result = dict(outcomes=[a, dict(a, **change)], samples=16, unique_deals=unique)
            return _confirm(result, False, False, strong=strong)
        self.assertTrue(check())
        self.assertFalse(check(strong=False))
        self.assertFalse(check(unique=1))
        for change in (dict(head=5, points=13), dict(against=14), dict(control=6),
                       dict(bomb_cut=3), dict(continuation=4), dict(single_exit=1)):
            self.assertFalse(check(**change))

    def test_finalists_must_beat_each_other_on_the_same_deals(self):
        base = dict(head=7, points=12, against=14, swept=1, control=8, continuation=6,
                    bomb_cut=2, enemy_exit=0, single_exit=0)
        prior = dict(base, head=9, points=16, against=10)
        win = dict(prior, head=10, points=18, against=9)
        lose = dict(prior, head=8, points=15, against=11)
        for main, stress, expected in ((lose, win, 2), (win, lose, 2), (win, win, 1),
                                       (win, dict(win, head=4), 2), (prior, prior, 2)):
            rows = [dict(action=str(i), reason="supported") for i in range(3)]
            check = dict(samples=16, unique_deals=16, outcomes=[base, stress, prior])
            index, info = _verify_choices(rows, [base, main, prior], check, [1, 2],
                                          "endgame", False, False)
            self.assertEqual(index, expected)
            self.assertEqual(info["action"], str(expected))
            self.assertEqual(info["outcomes"], [base, check["outcomes"][expected]])
            self.assertEqual(info["comparison"]["stress"]["head"], stress["head"] - prior["head"])

    def test_weak_retake_needs_second_policy_to_improve_head_too(self):
        base = dict(head=11, points=18, against=6, swept=0, control=10, continuation=5,
                    bomb_cut=2, enemy_exit=0, single_exit=0)
        rows = [dict(action="a"), dict(action="b", strong_finish=True, guard="weak_retake")]
        for heads, expected in ((11, 0), (12, 1)):
            stress = dict(samples=16, unique_deals=16, outcomes=[base, dict(base, head=heads, points=24)])
            index, info = _verify_choices(rows, [], stress, [1], "return_lead", False, False)
            self.assertEqual(index, expected)
            self.assertEqual(info["supported"], bool(expected))

    def test_bomb_losing_control_and_continuation_keeps_q_penalty(self):
        self.assertEqual(self.choose(kind="BOMB", control=.25, continuation=.15), 0)


class ServerSwitch(TestCase):
    def test_switch_is_independent_of_tail(self):
        import server
        for switch in (None, "on", "off"):
            argv = ["server.py", "--port", "8001"]
            if switch:
                argv.extend(["--phase2", switch])
            model = SimpleNamespace(opponents=SimpleNamespace())
            with patch("sys.argv", argv), patch.object(server, "Agent", return_value=SimpleNamespace(model=model)), \
                 patch.object(server, "ThreadingHTTPServer") as factory, patch("server.logging.basicConfig"):
                server.main()
            self.assertTrue(model.optimize_tail)
            self.assertIs(model.optimize_phase2, switch != "off")
            self.assertIs(factory.return_value.phase2, model.optimize_phase2)
