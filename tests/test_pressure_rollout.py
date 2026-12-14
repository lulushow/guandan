"""Attribution of ordinary leads, replies and intentional passes in paired trials."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from chain_risk import make_risk
from counter_model import CounterChoices
from head_rollout import PAIRS, _race, paired_head, paired_pressure
from reserve_model import ReserveModel
from rules import classify, generate


INF = float("inf")


def race(south, east, north, west, choice, target=None, owner=None):
    hands = dict(zip("SENW", (h.split() for h in (south, east, north, west))))
    menus = {s: generate(hand) for s, hand in hands.items()}
    stats = Counter()
    won, _ = _race("S", hands, menus, classify(target.split()) if target else None, owner,
                   classify(choice.split()) if choice else None, INF, pressure=stats)
    return won, stats


class TrickTests(unittest.TestCase):
    def test_hold_removes_team_counters_but_preserves_finish(self):
        for south, north in (("RJ C3", "S8 C8 H8 D8 C4"), ("RJ S8 C8 H8 D8 C4", "C3"),
                             ("RJ C3", "S8 C8 H8 D8")):
            hands = dict(S=south.split(), E="S7 H7 C7 D7 S3".split(), N=north.split(), W=["D9"])
            menus = {s:generate(hand) for s,hand in hands.items()}
            args = ("S", hands, menus, None, None, classify(["RJ"]), INF)
            self.assertTrue(_race(*args)[0])
            self.assertEqual(_race(*args,hold_test=True)[0], len(hands["N"]) == 4)

    def test_hold_allows_the_root_counter_and_expires_on_the_next_free_lead(self):
        hands = dict(S="S8 C8 H8 D8 C4".split(), E=["D6"], N=["D3"], W=["D4"])
        menus = {s:generate(hand) for s,hand in hands.items()}
        self.assertTrue(_race("S",hands,menus,classify("S7 C7 H7 D7".split()),"W",
                              classify(hands["S"][:4]), INF, hold_test=True)[0])
        hands = dict(S="RJ D4 D5".split(), E="S7 H7 C7 D7 S3".split(),
                     N="S8 C8 H8 D8 D3".split(), W=["C3"])
        menus = {s:generate(hand) for s,hand in hands.items()}
        model = SimpleNamespace(enemies=("E","W"), profile=ReserveModel(), choices=CounterChoices())
        model.choices.prepare("R1",1)
        # East passes on RJ, bombs on South's next free lead. North may now counter.
        won, _ = _race("S",hands,menus,None,None,classify(["RJ"]),INF,hold_test=True,
                       model=model,draws=[0.,.99]+[0.]*30)
        self.assertTrue(won)

    def test_free_lead_before_loss_does_not_attribute_the_next_trick(self):
        won, stats = race("RJ D3 D4", "S6", "S5", "S8", "RJ")
        self.assertFalse(won)
        self.assertEqual((stats["free_lead"], stats["team_lead"], stats["next_free"]), (1, 1, 1))
        self.assertEqual((stats["first_plain"], stats["early_loss"]), (0, 0))

    def test_partner_can_finish_with_the_first_reply(self):
        won, stats = race("S6 D3", "C4", "C7", "C8", "S6")
        self.assertTrue(won)
        self.assertEqual((stats["first_partner"], stats["early_win"], stats["mate_first"]), (1, 1, 1))
        self.assertEqual((stats["team_lead"], stats["next_free"], stats["plain_retake"]), (1, 0, 0))

    def test_ordinary_capture_and_recapture_by_our_high_single(self):
        won, stats = race("S9 C3", "C4 D5", "D3", "S4", "C3")
        self.assertTrue(won)
        self.assertEqual((stats["first_plain"], stats["plain_retake"], stats["early_win"]), (1, 1, 1))
        self.assertEqual((stats["team_bomb"], stats["enemy_bomb"]), (0, 0))
        _, stats = race("S9 C3", "C4 D5", "D8 C8 H8 S8", "S4", "C3")
        self.assertEqual((stats["first_plain"], stats["plain_retake"], stats["team_bomb"]), (1, 0, 1))

    def test_bomb_can_be_unsafe_or_give_partner_first(self):
        won, stats = race("RJ C3", "S7 H7 C7 D7", "C8", "D9", "RJ")
        self.assertFalse(won)
        self.assertEqual((stats["first_bomb"], stats["first_bomb_exit"], stats["early_loss"]), (1, 1, 1))
        self.assertEqual((stats["bomb_exit"], stats["first_bomb_first"], stats["team_lead"]), (1, 0, 0))
        won, stats = race("RJ C3", "S7 H7 C7 D7 S3", "D8 H8 C8 S8", "D9", "RJ")
        self.assertTrue(won)
        self.assertEqual((stats["first_bomb"], stats["first_bomb_retake"], stats["bomb_retake"]), (1, 1, 1))
        self.assertEqual((stats["first_bomb_first"], stats["bomb_first"], stats["team_bomb"]), (1, 1, 1))

    def test_later_bomb_does_not_turn_a_plain_first_reply_into_a_direct_bomb(self):
        won, stats = race("D9 C3", "C4 D5", "C8 D3", "S6 C6 D6 H6", "C3")
        self.assertFalse(won)
        self.assertEqual((stats["first_plain"], stats["first_bomb"], stats["first_bomb_exit"]), (1, 0, 0))
        self.assertEqual((stats["enemy_bomb"], stats["bomb_exit"], stats["early_loss"]), (1, 1, 1))

    def test_passing_to_owner_or_opponent_is_not_a_lead(self):
        won, stats = race("C6 S7", "D4", "D9", "S4", None, "RJ", "N")
        self.assertTrue(won)
        self.assertEqual((stats["next_free"], stats["team_lead"], stats["early_win"]), (1, 1, 0))
        won, stats = race("C6 S7", "SA", "D9", "S4", None, "C3", "W")
        self.assertFalse(won)
        self.assertEqual(stats["early_loss"], 1)
        self.assertFalse(any(stats[k] for k in ("first_plain", "first_bomb", "first_partner", "free_lead")))


class PairedPressureTests(unittest.TestCase):
    def setUp(self):
        self.req = dict(seat="S", stage="R1", game_no=1, hand="S4 D5 SA CA".split(),
                        current_trick=[dict(classify(["C3"]).response(), seat="W")])
        self.model = make_risk(CounterChoices(), self.req, dict(S=4,E=5,N=4,W=5),
                               Counter("C4 C4 H4 D4 H5 D6 S7 H7 CQ D8 S8 C9 DJ SQ".split()),
                               [], ReserveModel())
        self.candidate = classify(["SA"])

    def test_same_deal_and_random_draws_for_both_branches(self):
        with patch("head_rollout._race", wraps=_race) as play:
            result = paired_pressure(self.req, self.model, self.candidate, None, INF)
        self.assertEqual(play.call_count, 2 * PAIRS)
        for a, b in zip(play.call_args_list[::2], play.call_args_list[1::2]):
            self.assertIs(a.args[1], b.args[1])
            self.assertIs(a.kwargs["draws"], b.kwargs["draws"])
            self.assertIsNot(a.kwargs["pressure"], b.kwargs["pressure"])
        keys = ("first_plain", "first_bomb", "first_partner", "free_lead")
        self.assertEqual(sum(result["candidate"][k] for k in keys), PAIRS)
        self.assertEqual(sum(result["alternative"][k] for k in keys), 0)
        for side in ("candidate", "alternative"):
            metrics = result[side]
            self.assertEqual(metrics["early_win"] + metrics["next_free"], metrics["team_lead"])
            self.assertLessEqual(metrics["team_lead"] + metrics["early_loss"], PAIRS)

    def test_trial_has_the_same_head_outcomes_as_the_legacy_race(self):
        alternative = classify(["D5"])
        legacy = paired_head(self.req, self.model, self.candidate, alternative, None, INF)
        result = paired_pressure(self.req, self.model, self.candidate, alternative, INF)
        for key in ("pairs", "unique_deals", "candidate_first", "alternative_first", "gained",
                    "lost", "head_delta", "adjustment"):
            self.assertEqual(legacy[key],result[key])
        self.assertNotIn("candidate",legacy)
        self.assertNotIn("alternative",legacy)
        same = paired_pressure(self.req, self.model, self.candidate, self.candidate, INF)
        self.assertEqual(same["candidate"], same["alternative"])
        self.assertEqual((same["gained"], same["lost"]), (0, 0))

    def test_timeout_cannot_return_a_partial_trial(self):
        with self.assertRaises(TimeoutError):
            paired_pressure(self.req, self.model, self.candidate, None, 0.)

    def test_hold_test_reuses_draws_and_replays_both_roots(self):
        seen = []
        def run(*args, pressure=None, hold_test=False, draws, **kwargs):
            seen.append((args[1], args[5], draws, hold_test))
            if pressure is not None:
                pressure["team_bomb"] += 1
            return (args[5] == self.candidate) != hold_test, False
        with patch("head_rollout._race",side_effect=run):
            result = paired_pressure(self.req,self.model,self.candidate,None,INF,hold_test=True)
        self.assertEqual(len(seen),4*PAIRS)
        for i in range(0,len(seen),4):
            group = seen[i:i+4]
            self.assertEqual([row[1] for row in group],[self.candidate,None]*2)
            self.assertEqual([row[3] for row in group],[False,False,True,True])
            self.assertTrue(all(row[0] is group[0][0] and row[2] is group[0][2] for row in group))
        self.assertEqual((result["gained"],result["lost"]),(PAIRS,0))
        self.assertEqual((result["held_gained"],result["held_lost"]),(0,PAIRS))
        self.assertEqual((result["held_candidate_first"],result["held_alternative_first"]),(0,PAIRS))

    def test_hold_test_does_not_rerun_equal_branches_or_return_partial_votes(self):
        def run(*args, pressure=None, hold_test=False, **kwargs):
            if hold_test:
                raise TimeoutError
            if args[5] is None:
                pressure["team_bomb"] += 1
            return True,False
        with patch("head_rollout._race",side_effect=run) as play:
            result = paired_pressure(self.req,self.model,self.candidate,self.candidate,INF,hold_test=True)
            self.assertEqual(play.call_count,2*PAIRS)
            self.assertEqual(result["held_candidate_first"],PAIRS)
            with self.assertRaises(TimeoutError):
                paired_pressure(self.req,self.model,self.candidate,None,INF,hold_test=True)
