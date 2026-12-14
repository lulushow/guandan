"""Check the rank planner against legal physical moves and guard cases."""
from collections import Counter
from functools import lru_cache
from random import Random
import unittest
from unittest.mock import patch

from hand_plan import _mask, _plans, has_bomb, plan_play
from rules import DECK, classify, contains, generate, mask


def physical_plans(cards, moves):
    """Independent full suit enumeration for small hands, including both decks."""
    @lru_cache(maxsize=None)
    def solve(state):
        if not state:
            return 0, 0
        candidates = []
        for move in moves:
            if contains(state, move.bits):
                turns, singles = solve(state - move.bits)
                candidates.append((turns + 1, singles + (move.n == 1)))
        return min(candidates)

    return {m: solve(mask(cards) - m.bits) for m in moves}


def decide(cards, first, other, *, gap=.01, owner=None, enemy=9, mate=8, deadline=float("inf")):
    hand = cards.split()
    trick = [] if not owner else [dict(classify(["D3"]).response(), seat=owner)]
    req = dict(seat="S", seq=1, hand=hand, finished=[], current_trick=trick)
    first, other = classify(first.split()), classify(other.split())
    scored = [(first, 1.), (other, 1. - gap)]
    trace = {}
    sizes = dict(S=len(hand), E=enemy, N=mate, W=10)
    with patch("hand_plan.public_remainder", return_value=(sizes, Counter())):
        result = plan_play(req, [], scored, first.response(), deadline, trace)
    return result, trace


class HandPlanTests(unittest.TestCase):
    def test_retain_sets_sequences_and_full_house(self):
        for hand, first, other in [
            ("S3 H3 D4 S7 H7 D9 D10", "S3", "D4"),
            ("S3 D3 H3 S9 C9 C8 DQ", "S3", "C8"),
            ("S3 D3 H3 D4 S4 C4 S8 H9", "S3", "S8"),
            ("S3 D3 S4 H4 D5 C5 S8 HJ", "S3", "S8"),
            ("D4 H5 S6 C7 H8 C9 SA", "S6", "C9"),
        ]:
            with self.subTest(hand=hand):
                response, trace = decide(hand, first, other)
                self.assertEqual(response, classify([other]).response())
                plan = trace["hand_plan"]
                self.assertLess(plan["turns_after"], plan["turns_before"])
                self.assertLessEqual(plan["singles_after"], plan["singles_before"])

    def test_no_bomb_may_be_hidden_by_filtering_scored_actions(self):
        for extra in ("D4 D4 C4 H2", "C4 D4 H2 H2", "S5 S6 S7 S8 S9", "D10 DJ DQ H2 H2",
                      "HA H2 H3 H4 H5", "BJ RJ BJ RJ", "C3 D3 H3 S3"):
            hand = "S9 C9 HJ HK HK " + extra
            self.assertTrue(has_bomb(hand.split()))
            self.assertIsNone(decide(hand, "S9", "HJ")[0])
        self.assertFalse(has_bomb("H2 D4 H5 S6 C7 HQ".split()))

    def test_budget_and_partner_guards(self):
        example = ("D4 H5 S6 C7 H8 C9 SA", "S6", "C9")
        self.assertEqual(decide(*example, owner="W")[0], classify(["C9"]).response())
        for options in (dict(owner="N"), dict(enemy=3), dict(mate=1), dict(gap=.15), dict(deadline=0)):
            self.assertIsNone(decide(*example, **options)[0])
        with patch("hand_plan._NODE_LIMIT", 1):
            result, trace = decide(*example)
            self.assertIsNone(result)
            self.assertFalse(trace["hand_plan"]["complete"])
        with patch("hand_plan.perf_counter", side_effect=[0., .001, .02]):
            self.assertIsNone(decide(*example)[0])

    def test_decline_incomplete_history_pass_and_existing_override(self):
        hand = "D4 H5 S6 C7 H8 C9 SA".split()
        req = dict(seat="S", seq=2, hand=hand, finished=[], current_trick=[])
        broken, other = classify(["S6"]), classify(["C9"])
        scored = [(broken, 1.), (other, .995)]
        self.assertIsNone(plan_play(req, [], scored, broken.response(), float("inf")))
        req["seq"] = 1
        self.assertIsNone(plan_play(req, [], scored, broken.response(), float("inf")))
        self.assertIsNone(plan_play(req, [], scored, {"action": "pass"}, float("inf")))
        self.assertIsNone(plan_play(req, [], scored, other.response(), float("inf")))
        req["finished"] = [{"seat": "W", "rank": 1}]
        self.assertIsNone(plan_play(req, [], scored, broken.response(), float("inf")))

    def test_compare_with_full_physical_partitions(self):
        rng = Random(391251)
        hands = [rng.sample(DECK, rng.randrange(3, 11)) for _ in range(60)]
        hands += [s.split() for s in ("D4 H5 S6 C7 H2 HQ", "D6 C6 S8 D8 H2 BJ BJ",
                                      "C3 D3 C4 D4 C5 D5 H2", "H2 H2 BJ BJ S7 HQ")]
        for hand in hands:
            with self.subTest(hand=hand):
                moves = generate(hand, variants=None)
                self.assertEqual(has_bomb(hand), any(m.tier > 1 for m in moves))
                if not has_bomb(hand):
                    removals = {_mask(m.cards): m.n for m in moves}
                    plans, _ = _plans(hand, removals, float("inf"))
                    for move, outcome in physical_plans(hand, moves).items():
                        self.assertEqual(outcome, plans[_mask(move.cards)])
