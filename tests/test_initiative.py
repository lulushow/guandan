from collections import Counter
from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bomb_timing import _late_counter, bomb_timing
from counter_model import CounterChoices, CounterRisk, _COPIES, _strongest
from danlm_history import Event
from headrace import _threats
from initiative import continue_lead, follow_up, ordinary_reply
from opponent_model import Frequencies
from rules import DECK, beats, classify, generate


PASS = {"action": "pass"}
INF = float("inf")
FOUR = classify("SQ HQ DQ CQ".split())


def prospect(tail, pool="S4 D5 C6 H7 D8 C10"):
    hand = [*FOUR.cards, *tail.split()]
    req = dict(seat="S", stage="R1", game_no=1, hand=hand)
    unseen = Counter(pool.split())
    counts = dict(S=len(hand), E=unseen.total()-2, N=1, W=1)
    model = CounterRisk(CounterChoices(), req, counts, unseen)
    return follow_up(req, FOUR, model.estimate(FOUR), model,
                     _threats(unseen, counts["E"]), INF)


class InitiativeTests(unittest.TestCase):
    def test_late_bomb_can_break_chain_despite_being_below_the_first_bomb(self):
        threats = _threats(Counter("S7 D7 H7 C7 H9".split()), 5)
        follow = dict(bonus=.05, next_play=classify(["DA", "SA"]).response())
        self.assertTrue(_late_counter(follow, threats, [5, 8]))
        self.assertFalse(_late_counter(follow, threats, [6, 8]))
        self.assertFalse(_late_counter(dict(follow, next_play=FOUR.response()), threats, [5, 8]))

    def test_regained_lead_recomputes_risk_after_passes(self):
        hand = ["SA", "D3", "C3"]
        req = dict(hand=hand, finished=[], current_trick=[], seat="S", stage="DEBUG", game_no=1, seq=5)
        events = [Event("S", FOUR.response(), False)] + [Event(s, PASS, False) for s in "ENW"]
        high, low = classify(["SA"]), classify(["C3","D3"])
        pool = Counter("S4 H4 C4 D4 S5 H5 C6 H7 D8 D9 C10 SJ".split())
        with patch("initiative.public_remainder", return_value=(dict(S=3, E=4, N=4, W=4), pool)):
            trace = {}
            result = continue_lead(req, events, [(low,.21), (high,.20)], low.response(), INF,
                                   trace, choices=CounterChoices())
            self.assertEqual(result, high.response())
            self.assertEqual(trace["initiative"]["second"], low.response())
            self.assertGreater(trace["initiative"]["safe_rate"], .7)
            self.assertIsNone(continue_lead(req, events, [(low,.41), (high,.20)], low.response(),
                                            INF, choices=CounterChoices()))

    def test_hidden_hand_responses_match_legal_actions(self):
        rng = Random(601)
        targets = [classify(cards.split()) for cards in (
            "S10", "S2", "BJ", "S9 D9", "CA DA", "D5 S5 H5", "S6 H6 D6 C3 D3",
            "SA D2 H3 C4 D5", "S9 H10 SJ CQ DK", "S4 D4 H5 D5 C6 C6",
            "C3 D3 S3 D4 S4 H4")]
        hands = [rng.sample(DECK, rng.randint(3, 17)) for _ in range(75)]
        hands += [h.split() for h in ("H2 H2 S10 SJ DQ", "SA H2 H2 RJ RJ",
                  "C6 C6 S6 H2 S7 S7", "CA CA DA H2 H2", "S10 SJ SQ SK SA", "RJ H2")]
        for hand in hands:
            bits = sum(sum(_COPIES[c][:n]) for c, n in Counter(hand).items())
            replies = generate(hand, variants=None)
            for target in targets:
                # A same-suit straight is already covered by the bomb test.
                blocked = _strongest(bits)[0] > 1 or ordinary_reply(bits, target)
                self.assertEqual(blocked, any(beats(m, target) for m in replies), (hand, target))

    def test_one_two_three_turn_plans_and_no_short_plan(self):
        one = prospect("S3 C3")
        self.assertEqual((one["turns"], one["lead"], one["continuation"], one["bonus"]), (1, 1., 1., 0.))
        two = prospect("RJ S3 C3")
        self.assertEqual((two["turns"], two["continuation"], two["bonus"]), (2, 1., .07))
        three = prospect("RJ SA S3 C3")
        self.assertEqual((three["turns"], three["continuation"], three["bonus"]), (3, 1., .035))
        self.assertEqual(prospect("S3 C5 D7 H9")["route"], "no_short_line")
        self.assertIsNone(prospect("S3 C5 D7 H9 H10 SJ SK CA DA SA S8 C8 H8 H4 S5")["continuation"])

    def test_weak_lead_and_bomb_held_back_on_first_trick(self):
        weak = prospect("S3 C5")
        self.assertEqual((weak["lead"], weak["continuation"], weak["bonus"]), (1., 0., 0.))
        risk = prospect("RJ S3 C3", "CK SK HK DK CK SK")
        self.assertEqual(risk["lead"], .5)
        self.assertEqual(risk["continuation"], 0.)

    def test_three_turn_proof_requires_own_bomb_and_three_passes(self):
        hand = ["RJ", "SA", "S3"]
        req = dict(hand=hand, finished=[], current_trick=[], seat="S")
        events = [Event("S", FOUR.response(), False)] + [Event(s, PASS, False) for s in "ENW"]
        scored = [(classify([c]), q) for c, q in zip(hand, (.2, .1, .3))]
        best = scored[-1][0].response()
        trace = {}
        with patch("initiative.public_remainder", return_value=(
                dict(S=3, E=2, N=2, W=2), Counter("S4 D5 C6 H7 D8 C10".split()))):
            result = continue_lead(req, events, scored, best, INF, trace)
            self.assertEqual(result["cards"], ["RJ"])
            self.assertEqual(trace["initiative"]["second"]["cards"], ["SA"])
            self.assertIsNone(continue_lead(req, events, scored, best, 0))
            self.assertIsNone(continue_lead(req, events[:-1], scored, best, INF))
            events[0] = Event("S", best, False)
            self.assertIsNone(continue_lead(req, events, scored, best, INF))

    def test_wildcard_chain_cannot_be_rewarded_for_breaking_bigger_bomb(self):
        # Spending H2 on a small bomb would destroy the four twos.
        low = classify("S3 H3 D3 H2".split(), {"H2":"C3"})
        bigger = classify("C2 D2 H2 H2".split())
        hand = "H2 H2 D2 C2 SA CA CA H9 C9 H6 D6 S3 H3 D3".split()
        req = dict(seat="N", stage="R1", seq=1, game_no=1, hand=hand, finished=[])
        counts = dict(N=14, S=4, E=4, W=4)
        model = SimpleNamespace(counts=counts, owner="E", stats=Frequencies(), prior_games=0)
        pool = Counter("H4 S5 C6 S7 D8 S9 H10 DJ DQ SK H5 C7".split())
        with patch("bomb_timing.public_remainder", return_value=(counts, pool)):
            for q, guard in ((.19, "stronger_reserve"), (-.41, "q_gap")):
                trace = {}
                result = bomb_timing(req, [], model, [(None, .2), (low, q), (bigger, -.6)], PASS,
                                     INF, trace, choices=CounterChoices(), control=True)
                self.assertIsNone(result)
                self.assertEqual(trace["bomb_timing"]["follow"]["guard"], guard)
                self.assertGreater(trace["bomb_timing"]["follow"]["bonus"], 0)
                self.assertEqual(trace["bomb_timing"]["adjustment"], 0)
