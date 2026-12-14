"""Forecasts share a weighted posterior and score the adjacent reply only."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from review import team_hidden as audit
from rules import CODES, classify


class HiddenReplyTests(TestCase):
    def test_forced_pass_and_immediate_exits_override_the_models(self):
        for hand, rates in [(["S3", "C3"], (1., 0., 0.)), (["D5"], (0., 1., 0.)),
                            (["D5", "C5", "H5", "S5"], (0., 0., 1.))]:
            self.assertEqual(audit.probabilities(hand, classify(["S4"]), 3, None, None), (rates, rates))

    def test_weighted_second_enemy_is_the_immediate_neighbor_of_north(self):
        low, high = (1 << CODES.index(c) for c in ("S3", "S5"))
        allocations = [(low, high, 3.), (high, low, 1.)] * 64
        risk = SimpleNamespace(enemies=("E", "W"), first=1, allocations=allocations,
                               scenarios=lambda: ((None, item) for item in allocations))
        req = dict(hand=["S4", "D9"], finished=[], seat="N", game_no=1, seq=1)
        with patch.object(audit, "make_risk", return_value=risk), \
                patch.object(audit, "public_remainder", return_value=({}, {})):
            result = audit.forecast(req, [], classify(["S4"]), SimpleNamespace(choices=None, profile=None), None)
        self.assertEqual(result["next_seat"], "W")
        self.assertEqual(result["old"], [.25, .75, 0.])
        self.assertEqual(result["new"], [.25, .75, 0.])

    def test_pass_is_an_outcome_even_if_a_later_opponent_bombs(self):
        rows = [dict(step=1, next_seat="E", old=[1., 0., 0.], new=[.5, .5, 0.])]
        audit.attach(rows, [{}, dict(seq=2, seat="E", action="pass"), {}, dict(seq=4, seat="W", action="play")])
        self.assertEqual(rows[0]["actual"], "pass")
        self.assertEqual(audit.metrics(rows)["new"]["brier"], .5)

    def test_future_actions_do_not_enter_a_forecast(self):
        action = dict(seq=1, seat="S", action="play", cards=["S4"], cardType="SINGLE",
                      handCountAfter=dict(S=26, E=27, N=27, W=27))
        unseen_reply = dict(seq=2, seat="E", handCountAfter=dict(S=26, E=0, N=27, W=27))
        with patch.object(audit, "forecast", side_effect=lambda req, events, *_: (req, len(events))):
            row, = audit.forecasts("S", ["S4", "C5"], 5, [action, unseen_reply], None, None)
        self.assertEqual(row[1], 0)
        self.assertEqual(row[0]["hand"], ["S4", "C5"])
