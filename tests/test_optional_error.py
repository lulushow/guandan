"""A fault in an optional layer must cost that layer only, not the whole move.

Before this guard any exception above the model ranking reached Agent.act,
which answers with the smallest single (or a pass).
"""
import logging
import unittest
from unittest.mock import patch

import danlm_policy
from agent import Agent
from rules import fallback, table_target, validate


def request(seq, hand, rows=(), seat="S", finished=()):
    order = "SENW"
    start = order.index(seat) + 1
    others = (order * 2)[start:start + 3]
    trick = [{"seat": player, "action": "pass", "cards": None, "card_type": None} for player in others]
    for player, cards, kind in rows:
        trick[others.index(player)] = {"seat": player, "action": "play", "cards": cards, "card_type": kind,
                                       "wildcard": {}}
    return {"round": 0, "stage": "DEBUG", "game_no": 900, "seq": seq, "seat": seat, "hand": hand,
            "current_trick": trick, "finished": list(finished), "level": "2"}


OPENING = ["RJ", "BJ", "S2", "SA", "HA", "DA", "CA", "SK", "HK", "SQ", "HQ", "DQ", "SJ", "S10", "H10",
           "S9", "S8", "H8", "D8", "S7", "S6", "H6", "S5", "S4", "H4", "S3", "H3"]
LAYERS = ("record_bombs", "bomb_timing", "cooperate", "plan_play", "next_opponent", "reduce_head_threat",
          "proven_first_play", "continue_lead", "compare_ordinary", "monte_carlo_move", "review_lead",
          "review_handoff")


def boom(*args, **kwargs):
    raise RuntimeError("injected")


def plain_agent():
    """Model ranking only: every optional switch off."""
    agent = Agent(.85, "danlm")
    for name in vars(agent.model):
        if name.startswith("optimize_") or name == "two_stage":
            setattr(agent.model, name, False)
    return agent


class OptionalErrorTests(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)  # the guard logs every injected traceback
        self.addCleanup(logging.disable, logging.NOTSET)

    def test_a_failing_layer_falls_back_to_the_model_choice(self):
        req = request(1, OPENING)
        expected = plain_agent().act(req, {})
        self.assertNotEqual(expected, fallback(req["hand"], None))
        reached = []
        for name in LAYERS:
            with self.subTest(layer=name):
                agent = Agent(.85, "danlm")
                trace = {}
                with patch.object(danlm_policy, name, boom):
                    response = agent.act(req, trace)
                reason = trace.get("fallback_reason")
                if reason is None:
                    continue  # this layer is not reached from an opening lead
                reached.append(name)
                self.assertEqual(reason, "optional_error:RuntimeError")
                self.assertTrue(trace["optional_error"].endswith(tuple("0123456789")), trace["optional_error"])
                self.assertIn(":boom:", trace["optional_error"])
                self.assertEqual(response, expected)
                self.assertIsNone(validate(req["hand"], response, table_target(req["current_trick"])[0]))
        self.assertIn("record_bombs", reached)

    def test_statistics_failure_does_not_reach_the_safe_fallback(self):
        req = request(1, OPENING)
        expected = plain_agent().act(req, {})
        agent = Agent(.85, "danlm")
        trace = {}
        with patch.object(danlm_policy.OpponentModel, "update", boom):
            response = agent.act(req, trace)
        self.assertEqual(trace.get("fallback_reason"), "optional_error:RuntimeError")
        self.assertEqual(response, expected)

    def test_a_model_failure_still_fails_closed(self):
        req = request(1, OPENING)
        agent = Agent(.85, "danlm")
        trace = {}
        with patch.object(danlm_policy, "decision_feats", boom):
            response = agent.act(req, trace)
        self.assertEqual(trace.get("fallback_reason"), "policy_error:RuntimeError")
        self.assertEqual(response, fallback(req["hand"], None))

    def test_normal_decisions_carry_no_fault_marker(self):
        req = request(1, OPENING)
        trace = {}
        Agent(.85, "danlm").act(req, trace)
        self.assertNotIn("optional_error", trace)
        self.assertIsNone(trace.get("fallback_reason"))


if __name__ == "__main__":
    unittest.main()
