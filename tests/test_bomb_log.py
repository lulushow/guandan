"""Bomb decision diagnostics and the two service trace levels, without a socket."""
from io import BytesIO
import json
import logging
import os
import sys
import unittest
from unittest.mock import Mock, patch

from bomb_log import record_bombs
from rules import classify
import server


PASS = {"action": "pass"}
FOUR = classify("C4 D4 H4 S4".split())
SINGLE = classify(["C4"])


def request(owner="W"):
    trick = [dict(PASS, seat=s) if s != owner else dict(classify(["D3"]).response(), seat=s)
             for s in "ENW"]
    return dict(stage="DEBUG", game_no=8, round=0, seq=13, seat="S", level="2",
                hand=[*FOUR.cards, "HK"], current_trick=trick, finished=[])


class BombLogTests(unittest.TestCase):
    def test_model_pass_groups_suit_variants_by_strength_and_keeps_best_q(self):
        req = request()
        req["hand"].append("C4")
        other = classify("C4 C4 D4 S4".split())
        trace = {}
        result = record_bombs(trace, req, [SINGLE, FOUR, other], True,
                              [.8, .2, .21, .35], PASS, True)
        self.assertIs(result, PASS)
        info = trace["bomb_decision"]
        self.assertEqual((info["outcome"], info["reason"], info["other"]), ("held", "q_gap", PASS))
        self.assertEqual((info["count"], info["scored"], info["strengths"], info["evaluated"]),
                         (2, 2, 1, 0))
        self.assertEqual(info["candidates"], [dict(action=other.response(), q=.35, gain=-.45)])

    def test_yielding_to_partner_and_awaiting_a_wind_are_distinct(self):
        req = request("N")
        for done, override, expected in [(False, None, "partner_on_top"),
                                         (True, None, "partner_out"),
                                         (False, "yield_partner", "yield_partner"),
                                         (True, "receive_wind", "receive_wind")]:
            with self.subTest(reason=expected):
                req["finished"] = [dict(seat="N", rank=1)] if done else []
                trace = {"override": {"reason": override}} if override else {}
                record_bombs(trace, req, [FOUR], True, [.4, .1], PASS, True)
                info = trace["bomb_decision"]
                self.assertEqual((info["owner"], info["reason"], info["outcome"]), ("N", expected, "held"))

    def test_adjusted_gain_and_follow_up_are_distinct_from_raw_q_gap(self):
        action = FOUR.response()
        next_play = classify(["HK"]).response()
        follow = dict(lead=.9234567, continuation=.71, turns=1, route="finish",
                      next_play=next_play, unused="not-for-compact-output")
        candidate = dict(action=action, q=.19, adjustment=.04, gain=.03,
                         risk=.0765433, follow=follow, reserve_guard=False)
        trace = dict(bomb_candidates=[candidate], bomb_timing=dict(adjustment=.04))
        self.assertIs(record_bombs(trace, request(), [FOUR], True, [.2, .19], action, True), action)
        self.assertNotIn("bomb_candidates", trace)
        info = trace["bomb_decision"]
        self.assertEqual((info["outcome"], info["reason"], info["evaluated"]), ("used", "adjusted_q", 1))
        row, = info["candidates"]
        self.assertAlmostEqual(row["q"] - info["other_q"], -.01)
        self.assertAlmostEqual(row["gain"], row["q"] + row["adjustment"] - info["other_q"])
        self.assertEqual((row["risk"], row["lead"], row["continuation"]), (.07654, .92346, .71))
        self.assertEqual((row["turns"], row["route"], row["next"]), (1, "finish", next_play))
        self.assertNotIn("follow", row)
        self.assertNotIn("unused", row)

    def test_splitting_on_a_free_lead_checks_remaining_physical_cards(self):
        req = request(None)
        for extra, expected in [([], "split"), (["C4"], "held"), (["H2"], "held")]:
            with self.subTest(extra=extra):
                trace = {}
                record_bombs(trace, dict(req, hand=req["hand"] + extra), [FOUR, SINGLE],
                             False, [.1, .12], SINGLE.response(), True)
                info = trace["bomb_decision"]
                self.assertEqual(info["outcome"], expected)
                self.assertEqual(info["other"], SINGLE.response())
                self.assertEqual(info["candidates"][0]["gain"], -.02)

    def test_missing_scores_are_not_reported_as_zero_or_invented_risks(self):
        for flag in ("truncated", "generation_budget_reached"):
            trace = {flag: True}
            record_bombs(trace, request(), [SINGLE, FOUR], True, [.5, .3], PASS, True)
            info = trace["bomb_decision"]
            self.assertEqual(info["reason"], "incomplete_scores")
            self.assertEqual((info["count"], info["scored"], info["candidates"]), (1, 0, []))
        trace = {"reason": "forced_finish"}
        req = dict(request(None), hand=list(FOUR.cards))
        record_bombs(trace, req, [SINGLE, FOUR], False, (), FOUR.response(), True)
        info = trace["bomb_decision"]
        self.assertEqual((info["outcome"], info["reason"]), ("used", "forced_finish"))
        self.assertIsNone(info["other_q"])
        self.assertEqual(info["candidates"], [])
        for complete, trace, reason in [(False, {}, "incomplete_history"),
                                         (True, {"counter_timeout": True}, "counter_timeout")]:
            record_bombs(trace, request(), [FOUR], True, [.3, .25], PASS, complete)
            self.assertEqual(trace["bomb_decision"]["reason"], reason)
            self.assertNotIn("risk", trace["bomb_decision"]["candidates"][0])

    def test_checks_and_plain_decisions_do_not_emit_bomb_diagnostics(self):
        for req, legal in [(dict(request(), stage="CHECK"), [FOUR]), (request(), [SINGLE])]:
            trace = {}
            self.assertIs(record_bombs(trace, req, legal, True, [.3, .2], PASS, True), PASS)
            self.assertEqual(trace, {})
        self.assertIs(record_bombs(None, request(), [FOUR], True, [.3, .2], PASS, True), PASS)


class ServiceTraceTests(unittest.TestCase):
    def post(self, verbose, path="/act"):
        def act(req, trace):
            trace.update(reason="model", top_candidates=[dict(response=classify(["HK"]).response(), q=.15)])
            return record_bombs(trace, req, [FOUR], True, [.4, .1], PASS, True)

        # Exercise CLI defaults as well as the handler. No server is bound and
        # neither a network connection nor the DanLM weights are required.
        argv = ["server.py", "--port", "8001", "--instance", "A"]
        if verbose:
            argv.append("--trace-decisions")
        agent = Mock(profile="danlm", budget=.85, model=None, act=act)
        logger = logging.getLogger("guandan.trace")
        self.addCleanup(logger.setLevel, logger.level)
        with patch.dict(os.environ, {"GUANDAN_TRACE": "0"}), patch.object(sys, "argv", argv), \
                patch.object(server, "Agent", return_value=agent), patch.object(server, "ThreadingHTTPServer") as http, \
                patch.object(logging, "basicConfig") as config, self.assertLogs(level="INFO") as capture:
            server.main()
            self.assertEqual(config.call_args.kwargs["level"], logging.INFO)
            handler = server.Handler.__new__(server.Handler)
            handler.server = http.return_value
            self.assertEqual(handler.server.trace_decisions, verbose)
            req = dict(request(), success=True, unrecognized="private-field")
            body = json.dumps(req).encode()
            handler.path = path
            handler.connection = Mock()
            handler.reply = Mock()
            handler.rfile = BytesIO(body)
            handler.headers = {"Content-Length": str(len(body)), "X-Game-Id": "game-8",
                               "X-Trace-Id": "step-13", "Authorization": "private-header"}
            handler.do_POST()
            handler.reply.assert_called_once_with(200, PASS if path == "/act" else {"ok": True})
        event, = [r for r in capture.records if r.name == "guandan.trace"]
        self.assertEqual(event.levelno, logging.INFO)
        message = event.getMessage()
        self.assertTrue(message.startswith("GUANDAN_TRACE "))
        self.assertNotIn("private-field", message)
        self.assertNotIn("private-header", message)
        parsed = json.loads(message.removeprefix("GUANDAN_TRACE "))
        self.assertEqual((parsed["event"], parsed["game_id"], parsed["trace_id"]),
                         (path[1:], "game-8", "step-13"))
        return parsed

    def test_default_info_keeps_bomb_rationale_but_omits_full_observations(self):
        event = self.post(False)
        self.assertNotIn("request", event)
        self.assertNotIn("top_candidates", event["decision"])
        self.assertNotIn("HK", json.dumps(event))
        self.assertEqual(event["response"], PASS)
        self.assertEqual(event["decision"]["bomb_decision"]["reason"], "q_gap")
        self.assertIsNone(event["fallback_reason"])

    def test_explicit_trace_includes_only_approved_observations_and_raw_candidates(self):
        event = self.post(True)
        self.assertEqual(event["request"], {k: request()[k] for k in ("hand", "current_trick", "finished", "level")})
        self.assertEqual(event["decision"]["top_candidates"][0]["response"]["cards"], ["HK"])
        self.assertEqual(event["decision"]["bomb_decision"]["outcome"], "held")

    def test_callback_correlation_does_not_require_full_tracing(self):
        for verbose in (False, True):
            event = self.post(verbose, "/callback")
            self.assertTrue(event["success"])
            self.assertNotIn("request", event)
            self.assertNotIn("decision", event)
