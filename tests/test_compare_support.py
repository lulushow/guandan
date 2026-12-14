"""Support experiment tests using synthetic actions only."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_support as trial


PASS = {"action": "pass"}
PAIR = {"action": "play", "cards": ["H6", "D6"]}


def sample(changed=True):
    return dict(mode="relay", reason="yield", original=PAIR, selected=PASS,
                changed=changed, applied=changed, elapsed_ms=1.5)


class CompareSupportTests(unittest.TestCase):
    def test_both_sides_use_team_search_and_bomb_calibration(self):
        model = SimpleNamespace(net=object(), optimize_control=True, optimize_chain=True,
                                optimize_pressure=True, optimize_team=False, optimize_mc=False,
                                optimize_support=False,
                                rollout_opponent=SimpleNamespace(key=None, calibrate_bombs=False))
        with patch.object(trial.mc.control, "template", SimpleNamespace(model=model), create=True):
            for side in ("SN", "EW", ""):
                agents = trial.players(side)
                for seat, agent in agents.items():
                    m = agent.model
                    self.assertEqual(m.optimize_support, seat in side)
                    self.assertTrue(m.optimize_pressure and m.optimize_team and m.optimize_mc)
                    self.assertTrue(m.rollout_opponent.calibrate_bombs)
                self.assertIsNot(agents["E"].model.rollout_opponent, agents["W"].model.rollout_opponent)
        self.assertFalse(model.optimize_support or model.rollout_opponent.calibrate_bombs)

    def test_rejected_superseded_fallback_and_applied(self):
        records = []
        for changed, reason, action, fallback in ((False, "model", PAIR, None),
                                                  (True, "proven_team_first", PASS, None),
                                                  (True, "support", PAIR, None),
                                                  (True, "support", PASS, "invalid"),
                                                  (True, "support", PASS, None)):
            detail = dict(action=action, override={"reason": reason}, fallback_reason=fallback)
            records.append(trial.support_record(sample(changed), detail, True, 7, "E"))
        self.assertEqual([x["applied"] for x in records], [False, False, False, False, True])
        report = trial.support_summary(records)
        self.assertEqual((report["attempts"], report["changed"], report["applied"], report["superseded"]),
                         (5, 4, 1, 3))
        self.assertEqual(report["modes"]["relay"]["reasons"], {"yield": 5})
        self.assertIsNone(trial.support_summary([])["latency"])

    def test_physical_reordering_is_not_a_change(self):
        reverse = dict(action="play", cards=["D6", "H6"])
        detail = dict(action=reverse, override={"reason": "support"})
        log = trial.support_record(dict(sample(), selected=reverse), detail, True, 3, "S")
        self.assertFalse(log["applied"])

    def test_baseline_and_missing_override_trace_are_rejected(self):
        with self.assertRaises(ValueError):
            trial.support_record(sample(), {}, False, 5, "W")
        with self.assertRaises(ValueError):
            trial.support_record(None, dict(override={"reason": "support"}), True, 5, "W")
        self.assertIsNone(trial.support_record(None, {}, False, 5, "W"))

    def test_first_divergence_includes_trace_and_mirror_disables_support(self):
        class Seat:
            def __init__(self, enabled):
                self.enabled = enabled

            def act(self, req, trace):
                if req["seq"] == 1:
                    a = dict(action="play", cards=["C4" if self.enabled else "C3"])
                    if self.enabled:
                        trace.update(override={"reason": "support"},
                                     monte_carlo=dict(mode="relay", team=True, changed=True,
                                                      status="complete", selected=a),
                                     support=dict(sample(), selected=a, original=dict(action="play", cards=["C3"]),
                                                  trial={"support_votes": 8}))
                    return a
                if req["seq"] in (3, 7):
                    return dict(action="play", cards=req["hand"])
                return PASS

        hands = dict(S=["C3", "C4"], E=["D5"], N=["H6"], W=["S7"])
        with patch.object(trial.mc, "deal", return_value=hands), \
                patch.object(trial, "players", side_effect=lambda side: {s: Seat(s in side) for s in "SENW"}):
            row, times = trial.pair((21, False))
            mirror, _ = trial.pair((21, True))
        self.assertEqual(row["divergence"]["candidate"]["support"]["trial"], {"support_votes": 8})
        self.assertEqual(row["games"][0]["support"][0]["step"], 1)
        self.assertFalse(any(g["support"] for g in mirror["games"]))
        self.assertIsNone(mirror["divergence"])
        report = trial.summarize([row], times)
        self.assertEqual(report["support"]["candidate"]["applied"], 1)
        self.assertEqual(report["support"]["baseline"]["attempts"], 0)
        self.assertEqual(report["team"]["candidate"]["partner_exit"]["hits"], 1)


if __name__ == "__main__":
    unittest.main()
