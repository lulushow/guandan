"""Test that V2 delivery is preserved on both sides of the V3 ablation."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_delivery_v3 as trial


def play(cards):
    return dict(action="play", cards=cards.split()) if cards else dict(action="pass")


def choice(old, new, mode="offer"):
    return dict(mode=mode, original=play(old), selected=play(new), changed=old != new,
                applied=old != new, reason="supported" if old != new else "keep", elapsed_ms=2.)


class V3IsolationTests(unittest.TestCase):
    def test_delivery_stays_enabled_for_both_sides_and_mirror(self):
        model = SimpleNamespace(net=object(), optimize_control=True, optimize_chain=True,
                                optimize_pressure=True, optimize_team=False, optimize_mc=False,
                                optimize_support=False, optimize_continuation=False, optimize_delivery=False,
                                optimize_handoff=True, rollout_opponent=SimpleNamespace(key=None, calibrate_bombs=False))
        with patch.object(trial.mc.control, "template", SimpleNamespace(model=model), create=True):
            for side in ("SN", "EW", ""):
                agents = trial.players(side)
                for seat, agent in agents.items():
                    m = agent.model
                    self.assertTrue(m.optimize_team and m.optimize_mc and m.optimize_support)
                    self.assertTrue(m.optimize_continuation and m.optimize_delivery)
                    self.assertTrue(m.rollout_opponent.calibrate_bombs)
                    self.assertEqual(m.optimize_handoff, seat in side)
                self.assertIsNot(agents["N"].model, agents["S"].model)
        self.assertFalse(model.optimize_delivery)

    def test_v2_selected_without_handoff_never_becomes_v3(self):
        detail = dict(action=play("C4"), override={"reason": "delivery"})
        v2 = choice("C3", "C4")
        self.assertTrue(trial.v2.delivery_record(v2, detail, True, 3, "S")["applied"])
        self.assertIsNone(trial.handoff_record(None, detail, False, 3, "S"))
        record = trial.handoff_record(choice("C4", "C4"), detail, True, 3, "S")
        self.assertFalse(record["applied"])

    def test_stale_selection_or_fallback_cannot_be_counted(self):
        info = choice(None, "D6 H6", "recover")
        detail = dict(action=play("H6 D6"), override={"reason": "handoff"})
        row = trial.handoff_record(info, detail, True, 8, "W")
        self.assertTrue(row["applied"])
        for stale in (dict(detail, action=play(None)), dict(detail, fallback_reason="invalid"),
                      dict(detail, override={"reason": "proven_team_first"})):
            self.assertFalse(trial.handoff_record(info, stale, True, 8, "W")["applied"])
        with self.assertRaises(ValueError):
            trial.handoff_record(info, detail, False, 8, "W")
        with self.assertRaises(ValueError):
            trial.handoff_record(None, detail, True, 8, "W")

    def test_pair_logs_v2_and_v3_mutually_exclusively(self):
        class Seat:
            def __init__(self, enabled):
                self.enabled = enabled

            def act(self, req, trace):
                if req["seq"] == 1:
                    if self.enabled:
                        trace["handoff"] = choice("C3", "C3")
                        return play("C3")
                    trace.update(delivery=choice("C3", "C4"), override={"reason": "delivery"})
                    return play("C4")
                if req["seq"] in (3, 7):
                    return dict(action="play", cards=req["hand"])
                return play(None)

        hands = dict(S=["C3", "C4"], E=["D5"], N=["H6"], W=["S7"])
        with patch.object(trial.mc, "deal", return_value=hands), \
                patch.object(trial, "players", side_effect=lambda side: {s: Seat(s in side) for s in "SENW"}):
            row, times = trial.pair((71, False))
            mirror, mtimes = trial.pair((71, True))
        self.assertIsNone(mirror["divergence"])
        m = trial.summarize([mirror], mtimes)
        for v in trial.mc.VERSIONS:
            self.assertEqual(m["delivery"][v]["applied"], 1)
            self.assertEqual(m["handoff"][v]["attempts"], 0)
        d = row["divergence"]
        self.assertEqual((d["source"], d["step"]), ("v2_offer", 1))
        self.assertTrue(d["same_incumbent"])
        self.assertFalse(d["candidate_result"]["handoff"]["applied"])
        self.assertIsNone(d["candidate_result"]["delivery"])
        self.assertTrue(d["baseline_result"]["delivery"]["applied"])
        self.assertIsNone(d["baseline_result"]["handoff"])
        s = trial.summarize([row], times)
        self.assertEqual(s["delivery"]["candidate"]["attempts"], 0)
        self.assertEqual(s["delivery"]["baseline"]["applied"], 1)
        self.assertEqual(s["handoff"]["candidate"]["applied"], 0)
        self.assertEqual(s["comparison"]["v2_only"]["deals"], 1)
        self.assertEqual(s["comparison"]["v3_only"]["deals"], 0)
        self.assertEqual(s["attribution"]["v2_offer"]["candidate_caught"], 1)

    def test_divergence_categories_and_different_upstream_actions(self):
        new = choice(None, "CA", "recover")
        for old, group, source in ((None, "v3_only", "recover"),
                                   (choice(None, "CK", "recover"), "both", "recover"),
                                   (choice("CQ", "CK", "recover"), "both", "upstream")):
            d = dict(candidate_result={"handoff": new}, baseline_result={"delivery": old},
                     candidate={"action": play("CA")}, baseline={"action": play("CK" if old else None)})
            trial.classify_difference(d)
            self.assertEqual((d["comparison"], d["source"]), (group, source))
            self.assertEqual(d["same_incumbent"], source != "upstream")


if __name__ == "__main__":
    unittest.main()
