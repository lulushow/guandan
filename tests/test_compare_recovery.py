"""Only a change of reaction to the same failed single counts as a recovery effect."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_recovery as trial


def play(card=None):
    return dict(action="play", cards=[card]) if card else dict(action="pass")


class Seat:
    def __init__(self, enabled, fourth):
        self.enabled = enabled
        self.fourth = fourth

    def act(self, req, trace):
        if req["seq"] == 1:
            return play("C3")
        if req["seq"] == (4 if self.fourth else 2):
            return play("S6" if self.fourth else "D5")
        if req["seq"] == 5:
            selected = play("C8") if self.enabled else play()
            trace["handoff"] = dict(mode="recover", original=play(), selected=selected,
                                    changed=self.enabled, applied=self.enabled, elapsed_ms=2.,
                                    candidates=[{}, {}], reason="supported" if self.enabled else "keep")
            if self.enabled:
                trace["override"] = {"reason":"handoff"}
            return selected
        if all(t["action"] == "pass" for t in req["current_trick"]):
            return play(req["hand"][0])
        return play()


class RecoveryCrossoverTests(unittest.TestCase):
    def test_only_recovery_changes_across_seats(self):
        model = SimpleNamespace(net=object(), optimize_control=True, optimize_chain=True,
                                optimize_pressure=True, optimize_team=False, optimize_mc=False,
                                optimize_support=False, optimize_continuation=False, optimize_delivery=False,
                                optimize_handoff=False, optimize_recovery=True,
                                rollout_opponent=SimpleNamespace(key=None, calibrate_bombs=False))
        with patch.object(trial.mc.control, "template", SimpleNamespace(model=model), create=True):
            for side in ("SN", "EW", ""):
                agents = trial.players(side)
                for s, a in agents.items():
                    m = a.model
                    self.assertTrue(m.optimize_handoff and m.optimize_delivery and m.optimize_continuation)
                    self.assertTrue(m.optimize_mc and m.optimize_team and m.optimize_support)
                    self.assertTrue(m.rollout_opponent.calibrate_bombs)
                    self.assertEqual(m.optimize_recovery, s in side)
                self.assertIsNot(agents["N"].model, agents["S"].model)
        self.assertFalse(model.optimize_handoff)

    def run_deal(self, fourth=False, mirror=False):
        hands = dict(S=["C3","C8","C9"], E=["D5","D4"], N=["H3" if fourth else "H4"], W=["S6","S7"])
        with patch.object(trial.mc, "deal", return_value=hands), patch.object(
                trial, "players", side_effect=lambda side: {s:Seat(s in side, fourth) for s in "SENW"}):
            row, times = trial.pair((321, mirror))
        return row, trial.summarize([row], times)

    def test_recovery_changes_first_place_after_genuine_block(self):
        row, report = self.run_deal()
        d = row["divergence"]
        self.assertEqual((d["source"], d["step"], d["applied_by"]), ("recover", 5, "candidate"))
        self.assertTrue(d["same_incumbent"] and d["blocked"])
        self.assertTrue(d["candidate_result"]["offer"]["recovered"])
        self.assertEqual(report["recovery_differences"]["gained"], 1)
        self.assertEqual(report["recovery_differences"]["control_gain"], 1)
        self.assertEqual(report["recovery_decisions"]["candidate"]["blocked"]["responded"], 1)
        self.assertEqual(report["recovery_decisions"]["baseline"]["blocked"]["responded"], 0)
        self.assertEqual(report["attribution"]["recover"]["deals"], 1)

    def test_fourth_seat_is_not_a_denial(self):
        row, report = self.run_deal(fourth=True)
        d = row["divergence"]
        self.assertTrue(d["recovery_difference"])
        self.assertFalse(d["blocked"])
        self.assertFalse(d["candidate_result"]["offer"]["middle_reply"])
        self.assertEqual(report["recovery_decisions"]["candidate"]["fourth"]["calls"], 1)

    def test_mirror_uses_v3_at_all_four_seats(self):
        row, report = self.run_deal(mirror=True)
        self.assertIsNone(row["divergence"])
        for g in row["games"]:
            self.assertEqual(set(g["handoff_seats"]),set("SENW"))
            self.assertFalse(g["recovery_seats"])
        self.assertEqual(report["recovery_differences"]["deals"], 0)
        for v in trial.mc.VERSIONS:
            self.assertEqual(report["handoff"][v]["attempts"],1)
            self.assertEqual(report["handoff"][v]["applied"],0)

    def test_compare_incoming_decisions_before_attribution(self):
        row, _ = self.run_deal()
        d = row["divergence"]
        old = d["baseline_result"]["handoff"]
        for record, source in ((dict(old, original=play("CQ")), "upstream"),
                               (dict(old, reason="budget"), "budget"),
                               (dict(old, fallback="invalid"), "superseded"),
                               (None, "missing")):
            d["baseline_result"]["handoff"] = record
            trial.classify_difference(d)
            self.assertFalse(d["recovery_difference"])
            self.assertEqual(d["source"], source)


if __name__ == "__main__":
    unittest.main()
