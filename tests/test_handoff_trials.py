"""Check common-prefix branching and report compatibility without loading the network."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import delivery_calibration as calibration
from review import handoff_trials as trial
from rules import SEATS


PASS = {"action": "pass"}


def play(card):
    return {"action": "play", "cards": [card]}


def agents():
    return {s: SimpleNamespace(model=SimpleNamespace(net=object(), optimize_delivery=True,
                                                      optimize_handoff=False)) for s in SEATS}


def log(original, selected):
    return dict(trace=dict(original=original, selected=selected, applied=original != selected))


class HandoffTrialsTests(unittest.TestCase):
    hands = dict(S=["S3", "SA", "D7"], E=["C9", "D4"], N=["H9"], W=["C4", "S4"])

    def _run(self, change, saved=None):
        # On the lead S3 the intervening C9 blocks H9 by tying it. An ace recovery
        # gives S a free lead and first place. Passing lets E play its last card.
        calls = []

        def act(agent, req, stats):
            active = agent.model.optimize_handoff
            turn = req["seq"]
            calls.append((turn, req["seat"], active))
            stats["calls"] += 1
            if active:
                self.assertEqual(req["seat"], "S")
                self.assertIn(turn, (1,5))
            if turn == 1:
                if change == "root_and_reply":
                    if not active:
                        return play("D7"), {}
                    info = dict(mode="offer", reason="supported", original=play("D7"), selected=play("S3"),
                                changed=True, applied=True, candidates=[{},{}])
                    return play("S3"), dict(handoff=info, override={"reason":"handoff"})
                return play("S3"), {}
            if turn == 2:
                return play("C9"), {}
            if turn == 5 and ((active and change in ("v3_only", "root_and_reply"))
                              or (not active and change == "v2_only")):
                key = "handoff" if active else "delivery"
                info = dict(mode="recover", reason="supported", original=PASS, selected=play("SA"),
                            changed=True, applied=True, candidates=[{},{}])
                return play("SA"), {key:info, "override":{"reason":key}}
            if turn == 9:
                return play("D7"), {}
            if turn == 6 and req["seat"] == "E" and all(
                    t["action"] == "pass" for t in req["current_trick"]):
                return play("D4"), {}
            return PASS, {}

        with patch.object(trial.feed, "deal", return_value=self.hands), patch.object(
                trial, "players", side_effect=agents), patch.object(trial.feed, "act", side_effect=act), patch.object(
                trial.delivery, "verify"), patch.object(trial, "observed_action"):
            result = trial.trial((1,saved))
            with patch.object(calibration, "forecast", side_effect=lambda req, events, m, n:
                              dict(offer=m.main, old={}, new={}, uniform={}, weighted={})):
                labels = calibration.replay(result, 8)
        self.assertTrue(labels["single"]["actual"]["blocked"])
        self.assertEqual(Counter(t for t, _, active in calls if active), {1:1, 5:1})
        return result

    def test_same_lead_real_denial_and_successful_v3_recovery(self):
        row = self._run("v3_only")
        c, = row["cases"]
        self.assertTrue(c["old"]["denied"] and c["new"]["denied_recovery"])
        self.assertFalse(c["root_changed"] or c["unpaired"])
        report = trial.summarize([row])
        self.assertEqual(report["reply_changes"], 1)
        self.assertEqual(report["same_denied"]["team_first"]["gained"], 1)
        self.assertEqual(report["by_source"]["v3_only"]["events"], 1)
        self.assertEqual(report["opening_trick"]["recover"]["compared"], 1)

    def test_v2_recovery_removed_even_without_v3_consultation(self):
        row = self._run("v2_only")
        c, = row["cases"]
        self.assertEqual(c["divergence"]["source"], "v2_only")
        self.assertEqual(c["handoff"], [])
        self.assertEqual(trial.summarize([row])["same_denied"]["team_first"]["lost"], 1)

    def test_changed_offer_preserves_the_follow_up_and_stops_on_next_lead(self):
        row = self._run("root_and_reply")
        c, = row["cases"]
        self.assertEqual([x["step"] for x in c["handoff"]], [1,5])
        report = trial.summarize([row])
        self.assertEqual(report["root_changes"],1)
        self.assertEqual(report["reply_changes"],0)
        self.assertEqual(report["opening_trick"]["recover"]["applied"],1)
        self.assertEqual(report["same_denied"]["events"],0)
        self.assertEqual(report["baseline_denied"]["events"],1)

    def test_legacy_calibration_path_preserved_when_new_control_differs(self):
        older = self._run("v3_only")
        row = self._run("v2_only", older["baseline_path"])
        self.assertEqual(row["baseline_path"], older["baseline_path"])
        c, = row["cases"]
        self.assertFalse(c["old"]["team_first"])
        self.assertTrue(c["v2_outcome"]["team_first"])
        report = trial.summarize([row])
        self.assertEqual(report["saved_baseline_differences"], 1)
        self.assertEqual(report["unique_changes"]["losses"], 1)

    def test_incumbent_mismatch_is_not_an_override_gain(self):
        a, b, incumbent = play("S3"), play("S4"), play("S5")
        self.assertEqual(trial.attribution(a,b,log(incumbent,a),log(incumbent,b)), "both_different")
        self.assertEqual(trial.attribution(a,b,log(incumbent,a),log(a,b)), "unpaired")
        self.assertEqual(trial.attribution(a,b,None,None), "unpaired")


if __name__ == "__main__":
    unittest.main()
