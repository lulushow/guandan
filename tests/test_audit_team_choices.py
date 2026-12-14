"""Conditional choices must not credit forced exits, suits or known class labels."""
import unittest

from review import audit_team_choices as audit
from rules import classify


def options(cards, target=None):
    hand = cards.split()
    old, new = audit.earlier(1, ("E", "W"))
    counts = dict(S=8, E=len(hand), N=12, W=4)
    return audit.predictions(hand, "E", counts, target, "S" if target else None, old, new)


class TeamChoiceAuditTests(unittest.TestCase):
    def test_direct_exit_or_single_lead_kind_is_excluded(self):
        self.assertFalse(options("S3 D3"))
        self.assertFalse(options("S3 H4"))
        self.assertFalse(options("S3 D3", classify("S2 D2".split())))
        self.assertFalse(options("S5 D5", classify("S3 D3".split())))
        self.assertEqual(options("S3 D3 H7")["lead"][0], {"SINGLE", "PAIR"})

    def test_all_reply_classes_are_predicted_without_a_recorded_action(self):
        result = options("S4 D4 C4 H4 S6 S9", classify(["C3"]))
        self.assertEqual(set(result), {"ordinary", "bomb"})
        self.assertEqual(result["ordinary"][0], {4, 6, 9})
        self.assertEqual(len(result["bomb"][0]), 1)
        for values, old, new in result.values():
            self.assertIn(old, values)
            self.assertIn(new, values)

    def test_kicker_or_suit_difference_does_not_create_a_rank_choice(self):
        menu, _, _ = options("S8 D8 H8 S4 D4 C6 S6", classify("S7 H7 D7 S5 D5".split()))["ordinary"]
        self.assertEqual(menu, {8})

    def test_minimum_and_exact_hit_are_separate_metrics(self):
        rows = [dict(mode="ordinary", old=4, new=7, actual=actual, minimum=4) for actual in [7, 4, 9]]
        summary = audit.summary(rows)
        self.assertEqual(summary["disagreements"], 3)
        self.assertEqual(summary["minimum"]["old"]["hits"], 3)
        self.assertEqual(summary["minimum"]["actual"]["hits"], 1)
        self.assertEqual(summary["new_only"], 1)
        self.assertEqual(summary["old_only"], 1)

    @unittest.skipUnless((audit.EXPORT / "matches.json").is_file(), "Local ten-game export unavailable")
    def test_non_forced_denominators_and_earlier_profiles(self):
        old, new = audit.earlier(6, ("E", "W"))
        for source in (old.profile, old.choices, new):
            self.assertEqual([n for n, _ in source.games], [1, 2, 3, 4, 5])
        result = audit.audit()
        self.assertEqual(result["games"], 10)
        for mode in ("lead", "ordinary", "bomb"):
            primary = result["choices"][mode]
            self.assertEqual(primary["n"], sum(g[mode]["n"] for g in result["by_game"]))
            if mode != "lead":
                inclusive = result["inclusive"][mode]
                forced = inclusive["n"] - primary["n"]
                self.assertGreater(forced, 0)
                for key in ("old", "new"):
                    self.assertEqual(inclusive[key]["hits"] - primary[key]["hits"], forced)
