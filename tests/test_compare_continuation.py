"""Synthetic trick-level checks for ordinary retakes and one-card partner leads."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_continuation as trial
from review.compare_control import Turn


def events(turns, multi=()):
    details = [dict(action=dict(action="play", cards=["C4", "D4"] if i in multi else ["C3"]),
                    sizes=dict.fromkeys("SENW", 7),
                    reason="model", kind="PAIR" if i in multi else "SINGLE", left=4)
               for i in range(len(turns))]
    first = next(t.seat for t in turns if t.out)
    retakes, feeds, direct = trial.lead_events(turns, details, first)
    old = trial.support.calibrated.team.team_counts(turns, details, first)
    assert len(retakes) == sum(c["answer_lead"] for c in old.values())
    assert sum(x["continued"] for x in retakes) == sum(c["answer_chain"] for c in old.values())
    assert sum(x["plain"] and x["continued"] for x in retakes) == sum(c["plain_chain"] for c in old.values())
    return trial.retake_summary(retakes, direct), trial.feed_summary(feeds)


class RetakeTests(unittest.TestCase):
    def test_direct_answer_to_rival_opening_wins_own_lead_without_three_play_exchange(self):
        r, _ = events([Turn("E", None, 6), Turn("N", "E", 7), Turn("W", "N", 5, played=False),
                       Turn("S", "N", 4, played=False), Turn("E", "N", 6, played=False),
                       Turn("N", None, 7), Turn("N", None, 6, out=True)])
        self.assertEqual(r["all"]["plays"], 0)
        self.assertEqual(r["direct"]["continued"], trial.mc.ratio(1, 1))
        self.assertEqual(r["direct_eligible"]["self_next"], trial.mc.ratio(1, 1))

    def test_repeated_counters_share_one_regained_lead_and_teammate_continues(self):
        turns = [Turn("S", None, 7), Turn("E", "S", 7), Turn("N", "E", 7), Turn("W", "N", 6),
                 Turn("S", "W", 6), Turn("S", None, 6), Turn("N", "S", 5), Turn("N", None, 5, out=True)]
        r, _ = events(turns)
        self.assertEqual(r["all"]["plays"], 2)
        for group in ("unique", "self_lead", "partner_lead", "responder_lead"):
            self.assertEqual(r[group]["continued"], trial.mc.ratio(1, 1))
            self.assertEqual(r[group]["self_next"]["hits"], 0)
        self.assertEqual(r["all"]["next_lead"]["hits"], 2)
        self.assertEqual(r["all"]["team_exit"]["hits"], 0)

    def test_exit_on_regained_lead_counts_but_exit_before_lead_does_not(self):
        prefix = [Turn("S", None, 4), Turn("E", "S", 3), Turn("N", "E", 3, played=False),
                  Turn("W", "E", 3, played=False)]
        r, _ = events(prefix + [Turn("S", "E", 4), Turn("S", None, 4, out=True)])
        self.assertEqual(r["plain_self_lead"]["team_exit"]["hits"], 1)
        self.assertEqual(r["plain_self_lead"]["next_lead"]["hits"], 0)
        for ending in ([Turn("S", "E", 4, out=True)],
                       [Turn("S", "E", 4, bomb=True), Turn("S", None, 4, out=True)]):
            r, _ = events(prefix + ending)
            self.assertEqual(r["all"]["plays"], 0)
            self.assertIsNone(r["all"]["continued"]["rate"])

    def test_late_bomb_and_competing_exit_do_not_leak_into_plain_chain(self):
        turns = [Turn("S", None, 9), Turn("E", "S", 7), Turn("N", "E", 8), Turn("W", "N", 8, bomb=True),
                 Turn("S", "W", 6, bomb=True), Turn("S", None, 6), Turn("E", "S", 3, out=True)]
        r, _ = events(turns)
        self.assertEqual(r["plain"]["plays"], 0)
        self.assertEqual(r["self_lead"]["rival_exit"]["hits"], 1)
        self.assertEqual(r["all"]["continued"], trial.mc.ratio(0, 1))

    def test_next_free_lead_and_eventual_first_are_distinct(self):
        r, _ = events([Turn("S", None, 9), Turn("E", "S", 7), Turn("N", "E", 8),
                       Turn("N", None, 8), Turn("W", "N", 4), Turn("W", None, 4),
                       Turn("S", "W", 6, out=True)])
        self.assertEqual(r["partner_lead"]["continued"], trial.mc.ratio(0, 1))
        self.assertEqual(r["partner_lead"]["team_first"], trial.mc.ratio(1, 1))
        self.assertEqual(r["partner_lead"]["rival_exit"]["hits"], 0)


class FeedTests(unittest.TestCase):
    def test_free_lead_feed_and_intercepted_single(self):
        for winner in ("E", "N"):
            _, f = events([Turn("S", None, 1), Turn(winner, "S", 4, out=True)])
            self.assertEqual(f["eligible"]["single"], trial.mc.ratio(1, 1))
            self.assertEqual(f["single"]["partner_exit"]["hits"], int(winner == "N"))
            self.assertEqual(f["single"]["rival_exit"]["hits"], int(winner == "E"))
            self.assertEqual(f["single"]["team_first"]["hits"], int(winner == "N"))

    def test_partner_finishes_in_later_trick_or_after_first(self):
        _, f = events([Turn("S", None, 1), Turn("E", "S", 8), Turn("E", None, 8),
                       Turn("N", "E", 4, out=True), Turn("S", None, 1, before_first=False)], multi={0})
        self.assertEqual(f["all"]["plays"], 1)
        self.assertEqual(f["multi"]["partner_exit"]["hits"], 0)
        self.assertEqual(f["multi"]["partner_first"]["hits"], 1)

    def test_leader_can_finish_without_feeding(self):
        _, f = events([Turn("S", None, 1, out=True)])
        self.assertEqual(f["all"]["lead_exit"]["hits"], 1)
        self.assertEqual(f["eligible"]["plays"], 0)


class SwitchTests(unittest.TestCase):
    def test_support_and_previous_policies_always_enabled(self):
        model = SimpleNamespace(net=object(), optimize_control=True, optimize_chain=True,
                                optimize_pressure=True, optimize_team=False, optimize_mc=False,
                                optimize_support=False, optimize_continuation=True,
                                rollout_opponent=SimpleNamespace(key=None, calibrate_bombs=False))
        with patch.object(trial.mc.control, "template", SimpleNamespace(model=model), create=True):
            for side in ("SN", "EW", ""):
                for seat, agent in trial.players(side).items():
                    m = agent.model
                    self.assertTrue(m.optimize_mc and m.optimize_team and m.optimize_support)
                    self.assertTrue(m.rollout_opponent.calibrate_bombs)
                    self.assertEqual(m.optimize_continuation, seat in side)

    def test_only_true_applied_changes_and_no_baseline_trace(self):
        log = dict(mode="retake", original={"action": "pass"}, selected=dict(action="play", cards=["C3"]),
                   reason="selected", changed=True, applied=True)
        detail = dict(action=log["selected"], override={"reason": "continuation"})
        self.assertTrue(trial.continuation_record(log, detail, True, 2, "N")["applied"])
        for rejected in (dict(detail, fallback_reason="invalid"), dict(detail, action=log["original"]),
                         dict(detail, override={"reason": "two_turn_finish"})):
            self.assertFalse(trial.continuation_record(log, rejected, True, 2, "N")["applied"])
        with self.assertRaises(ValueError):
            trial.continuation_record(log, detail, False, 2, "N")

    def test_full_pair_and_mirror_keep_both_first_divergence_outcomes(self):
        class Seat:
            def __init__(self, enabled):
                self.enabled = enabled

            def act(self, req, trace):
                if req["seq"] == 1:
                    a = dict(action="play", cards=["C4" if self.enabled else "C3"])
                    trace["support"] = dict(mode="relay", changed=False, applied=False)
                    if self.enabled:
                        trace.update(override={"reason": "continuation"},
                                     continuation=dict(mode="feed", changed=True, applied=True, selected=a,
                                                       original=dict(action="play", cards=["C3"])))
                    return a
                if req["seq"] in (3, 7):
                    return dict(action="play", cards=req["hand"])
                return dict(action="pass")

        hands = dict(S=["C3", "C4"], E=["D5"], N=["H6"], W=["S7"])
        with patch.object(trial.mc, "deal", return_value=hands), \
                patch.object(trial, "players", side_effect=lambda side: {s: Seat(s in side) for s in "SENW"}):
            row, times = trial.pair((47, False))
            mirror, _ = trial.pair((47, True))
        self.assertIsNone(mirror["divergence"])
        self.assertFalse(any(g["continuation"] for g in mirror["games"]))
        report = trial.summarize([row], times)
        self.assertEqual(row["divergence"]["source"], "feed")
        self.assertEqual(report["attribution"]["feed"]["deals"], 1)
        for side in trial.mc.VERSIONS:
            self.assertEqual(report["support"][side]["attempts"], 1)
            self.assertTrue(row["divergence"][side+"_result"]["feed"]["partner_exit"])
            self.assertEqual(report["attribution"]["feed"][side+"_feed_partner_exit"], 1)


if __name__ == "__main__":
    unittest.main()
