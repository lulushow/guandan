"""Synthetic crossover checks. No model inference, live exports or profile writes."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_mc as trial
from review.compare_control import Turn


def threat_events(turns, sizes=None, cards=None):
    sizes = sizes or dict(S=9, E=1, N=5, W=1)
    details = [dict(sizes=sizes, action={"cards": cards or ["C3"]}) for _ in turns]
    return list(trial.single_enemy_events(turns, details))


class SingleEnemyTests(unittest.TestCase):
    def test_two_threats_one_play_pass_then_direct_exit(self):
        events = threat_events([Turn("S", None, 5), Turn("E", "S", 1, played=False),
                                Turn("N", "S", 8, played=False), Turn("W", "S", 1, out=True)])
        event, = events
        self.assertEqual(set(event["short"]), {"E", "W"})
        self.assertTrue(event["direct"] and event["trick"] and event["next_exit"])
        counts = trial.single_summary(events)
        self.assertEqual(counts["head_lead"]["single"]["direct"], trial.ratio(1, 1))
        self.assertEqual(counts["head_follow"]["plays"], 0)
        self.assertIsNone(counts["all"]["multi"]["direct"]["rate"])

    def test_direct_reply_is_distinct_from_later_same_trick_exit(self):
        events = threat_events([Turn("S", None, 5), Turn("N", "S", 8), Turn("W", "N", 1, out=True)])
        self.assertEqual([x["direct"] for x in events], [False, True])
        self.assertEqual([x["trick"] for x in events], [True, True])
        self.assertEqual(trial.single_summary(events)["follow"]["single"]["direct"]["hits"], 1)

    def test_multi_then_later_trick_and_placement(self):
        turns = [Turn("S", None, 0, before_first=False), Turn("S", None, 0, before_first=False),
                 Turn("E", "S", 3, out=True, before_first=False)]
        details = [dict(sizes=dict(S=4, E=1, N=0, W=3), action={"cards": cards})
                   for cards in (["C3", "D3"], ["S4"], ["D6"])]
        events = list(trial.single_enemy_events(turns, details))
        report = trial.single_summary(events)
        multi = report["placement_lead"]["multi"]
        self.assertEqual(multi["share"], trial.ratio(1, 2))
        self.assertEqual(multi["next_exit"], trial.ratio(1, 1))
        self.assertEqual(multi["trick"], trial.ratio(0, 1))
        self.assertEqual(report["before_first"]["plays"], 0)

    def test_partner_or_finished_opponent_is_not_a_threat(self):
        sizes = dict(S=5, E=0, N=1, W=3)
        self.assertEqual(threat_events([Turn("S", None, 1), Turn("N", "S", 4, out=True)], sizes), [])
        self.assertEqual(threat_events([Turn("S", None, 1, out=True)]), [])


class SearchTests(unittest.TestCase):
    def test_baseline_never_consults_search(self):
        for trace in (dict(monte_carlo={}), dict(override={"reason": "monte_carlo"})):
            with self.assertRaises(ValueError):
                trial.search_record(trace, False, 1, "S", {})
        self.assertIsNone(trial.search_record({}, False, 1, "S", {}))
        with self.assertRaises(ValueError):
            trial.search_record(dict(override={"reason": "monte_carlo"}), True, 1, "S", {})

    def test_timeout_fallback_superseded_and_applied(self):
        rows = []
        for status, reason, fallback in (("timeout", None, False), ("budget", None, False),
                                          ("complete", "monte_carlo", True), ("complete", "other", False),
                                          ("complete", "monte_carlo", False)):
            item = dict(mode="placement", status=status, elapsed_ms=7, changed=bool(reason),
                        samples=20 if reason else 0, candidates=[1, 2])
            trace = dict(monte_carlo=item, override={"reason": reason}, fallback_reason=fallback)
            rows.append(trial.search_record(trace, True, 4, "S", {"action": "pass"}))
        report = trial.search_summary(rows)
        self.assertEqual((report["attempts"], report["complete"], report["samples"]), (5, 3, 60))
        self.assertEqual(report["rollouts"], 120)
        self.assertEqual((report["changed"], report["applied"]), (3, 1))
        self.assertEqual(report["modes"]["placement"]["status"]["timeout"], 1)
        self.assertEqual(rows[-1]["monte_carlo"]["candidates"], [1, 2])
        self.assertIsNone(trial.search_summary([])["latency"])

    def test_priors_trimmed_and_only_mc_switch_differs(self):
        data = tuple((n, {}) for n in range(1, 13))
        model = SimpleNamespace(net=object(), optimize_control=True, optimize_chain=True,
                                optimize_mc=True, optimize_pressure=True,
                                opponents=SimpleNamespace(games=data, carry_debug=True),
                                counter_choices=SimpleNamespace(games=data), reserve_model=SimpleNamespace(games=data))
        template = SimpleNamespace(model=model)
        with patch.dict("sys.modules", {"torch": SimpleNamespace(set_num_threads=lambda n: None)}), \
                patch.object(trial.control, "Agent", return_value=template), \
                patch.object(trial.control, "template", None, create=True):
            trial.setup(.85)
            agents = trial.players("EW")
            for name in ("opponents", "counter_choices", "reserve_model"):
                self.assertEqual(getattr(model, name).games, data[:9])
            self.assertEqual(len(data), 12)
            self.assertFalse(model.opponents.carry_debug)
            self.assertEqual({s for s, a in agents.items() if a.model.optimize_mc}, set("EW"))
            for a in agents.values():
                self.assertTrue(a.model.optimize_control and a.model.optimize_chain and a.model.optimize_pressure)
            self.assertIsNot(agents["E"].model.opponents, agents["W"].model.opponents)
            self.assertIs(agents["E"].model.net, agents["W"].model.net)
            self.assertFalse(any(a.model.optimize_mc for a in trial.players("").values()))


class PairedTests(unittest.TestCase):
    def test_exact_paired_distribution_ignores_ties(self):
        self.assertEqual(trial.paired_stats([0, 0])["sign_flip_p"], 1.)
        report = trial.paired_stats([0, 4, -1, 2])
        self.assertEqual((report["gain"], report["tie"], report["loss"], report["delta"]), (2, 1, 1, 5))
        self.assertEqual(report["sign_flip_p"], .5)

    def test_full_mock_game_retains_first_divergence_and_both_doubles(self):
        class Agent:
            def __init__(self, enabled):
                self.enabled = enabled

            def act(self, req, trace):
                if req["seq"] == 1:
                    if self.enabled:
                        trace.update(override={"reason": "monte_carlo"},
                                     monte_carlo=dict(status="complete", mode="endgame",
                                                      candidates=[1, 2], samples=8, changed=True))
                    return dict(action="play", cards=["C4" if self.enabled else "C3"])
                if req["seq"] in (3, 7):
                    return dict(action="play", cards=req["hand"])
                return {"action": "pass"}

        hands = dict(S=["C3", "C4"], E=["D5"], N=["H6"], W=["S7"])
        with patch.object(trial, "deal", return_value=hands), \
                patch.object(trial, "players", side_effect=lambda side: {s: Agent(s in side) for s in "SENW"}):
            row, times = trial.pair((42, False))
            mirror, _ = trial.pair((42, True))
        self.assertIsNone(mirror["divergence"])
        d = row["divergence"]
        self.assertEqual((d["step"], d["seat"], d["candidate"]["monte_carlo"]["samples"]), (1, "S", 8))
        self.assertEqual(d["baseline"]["action"]["cards"], ["C3"])
        self.assertEqual(d["candidate_result"]["finishers"], ["N", "S"])
        report = trial.summarize([row], times)
        self.assertEqual((report["candidate_doubles"], report["baseline_doubles"]), (1, 1))
        self.assertEqual(report["swept"], 0)
        self.assertEqual(report["paired_stats"]["doubles"]["tie"], 1)
        self.assertEqual(report["search"]["candidate"]["applied"], 1)
        self.assertEqual(report["search"]["baseline"]["attempts"], 0)

    def test_double_can_change_after_head_without_a_head_flip(self):
        games = []
        for side, finish, points in (("SN", ["N", "S"], 3), ("EW", ["N", "E", "S"], 2)):
            games.append(dict(side=side, first="N", finishers=finish, points=points if side == "SN" else 0,
                              baseline_points=points if side == "EW" else 0, race=[], searches=[], single_enemy=[],
                              calls={v: {} for v in trial.VERSIONS}))
        row = dict(games=games, divergence=dict(before_first=False, candidate={"reason": "monte_carlo"},
                                                baseline={"reason": "model"}))
        report = trial.summarize([row], {v: [1.] for v in trial.VERSIONS})
        self.assertEqual(report["paired_stats"]["doubles"]["delta"], 1)
        self.assertEqual(report["paired_stats"]["points"]["delta"], 1)
        self.assertEqual(report["paired_stats"]["firsts"]["delta"], 0)
        self.assertEqual(report["changed_before_first"], 0)


if __name__ == "__main__":
    unittest.main()
