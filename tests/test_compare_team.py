"""Offline attribution and policy-isolation tests using small fixed sequences."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_team as trial
from review.compare_control import Turn, outcomes


def counts(turns, seat="S"):
    first = next(t.seat for t in turns if t.out)
    details = [dict(left=4, kind="PAIR", reason="model") for _ in turns]
    data = trial.team_counts(turns, details, first)[seat]
    data.update(outcomes(turns)[seat])
    return trial.team_rates(data)


class TeamMetricsTests(unittest.TestCase):
    def test_partner_answer_and_handoff_keep_consecutive_team_leads(self):
        actions = [Turn("S", None, 9), Turn("E", "S", 7), Turn("N", "E", 7),
                   Turn("N", None, 7), Turn("S", "N", 5), Turn("S", None, 5, out=True)]
        report = counts(actions)
        for name in ("ordinary_cut", "plain_answer", "partner_answer", "partner_answer_control",
                     "answer_control", "answer_lead", "answer_chain", "chain_lead", "chain_handoff",
                     "chain_first"):
            self.assertEqual(report[name]["hits"], 1, name)
        self.assertEqual(report["chain_exit"]["hits"], 0)
        self.assertEqual(counts(actions, "N")["partner_control"]["hits"], 1)

    def test_immediate_exit_is_control_but_no_free_lead(self):
        actions = [Turn("S", None, 2), Turn("E", "S", 4), Turn("N", "E", 4, out=True)]
        report = counts(actions)
        self.assertEqual(report["answer_exit"]["hits"], 1)
        self.assertEqual(report["answer_lead"]["hits"], 0)
        self.assertIsNone(report["answer_chain"]["rate"])

    def test_finish_on_regained_lead_or_by_partner_in_same_trick(self):
        prefix = [Turn("S", None, 5), Turn("E", "S", 6), Turn("N", "E", 3)]
        for ending, handoff in (([Turn("N", None, 3, out=True)], 0),
                                ([Turn("N", None, 3), Turn("S", "N", 2, out=True)], 1)):
            report = counts(prefix + ending)
            self.assertEqual(report["answer_lead"]["hits"], 1)
            self.assertEqual(report["chain_exit"]["hits"], 1)
            self.assertEqual(report["chain_lead"]["hits"], 0)
            self.assertEqual(report["chain_handoff"]["hits"], handoff)
        lost = counts(prefix + [Turn("N", None, 3), Turn("W", "N", 4, out=True)])
        self.assertEqual(lost["answer_chain"]["misses"], 1)

    def test_lost_control_direct_bomb_and_new_trick_are_not_ordinary_answers(self):
        prefix = [Turn("S", None, 6), Turn("E", "S", 9)]
        lost = counts(prefix + [Turn("N", "E", 7), Turn("W", "N", 4, bomb=True, out=True)])
        self.assertEqual(lost["plain_answer"]["hits"], 1)
        self.assertEqual(lost["answer_control"]["misses"], 1)
        for ending in ([Turn("N", "E", 7, bomb=True, out=True)], [Turn("E", None, 4, out=True)]):
            report = counts(prefix + ending)
            self.assertEqual(report["plain_answer"]["misses"], 1)
            self.assertIsNone(report["answer_control"]["rate"])

    def test_original_actor_can_retake_after_passes(self):
        report = counts([Turn("S", None, 6), Turn("E", "S", 9), Turn("N", "E", 8, played=False),
                         Turn("W", "E", 7, played=False), Turn("S", "E", 6, out=True)])
        self.assertEqual(report["plain_answer"]["hits"], 1)
        self.assertEqual(report["partner_answer"]["hits"], 0)
        self.assertEqual(report["answer_exit"]["hits"], 1)

    def test_later_bomb_in_same_trick_is_not_pure_ordinary_recovery(self):
        prefix = [Turn("S", None, 6), Turn("E", "S", 9), Turn("N", "E", 7)]
        mixed = counts(prefix + [Turn("W", "N", 4, bomb=True), Turn("S", "W", 5, bomb=True, out=True)])
        self.assertEqual(mixed["answer_control"]["hits"], 1)
        self.assertEqual(mixed["plain_retake"]["hits"], 0)
        clean = counts(prefix + [Turn("N", None, 7, bomb=True, out=True)])
        self.assertEqual(clean["plain_retake"]["hits"], 1)
        self.assertEqual(clean["plain_chain"]["hits"], 1)

    def test_cover_and_voluntary_yield_have_explicit_misses(self):
        prefix = [Turn("E", None, 5), Turn("S", "E", 2, can_reply=True)]
        won = counts(prefix + [Turn("N", "S", 3, out=True)])
        lost = counts(prefix + [Turn("W", "S", 2, out=True)])
        for name in ("cover_control", "cover_first", "partner_control", "partner_exit"):
            self.assertEqual(won[name]["hits"], 1)
        self.assertEqual(lost["cover_control"]["misses"], 1)
        self.assertEqual(lost["cover_first"]["misses"], 1)
        passes = [Turn("N", None, 8), Turn("S", "N", 2, can_reply=True, played=False)]
        self.assertEqual(counts(passes + [Turn("N", None, 8, out=True)])["yield_lead"]["hits"], 1)
        self.assertEqual(counts(passes + [Turn("E", "N", 8, out=True)])["short_yield_lead"]["misses"], 1)

    def test_finished_partner_and_forced_pass_excluded_from_yield(self):
        turns = [Turn("N", None, 4, out=True),
                 Turn("S", "N", 0, owner_out=True, can_reply=True, played=False, before_first=False),
                 Turn("S", None, 0, before_first=False, out=True)]
        self.assertEqual(counts(turns)["yield_pass"]["total"], 0)
        self.assertEqual(counts(turns, "N")["receive_wind"]["hits"], 1)
        forced = [Turn("N", None, 8), Turn("S", "N", 2, played=False), Turn("N", None, 8, out=True)]
        self.assertIsNone(counts(forced)["yield_pass"]["rate"])


class TeamIsolationTests(unittest.TestCase):
    def test_profiles_and_switches_are_seat_local(self):
        data = tuple((n, {}) for n in range(1, 13))
        model = SimpleNamespace(net=object(), optimize_control=True, optimize_chain=True,
                                optimize_pressure=True, optimize_mc=True, optimize_team=True)
        for name in ("opponents", "counter_choices", "reserve_model", "rollout_opponent"):
            setattr(model, name, SimpleNamespace(games=data))
        with patch.dict("sys.modules", {"torch": SimpleNamespace(set_num_threads=lambda n: None)}), \
                patch.object(trial.mc.control, "Agent", return_value=SimpleNamespace(model=model)), \
                patch.object(trial.mc.control, "template", None, create=True):
            trial.setup(.85)
            for name in ("opponents", "counter_choices", "reserve_model"):
                self.assertEqual(getattr(model, name).games, data[:9])
            self.assertEqual(model.rollout_opponent.games, data[:10])
            self.assertEqual(len(data), 12)
            agents = trial.players("SN")
            self.assertTrue(all(x.model.optimize_mc and x.model.optimize_pressure for x in agents.values()))
            self.assertEqual({s for s, a in agents.items() if a.model.optimize_team}, {"S", "N"})
            self.assertFalse(any(a.model.optimize_team for a in trial.players("").values()))
            self.assertIsNot(agents["S"].model.rollout_opponent, agents["N"].model.rollout_opponent)
            self.assertIs(agents["S"].model.net, agents["E"].model.net)
            model.rollout_opponent.games = data[:9]
            with self.assertRaisesRegex(ValueError, "through 10"):
                trial.setup(.85)

    def test_both_sides_search_with_legacy_and_team_reasons(self):
        for reason in ("team_search", "monte_carlo"):
            trace = dict(override={"reason": reason}, monte_carlo={"team": True, "changed": True})
            row = trial.mc.search_record(trace, True, 17, "S", {"action": "pass"})
            self.assertTrue(row["team"] and row["applied"])

    def test_pair_and_mirror_run_old_search_on_baseline(self):
        class Agent:
            def __init__(self, team):
                self.team = team

            def act(self, req, trace):
                if req["seq"] == 1:
                    trace.update(monte_carlo=dict(team=self.team, mode="relay" if self.team else "endgame",
                                                  status="complete", changed=self.team, samples=4))
                    if self.team:
                        trace["override"] = {"reason": "monte_carlo"}
                    return dict(action="play", cards=["C4" if self.team else "C3"])
                if req["seq"] in (3, 7):
                    return dict(action="play", cards=req["hand"])
                return dict(action="pass")

        hands = dict(S=["C3", "C4"], E=["D5"], N=["H6"], W=["S7"])
        with patch.object(trial.mc, "deal", return_value=hands), \
                patch.object(trial, "players", side_effect=lambda side: {s: Agent(s in side) for s in "SENW"}):
            row, times = trial.pair((33, False))
            mirror, mtimes = trial.pair((33, True))
        self.assertEqual(row["divergence"]["candidate"]["monte_carlo"]["mode"], "relay")
        self.assertIsNone(mirror["divergence"])
        report = trial.summarize([row], times)
        mirror_report = trial.summarize([mirror], mtimes)
        self.assertEqual(report["search"]["candidate"]["applied"], 1)
        self.assertEqual(report["search"]["baseline"]["complete"], 1)
        for v in trial.mc.VERSIONS:
            self.assertEqual(mirror_report["search"][v]["complete"], 1)
            self.assertEqual(mirror_report["search"][v]["applied"], 0)
            self.assertEqual(report["team"][v]["partner_exit"]["hits"], 1)


if __name__ == "__main__":
    unittest.main()
