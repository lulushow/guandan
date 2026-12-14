"""The report should measure actual play independently of the predicted line."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_chain as trial
from review.compare_chain import Turn


def play(seat, owner=None, **fields):
    return Turn(seat, owner, 12, **fields)


class ChainMetricsTests(unittest.TestCase):
    def test_first_interruption_including_partner_and_terminal_responses(self):
        bomb, first = play("S", "W", bomb=True), play("S")
        passes = [play(s, "S", played=False) for s in "ENW"]
        for response, expected in [
            (play("E", "S", out=True, bomb=True), "bomb_cut"),
            (play("W", "S", out=True), "ordinary_cut"),
            (play("N", "S", out=True, bomb=True), "partner_take"),
            (play("S", out=True), "second_lead"),
        ]:
            turns = [bomb, *passes, first, *passes, response]
            event, = trial.race_events(turns)
            self.assertEqual(event, dict(step=1, result_step=9, seat="S", stage=expected, ended=True))
            c = trial.race_counts([event], response.seat, "EW")["baseline"]
            self.assertEqual(c["exposed"], 1)
            self.assertEqual(c["open_second"] + c["open_cut"] + c["open_partner"], 0)
            self.assertEqual(c["bombs_won"], int(response.seat in "SN"))

    def test_open_partner_separate_from_opponent_interceptions(self):
        c = Counter()
        for seat, bomb in (("N", False), ("E", True), ("W", False)):
            first = "N" if seat == "N" else "E"
            plays = [play("S", bomb=True), play("S"), play(seat, "S", bomb=bomb),
                     play(first, seat if first != seat else None, out=True)]
            c.update(trial.race_counts(trial.race_events(plays), first, "SN")["candidate"])
        report = trial.race_summary(c)["team_first"]
        self.assertEqual(report["open_cut"], dict(hits=0, total=2, rate=0.))
        self.assertEqual(report["open_partner"], dict(hits=1, total=1, rate=1.))

    def test_first_exit_and_direct_counter_are_not_at_risk_again(self):
        for reply, stage in [(play("N", "S", bomb=True, out=True), "partner_counter"),
                             (play("E", "S", bomb=True, out=True), "countered"),
                             (play("S", out=True), "first_exit")]:
            rows = [play("S", bomb=True), reply, play("N", bomb=True, before_first=False)]
            event, = trial.race_events(rows)
            self.assertEqual(event["stage"], stage)
            c = trial.race_counts([event], reply.seat, "SN")["candidate"]
            self.assertEqual(c["chain"], int(stage == "first_exit"))
            self.assertEqual(c["exposed"], 0)
            self.assertIsNone(trial.race_summary(c)["rates"]["intercepted"]["rate"])

    def test_overlapping_bombs_count_per_event_but_not_twice_per_game(self):
        rows = [play("S", bomb=True), play("S", bomb=True), play("S"), play("E", "S"),
                play("W", "E", out=True)]
        events = list(trial.race_events(rows))
        self.assertEqual([e["stage"] for e in events], ["second_lead", "ordinary_cut"])
        result = trial.race_counts(events, "W", "SN")
        c = result["candidate"]
        self.assertEqual((c["open_second"], c["open_cut"]), (1, 1))
        self.assertEqual((c["chain"], c["no_chain"]), (1, 1))
        self.assertEqual((c["game_chain"], c["game_no_chain"]), (1, 0))
        self.assertEqual(result["baseline"]["game_no_bomb_won"], 1)
        rates = trial.race_summary(c)
        self.assertEqual(rates["rates"]["intercepted"]["rate"], .5)
        self.assertEqual(rates["team_first"]["game_chain"]["rate"], 0.)
        self.assertIsNone(rates["team_first"]["game_no_chain"]["rate"])
        self.assertEqual(c["chain"], trial.control.outcomes(rows)["S"]["two_leads"])

    def test_first_flip_always_follows_the_changed_seats_team(self):
        self.assertEqual(trial.flip("W", "E", "W"), "same")
        self.assertEqual(trial.flip("E", "W", "N"), "gained")
        self.assertEqual(trial.flip("N", "W", "S"), "lost")

    def test_partial_rollout_votes_do_not_count(self):
        calls = Counter()
        trial.count_call(calls, dict(head_trial=dict(timeout=True, gained=7),
                                     post_bomb=dict(timeout=True)), 110.)
        trial.count_call(calls, dict(head_trial=dict(pairs=12, gained=4, lost=1, adjustment=.04)), 98.)
        self.assertEqual((calls["head_trial_attempts"], calls["head_trial_complete"],
                          calls["head_trial_timeouts"], calls["post_bomb_timeouts"]), (2, 1, 1, 1))
        self.assertEqual((calls["head_trial_pairs"], calls["head_trial_gained"],
                          calls["head_trial_lost"], calls["head_trial_positive"]), (12, 4, 1, 1))
        self.assertEqual((calls["timeouts"], calls["fallbacks"]), (0, 0))
        trial.count_call(calls, dict(head_trial=dict(pairs=12, adjustment=.02, applied=0.)), 20.)
        self.assertEqual(calls["head_trial_positive"], 1)

    def test_countered_and_partner_rollout_counts_require_complete_trials(self):
        calls = Counter()
        for timeout in (True, False, False):
            trial.count_call(calls, dict(head_trial=dict(timeout=timeout, countered=7, countered_wins=2,
                                                         mate_first=4)), 38.)
        self.assertEqual((calls["head_trial_countered"], calls["head_trial_countered_wins"],
                          calls["head_trial_mate_first"]), (14, 4, 8))

    def test_both_seats_get_control_only_candidate_has_chain(self):
        template = SimpleNamespace(model=SimpleNamespace(net=object(), optimize_control=True))
        with patch.object(trial.control, "template", template, create=True):
            seats = trial.players("EW")
            self.assertTrue(all(a.model.optimize_control for a in seats.values()))
            self.assertEqual({s for s, a in seats.items() if a.model.optimize_chain}, set("EW"))
            self.assertFalse(any(a.model.optimize_chain for a in trial.players("").values()))
            self.assertIsNot(seats["E"].model, seats["W"].model)
            self.assertIs(seats["E"].model.net, seats["W"].model.net)

    def test_single_change_replay_uses_same_prefix_and_control_on_both_branches(self):
        class Seat:
            def act(self, req, trace):
                return dict(action="play", cards=req["hand"]) if req["seat"] == "N" else dict(action="pass")

        hands = dict(S=["C3", "H3"], E=["D4"], N=["D6"], W=["S7"])
        divergence = dict(step=2, seat="E", candidate=dict(action=dict(action="play", cards=["D4"])),
                          baseline=dict(action=dict(action="pass")))
        with patch.object(trial, "players", side_effect=lambda side: {s: Seat() for s in "SENW"}) as player, \
                patch.object(trial, "observed_action") as observed:
            report = trial.isolated(hands, 44, [dict(action="play", cards=["C3"])], divergence)
        self.assertEqual(report["flip"], "gained")
        self.assertEqual(report["first"], {"candidate": "E", "baseline": "N"})
        self.assertEqual(report["calls"]["decisions"], 1)
        self.assertEqual([call.args[0] for call in player.call_args_list], ["", ""])
        self.assertEqual([call.args[0]["game_no"] for call in observed.call_args_list], [44] * 4)
        self.assertEqual([call.args[2]["action"] for call in observed.call_args_list], ["play"] * 3 + ["pass"])

    def test_crossovers_and_single_action_controls_need_separate_results(self):
        candidate = dict(reason="play_bomb", action=dict(action="play", cards=["S4"] * 4))
        baseline = dict(reason="model", action=dict(action="pass"))
        games = [dict(side=s, first=first, points=1, baseline_points=0, race=[],
                      calls={v: Counter() for v in trial.VERSIONS}) for s, first in [("SN", "S"), ("EW", "W")]]
        changed = dict(candidate=candidate, baseline=baseline, before_first=True, flip="gained",
                       isolated=dict(flip="same", calls={"decisions": 10}))
        summary = trial.summarize([dict(games=games, divergence=changed)],
                                  {v: [1., 2.] for v in trial.VERSIONS})
        self.assertEqual(summary["paired"]["gained"], 1)
        self.assertEqual(summary["isolated"]["gained"], 0)
        self.assertEqual(summary["branch_calls"]["decisions"], 10)
        self.assertEqual(summary["race"]["candidate"]["team_first"]["game_no_bomb"]["rate"], 1.)
        self.assertEqual(summary["race"]["baseline"]["team_first"]["game_no_bomb"]["rate"], 0.)
