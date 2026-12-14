"""Verify the calibration comparison keeps both complete team policies isolated."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_bomb_calibration as trial
from rollout_opponent import RolloutOpponent
from rules import classify


def template():
    model = SimpleNamespace(net=object(), optimize_mc=True, optimize_team=False,
                            optimize_pressure=True, optimize_chain=True, optimize_control=True,
                            rollout_opponent=RolloutOpponent())
    for name in ("opponents", "counter_choices", "reserve_model"):
        setattr(model, name, SimpleNamespace(games=tuple((n, {}) for n in range(1, 13))))
    return SimpleNamespace(model=model)


class CalibrationTests(unittest.TestCase):
    def test_crossover_and_mirror_keep_both_team_models_and_frozen_priors(self):
        source = template()
        source.model.rollout_opponent.games += ((11, {}),)
        with patch.dict("sys.modules", {"torch": SimpleNamespace(set_num_threads=lambda n: None)}), \
                patch.object(trial.mc.control, "Agent", return_value=source), \
                patch.object(trial.mc.control, "template", None, create=True):
            trial.setup(.85)
            for side in ("SN", "EW", ""):
                agents = trial.players(side)
                for seat, agent in agents.items():
                    m = agent.model
                    self.assertTrue(m.optimize_chain and m.optimize_pressure and m.optimize_mc and m.optimize_team)
                    self.assertEqual(m.rollout_opponent.calibrate_bombs, seat in side)
                    self.assertEqual([n for n, _ in m.rollout_opponent.games], list(range(1, 11)))
                    for name in ("opponents", "counter_choices", "reserve_model"):
                        self.assertEqual(len(getattr(m, name).games), 9)
                self.assertIsNot(agents["N"].model.rollout_opponent, agents["S"].model.rollout_opponent)
                self.assertIs(agents["N"].model.net, agents["S"].model.net)

    def test_real_profile_switch_changes_only_the_bomb_only_response(self):
        with patch.object(trial.mc.control, "template", template(), create=True):
            seats = trial.players("SN")
        new, old = (seats[s].model.rollout_opponent for s in "SE")
        for profile in (new, old):
            profile.prepare("DEBUG", 11)
        plain, bomb = classify(["S4"]), classify(["S4", "D4", "C4", "H4"])
        for target, can_plain, can_bomb in ((plain, True, True), (plain, True, False), (bomb, False, False)):
            args = (9, 2, target, can_plain, can_bomb)
            self.assertEqual(new.rates(*args), old.rates(*args))
        for target in (plain, bomb):
            args = (9, 2, target, False, True)
            self.assertNotEqual(new.rates(*args), old.rates(*args))
            self.assertEqual(new.rates(*args)[1], 0.)
        for profile in (new, old):
            profile.prepare("MATCH", 11)
        self.assertEqual(new.rates(*args), old.rates(*args))

    def test_cached_or_missing_switch_fails_closed(self):
        for profile in (SimpleNamespace(key=None), SimpleNamespace(key=("DEBUG", 11), calibrate_bombs=True)):
            source = template()
            source.model.rollout_opponent = profile
            with patch.object(trial.mc.control, "template", source, create=True), self.assertRaises(ValueError):
                trial.players("SN")

    def test_original_mc_pair_receives_calibration_factory_and_team_analytics(self):
        class Seat:
            def act(self, req, trace):
                if req["seq"] == 1:
                    trace["monte_carlo"] = dict(status="complete", mode="relay", team=True)
                    return dict(action="play", cards=["C3"])
                if req["seq"] in (3, 7):
                    return dict(action="play", cards=req["hand"])
                return dict(action="pass")

        hands = dict(S=["C3", "C4"], E=["D5"], N=["H6"], W=["S7"])
        with patch.object(trial.mc, "deal", return_value=hands), \
                patch.object(trial, "players", side_effect=lambda _: {s: Seat() for s in "SENW"}) as factory:
            row, times = trial.pair((17, False))
            mirror, _ = trial.pair((17, True))
        self.assertEqual([call.args[0] for call in factory.call_args_list], ["SN", "EW", "", ""])
        self.assertEqual([g["calibrated_seats"] for g in row["games"]], [list("SN"), list("EW")])
        self.assertEqual([g["calibrated_seats"] for g in mirror["games"]], [[], []])
        report = trial.summarize([row], times)
        self.assertEqual(report["changed_deals"], 0)
        for side in trial.mc.VERSIONS:
            self.assertEqual(report["search"][side]["complete"], 1)
            self.assertEqual(report["team"][side]["partner_exit"]["hits"], 1)


if __name__ == "__main__":
    unittest.main()
