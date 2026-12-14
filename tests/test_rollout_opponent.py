"""Conditional rollout calibration is collected only from earlier completed games."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from review.build_rollout_opponent import EXPORT, build, opportunities
from review.evaluate_rollout_opponent import evaluate, loss
from rollout_opponent import SCHEMA, RolloutOpponent, context, load_profile
from rules import classify


SINGLE = classify(["S4"])
BOMB = classify("D7 C7 S7 H7".split())


def example(no=1):
    return dict(id=f"DEBUG-{no}", no=no,
                replies=[[*context(10, 7, SINGLE, True, True), 0, 0, 5]],
                leads=[[1, "PAIR", 2, 8, 7], [1, "SINGLE", 2, 8, 1]])


def early_game(hand, actor="E", first="S3", lead=None):
    start = dict(S=[first, "S5"] if lead is None else lead, E=hand, N=["H9"], W=["D10"])
    steps = [dict(seq=1, seat="S", action="play", cardType="SINGLE", cards=[first]),
             dict(seq=2, seat="E", action="pass", cardType=None)]
    return dict(firstSeat="S", initialHands=start, steps=steps, mySeats=["S", "N"], opponentSeats=[actor])


class ConditionalRatesTests(unittest.TestCase):
    def setUp(self):
        self.model = RolloutOpponent(None)
        self.model.games = ((1, example()), (3, example(3)))

    def test_profile_has_no_same_game_future_or_non_debug_effect(self):
        model = self.model
        args = (10, 7, SINGLE, True, True)
        cold = model.rates(*args)
        model.prepare("DEBUG", 1)
        self.assertEqual(cold, model.rates(*args))
        self.assertEqual(model.lead_weight(10, "PAIR"), 1.)
        model.prepare("DEBUG", 2)
        first = model.rates(*args)
        self.assertGreater(first[2], cold[2])
        self.assertGreater(model.lead_weight(10, "PAIR"), 1.)
        self.assertLess(model.lead_weight(10, "SINGLE"), 1.)
        model.prepare("DEBUG", 3)
        self.assertEqual(first, model.rates(*args))
        model.prepare("DEBUG", 4)
        self.assertGreater(model.rates(*args)[2], first[2])
        for stage in ("CHECK", "R1", "FINAL"):
            model.prepare(stage, 100)
            self.assertEqual(cold, model.rates(*args))
            self.assertEqual(model.lead_weight(10, "PAIR"), 1.)

    def test_legal_masks_and_smoothing(self):
        self.model.prepare("DEBUG", 2)
        for plain, bomb in ((True, True), (False, True), (True, False), (False, False)):
            rates = self.model.rates(10, 7, SINGLE, plain, bomb)
            self.assertAlmostEqual(sum(rates), 1.)
            self.assertGreater(rates[0], 0.)
            self.assertEqual(rates[1] > 0, plain)
            self.assertEqual(rates[2] > 0, bomb)
        self.assertEqual(self.model.rates(10, 7, BOMB, True, True)[1], 0.)
        self.assertGreater(self.model.rates(10, 2, SINGLE, False, True)[2],
                           self.model.rates(10, 23, SINGLE, False, True)[2])

    def test_shape_rank_threat_and_size_each_adjust_similarity(self):
        self.model.prepare("DEBUG", 2)
        rate = self.model.rates(10, 7, SINGLE, True, True)[2]
        for hand, owner, target in ((14, 7, SINGLE), (10, 22, SINGLE), (10, 7, classify(["SA"])),
                                    (10, 7, classify(["S4", "H4"]))):
            self.assertLess(self.model.rates(hand, owner, target, True, True)[2], rate)

    def test_beta_blend_is_limited_to_bomb_only_replies_to_ordinary_plays(self):
        self.model.calibrate_bombs = False  # Previous policy, retained for A/B tests.
        args = (10, 7, SINGLE, False, True)
        first = example(1)
        first["replies"].append([*context(*args), 1, 0, 3])
        future = example(2)
        future["replies"].append([*context(*args), 40, 0, 0])
        self.model.games = ((1, first), (2, future))
        self.model.prepare("DEBUG", 2)
        for left, expected in ((7, 4 / 6), (12, 4 / 6), (13, .5)):
            position = (10, left, SINGLE, False, True)
            base = self.model._unblended(context(*position))[2]
            self.assertAlmostEqual(self.model.rates(*position)[2], (base + expected) / 2)
        for other in ((10, 7, BOMB, False, True), (10, 7, SINGLE, True, True)):
            self.assertEqual(self.model.rates(*other), self.model._unblended(context(*other)))

    def test_bad_profile_and_duplicate_numbers_are_ignored(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            self.assertEqual(load_profile(path), ())
            game = example()
            path.write_text(json.dumps(dict(schema=SCHEMA, games=[game])))
            self.assertEqual(load_profile(path), ((1, game),))
            bad = deepcopy(game)
            bad["replies"][0][0] = 1  # Contains bombs despite a plain-only menu.
            for games in ([bad], [game, dict(game, id="other")], [game, dict(game, no=2)],
                          [dict(game, leads=[[1, "PAIR", 2, 3, 4]])]):
                path.write_text(json.dumps(dict(schema=SCHEMA, games=games)))
                self.assertEqual(load_profile(path), ())

    def test_no_forced_or_ally_observations(self):
        self.assertFalse(list(opportunities(early_game(["S4"]))))  # Can finish directly.
        self.assertFalse(list(opportunities(early_game(["S3", "C3"]))))  # Cannot beat.
        self.assertFalse(list(opportunities(early_game(["S4", "S6"], lead=["S3"]))))  # Owner out.
        other = early_game(["S4", "S6"])
        other["mySeats"] = ["N"]
        self.assertFalse(list(opportunities(other)))
        mode, features, label = next(opportunities(early_game(["S4", "S6"])))
        self.assertEqual((mode, features[-2:], label), ("reply", (True, False), 0))
        _, features, _ = next(opportunities(early_game(["S3", "H3", "C3", "H2", "D7"])))
        self.assertEqual(features[-1], True)

    def test_three_class_brier_is_sum_per_observation(self):
        metric = loss([dict(label=1, old=(.25, .5, .25))], "old")
        self.assertEqual(metric["brier"], .375)
        self.assertAlmostEqual(metric["log_loss"], .6931472)

    @unittest.skipUnless((EXPORT / "matches.json").is_file(), "Local verified export unavailable")
    def test_full_export_build_and_rolling_denominators(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            games = build(EXPORT, path)
            self.assertEqual(list(load_profile(path)), [(g["no"], g) for g in games])
            self.assertEqual([g["no"] for g in games], list(range(1, 11)))
            self.assertTrue(all(set(g) == {"id", "no", "replies", "leads"} for g in games))
            report = evaluate(EXPORT)
            self.assertEqual(report["all"]["n"], sum(sum(r[-3:]) for g in games for r in g["replies"]))
            self.assertEqual(report["leads"]["n"], sum(r[-1] for g in games for r in g["leads"]))
            self.assertEqual([r["previous_games"] for r in report["games"]], list(range(10)))
            self.assertEqual(report["games"][0]["learned"], report["games"][0]["prior"])
