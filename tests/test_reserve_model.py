"""Guard the observation boundary between prior DEBUG replays and live decisions."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reserve_model import ReserveModel, SCHEMA, load_reserve
from review.build_reserve import build, choice, reserve_sample, uniform_hold
from rules import classify

if __package__:
    from .test_build_opponents import game, snapshot
else:
    from test_build_opponents import game, snapshot


PASS = dict(action="pass")


class ReserveTests(unittest.TestCase):
    def test_ordinary_capability_and_forced_pass(self):
        target = classify(["SA"])
        self.assertIsNone(choice(["S3", "D3", "S4"], target, 3, PASS))
        self.assertIsNone(choice(["S3", "D3", "S4"], None, 3, PASS))
        self.assertIsNone(choice("CK SK DK HK".split(), classify("S3 H3 C3 D3".split()), 3, PASS))
        self.assertEqual(choice(["S2"], target, 13, PASS),
                         ((False, False, True), (1, 0, 0, 0)))
        self.assertEqual(choice("S4 D4 H4 H2".split(), target, 12, PASS),
                         ((True, True, True), (1, 0, 0, 1)))
        self.assertEqual(choice("S4 S5 S6 S7 S8".split(), target, 12, PASS),
                         ((True, True, False), (1, 0, 0, 1)))
        self.assertEqual(choice("RJ RJ BJ BJ".split(), classify(["RJ"]), 1,
                                classify("RJ RJ BJ BJ".split()).response()),
                         ((True, True, False), (0, 0, 1, 0)))

    def test_ordinary_play_can_break_or_preserve_a_bomb(self):
        target = classify(["D4"])
        played = classify(["C5"]).response()
        self.assertEqual(choice("C5 D5 H5 S5".split(), target, 2, played),
                         ((True, True, True), (0, 1, 0, 0)))
        self.assertEqual(choice("C5 D5 H5 S5 S5".split(), target, 2, played),
                         ((True, True, True), (0, 1, 0, 1)))

    def test_no_teammate_or_post_first_decisions_and_one_exposure_per_band(self):
        # S and N are rivals. S leads every trick to first, N passes, then
        # N receives the wind. Neither S's leads nor N's passes are replies to us.
        rival_lead = game(side="WE")
        row = reserve_sample(rival_lead)
        self.assertEqual(row["choices"], [])
        self.assertEqual([v[:2] for v in row["hold"]], [[6,1], [12,1], [18,1], [27,2]])
        self.assertEqual(reserve_sample(game())["choices"],
                         [[False,True,True,28,0,0,28], [True,True,True,24,0,0,24]])
        rival_lead["steps"][-1]["source"] = "FALLBACK"
        self.assertIsNone(reserve_sample(rival_lead))

    def test_uniform_pool_is_physical_and_deterministic(self):
        pool = Counter("SK SK CK DK D6 D8".split())
        self.assertEqual(uniform_hold(pool, 3), 0.)
        self.assertEqual(uniform_hold(pool, 6), 1.)
        self.assertEqual(uniform_hold(pool, 4), uniform_hold(Counter(reversed(list(pool.elements()))), 4))
        self.assertAlmostEqual(uniform_hold(pool, 4), 1 / 15, delta=.04)
        self.assertEqual(uniform_hold(Counter("S4 D5 S6 D7 S8".split()), 5), 0.)

    def test_prefix_probabilities_separate_bomb_and_nonbomb_denominators(self):
        first = dict(hold=[[6, 2, 2, .01], [12, 2, 1, .5]],
                     choices=[[True,True,True,1,4,2,5], [True,False,True,1,2,0,0],
                              [True,True,False,4,0,1,4], [False,True,False,1,0,4,1]])
        future = dict(hold=[[6, 2, 0, 1.]], choices=[[True,True,True,0,0,12,0]])
        model = ReserveModel()
        model.games = ((1, first), (3, future))
        model.prepare("DEBUG", 3)
        self.assertEqual(model.odds(3), (1., 0))
        self.assertEqual(model.odds(4), (3., 2))
        self.assertGreater(model.odds(11)[0], 1.)
        self.assertEqual(model.willingness(12, True), (3 / 9, 7))
        self.assertEqual(model.willingness(12, False), (2 / 7, 5))
        self.assertEqual(model.willingness(13, False), (5 / 7, 5))
        self.assertEqual(model.plain_rate(12, True), (5 / 7, 5))
        self.assertEqual(model.plain_rate(12, False), (3 / 5, 3))
        model.prepare("DEBUG", 4)
        self.assertEqual(model.willingness(12, True), (15 / 21, 19))
        for stage, number in [("DEBUG",1), ("CHECK",10), ("R1",10)]:
            model.prepare(stage, number)
            self.assertEqual(model.odds(4), (1., 0))
            self.assertEqual(model.willingness(6, False), (.5, 0))
            self.assertEqual(model.plain_rate(6, True), (.5, 0))

    def test_invalid_profile_is_neutral(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            self.assertEqual(load_reserve(path), ())
            record = dict(id="g", no=1, hold=[], choices=[])
            for rows in ([record, dict(record, id="ambiguous")],
                         [dict(record, hold=[[6, 1, 2, 1.]])],
                         [dict(record, hold=[[6, 1, 1, float("nan")]])],
                         [dict(record, choices=[[True,False,False,1,0,0,0]])],
                         [dict(record, choices=[[True,True,False,1,1,0,2]])]):
                path.write_text(json.dumps(dict(schema=SCHEMA, games=rows)), encoding="utf8")
                self.assertEqual(load_reserve(path), ())

    def test_repeated_snapshots_are_deduplicated_without_hands(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "profile.json"
            one = snapshot(root, [game(side="WE")])
            snapshot(root, [game(side="WE")], "000001")
            rows = build(root, output)
            self.assertEqual(len(rows), 1)
            self.assertEqual(set(rows[0]), {"id", "no", "hold", "choices"})
            self.assertEqual(load_reserve(output), ((1, rows[0]),))
            self.assertEqual(build(one, output), rows)
            before = output.read_bytes()
            snapshot(root, [game(2, side="WE")], "000002")
            with patch.object(Path, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                build(root, output)
            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(list(root.glob(".profile.json-*")), [])
