from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from danlm_history import Event
from opponent_model import Frequencies, OpponentModel, load_profile, observe_key
from rules import DECK, classify


class ProbabilityTests(unittest.TestCase):
    def test_context_smoothing_and_legal_shapes(self):
        stats = Frequencies()
        counts = dict(S=9, E=12, N=7, W=15)
        target = classify("C5 S5".split())
        cold = stats.predict("E", counts, "S", target)
        stats.add(observe_key("E", counts, "S", target, None), 15)
        single = classify(["C3"])
        stats.add(observe_key("E", counts, "S", single, classify(["D8"])), 15)
        same = stats.predict("E", counts, "S", target)
        self.assertGreater(same.passed, cold.passed)
        self.assertLess(same.passed, 1.)
        self.assertGreater(same.passed, stats.predict("E", counts, "S", single).passed)
        self.assertNotEqual(same.passed, stats.predict("E", dict(counts, E=5), "S", target).passed)
        self.assertNotEqual(same.passed, stats.predict("E", dict(counts, S=15), "S", target).passed)
        self.assertEqual(stats.predict("E", counts, "W", target).observations, 0)
        self.assertEqual(stats.predict("E", counts, None, None).passed, 0.)
        self.assertAlmostEqual(same.passed + same.bomb + same.ordinary, 1.)
        self.assertEqual(stats.predict("E", dict(counts, E=1), "S", target).passed, 1.)
        flush = classify("D4 D5 D6 D7 D8".split())
        self.assertNotIn("BOMB", stats.predict("E", dict(counts, E=5), "S", flush).probabilities)
        jokers = classify("BJ BJ RJ RJ".split())
        self.assertEqual(stats.predict("E", counts, "S", jokers).passed, 1.)

    def test_no_malformed_prior_or_lookahead(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "temp.json"
            self.assertEqual(load_profile(path), ())
            path.write_text('{"schema":1,"games":[{"bad":1}]}', encoding="utf8")
            self.assertEqual(load_profile(path), ())
            model = OpponentModel(path)
        example = ["rival", "23", "SINGLE", "mid", "9", "race", "PASS", 6]
        model.games = ((1, [example]), (3, [example]), (4, [example]))
        req = self.request(3)
        self.assertTrue(model.update(req, []))
        self.assertEqual(model.prior_games, 1)
        self.assertEqual(model.stats.tables["rival", "ordinary"]["PASS"], 6)
        self.assertTrue(model.update(dict(req, stage="R1"), []))
        self.assertEqual(model.prior_games, 0)
        self.assertFalse(model.stats.tables)

    def request(self, number):
        return dict(round=0, stage="DEBUG", game_no=number, seq=1, seat="S",
                    hand=list(DECK[:27]), current_trick=[], finished=[])

    def test_public_updates_retry_check_gap_and_new_game(self):
        model = OpponentModel()
        model.games = ()
        model.carry_debug = True
        req = self.request(1)
        events = [Event("S", classify(["S3"]).response(), False)]
        events += [Event(s, {"action": "pass"}, False) for s in "ENW"]
        next_req = dict(req, seq=5, hand=req["hand"][1:])
        self.assertTrue(model.update(next_req, events))
        self.assertTrue(model.update(next_req, events))
        self.assertEqual(model.observed.total(), 2)  # No teammate pass.
        self.assertFalse(model.update(dict(req, stage="CHECK"), []))
        self.assertEqual(model.used, 4)
        self.assertTrue(model.update(self.request(2), []))
        self.assertEqual(model.stats.tables["rival", "ordinary"]["PASS"], 2)
        self.assertEqual(model.counts, dict.fromkeys("SENW", 27))
        self.assertEqual(model.used, 0)
        self.assertFalse(model.update(dict(next_req, game_no=2), events[:-1], False))
        self.assertTrue(model.update(self.request(3), []))
        self.assertEqual(model.prior_games, 1)
        self.assertNotIn(2, model.recent)

    def test_imported_game_supersedes_live_frequencies(self):
        model = OpponentModel()
        model.carry_debug = True
        model.games = ((1, [["rival", "20", "SINGLE", "mid", "7", "race", "PASS", 7]]),)
        model.update(self.request(1), [])
        model.observed["rival", "27", "SINGLE", "low", "26", "race", "PASS"] = 1
        model.update(self.request(2), [])
        self.assertEqual(model.stats.tables["rival", "ordinary"]["PASS"], 7)
        self.assertEqual(model.prior_games, 1)


if __name__ == "__main__":
    unittest.main()
