"""Checks for holding the natural opening and scoring labels only after simulation."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import delivery_calibration as d
from rules import CODES


def path(*actions):
    return [dict(step=i+1, seat=d.SEATS[i%4], lead=i==0,
                 action=(dict(action="play", cards=cards.split()) if cards else dict(action="pass")))
            for i,cards in enumerate(actions)]


class DeliveryCalibrationTests(unittest.TestCase):
    def test_counterfactual_capacity_and_actual_interception_are_separate(self):
        row = d.label(path("C3", "D5", "S6"), ["D5", "D7"], "S6")
        self.assertEqual(row, dict(reachable=True, answered=True, can_block=True,
                                   blocked=False, delivered=True))
        row = d.label(path("C3", None, "S6"), ["D5", "H4"], "S6")
        self.assertTrue(row["delivered"])
        self.assertFalse(row["can_block"] or row["answered"])

    def test_an_enemy_exit_can_block_even_below_the_partner(self):
        row = d.label(path("C3", "D5"), ["D5"], "S6")
        self.assertTrue(row["blocked"] and row["can_block"])
        tied = d.label(path("C3", "D5"), ["D5"], "S3")
        self.assertTrue(tied["answered"])
        self.assertFalse(tied["blocked"] or tied["reachable"] or tied["can_block"])

    def test_bomb_blocks_even_a_joker(self):
        cards = "C3 S3 H3 D3"
        row = d.label(path("C6", cards), cards.split(), "RJ")
        self.assertTrue(row["can_block"] and row["blocked"])
        self.assertFalse(row["delivered"])

    def test_brier_uses_all_ranks_and_paired_support(self):
        self.assertAlmostEqual(d.rank_brier({"A":.75,"RJ":.25}, "RJ"), 1.125)
        self.assertEqual(d.rank_brier({"A":1.}, "RJ"), 2.)
        hit = dict(actual=dict(blocked=True, reachable=True),
                   old=dict(blocked=.1, reachable=.5), new=dict(blocked=.4, reachable=.5))
        unsupported = dict(hit, old=dict(blocked=0., reachable=0.))
        too_high = dict(hit, actual=dict(blocked=False, reachable=False))
        res = d.binary([hit, unsupported, too_high], "blocked", "reachable")
        self.assertEqual((res["n"], res["observed"], res["excluded_zero_support"]), (1,1,1))
        self.assertAlmostEqual(res["brier_delta"], -.60)

    def test_baseline_observer_does_not_change_allocations(self):
        bits = [1 << CODES.index(c) for c in ("S3", "H5", "S6")]
        allocations = [(bits[0], bits[1], 3.), (bits[0], bits[2], 1.)]
        tracker = d.OriginalTracker(dict.fromkeys(CODES, 1.))
        result = tracker.condition(SimpleNamespace(stock=bits), allocations, float("inf"))
        self.assertIs(result, allocations)
        self.assertEqual(tracker.posterior, {"6": .75, "5": .25})

    @unittest.skipUnless((d.HERE / "feed_dev.json").is_file(), "No historical trial archive")
    def test_first_rank_and_first_actual_single_can_differ(self):
        raw = json.loads((d.HERE/"feed_dev.json").read_bytes())
        rec = next(r for r in raw["results"] if r["cases"] and not r["cases"][0]["old"]["single"]
                   and any(c["old"]["single"] for c in r["cases"]))
        first = rec["cases"][0]["step"]
        offer = next(c["step"] for c in rec["cases"] if c["old"]["single"])
        with patch.object(d, "forecast", wraps=d.forecast) as predict:
            out = d.replay(rec, 12)
        self.assertEqual([c.args[0]["seq"] for c in predict.call_args_list], [first, offer])
        self.assertEqual((out["rank"]["step"], out["single"]["step"]), (first, offer))
        for call in predict.call_args_list:
            request, events, move, _ = call.args
            self.assertEqual(len(events), request["seq"]-1)
            self.assertNotIn("hindsight_partner", request)
            self.assertNotIn("hands", request)
            if move:
                self.assertEqual(list(move.cards), rec["baseline_path"][offer-1]["action"]["cards"])
        rec["cases"][0]["hindsight_partner"] = "invalid"
        with patch.object(d, "forecast", wraps=d.forecast) as predict:
            with self.assertRaisesRegex(ValueError, "Incorrect case label"):
                d.replay(rec, 12)
            self.assertEqual(predict.call_count, 2)

    def test_only_distinct_natural_deals(self):
        fake = dict(seed=1, cases=[], baseline_path=None)
        for records, previous in (([fake, fake], None), ([fake], {"source": "replay"})):
            raw = json.dumps(dict(results=records, replay_of=previous, summary={"deals":len(records)}))
            source = SimpleNamespace(read_bytes=lambda:raw.encode())
            with self.assertRaisesRegex(ValueError, "natural"):
                d.run(source, 128)


if __name__ == "__main__":
    unittest.main()
