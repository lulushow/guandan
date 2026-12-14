"""Forecast, label isolation and paired-sample checks for the V2/V3 audit."""
from collections import Counter
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import handoff_calibration as cal


def proposal(**changes):
    row = dict(posterior={"A":.75,"K":.25}, reachable=.75, answered=.8,
               can_block=.6, blocked=.5, delivered=.25)
    return dict(row, **changes)


class HandoffCalibrationTests(unittest.TestCase):
    def test_rank_support_and_event_conservation(self):
        pool = Counter(["HA","DA","SK"])
        self.assertEqual(cal.validate(proposal(), pool), proposal())
        for change in (dict(posterior={"RJ":1.}),dict(posterior={"A":.9}),
                       dict(posterior={"A":-.1,"K":1.1}), dict(can_block=.49),
                       dict(delivered=.24), dict(answered=.49),dict(reachable=float("nan"))):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    cal.validate(proposal(**change),pool)

    def test_replay_requires_disjoint_deals_unless_archived(self):
        source = dict(results=[dict(seed=1,cases=[1],baseline_path=["a"])],
                      summary=dict(deals=1), replay_of=None)
        seen = set()
        cal.check(source,seen,{2})
        self.assertEqual(seen,{1})
        with self.assertRaisesRegex(ValueError,"duplicate"):
            cal.check(source,seen,{2})
        with self.assertRaisesRegex(ValueError,"overlap"):
            cal.check(source,set(),{1})
        source["replay_of"] = {"sha256":"archive"}
        with self.assertRaisesRegex(ValueError,"Unaudited"):
            cal.check(source,set(),{2})
        with self.assertRaisesRegex(ValueError,"prefixes"):
            cal.check(source,set(),{1},("known",{1:["wrong"]}))
        cal.check(source,set(),{1},("known",{1:["a"]}))

    def test_uses_the_frozen_v2_arm_and_physical_weighted_rank(self):
        old = proposal(delivered=.15, blocked=.6)
        v2 = proposal()
        new = proposal(delivered=.35, blocked=.4)
        row = dict(seed=9,rank=dict(step=6,uniform={"K":1.},weighted={"A":1.},actual="A"),
                   single=dict(step=10,old=old,new=v2,last="A",actual=dict(reachable=True,
                               answered=False,can_block=False,blocked=False,delivered=True)))
        candidate = dict(rank=(6,{"A":.5,"K":.5}),single=(10,new))
        record = dict(seed=9,baseline_path=[])
        with patch.object(cal,"candidate",return_value=candidate), \
                patch.object(cal.v2,"replay",return_value=row):
            with self.assertRaisesRegex(ValueError,"drift"):
                cal.replay(record,None,dict(row,seed=10))
            out = cal.replay(record,None,row)
        scores = cal.rename(cal.v2.summarize([out]))
        self.assertEqual(scores["first_opportunity_rank"]["v2"],0.)
        self.assertAlmostEqual(scores["first_opportunity_rank"]["v3"],.5)
        self.assertAlmostEqual(scores["delivered"]["v2"]["expected"],.25)
        self.assertAlmostEqual(scores["delivered"]["v3"]["expected"],.35)

    def test_cannot_compare_different_turns(self):
        with patch.object(cal,"candidate",return_value=dict(rank=(2,{}))), \
                patch.object(cal.v2,"replay",return_value=dict(rank=dict(step=3))):
            with self.assertRaisesRegex(ValueError,"Different opportunities"):
                cal.replay(dict(seed=2,baseline_path=[]),None)

    @unittest.skipUnless((cal.HERE/"delivery_natural.json").exists(),"No local trial archive")
    def test_forecast_receives_only_prefix_and_fixed_single(self):
        source = json.loads((cal.HERE/"delivery_natural.json").read_bytes())
        rec = next(r for r in source["results"] if r["cases"] and
                   not r["cases"][0]["old"]["single"] and any(c["old"]["single"] for c in r["cases"]))
        first = rec["cases"][0]["step"]
        single = next(c["step"] for c in rec["cases"] if c["old"]["single"])
        path = rec["baseline_path"]
        calls = []

        def check_prefix(req,events):
            calls.append(req["seq"])
            self.assertEqual(len(events), req["seq"]-1)
            self.assertEqual([e.response for e in events], [t["action"] for t in path[:req["seq"]-1]])
            self.assertFalse(set(req) & {"hands","hindsight_partner","candidate","alternative_path"})

        def weights(req, events, pool):
            check_prefix(req,events)
            return dict.fromkeys(+pool,1.)

        def forecast(req, events, move, risk, opponent):
            check_prefix(req,events)
            self.assertEqual(list(move.cards),path[single-1]["action"]["cards"])
            self.assertTrue(opponent.calibrate_bombs)
            self.assertEqual(len(risk.stock)-sum(risk.sizes),1)
            _,pool = cal.v2.public_remainder(req,events)
            return proposal(posterior=cal.v2.rank_mass(+pool))

        model = SimpleNamespace(last_weights=weights,forecast=forecast)
        out = cal.candidate(rec["seed"],path[:single],model)
        self.assertEqual(calls,[first,single])
        self.assertEqual((out["rank"][0], out["single"][0]),(first,single))


if __name__=="__main__":
    unittest.main()
