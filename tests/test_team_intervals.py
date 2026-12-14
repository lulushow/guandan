import unittest

from review.team_intervals import intervals


def sample():
    rows = []
    for seed in range(3):
        games = []
        for side in ("SN","EW"):
            games.append(dict(side=side, first=side[0], points=2, baseline_points=0, calls={
                "candidate": dict(answer_lead=2,answer_chain=2),
                "baseline": dict(answer_lead=2,answer_chain=1)}))
        rows.append(dict(seed=seed,games=games))
    return dict(complete=True,summary=dict(deals=3),results=rows)


class IntervalTests(unittest.TestCase):
    def test_known_paired_margins_and_missing_opportunities(self):
        stats = intervals(sample(), repetitions=30)["results"]
        self.assertEqual(stats["first"]["interval95"],[1.,1.])
        self.assertEqual(stats["points"]["interval95"],[2.,2.])
        self.assertEqual(stats["chain_given_lead"]["interval95"],[.5,.5])
        self.assertIsNone(stats["receive_wind"])

    def test_opportunities_weight_rates_and_mirror_seats_stay_paired(self):
        data = sample()
        for row in data["results"]:
            row["games"][1].update(first="S",points=0,baseline_points=2)
        data["results"][0]["games"][0]["calls"]["candidate"].update(answer_lead=6)
        stats = intervals(data, repetitions=40)["results"]
        self.assertEqual(stats["first"]["interval95"],[0.,0.])
        self.assertEqual(stats["points"]["interval95"],[0.,0.])
        self.assertEqual(stats["chain_given_lead"]["candidate"],.75)

    def test_reject_partial_duplicate_or_one_sided_deals(self):
        data = sample()
        with self.assertRaises(ValueError):
            intervals(dict(data,complete=False))
        data["results"][1]["seed"] = 0
        with self.assertRaises(ValueError):
            intervals(data)
        data = sample()
        data["results"][0]["games"][1]["side"] = "SN"
        with self.assertRaises(ValueError):
            intervals(data)
