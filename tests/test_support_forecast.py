"""Paired reweighting must not mutate a deployed forecast or invent a legal play."""
from unittest import TestCase
from unittest.mock import Mock, patch

from review import support_forecast as forecast
from rules import classify, mask


class SupportForecastTests(TestCase):
    def test_separate_weight_and_choice_changes_on_reordered_draws(self):
        base = [(1, 2, 1.), (2, 1, 1.)]
        adjusted = [(2, 1, 3.), (1, 2, 1.)]
        values = {1: ((1., 0., 0.), (0., 1., 0.)), 2: ((0., 0., 1.), (0., 0., 1.))}
        result = forecast.integrate(base, adjusted, 0, values.__getitem__)
        self.assertEqual(result["old"], [.5, 0., .5])
        self.assertEqual(result["new"], [0., .25, .75])
        self.assertEqual(result["weights_only"], [.25, 0., .75])
        self.assertEqual(result["rates_only"], [0., .5, .5])

    def test_resampled_deals_or_invalid_weight_fail(self):
        for updated in ([(2, 1, 1.)], [(1, 2, -1.)], [(1, 2, 0.)]):
            with self.assertRaises(ValueError):
                forecast.integrate([(1, 2, 1.)], updated, 0, lambda _: [(1., 0., 0.)] * 2)

    def test_response_adapter_receives_a_mask_and_minimum_bomb(self):
        hand = "S5 C5 H5 D5 S7 H7 D7 C7 D6".split()
        deployed, wrapper = Mock(), Mock()
        deployed.rates.return_value = wrapper.response_rates.return_value = (.2, .6, .2)
        forecast.probabilities(hand, classify(["S4"]), 5, deployed, wrapper)
        n, left, _, ordinary, bomb, bits = wrapper.response_rates.call_args.args
        self.assertEqual((n, left, bomb.main, bits), (9, 5, 5, mask(hand)))
        self.assertTrue(all(m.main > 4 and m.tier == 1 for m in ordinary))
        self.assertEqual({m.main for m in ordinary}, {5, 6, 7})

    def test_no_choice_skips_both_response_models(self):
        lead = classify(["S5"])
        self.assertEqual(forecast.probabilities(["S4"], lead, 2, None, None), ((1., 0., 0.),) * 2)
        self.assertEqual(forecast.probabilities(["S6"], lead, 2, None, None), ((0., 1., 0.),) * 2)

    def test_wrapper_sees_prefix_only_at_new_lead(self):
        steps = [dict(seq=1, seat="S", action="play", cards=["D3"], cardType="SINGLE", handCountAfter={"S": 2})]
        for i, seat in enumerate("ENW", 2):
            steps.append(dict(seq=i, seat=seat, action="pass", handCountAfter={seat: 27}))
        steps.append(dict(seq=5, seat="S", action="play", cards=["C5"], cardType="SINGLE", handCountAfter={"S": 1}))
        with patch.object(forecast, "forecast", side_effect=lambda req, events, *_: (req, len(events))):
            rows, _ = forecast.seat_forecasts("S", ["D3", "C5", "C6"], 1, steps, ("E", "W"), None)
        self.assertEqual([n for req, n in rows], [0, 4])
        self.assertEqual(rows[1][0]["hand"], ["C5", "C6"])
        self.assertTrue(all(s["action"] == "pass" for s in rows[1][0]["current_trick"]))
