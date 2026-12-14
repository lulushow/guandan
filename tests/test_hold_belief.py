from collections import Counter
import unittest

from counter_model import CounterChoices, CounterRisk, _COPIES
from danlm_history import Event
from hold_belief import HoldBelief
from rules import classify


def event(seat, cards=""):
    response = {"action": "play", "cards": cards.split()} if cards else {"action": "pass"}
    return Event(seat, response, False)


def bits(cards):
    value = 0
    for card in cards.split():
        low, high = _COPIES[card]
        value |= high if value & low else low
    return value


def belief(*events):
    return HoldBelief(dict(seat="N", seq=len(events) + 1), events)


def deal(east, south="", west=""):
    return {"S": bits(south), "E": bits(east), "W": bits(west)}


class HoldBeliefTests(unittest.TestCase):
    def test_pass_on_single_is_weak_evidence_for_higher_cards_only(self):
        model = belief(event("S", "S10"), event("E"))
        high = deal("SA D4 H4 C4", "S4")
        low = deal("S4 D4 H4 C4", "SA")
        self.assertGreater(model.weight(high), .8)
        self.assertLess(model.weight(high), model.weight(low))
        self.assertEqual(model.weight(low), 1.)  # Four low cards are a bomb.
        self.assertEqual(model.summary(), dict(evidence=1, ordinary_passes=1, bomb_passes=0, group_plays=0))

    def test_ally_pass_and_missing_history_give_no_pass_evidence(self):
        events = [event("S", "S4"), event("E", "D5"), event("N"), event("W")]
        model = HoldBelief(dict(seat="S", seq=5), events)
        self.assertEqual(model.summary()["ordinary_passes"], 0)
        self.assertEqual(model.weight(dict(E=0, N=0, W=bits("RJ"))),
                         model.weight(dict(E=0, N=bits("RJ"), W=0)))
        incomplete = HoldBelief(dict(seat="S", seq=6), events)
        self.assertEqual(incomplete.evidence, 0)
        self.assertEqual(incomplete.weight({}), 1.)

    def test_same_shape_and_wildcards_without_wild_jokers(self):
        pair = belief(event("S", "S9 C9"), event("E"))
        self.assertLess(pair.weight(deal("CA H2")), pair.weight(deal("CA H3")))
        self.assertEqual(pair.weight(deal("RJ H2")), 1.)
        self.assertLess(pair.weight(deal("RJ RJ")), 1.)
        triple = belief(event("S", "S9 C9 H9"), event("E"))
        self.assertLess(triple.weight(deal("CA SA H2")), triple.weight(deal("CA SA D3")))
        self.assertEqual(triple.weight(deal("RJ RJ H2")), 1.)

    def test_later_revealed_reply_removes_pass_evidence(self):
        model = belief(event("S", "S9"), event("E"), event("N"), event("W"),
                       event("S", "SK"), event("E", "HA"))
        # East was known to have HA on the first trick. Whether East also
        # holds a jack makes no difference to the earlier single pass.
        self.assertEqual(model.weight(deal("DJ", "C7")), model.weight(deal("C7", "DJ")))
        self.assertEqual(model.summary()["ordinary_passes"], 1)  # West only

    def test_later_play_can_complete_a_past_counter_with_either_copy(self):
        prefix = [event("S", "S9 C9 D9 H9"), event("E"), event("N"), event("W")]
        suffix = [event("S", "C3"), event("E", "CQ")]
        with_pass, without_pass = belief(*prefix, *suffix), belief(*suffix)
        hands = deal("SQ DQ CQ")
        weight = with_pass.weight(hands)
        self.assertLess(weight, without_pass.weight(hands))
        # The CQ in the observation and the sampled CQ are distinct cards.
        self.assertEqual(weight, with_pass.weight(dict(hands, E=hands["E"] << 54)))
        self.assertEqual(with_pass.weight(deal("SQ DQ SJ")), without_pass.weight(deal("SQ DQ SJ")))
        self.assertLess(with_pass.weight(deal("S3 S4 S5 S6 H2")), 1.)

    def test_ordinary_play_discounts_splits_and_preserves_positive_support(self):
        model = belief(event("S", "S4"), event("E", "C7"))
        broken_bomb, split_pair, loose = (model.weight(deal(h)) for h in
                                         ("S7 D7 H7", "S7 D8 H9", "S5 D8 H9"))
        self.assertGreaterEqual(broken_bomb, .2)
        self.assertLess(broken_bomb, split_pair)
        self.assertLess(split_pair, loose)
        self.assertEqual(loose, 1.)

    def test_repeated_passes_do_not_compound_without_bound(self):
        trick = [event("S", "S10"), event("E"), event("N"), event("W")]
        model = belief(*(trick * 2))
        self.assertEqual(model.evidence, 2)
        hands = deal("SQ", "D3", "C2")
        self.assertEqual(model.weight(hands), belief(*trick).weight(hands))
        self.assertEqual(hands, deal("SQ", "D3", "C2"))

    def test_joint_sampler_retains_support_after_declined_bomb(self):
        # West cannot hold four kings in one card. East could have passed
        # despite holding the kings, so keep this event possible.
        req = dict(seat="N", stage="R1", game_no=9, seq=3)
        model = belief(event("S", "S9 C9 D9 H9"), event("E"))
        counts = dict(E=4, W=1, S=1, N=7)
        pool = Counter("SK HK CK DK H3 H5".split())
        risk = CounterRisk(CounterChoices(), req, counts, pool, belief=model)
        result = risk.estimate(classify("SQ HQ DQ CQ".split()))
        self.assertAlmostEqual(result["uniform_capacity"], 1 / 15)
        self.assertGreater(result["capacity"], 0)
        self.assertLess(result["capacity"], result["uniform_capacity"])
        for _, (east, west, weight) in risk.scenarios():
            self.assertFalse(east & west)
            self.assertGreater(weight, 0.)
