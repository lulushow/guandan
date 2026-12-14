"""Partner handoff, immediate danger and defensive overcall regressions."""
from collections import Counter
from itertools import combinations
import unittest
from unittest.mock import patch

from cooperation import PASS, _exposes_third, _finish_risk, cooperate
from danlm_history import Event
from rules import beats, classify, generate, validate


def decide(hand, owner, table, sizes, pool, options, *, deadline=float("inf"), stale=False):
    """Use real legal moves with a small reconstructed public remainder."""
    target = classify(table.split())
    counts = dict(zip("SENW", sizes))
    hand = hand.split()
    assert counts["S"] == len(hand) and sum(sizes) == len(pool.split()) + len(hand)
    done = [s for s, n in counts.items() if not n]
    # If two players have finished, the current owner just went out second.
    done.sort(key=lambda s: s == owner)
    req = dict(seat="S", stage="DEBUG", hand=hand,
               finished=[dict(seat=s, rank=i + 1) for i, s in enumerate(done)],
               current_trick=[dict(target.response(), seat=owner)])
    events = [Event(owner, target.response(), owner in done)]
    events.extend(Event(s, PASS, False) for s in "ENW"["ENW".index(owner) + 1:] if counts[s])
    req["seq"] = len(events) + 1 + stale
    scored = [(classify(cards.split()) if cards else None, q) for cards, q in options]
    best = scored[0][0].response() if scored[0][0] else PASS
    trace = {}
    with patch("cooperation.public_remainder", return_value=(counts, Counter(pool.split()))):
        pick = cooperate(req, events, scored, best, deadline, trace)
    if pick:
        assert trace["cooperation"]["reason"] == pick[0]
        assert validate(hand, pick[1], target) is None
    return pick, trace.get("cooperation")


class CooperationTests(unittest.TestCase):
    def test_last_rival_can_win_third_immediately_over_partners_single(self):
        self.assertTrue(_exposes_third(Counter(["D2", "CQ"]), 1))
        self.assertFalse(_exposes_third(Counter(["DQ", "CQ"]), 1))
        self.assertTrue(_exposes_third(Counter("D4 H4 S4 H2 CA".split()), 4))
        self.assertFalse(_exposes_third(Counter("D4 H4 S4 C3 CA".split()), 4))
        req = dict(seat="S", stage="DEBUG", hand=["DJ", "CJ", "D4", "S8"], seq=2,
                   finished=[dict(seat="E", rank=1)], current_trick=[])
        pair, low = classify(["CJ", "DJ"]), classify(["D4"])
        counts = dict(S=4, E=0, N=1, W=1)
        with patch("cooperation.public_remainder", return_value=(counts, Counter(["CQ", "D2"]))):
            pick = cooperate(req, [Event("W", PASS, False)], [(pair,.21), (low,.2)],
                             pair.response(), float("inf"))
            self.assertIsNone(pick)
        pick, _ = decide("S8 H8 D4 C5", "N", "H7 C7", (4, 0, 1, 1), "CQ D2",
                         [("S8 H8", .8), ("", .2)])
        self.assertIsNone(pick)

    def test_preserve_own_exit_when_last_single_can_feed_partner_later(self):
        # The rival has first. Giving partner second now may surrender third.
        req = dict(seat="S", stage="DEBUG", hand=["DJ", "CJ", "D4"], seq=2,
                   finished=[dict(seat="E", rank=1)], current_trick=[])
        events = [Event("W", PASS, False)]
        pair, low = classify(["CJ", "DJ"]), classify(["D4"])
        counts = dict(S=3, E=0, N=1, W=2)
        with patch("cooperation.public_remainder", return_value=(counts, Counter(["CQ", "RJ", "S8"]))):
            pick = cooperate(req, events, [(pair, .21), (low, .2)], pair.response(), float("inf"))
            self.assertIsNone(pick)

    def test_no_speculative_yield_when_rival_has_first(self):
        hand = "S2 DA CA HQ DQ CQ S10 H10 C10 S9 D9 C9 C9 D7 D4 C4"
        pick, _ = decide(hand, "N", "CK", (16, 0, 3, 4), "CA SA RJ BJ C8 S10 HJ",
                         [("S2", .2), ("", .19)])
        self.assertIsNone(pick)

    def test_feed_single_only_when_partner_is_next_and_every_last_card_wins(self):
        req = dict(seat="S", stage="DEBUG", hand=["H3", "S8", "C9"], seq=2,
                   finished=[dict(seat="E", rank=1)], current_trick=[])
        events = [Event("W", PASS, False)]
        high, low = classify(["C9"]), classify(["H3"])
        scores = [(high, .9), (low, .7)]
        counts = dict(S=3, E=0, N=1, W=2)
        with patch("cooperation.public_remainder", return_value=(counts, Counter(["D4", "S8", "HJ"]))):
            pick = cooperate(req, events, scores, high.response(), float("inf"))
            self.assertEqual(pick, ("feed_partner", low.response()))
            req["finished"] = [dict(seat="W", rank=1)]
            self.assertIsNone(cooperate(req, events, scores, high.response(), float("inf")))
        req["finished"] = [dict(seat="E", rank=1)]
        with patch("cooperation.public_remainder", return_value=(counts, Counter(["D3", "S8", "HJ"]))):
            self.assertIsNone(cooperate(req, events, scores, high.response(), float("inf")))

    def test_only_defender_with_a_reply_against_one_card_owner(self):
        options = [("", .8), ("S8 H8 D8", .3)]
        args = ("S8 H8 D8 C4", "W", "D7 S7 C7")
        pick, info = decide(*args, (4, 2, 2, 1), "C3 H5 D9 SJ SK", options)
        self.assertEqual(pick, ("cover_partner", classify(["S8", "H8", "D8"]).response()))
        self.assertEqual(info["basis"], "partner_cannot_block")
        # The five-card lead exception in the immediate threat model must not
        # be undone when the owner has two cards after leading a triple.
        self.assertIsNone(decide(*args, (4, 1, 2, 2), "C3 H5 D9 SJ SK", options)[0])
        self.assertIsNone(decide(*args, (4, 3, 2, 1), "H9 D9 C9 H5 SJ SK", options)[0])

    def test_let_partner_play_last_card_when_intervening_seat_cannot_reply(self):
        options = [("S8 H8", 1.), ("", .3)]
        pick, info = decide("S8 H8 C9 H10", "N", "D7 S7", (4, 1, 1, 4),
                            "D3 D5 C6 SJ DJ CQ", options)
        self.assertEqual(pick, ("yield_partner", PASS))
        self.assertEqual(info["waiting"], ["E"])
        self.assertIsNone(decide("S8 H8 C9 H10", "N", "D7 S7", (4, 2, 1, 3),
                                 "D3 D5 C6 SJ DJ CQ", options)[0])

    def test_intercept_rival_before_they_can_go_out_over_partner(self):
        options = [("", .9), ("C8", .8), ("RJ", .2)]
        pick, info = decide("C8 RJ SJ CA C4", "N", "D3", (5, 1, 1, 3),
                            "C5 D8 H9 HQ DK", options)
        self.assertEqual(pick, ("cover_partner", classify(["RJ"]).response()))
        self.assertEqual(info["finish_risk"], 1.)
        # A lower single still risks a direct loss. Avoid a speculative override.
        self.assertIsNone(decide("C8 RJ SJ CA C4", "N", "D3", (5, 1, 1, 3),
                                 "C5 D8 H9 HQ DK", options[:2])[0])

    def test_safe_wind_gives_free_lead_without_outbidding_partner(self):
        options = [("S8 H8", 1.), ("", .15)]
        pick, info = decide("S8 H8 C9 H10", "N", "D7 S7", (4, 1, 0, 4),
                            "D3 D5 C6 SJ DJ", options)
        self.assertEqual(pick, ("receive_wind", PASS))
        self.assertEqual(info["basis"], "safe_free_lead")
        # The last rival can play JJ. No safe free lead is available.
        self.assertIsNone(decide("S8 H8 C9 H10", "N", "D7 S7", (4, 2, 0, 3),
                                 "D3 D5 C6 SJ DJ", options)[0])

    def test_receive_wind_can_require_playing_and_preserving_a_finish(self):
        options = [("", .9), ("S8 H8", .2)]
        # When wind is certain, keep the free lead. The same 88 then 3
        # finish can be selected on that lead by the placement proof.
        self.assertIsNone(decide("S8 H8 D3", "N", "D7 S7", (3, 1, 0, 2), "S3 S5 C6", options)[0])
        # East may have two eights, beating 77 but unable to beat our 88.
        args = ("S8 H8 D3", "N", "D7 S7", (3, 2, 0, 1), "C8 D8 C6")
        pick, info = decide(*args, options)
        self.assertEqual(pick, ("receive_wind", classify(["S8", "H8"]).response()))
        self.assertEqual(info["basis"], "guaranteed_two_turn_finish")
        self.assertIsNone(decide(*args, [("S8 H8", .9), ("", .2)])[0])
        # When the next opponent can answer a finisher, a pass need not
        # produce a wind handoff even for a team that has already won.
        pick, _ = decide("RJ C8 H9 C4", "N", "D3", (4, 1, 0, 2),
                         "D5 HJ SK", [("", 1.), ("RJ", .4)])
        self.assertEqual(pick, ("cover_partner", classify(["RJ"]).response()))

    def test_deny_enemy_wind_but_never_feed_receiver_their_last_play(self):
        options = [("", 1.), ("S9", .8), ("SA", .2)]
        args = ("S9 SA H4", "E", "D3", (3, 0, 3, 1), "SK D5 H8 D9")
        pick, info = decide(*args, options)
        self.assertEqual(pick, ("deny_wind", classify(["SA"]).response()))
        self.assertEqual(info["receiver"], "W")
        self.assertEqual(info["waiting"], [])
        self.assertIsNone(decide(*args, options[:2])[0])
        self.assertIsNone(decide(*args, options, stale=True)[0])
        self.assertIsNone(decide(*args, options, deadline=0)[0])
        self.assertIsNone(decide("S9 SA H4", "E", "D3", (3, 0, 2, 2),
                                 "SK D5 H8 D9", options)[0])

    def test_exact_last_two_hands_and_own_direct_finish(self):
        # N has already finished. E just went out. W has a known last pair.
        pick, _ = decide("SA C5 D9", "E", "D3", (3, 0, 0, 2),
                         "S9 H9", [("", 1.), ("C5", .9)])
        self.assertEqual(pick, ("deny_wind", classify(["C5"]).response()))
        # Passing would let the partner lead their single, but we can finish now.
        self.assertIsNone(decide("S8 H8", "N", "D7 S7", (2, 1, 1, 4),
                                 "D3 D5 C6 SJ DJ CQ", [("S8 H8", 1.), ("", .8)])[0])

    def test_last_hand_risk_matches_physical_draws_with_wildcards(self):
        unseen = "H2 H2 SK D9 H9 H9 HJ RJ BJ BJ".split()
        for cards in ("C8", "C8 S8", "C8 S8 D8", "CA", "CA DA", "S2 D2 C2"):
            target = classify(cards.split())
            hands = list(combinations(unseen, target.n))
            possible = sum(any(m.n == target.n and beats(m, target) for m in generate(hand))
                           for hand in hands)
            self.assertAlmostEqual(_finish_risk(Counter(unseen), target.n, target),
                                   possible / len(hands))
