"""Check competition-to-DanLM encodings and decisions with the published weights."""
from time import monotonic
import unittest
from unittest.mock import patch

import torch

from agent import Agent
from danlm_history import Event
from danlm_policy import model_move, must_block_last_card
from head_threat import NextOpponent
from rules import DECK, SEATS, beats, classify, generate

PASS = {"action": "pass"}


def request(seat, seq, hand, rows=()):
    order = "SENW"
    start = order.index(seat) + 1
    others = (order * 2)[start:start + 3]
    trick = [{"seat": player, "action": "pass"} for player in others]
    for player, cards in rows:
        trick[others.index(player)] = {"seat": player, "action": "play", "cards": cards}
    return {
        "round": 1, "stage": "R1", "game_no": 1, "seq": seq, "seat": seat,
        "hand": hand, "current_trick": trick, "finished": [], "level": "2",
    }


class MoveEncodingTests(unittest.TestCase):
    def test_physical_cards_and_declared_ranks(self):
        cases = [
            ("S2", None, [13], 1, 0),
            ("C10 C10", None, [34, 34], 2, 8),
            ("BJ", None, [52], 1, 13),
            ("RJ", None, [53], 1, 14),
            ("SA HA DA S2 H2 D2", None, [25, 12, 51, 13, 0, 39], 6, 0),
            ("SA HA S2 H2 S3 H3", None, [25, 12, 13, 0, 14, 1], 5, 1),
            ("SA H2 D3 S4 C5", None, [25, 0, 40, 15, 29], 7, 3),
            ("S8 S9 S10 H2 H2", {"H2": "SJ,SQ"}, [19, 20, 21, 0, 0], 9, 10),
            ("C9 H2 H2", {"H2": "S9,D9"}, [33, 0, 0], 3, 7),
            ("H3 H3 H2 C9 D9", {"H2": "S3"}, [1, 1, 0, 33, 46], 4, 1),
            ("H3 H3 S3 H2", {"H2": "C3"}, [1, 1, 14, 0], 8, 1),
            ("BJ BJ RJ RJ", None, [52, 52, 53, 53], 10, None),
        ]
        for cards, wildcard, ids, play_type, key in cases:
            with self.subTest(cards=cards):
                self.assertEqual(model_move(classify(cards.split(), wildcard)), (ids, play_type, key))


class LastCardDefenseTests(unittest.TestCase):
    def test_cannot_return_lead_to_the_next_opponents_last_single(self):
        # South faces East's single after both North and West have passed.
        remaining = list(DECK)
        remaining.remove("S3")
        events = []
        for i, rank in enumerate("456789"):
            cards = [s + rank for s in ("SSHDC" if i < 5 else "C")]
            for card in cards:
                remaining.remove(card)
            lead = classify(["S3"]).response() if i == 0 else PASS
            events.extend([Event("S", lead, False), Event("E", classify(cards).response(), False),
                           Event("N", PASS, False), Event("W", PASS, False)])
        req = request("S", 25, remaining[-26:], [("E", ["C9"])])
        self.assertTrue(must_block_last_card(req, events))
        events[1] = Event("E", PASS, False)
        self.assertFalse(must_block_last_card(req, events))

    def test_only_complete_public_history_with_two_last_singles(self):
        # Counts from the 58 public turns preceding the second game's full house.
        # The values of previously played cards are irrelevant to this condition.
        counts = [6,0,0,0,5,5,0,0,5,5,5,0,0,0,2,2,0,0,2,0,0,0,2,2,2,2,4,0,0,
                  0,2,2,2,2,0,0,0,1,1,1,1,0,0,1,0,0,0,1,1,1,0,1,4,5,0,0,0,5]
        events = [Event(SEATS[i % 4], {"action": "play", "cards": [None] * n}
                        if n else {"action": "pass"}, False) for i, n in enumerate(counts)]
        hand = "HK DK SQ CQ CJ H8 H8 D8 C8".split()
        full_house = "C6 D6 S6 D3 D3".split()
        req = request("N", 59, hand, [("E", full_house)])
        self.assertTrue(must_block_last_card(req, events))
        self.assertFalse(must_block_last_card(req, events[1:]))
        self.assertFalse(must_block_last_card(req, [events[1], events[0], *events[2:]]))
        self.assertFalse(must_block_last_card(dict(req, finished=[{"seat": "W", "rank": 1}]), events))
        self.assertFalse(must_block_last_card(dict(req, hand=hand[:-1]), events))
        for rows in [[], [("S", full_house)], [("E", ["S2"])]]:
            with self.subTest(rows=rows):
                self.assertFalse(must_block_last_card(request("N", 59, hand, rows), events))
        for i in (0, 5):  # South or East still has at least two cards.
            missing_play = events.copy()
            missing_play[i] = Event(events[i].seat, {"action": "pass"}, False)
            self.assertFalse(must_block_last_card(req, missing_play))


class ModelDecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = Agent(profile="danlm")

    def test_head_risk_changes_only_pre_first_decisions_and_keeps_raw_q(self):
        policy = self.agent.model
        req = dict(request("S", 1, ["S7", "C4", "D4", "CA"]), game_no=400)
        single, pair = classify(["S7"]), classify(["C4", "D4"])
        threat = NextOpponent(1, [0.8] * 18, None)
        for enabled, finished in [(True, []), (False, []), (True, [{"seat": "W", "rank": 1}])]:
            with self.subTest(enabled=enabled, finished=finished):
                trace = {}
                with patch.object(policy, "optimize_head", enabled), \
                        patch("danlm_policy.next_opponent", return_value=threat), \
                        patch("danlm_policy.proven_first_play", return_value=None), \
                        patch.object(policy.net, "q_values", return_value=torch.tensor([[0.1, 0.0]])):
                    result = policy.choose(dict(req, finished=finished), [single, pair], False,
                                           monotonic() + 2, trace)
                self.assertEqual(trace["top_candidates"][0]["response"], single.response())
                if enabled and not finished:
                    self.assertEqual(result, pair.response())
                    self.assertEqual(trace["override"]["model_response"], single.response())
                    self.assertEqual(trace["override"]["risk_after"], 0)
                else:
                    self.assertEqual(result, single.response())
                    self.assertNotIn("override", trace)

    def test_model_selects_lead_from_real_q_values(self):
        # Independent input fixture: hand counts, action counts, type and rank
        # occupy columns 0:54, 54:108, 108:119, 119:134 respectively.
        hand = ["S3", "S3", "C9", "DA"]
        choices = [["S3"], ["C9"], ["DA"], ["S3", "S3"]]
        rows = torch.zeros(1, 4, 134)
        rows[0, :, 14] = 2
        rows[0, :, 33] = rows[0, :, 51] = 1
        for i, (card, count, kind, rank) in enumerate(
            [(14, 1, 1, 1), (33, 1, 1, 7), (51, 1, 1, 12), (14, 2, 2, 1)]
        ):
            rows[0, i, 54 + card] = count
            rows[0, i, 108 + kind] = rows[0, i, 119 + rank] = 1
        with torch.inference_mode():
            # Start of round at level two, next decision by the viewing seat.
            scores = self.agent.model.net(torch.tensor([[71, 1]]), torch.tensor([2]), rows)
        torch.testing.assert_close(
            scores, torch.tensor([[-1.418525, -1.250754, -1.504308, -0.678632]]),
            atol=1e-4, rtol=0,
        )
        expected = {"action": "play", "cards": choices[int(scores.argmax())]}
        with patch.object(self.agent.model.net, "q_values", wraps=self.agent.model.net.q_values) as score:
            self.assertEqual(self.agent.act(request("S", 1, hand)), expected)
            self.assertTrue(score.called)

    def test_same_physical_cards_keep_the_model_selected_wildcard(self):
        # H2 can fill either end of the same four natural spades. A wire
        # response must retain both the model's rank and its declaration.
        policy = self.agent.model
        req = request("S", 1, ["S7", "S8", "S9", "S10", "H2", "D3"])
        req["game_no"] = 2
        low = classify("H2 S7 S8 S9 S10".split(), {"H2": "S6"})
        high = classify("S7 S8 S9 S10 H2".split(), {"H2": "SJ"})
        rows = torch.zeros(1, 2, 134)
        ids = [0, 18, 19, 20, 21]
        rows[:, :, ids + [40]] = 1
        rows[:, :, [54 + card for card in ids]] = 1
        rows[:, :, 108 + 9] = 1
        rows[0, 0, 119 + 8] = rows[0, 1, 119 + 9] = 1
        with torch.inference_mode():
            scores = policy.net(torch.tensor([[71, 1]]), torch.tensor([2]), rows)
        self.assertNotEqual(float(scores[0, 0]), float(scores[0, 1]))
        expected = (low, high)[int(scores.argmax())].response()
        for candidates in ([low, high], [high, low]):
            self.assertEqual(policy.choose(req, candidates, False, monotonic() + 2), expected)

    def test_follower_sees_relative_seats_and_can_pass(self):
        # N acts after S leads H3 and E passes. W has not acted. The model
        # must see S as its teammate P2, E as P3 and N as the decision seat P0.
        policy = self.agent.model
        cases = [
            (["S3", "SA", "RJ"], ["SA", "RJ"], {"action": "play", "cards": ["SA"]}),
            (["S3", "S3", "S4", "S4", "RJ"], ["S4", "RJ"], {"action": "pass"}),
        ]
        for game_no, (hand, singles, expected) in enumerate(cases, 10):
            with self.subTest(hand=hand):
                req = request("N", 3, hand, [("S", ["H3"])])
                req["game_no"] = game_no
                candidates = [classify([card]) for card in singles]
                with patch.object(policy.net, "encode_seq", wraps=policy.net.encode_seq) as encode:
                    response = policy.choose(req, candidates, True, monotonic() + 2)
                self.assertEqual(encode.call_args.args[0].tolist(), [[71, 3, 60, 72, 6, 4, 59, 1]])
                self.assertEqual(response, expected)

    def test_trace_keeps_declared_actions_and_skips_unscored_plays(self):
        policy = self.agent.model
        hand = [s + r for r in "456789" for s in "SHDC"]
        target = classify(["S3", "H3", "C3", "SQ", "CQ"])
        legal = [m for m in generate(hand) if beats(m, target)][:70]
        self.assertEqual(len(legal), 70)
        req = request("E", 2, hand, [("S", list(target.cards))])
        req["game_no"] = 20
        for deadline, scored_count in [(0, 65), (monotonic() + 5, 71)]:
            with self.subTest(scored_count=scored_count):
                # Increasing Qs make the last evaluated row win, so a missing
                # pass offset or reordered rows are visible in the response.
                batches = [torch.arange(65.).unsqueeze(0), torch.arange(65., 71.).unsqueeze(0)]
                trace = {}
                with patch.object(policy.net, "q_values", side_effect=batches) as score:
                    result = policy.choose(req, legal, True, deadline, trace)
                self.assertEqual(score.call_count, 1 if scored_count == 65 else 2)
                self.assertEqual(trace["candidate_count"], 71)
                self.assertEqual(trace["scored_count"], scored_count)
                self.assertEqual(trace["truncated"], scored_count < 71)
                self.assertEqual(trace["reason"], "model")
                self.assertEqual(trace["pass_q"], 0.)
                self.assertEqual(trace["history_events"], 1)
                self.assertGreater(trace["history_tokens"], 2)
                self.assertEqual(result, legal[scored_count - 2].response())
                self.assertEqual(trace["top_candidates"], [
                    {"response": legal[i - 1].response(), "q": float(i)}
                    for i in range(scored_count - 1, scored_count - 6, -1)
                ])

    def test_trace_for_shortcuts_has_no_invented_q_values(self):
        policy = self.agent.model
        req = request("E", 2, ["S8", "S9", "S10", "H2", "H2"], [("S", ["S3"])])
        req["game_no"] = 21
        finish = classify(req["hand"], {"H2": "SJ,SQ"})
        with patch.object(policy.net, "q_values", side_effect=AssertionError("unexpected model call")):
            for legal, reason, response in [
                    ([], "no_legal_play", {"action": "pass"}),
                    ([finish], "forced_finish", finish.response())]:
                trace = {}
                self.assertEqual(policy.choose(req, legal, True, 0, trace), response)
                self.assertEqual(trace, {
                    "reason": reason, "history_events": 1, "history_tokens": None,
                    "candidate_count": len(legal) + 1, "scored_count": 0,
                    "truncated": False, "top_candidates": [], "pass_q": None,
                })


    def test_block_uses_best_scored_play_across_batches_and_keeps_raw_trace(self):
        policy = self.agent.model
        hand = [s + r for r in "456789" for s in "SHDC"]
        target = classify(["S3", "H3", "C3", "SQ", "CQ"])
        legal = [m for m in generate(hand) if beats(m, target)][:70]
        req = request("E", 2, hand, [("S", list(target.cards))])
        req["game_no"] = 32
        for pass_q, deadline, selected in [(100., 0, 63), (100., float("inf"), 69),
                                           (67., float("inf"), 69)]:
            with self.subTest(pass_q=pass_q, deadline=deadline):
                first = torch.arange(65.).unsqueeze(0)
                first[0, 0] = pass_q
                batches = [first, torch.arange(65., 71.).unsqueeze(0)]
                trace = {}
                with patch("danlm_policy.must_block_last_card", return_value=True), \
                        patch.object(policy.net, "q_values", side_effect=batches):
                    picked = policy.choose(req, legal, True, deadline, trace)
                self.assertEqual(picked, legal[selected].response())
                self.assertEqual(trace["pass_q"], pass_q)
                if pass_q == 100.:
                    self.assertEqual(trace["top_candidates"][0]["response"], {"action": "pass"})
                    self.assertEqual(trace["override"], {"reason": "block_last_card",
                                     "model_action": "pass", "selected_q": selected + 1.})
                else:
                    self.assertNotIn("override", trace)


if __name__ == "__main__":
    unittest.main()
