"""Check the rank planner against independent physical move enumeration."""
from collections import Counter
from functools import lru_cache
from random import Random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from reserve_guard import _reserve
from reserve_plan import Routes, _cover, _encode, free_cards, high_cost, saves_control
from rules import DECK, classify, contains, generate, mask


def physical(cards):
    moves = generate(cards, variants=None)

    @lru_cache(None)
    def solve(state):
        if not state:
            return 0, 0, 0
        best = (28, 28, 0)
        for move in moves:
            if not contains(state, move.bits):
                continue
            t, s, run = solve(state - move.bits)
            is_run = move.kind in ("STRAIGHT", "TRIPLE_PAIR", "STEEL_PLATE", "STRAIGHT_FLUSH")
            best = min(best, (t + 1, s + (move.n == 1), run - move.n * is_run))
        return best

    return solve(mask(cards))


class ReservePlanTests(TestCase):
    def test_partition_parity_with_duplicates_wildcards_and_bombs(self):
        rng = Random(61903)
        deck = [c for c in DECK if c != "H2"]
        cases = [rng.sample(deck, rng.randrange(4, 9)) + ["H2"]*(i%3) for i in range(90)]
        cases.extend(text.split() for text in (
            "H2", "H2 H2", "BJ BJ RJ RJ", "H2 H2 D2 C2 S2 C2 S2 D2",
            "D4 D4 S4 S4 C4 C4 H4 H4 H2 H2", "S3 D3 C3 H3 H2 H2 DA HA",
            "S5 S6 S7 S8 S9 H2 H2", "H2 D5 H5 S6 H6 D7 S7 S8 H8"))
        for hand in cases:
            cards = Counter(hand)
            routes = Routes(cards, float("inf"))
            self.assertEqual(routes.solve(_encode(cards)), physical(hand), hand)

    def test_reserve_consumes_only_one_copy_and_fills_gaps(self):
        for hand, expected in (("S5 S6 S7 S7 S8 S9 C3", "S7 C3"),
                               ("H5 H6 H7 H2 H9 H6", "H6"),
                               ("SA S2 S3 S4 S5 D8", "D8"),
                               ("S3 H3 D3 D3 C3 H2 C7 C7", "C7 C7"),
                               ("S2 C2 H2 H2 D2 HA", "HA"),
                               ("BJ BJ RJ RJ C4", "C4")):
            cards = Counter(hand.split())
            self.assertEqual(free_cards(cards, _reserve(cards.elements())), Counter(expected.split()))

    def test_overlapping_runs_count_only_once(self):
        cards = Counter("S3 H4 D5 C6 S7 H8 D9".split())
        result = Routes(cards, float("inf")).solve(_encode(cards))
        self.assertEqual(result, (3, 2, -5))

    def test_retake_needs_a_gap_and_cannot_borrow_reserved_cards(self):
        pair = classify(["S6", "D6"])
        self.assertFalse(_cover(Counter(["D7", "S7"]), pair))
        self.assertTrue(_cover(Counter(["D8", "S8"]), pair))
        cards = Counter("D8 S8 H8 C8 H2 S7".split())
        report = Routes(cards, float("inf")).evaluate(cards, pair, _reserve(cards.elements()), lock=True)
        self.assertFalse(report["cover"])

    def test_high_wings_and_high_rank_runs(self):
        triple = classify("D9 H9 S9 C5 D5".split())
        self.assertTrue(high_cost(triple, classify("D9 H9 S9 CQ DQ".split()), True))
        self.assertFalse(high_cost(triple, classify("D9 H9 S9 C6 D6".split()), True))
        low = classify("H3 S3 C4 D4 D5 H2".split(), {"H2":"C5"})
        self.assertTrue(high_cost(low, classify("CJ DJ HQ SQ CK SK".split()), True))
        self.assertTrue(high_cost(classify(["C3"]), classify(["D9"]), True))
        self.assertFalse(high_cost(classify(["C3"]), classify(["D9"]), False))
        self.assertFalse(saves_control(classify("CJ DJ SJ C4 D4".split()),
                                       classify("C7 D7 S7 HQ DQ".split())))
        self.assertFalse(saves_control(classify(["D9"]), classify(["C3"])))
        self.assertTrue(saves_control(classify(["DK"]), classify(["C5"])))

    def test_switch_and_phase2_dependency(self):
        import server
        for phase, flag, expected in (("on", "off", False), ("off", "on", False), ("on", "on", True)):
            argv = ["server.py", "--port", "8001", "--phase2", phase, "--reserve-plan", flag]
            model = SimpleNamespace(opponents=SimpleNamespace())
            with patch("sys.argv", argv), patch.object(server, "Agent", return_value=SimpleNamespace(model=model)), \
                 patch.object(server, "ThreadingHTTPServer") as factory, patch("server.logging.basicConfig"):
                server.main()
            self.assertIs(model.optimize_reserve_plan, expected)
            self.assertIs(factory.return_value.reserve_plan, expected)
            self.assertTrue(model.optimize_tail)
