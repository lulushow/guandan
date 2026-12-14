"""Common-deal comparisons, root attribution and parity with the replay referee."""
from collections import Counter
from random import Random
import unittest
from unittest.mock import patch

from chain_risk import make_risk
from counter_model import CounterChoices, _COPIES
from mc_rollout import _Menu, _play, _short, simulate
from reserve_model import ReserveModel
from review.debug1_branches import ReplayState
from rules import DECK, SEATS, beats, classify, generate, mask


INF = float("inf")


def fixture(hands, prefix=()):
    state = ReplayState({s: text.split() for s, text in zip(SEATS, hands)})
    for text in prefix:
        state.advance(classify(text.split()).response() if text else {"action": "pass"})
    return state


def fixed(state):
    """Reconstruct one known deal just for replay verification."""
    req = state.request()
    counts = {s: len(h) for s, h in state.hands.items()}
    pool = Counter(c for s, h in state.hands.items() if s != state.seat for c in h)
    model = make_risk(CounterChoices(), req, counts, pool, [], ReserveModel())
    physical = {c: list(copies) for c, copies in model.physical.items()}
    a, b = [sum(physical[c].pop() for c in state.hands[s]) for s in model.enemies]
    model.allocations = [(a, b, 1.)]
    return req, model


def trial(state, *texts):
    req, model = fixed(state)
    choices = [classify(t.split()) if t else None for t in texts]
    return simulate(req, model, choices, INF, 1)["outcomes"]


class ScoreTests(unittest.TestCase):
    def test_handoff_to_partner_when_owner_already_exited(self):
        state = fixture(("RJ", "C3", "H7", "D6"), ["RJ", ""])
        self.assertEqual((state.seat, state.owner, state.passes), ("N", "S", 1))
        result, = trial(state, "")
        self.assertEqual((result["head"], result["sweep"], result["points"]), (1, 1, 3))
        self.assertEqual((result["bomb_cut"], result["plain_cut"], result["control"]), (0, 0, 1))
        self.assertEqual((result["enemy_exit"], result["against"]), (0, 0))

    def test_previous_two_finishers_and_current_owner_out(self):
        state = fixture(("C3", "C4", "C5", "C6"), ["C3", "C4"])
        req, model = fixed(state)
        self.assertEqual(state.finished, ["S", "E"])
        req["finished"].reverse()  # the rank labels, not row order, decide first
        model.allocations = None  # Exercise real ReserveRisk with two empty seats.
        result = simulate(req, model, [None, classify(["C5"])], INF, 3)
        self.assertEqual(result["unique_deals"], 1)
        lose_third, take_third = result["outcomes"]
        self.assertEqual((lose_third["points"], lose_third["enemy_exit"]), (3, 3))
        self.assertEqual((take_third["points"], take_third["enemy_exit"]), (6, 0))
        self.assertEqual((take_third["head_gained"], take_third["points_better"]), (0, 3))

    def test_scoring_when_the_enemy_finished_first(self):
        state = fixture(("RJ", "D3", "C4 C6", "C5 RJ"), ["RJ", "", "", "", "C4"])
        self.assertEqual(state.seat, "W")
        swept, improve = trial(state, "C5", "RJ")
        self.assertEqual((swept["swept"], swept["against"], swept["points"]), (1, 3, 0))
        self.assertEqual((improve["swept"], improve["against"], improve["points"]), (0, 2, 0))
        self.assertEqual((improve["head"], improve["head_gained"], improve["points_better"]), (0, 0, 1))

    def test_paired_head_counts_are_relative_to_first_choice(self):
        state = fixture(("RJ C3", "SA", "D3", "S4"))
        base, better, same = trial(state, "C3", "RJ", "C3")
        self.assertEqual(base, same)
        self.assertEqual((base["head"], base["head_gained"], base["points_better"]), (0, 0, 0))
        self.assertEqual((better["head"], better["head_gained"], better["points_better"]), (1, 1, 1))
        other, worse = trial(state, "RJ", "C3")
        self.assertEqual((other["points"], other["points_worse"]), (better["points"], 0))
        self.assertEqual((worse["head_lost"], worse["points_worse"]), (1, 1))

    def test_direct_reply_and_exit_are_distinct(self):
        result, = trial(fixture(("RJ C3", "S7 D7 H7 C7", "C4", "C5")), "RJ")
        self.assertEqual((result["bomb_cut"], result["plain_cut"], result["enemy_exit"]), (1, 0, 1))
        self.assertEqual((result["control"], result["head"], result["swept"]), (0, 0, 1))
        result, = trial(fixture(("C4 C5", "C3", "C7", "S8")), "C4")
        # North replies first and goes out. West goes out in the same trick.
        self.assertEqual((result["bomb_cut"], result["plain_cut"], result["enemy_exit"]), (0, 0, 1))
        self.assertEqual((result["control"], result["head"]), (1, 1))
        result, = trial(fixture(("C3 D4", "RJ", "C5", "S4")), "C3")
        self.assertEqual((result["plain_cut"], result["bomb_cut"], result["control"]), (1, 0, 0))

    def test_no_interruptions_from_the_next_trick(self):
        result, = trial(fixture(("RJ D3 D4", "S6", "S5", "S8")), "RJ")
        self.assertEqual((result["control"], result["head"]), (1, 0))
        self.assertEqual((result["bomb_cut"], result["plain_cut"], result["enemy_exit"]), (0, 0, 0))


class SamplingTests(unittest.TestCase):
    def test_shared_random_stream_weighting_and_interchangeable_copies(self):
        req, model = fixed(fixture(("C3 C7", "D4", "D5", "D4")))
        low, high = _COPIES["D4"]
        other = _COPIES["D5"][0]
        model.allocations = [(low, high, 1.), (high, low, 1.), (low, other, 2.)]
        seen = []

        def observe(*args):
            seen.append((tuple(args[1][s].hand for s in SEATS), args[-2]))
            self.assertFalse(hasattr(args[-3], "allocations"))
            return _play(*args)

        actions = [classify(["C3"]), classify(["C7"])]
        with patch("mc_rollout._play", side_effect=observe):
            result = simulate(req, model, actions, INF, 8)
        self.assertEqual((result["samples"], result["unique_deals"]), (8, 2))
        self.assertEqual(len(seen), 16)
        self.assertEqual(sorted(Counter(h for h, _ in seen[::2]).values()), [4, 4])
        for a, b in zip(seen[::2], seen[1::2]):
            self.assertEqual(a[0], b[0])
            self.assertIs(a[1], b[1])
        self.assertEqual(len(set(d for _, d in seen)), 8)
        self.assertEqual(simulate(req, model, actions, INF, 8), result)
        reverse = simulate(req, model, actions[::-1], INF, 8)
        for left, right in zip(result["outcomes"], reverse["outcomes"][::-1]):
            for key in ("head", "points", "against", "sweep", "swept", "control", "enemy_exit"):
                self.assertEqual(left[key], right[key])

    def test_invalid_root_and_overlapping_physical_cards(self):
        req, model = fixed(fixture(("C3 C7", "D4", "D5", "D4")))
        for action in (None, classify(["C8"]), classify(["C3", "C3"])):
            with self.assertRaises(ValueError):
                simulate(req, model, [action], INF, 1)
        low, _ = _COPIES["D4"]
        model.allocations = [(low, low, 1.)]
        with self.assertRaises(ValueError):
            simulate(req, model, [classify(["C3"])], INF, 1)

    def test_either_clock_or_a_partial_batch_must_raise(self):
        req, model = fixed(fixture(("C3 C7", "D4", "D5", "D4")))
        choices = [classify(["C3"]), classify(["C7"])]
        with self.assertRaises(TimeoutError):
            simulate(req, model, choices, 0., 2)
        model.cutoff = 0.
        with self.assertRaises(TimeoutError):
            simulate(req, model, choices, INF, 2)
        model.cutoff = INF
        with patch("mc_rollout._play", side_effect=[(1, False, False, False, True)] * 3 + [TimeoutError]):
            with self.assertRaises(TimeoutError):
                simulate(req, model, choices, INF, 2)
        model.allocations = None
        with patch.object(model, "_sample", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                simulate(req, model, choices, INF, 2)
        self.assertEqual(model.cutoff, INF)


class ContinuationTests(unittest.TestCase):
    def test_rebuild_after_splitting_an_initial_realization(self):
        for tail in ("D3 S3", "D3 S3 H2", "D3 S4 S5 S6 C7", "D3 S3 S4 C4 S5 C5"):
            rest = tail.split()
            menu = _Menu(rest + "C3 C8 D9 S10 CQ CK CA".split(), INF)
            counts = dict(S=len(rest), E=1, N=3, W=2)
            response = menu.choose(mask(rest), "S", None, None, counts, None, None)
            self.assertEqual(response.bits, mask(rest))
            self.assertEqual(classify(response.cards, response.response().get("wildcard")), response)

    def test_short_hand_physical_choices_match_exhaustive_generation(self):
        rng = Random(1203)
        hands = [rng.sample(DECK, rng.randint(1, 8)) for _ in range(50)]
        hands.extend(t.split() for t in ("S3 D3 C3 H3 D3 HA CA SA", "BJ BJ RJ RJ D4 D4 C3",
                                         "S3 S4 S5 S6 S7 C7 C3 C4", "S3 D3 S4 D4 C4 H3 S5 D5",
                                         "C3 C4 H2 H2 H3 H4 D3 D4", "SA C2 C3 D4 C5"))
        for hand in hands:
            def keys(moves):
                return {(m.kind, m.main, m.bits, m.suit) for m in moves}
            self.assertEqual(keys(_short(hand, INF)), keys(generate(hand, variants=None)), hand)

    def test_random_branches_agree_step_by_step_with_replay(self):
        rng = Random(3167)
        choose = _Menu.choose
        for _ in range(15):
            n = rng.randint(3, 15)
            deck = rng.sample(DECK, 4*n)
            state = ReplayState({s: deck[i*n:(i+1)*n] for i, s in enumerate(SEATS)})

            def verify(menu, hand, seat, target, owner, sizes, model, draw):
                self.assertFalse(state.over)
                self.assertEqual((seat, owner, target), (state.seat, state.owner, state.target))
                self.assertEqual(hand, mask(state.hands[seat]))
                self.assertEqual(sizes, {s: len(h) for s, h in state.hands.items()})
                move = choose(menu, hand, seat, target, owner, sizes, model, draw)
                state.advance(move.response() if move else {"action": "pass"})
                return move

            req, model = fixed(state)
            root = rng.choice([m for m in generate(req["hand"]) if beats(m, state.target)])
            state.advance(root.response())
            with patch.object(_Menu, "choose", verify):
                row, = simulate(req, model, [root], INF, 1)["outcomes"]
            self.assertTrue(state.over)
            self.assertEqual((row["points"], row["against"]), state.score())
