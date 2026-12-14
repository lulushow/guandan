"""Synthetic complete games for the offline counter-choice extractor."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from opponent_model import load_profile, observe_key
from review.arena import TEAM
from review.build_counter_choices import build_choices, can_counter, choice_sample
from review.debug1_branches import ReplayState
from rules import DECK, SEATS, classify

if __package__:
    from .test_build_opponents import snapshot
else:
    from test_build_opponents import snapshot


def fixture(no=1, lead="S", cards="S3 S3 H3 H3", counter=None):
    # Consecutive blocks give S eight threes, E eight sevens, N eight jacks,
    # and W eight aces plus four jokers. After the opening trick, lead singles.
    hands = {s: list(DECK[i * 27:(i + 1) * 27]) for i, s in enumerate(SEATS)}
    state = ReplayState(hands)
    state.seat = lead
    steps = []
    while not state.over:
        seat = state.seat
        action = {"action": "pass"}
        if state.seq == 1:
            action = classify(cards.split()).response()
        elif state.seq == 2 and counter:
            action = classify(counter.split()).response()
        elif state.target is None:
            action = classify([state.hands[seat][-1]]).response()
        step = dict(action, seat=seat, seq=state.seq, source="AGENT", violation=False,
                    handCountBefore={s: len(h) for s, h in state.hands.items()})
        state.advance(action)
        step.update(cardType=state.target.kind if action["action"] == "play" else None,
                    handCountAfter={s: len(h) for s, h in state.hands.items()})
        steps.append(step)
    ours, theirs = ("SN", "WE") if lead in "SN" else ("WE", "SN")
    order = state.finished + [s for s in SEATS if s not in state.finished]
    points = state.score() if ours == "SN" else state.score()[::-1]
    return dict(kind="DEBUG", stage="DEBUG", round=0, gameNo=no, gameId=f"GAME-{no}",
                level="2", status="FINISHED", endReason="ONE_TEAM_FINISHED", firstSeat=lead,
                initialHands=hands, mySide=ours, mySeats=list(ours), opponentSeats=list(theirs),
                teams={ours: TEAM, theirs: None}, steps=steps,
                ranks=[dict(seat=s, rank=i + 1) for i, s in enumerate(order)],
                result=dict(myPoints=points[0], opponentPoints=points[1]))


class CounterChoiceTests(unittest.TestCase):
    def test_eligible_pass_counted_once_per_seat_despite_many_bomb_options(self):
        row = choice_sample(fixture())
        target = classify("S3 S3 H3 H3".split())
        key = observe_key("E", dict(S=23, E=27, N=27, W=27), "S", target, None)
        self.assertEqual(row["rows"], [[*key, 2]])

    def test_counter_replaces_owner_and_teammate_pass_is_excluded(self):
        row = choice_sample(fixture(counter="S7 S7 H7 H7"))
        self.assertEqual(row["rows"], [["rival", "27", "BOMB", "4", "23", "race", "BOMB", 1]])
        # North may beat East's eight sevens with eight jacks. South has no counter.
        game = fixture(lead="E", cards="S7 S7 H7 H7 D7 D7 C7 C7")
        self.assertEqual(choice_sample(game)["rows"], [["rival", "27", "BOMB", "8", "19", "race", "PASS", 1]])
        # West's eight aces beat all hands still in play. Nobody can choose to counter.
        game = fixture(lead="W", cards="SA SA HA HA DA DA CA CA")
        self.assertEqual(choice_sample(game)["rows"], [])

    def test_wildcard_flush_and_jokers(self):
        self.assertTrue(can_counter("S4 H4 C4 H2".split(), classify("S3 H3 C3 D3".split())))
        self.assertTrue(can_counter("S4 S5 H2 S7 S8".split(), classify("SK HK DK CK CK".split())))
        self.assertFalse(can_counter("SK HK DK CK CK".split(), classify("S4 S5 S6 S7 S8".split())))
        self.assertTrue(can_counter("RJ RJ BJ BJ".split(), classify("S4 S5 S6 S7 S8".split())))
        self.assertEqual(choice_sample(fixture(lead="W", cards="RJ RJ BJ BJ"))["rows"], [])

    def test_invalid_tail_or_non_debug_invalidates_the_whole_game(self):
        game = fixture()
        self.assertIsNone(choice_sample(dict(game, kind="MATCH")))
        game["steps"][-1]["source"] = "FALLBACK"
        self.assertIsNone(choice_sample(game))
        game["steps"][-1]["source"] = "AGENT"
        game["result"]["myPoints"] = 0
        with self.assertRaises(ValueError):
            choice_sample(game)

    def test_repeated_exports_atomicity_and_public_fields(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "choices.json"
            snapshot(root, [fixture()])
            duplicate = snapshot(root, [fixture()], "000001")
            games = build_choices(root, out)
            self.assertEqual(len(games), 1)
            self.assertEqual(set(games[0]), {"id", "no", "rows"})
            self.assertEqual(load_profile(out), ((1, games[0]["rows"]),))
            expected = out.read_bytes()
            self.assertEqual(json.loads(expected), {"schema": 1, "games": games})
            snapshot(root, [fixture(2)], "000002")
            with patch.object(Path, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                build_choices(root, out)
            self.assertEqual(out.read_bytes(), expected)
            self.assertFalse(list(root.glob(".choices.json-*")))
            (duplicate / "steps.csv").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                build_choices(root, out)
            self.assertEqual(out.read_bytes(), expected)
