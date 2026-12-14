"""Use a synthetic two-finisher replay. No exported matches or model weights needed."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from opponent_model import load_profile, observe_key
from review import arena
from review.build_opponents import build_profile, sample
from review.debug1_branches import ReplayState
from rules import DECK, SEATS, classify


def game(no=1, side="SN"):
    # South leads until out, North receives the wind and finishes second.
    hands = {s: list(DECK[27*i:27*(i+1)]) for i, s in enumerate(SEATS)}
    state = ReplayState(hands)
    steps = []
    while not state.over:
        seat = state.seat
        action = ({"action": "pass"} if state.target else
                  {"action": "play", "cards": [state.hands[seat][-1]]})
        row = dict(action, seat=seat, seq=state.seq, source="AGENT", violation=False,
                   cardType="SINGLE" if not state.target else None, latencyMs=10,
                   handCountBefore={s: len(h) for s, h in state.hands.items()})
        state.advance(action)
        row["handCountAfter"] = {s: len(h) for s, h in state.hands.items()}
        steps.append(row)
    other = "SN" if side == "WE" else "WE"
    return dict(kind="DEBUG", stage="DEBUG", round=0, gameNo=no, gameId=f"GAME-{no}",
                level="2", status="FINISHED", endReason="ONE_TEAM_FINISHED", firstSeat="S",
                initialHands=hands, mySide=side, mySeats=list(side), opponentSeats=list(other),
                teams={side: arena.TEAM, other: None}, steps=steps,
                ranks=[dict(seat=s, rank=i+1) for i, s in enumerate("SNEW")],
                result=dict(myPoints=3 if side == "SN" else 0, opponentPoints=3 if side == "WE" else 0))


def snapshot(root, games, suffix="000000"):
    folder = root / f"guandan-export-{arena.TEAM}-20261213-{suffix}"
    folder.mkdir()
    files = []
    for name in arena.FILES:
        raw = json.dumps({"matches": [{"games": games}]}).encode() if name == "matches.json" else b"data"
        (folder / name).write_bytes(raw)
        files.append({"path": name, "bytes": len(raw), "sha256": sha256(raw).hexdigest()})
    manifest = dict(schemaVersion="arena-match-export/1.0", team={"teamId": arena.TEAM},
                    selection={"includeSteps": True}, files=files)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    return folder


class ProfileBuilderTests(unittest.TestCase):
    def test_opponent_only_before_action_counts_and_rotated_sides(self):
        for side in ("SN", "WE"):
            record = game(side=side)
            rows = sample(record)["rows"]
            self.assertEqual(sum(r[-1] for r in rows),
                             sum(s["seat"] not in side for s in record["steps"]))
            if side == "SN":
                self.assertTrue(all(r[-2] == "PASS" for r in rows))
                key = observe_key("E", dict(S=26, E=27, N=27, W=27), "S",
                                  classify(record["steps"][0]["cards"]), None)
                self.assertIn([*key, 2], rows)
            else:
                self.assertTrue(any(r[0] == "lead" and r[-2] == "SINGLE" for r in rows))

    def test_ignores_violations_fallbacks_incomplete_and_official_games(self):
        baseline = game()
        for fields in (dict(kind="MATCH"), dict(level="3"), dict(status="ABORTED"),
                       dict(teams={"SN": arena.TEAM, "WE": "another-team"}),
                       dict(endReason="FORFEIT_TRANSPORT")):
            self.assertIsNone(sample(dict(baseline, **fields)))
        for fields in (dict(source="FALLBACK"), dict(violation=True), dict(violationReason="TIMEOUT")):
            steps = baseline["steps"][:-1] + [dict(baseline["steps"][-1], **fields)]
            self.assertIsNone(sample(dict(baseline, steps=steps)))
        with self.assertRaises(ValueError):
            sample(dict(baseline, steps=baseline["steps"][:-1]))
        baseline["steps"][2]["handCountBefore"]["N"] -= 1
        with self.assertRaises(ValueError):
            sample(baseline)

    def test_unique_sorted_rebuild_and_preservation_on_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "profile.json"
            snapshot(root, [game(2), game(1)])
            duplicate = snapshot(root, [game(1)], "000001")
            build_profile(root, output)
            self.assertEqual([no for no, _ in load_profile(output)], [1, 2])
            expected = output.read_bytes()
            self.assertNotIn(b"initialHands", expected)
            self.assertNotIn(b"steps", expected)
            build_profile(root, output)
            self.assertEqual(output.read_bytes(), expected)
            snapshot(root, [game(3)], "000002")
            with patch.object(Path, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                build_profile(root, output)
            self.assertEqual(output.read_bytes(), expected)
            self.assertEqual(list(root.glob(".profile.json-*")), [])
            (duplicate / "steps.csv").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                build_profile(root, output)
            self.assertEqual(output.read_bytes(), expected)

    def test_offline_import_refreshes_profile_even_on_reimport(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = snapshot(root, [game()])
            archive = root / "fixture.zip"
            with ZipFile(archive, "w") as fp:
                for path in folder.iterdir():
                    fp.write(path, arcname=f"{folder.name}/{path.name}")
            with patch.object(arena, "ROOT", root), patch("sys.argv", ["arena", "--zip", str(archive)]), \
                    patch("builtins.print"), patch.object(arena, "fetch", side_effect=AssertionError):
                arena.main()
                arena.main()
            self.assertEqual(len(load_profile(root / "models" / "debug_opponents.json")), 1)
            self.assertEqual(load_profile(root / "models" / "counter_choices.json"), ((1, []),))

    def test_conflicting_duplicate_keeps_previous_profile(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "profile.json"
            snapshot(root, [game()])
            build_profile(root, output)
            expected = output.read_bytes()
            snapshot(root, [game(side="WE")], "000001")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                build_profile(root, output)
            self.assertEqual(output.read_bytes(), expected)
