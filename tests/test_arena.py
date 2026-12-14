import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from review import arena


def sample_export(corrupt=False):
    manifest = dict(schemaVersion="arena-match-export/1.0", team={"teamId": arena.TEAM},
                    selection={"includeSteps": True}, files=[])
    prefix = f"guandan-export-{arena.TEAM}-20261213-130000/"
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in arena.FILES:
            data = b'{"matches":[]}' if name == "matches.json" else b"sample"
            manifest["files"].append({"path": name, "bytes": len(data), "sha256": sha256(data).hexdigest()})
            archive.writestr(prefix + name, b"broken" if corrupt and name == "games.csv" else data)
        archive.writestr(prefix + "manifest.json", json.dumps(manifest))
    return buffer.getvalue()


class ArenaTests(unittest.TestCase):
    def setUp(self):
        self.team = dict(canDebug=True, debugUsed=0, debugLimit=10, checkStatus="PASSED",
                         endpoints=[{"url": url} for url in arena.ENDPOINTS])

    def test_sync_verifies_entire_archive_and_is_idempotent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                arena.save_export(sample_export(corrupt=True), root)
            self.assertEqual(list(root.iterdir()), [])
            first = arena.save_export(sample_export(), root)
            self.assertEqual(first, arena.save_export(sample_export(), root))
            self.assertEqual(len(list(first.iterdir())), 6)

    def test_no_game_when_quota_exhausted_or_endpoint_unhealthy(self):
        with patch.object(arena, "api_json") as api, patch.object(arena, "fetch") as health:
            with self.assertRaises(RuntimeError):
                arena.play_one(dict(self.team, debugUsed=10), "sample-token")
            health.assert_not_called()
            health.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                arena.play_one(self.team, "sample-token")
            api.assert_not_called()

    def test_debug_timeout_cannot_trigger_a_second_submission(self):
        checks = [json.dumps(dict(status="ok", profile="danlm", instance=i)) for i in ("A", "B")]
        with patch.object(arena, "fetch", side_effect=checks) as health, \
                patch.object(arena, "api_json", side_effect=TimeoutError) as api, patch("builtins.print"):
            with self.assertRaises(TimeoutError):
                arena.play_one(self.team, "sample-token")
            self.assertEqual(health.call_count, 2)
            for call in health.call_args_list:
                self.assertNotIn("sample-token", str(call))
            api.assert_called_once_with(f"/teams/{arena.TEAM}/debug", {"games": 1},
                                        "sample-token", timeout=120)

    def test_normal_win_and_forfeit_do_not_share_head_denominator(self):
        game = dict(kind="DEBUG", gameId="test", gameNo=1, status="FINISHED",
                    endReason="ONE_TEAM_FINISHED", mySeats=["W", "E"],
                    steps=[dict(seat="E", handCountAfter={"E": 0}, latencyMs=17,
                                violation=False, source="AGENT", seq=55)],
                    result=dict(myPoints=3, opponentPoints=0))
        aborted = dict(game, gameId="aborted", gameNo=2, status="ABORTED_FORFEIT", steps=[],
                       endReason="FORFEIT_TRANSPORT", result=dict(myPoints=0, opponentPoints=3))
        summary = arena.debug_summary([dict(games=[game, game, aborted, dict(game, kind="MATCH", gameId="m")])])
        self.assertEqual((summary["debug_games"], summary["completed"], summary["team_heads"]), (2, 1, 1))
        self.assertEqual((summary["points"], summary["against"]), (3, 3))
