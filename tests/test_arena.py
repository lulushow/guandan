import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

from review import arena, verify_debug_bomb
from review.build_opponents import collect, training_games
from review.replay_export import read_export
from review.sparring.pairs import pair_up, verify_sessions

if __package__:
    from .test_build_opponents import game
else:
    from test_build_opponents import game


def sample_export(corrupt=False, matches=()):
    manifest = dict(schemaVersion="arena-match-export/1.0", team={"teamId": arena.TEAM},
                    selection={"includeSteps": True}, files=[])
    prefix = f"guandan-export-{arena.TEAM}-20261213-130000/"
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in arena.FILES:
            data = json.dumps(dict(matches=matches)).encode() if name == "matches.json" else b"sample"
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

    def test_manual_nested_folder_is_verified_once_and_unverified_exports_stay_out(self):
        match = dict(kind="DEBUG", debugId="old", games=[game(1)], seriesGames=1, gamesFinished=1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            outer = root / f"guandan-export-{arena.TEAM}-20261213-130000"
            data = sample_export(matches=[match])
            inner = arena.save_export(data, outer)
            self.assertEqual(arena.save_export(data, root), inner)
            self.assertEqual(len(read_export(outer)), 1)
            broken = dict(match, debugId="incomplete", games=[game(2)], seriesGames=2)
            with self.assertRaisesRegex(ValueError, "unverified"):
                arena.save_export(sample_export(matches=[broken]), root)
            self.assertEqual([g["no"] for g in collect(root)], [1])

    def test_debug_timeout_cannot_trigger_a_second_submission(self):
        checks = [json.dumps(dict(status="ok", profile="danlm", instance=i)) for i in ("A", "B")]
        with patch.object(arena, "fetch", side_effect=checks) as health, \
                patch.object(arena, "api_json", side_effect=TimeoutError) as api, patch("builtins.print"):
            with self.assertRaises(TimeoutError):
                arena.play_one(self.team, "sample-token")
            self.assertEqual(health.call_count, 2)
            for call in health.call_args_list:
                self.assertNotIn("sample-token", str(call))
            api.assert_called_once_with(f"/teams/{arena.TEAM}/debug", {},
                                        "sample-token", timeout=120)

    def test_post_uses_platform_default_on_https_without_redirect(self):
        self.assertEqual(arena.API, "https://111.170.16.180/api/v1")
        self.assertIsNone(arena.NoRedirect().redirect_request(None, None, 302, "", {}, "/"))
        with patch.object(arena, "build_opener") as opener:
            arena.fetch(arena.API + "/test", {}, "token")
            request = opener.return_value.open.call_args.args[0]
            self.assertEqual((request.get_method(), request.data), ("POST", b"{}"))
            opener.assert_called_once_with(arena.NoRedirect)

    def test_business_rejection_clears_receipt_but_ambiguous_responses_do_not(self):
        checks = [json.dumps(dict(status="ok", profile="danlm", instance=i)) for i in ("A", "B")]
        rejection = b'{"code":"E1010","data":null}'
        replies = [(rejection, True),
                   (HTTPError(arena.API, 400, "invalid", {}, BytesIO(rejection)), True),
                   (HTTPError(arena.API, 502, "bad gateway", {}, BytesIO(b"offline")), False),
                   (b'{"code":null}', False), (b'{"code":"E0000","data":{}}', False)]
        for resp, rejected in replies:
            with self.subTest(reply=resp), TemporaryDirectory() as tmp, patch("builtins.print"), \
                    patch.object(arena, "fetch", side_effect=checks + [resp]) as fetch:
                receipt = Path(tmp) / "pending.json"
                error = arena.PlatformRejected if rejected else (ValueError, KeyError)
                with self.assertRaises(error):
                    arena.play_one(self.team, "token", receipt=receipt)
                self.assertEqual(fetch.call_count, 3)
                self.assertEqual(receipt.exists(), not rejected)

    def test_existing_bomb_experiment_receipt_does_not_block_or_change(self):
        checks = [json.dumps(dict(status="ok", profile="danlm", instance=i)) for i in ("A", "B")]
        match = dict(kind="DEBUG", debugId="new", games=[game(1), game(2, "WE")])
        team = dict(self.team, teamId=arena.TEAM)
        with TemporaryDirectory() as tmp, patch.object(arena, "ROOT", Path(tmp)), \
                patch.object(verify_debug_bomb, "ROOT", Path(tmp)), patch("builtins.print"), \
                patch("sys.argv", ["verify", "--user", "local", "--expected-used", "0", "--play-one"]), \
                patch.object(verify_debug_bomb, "getpass", return_value="p"), \
                patch.object(verify_debug_bomb, "api_json", side_effect=[{"token": "test"}, team, team]), \
                patch.object(verify_debug_bomb, "fetch", return_value=sample_export(matches=[match])), \
                patch.object(arena, "fetch", side_effect=checks), \
                patch.object(arena, "api_json", return_value={"debugId": "new"}) as submit:
            receipt = Path(tmp) / "review" / "bomb_debug_request.json"
            receipt.parent.mkdir()
            receipt.write_bytes(b"old")
            verify_debug_bomb.main()
            submit.assert_called_once()
            self.assertEqual(receipt.read_bytes(), b"old")
            self.assertFalse((receipt.parent / ".arena-pending.json").exists())
            self.assertFalse((Path(tmp) / "models").exists())

    def test_complete_fallback_pair_is_replayable_but_neither_half_is_a_training_game(self):
        a, b = game(1), game(2, "WE")
        a["steps"][1].update(source="FALLBACK", violation=True, violationReason="TIMEOUT")
        old = dict(kind="DEBUG", debugId="downgrade", games=[a, b], seriesGames=2)
        fresh = dict(kind="DEBUG", debugId="new", games=[game(3), game(4, "WE")], seriesGames=2)
        with TemporaryDirectory() as tmp, patch.object(arena, "ROOT", Path(tmp)):
            receipt = Path(tmp) / "pending.json"
            payload = sample_export(matches=[old, fresh])
            for key in ("downgrade", "new"):
                receipt.write_text(json.dumps(dict(debug_id=key)))
                export = arena.sync(payload, key, receipt)
                self.assertFalse(receipt.exists())
            self.assertEqual(len(read_export(export)), 4)
            self.assertEqual([g["gameNo"] for g in training_games(export)], [3, 4])
            self.assertEqual([row["no"] for row in collect(export.parent)], [3, 4])
            report = arena.debug_summary([old, fresh])
            self.assertEqual(report["paired"]["excluded_from_training"], ["downgrade"])
            self.assertEqual(report["paired"]["pairs"], 2)
            a["steps"].pop()
            with self.assertRaises(ValueError):
                arena.debug_summary([old, fresh])

    def test_pair_requires_a_unique_session_seats_cards_and_two_complete_games(self):
        a, b = [dict(game(i, side), debugId="session") for i, side in enumerate(("SN", "WE"), 1)]
        b["initialHands"]["S"].reverse()
        self.assertEqual(pair_up([b, a]), ([(a, b)], []))
        for extra in ([], [a], [b, b], [dict(b, gameId=a["gameId"])], [dict(b, debugId="other")],
                      [dict(b, status="RUNNING")], [dict(b, kind="R1")], [dict(b, stage="R1")],
                      [dict(b, mySeats=["S", "N"])], [dict(b, result=None)], [dict(b, initialHands={})]):
            with self.subTest(keys=[x.get("gameId") for x in extra]):
                self.assertEqual(pair_up([a] + extra)[0], [])
                with self.assertRaises(ValueError):
                    verify_sessions([dict(games=[a] + extra)], "session")
        hands = b["initialHands"]
        hands["S"][-1], hands["E"][0] = hands["E"][0], hands["S"][-1]
        self.assertFalse(pair_up([a, b])[0])

    def test_match_id_can_be_inherited_but_never_overrule_a_conflicting_game_id(self):
        a, b = game(1), game(2, "WE")
        match = dict(kind="DEBUG", debugId="session", games=[a, b], seriesGames=2, gamesFinished=2)
        self.assertEqual(len(verify_sessions([match], "session")), 1)
        report = arena.debug_summary([match])
        self.assertEqual(report["paired"]["split"], 1)
        self.assertEqual(report["paired"]["margins"], [0])
        for broken in (dict(match, gamesFinished=1), dict(match, games=[a]),
                       dict(match, games=[a, dict(b, steps=b["steps"][:-1])]),
                       dict(match, games=[a, dict(b, debugId="other")])):
            with self.assertRaises(ValueError):
                verify_sessions([broken])
        old = dict(match, seriesGames=1, gamesFinished=1, games=[a])
        self.assertEqual(verify_sessions([old]), [])
        with self.assertRaises(ValueError):
            verify_sessions([old], "session")

    def test_partial_export_held_out_then_sync_without_duplicate_post(self):
        a, b = game(1), game(2, "WE")
        first = dict(kind="DEBUG", debugId="session", games=[a], seriesGames=2, gamesFinished=1)
        both = dict(first, games=[a, b], gamesFinished=2)
        checks = [json.dumps(dict(status="ok", profile="danlm", instance=i)) for i in ("A", "B")]
        team = dict(self.team, teamId=arena.TEAM)
        login = dict(token="test")
        with TemporaryDirectory() as tmp, patch.object(arena, "ROOT", Path(tmp)), \
                patch("sys.argv", ["arena", "--play-one"]), patch("builtins.input", return_value="u"), \
                patch.object(arena, "getpass", return_value="p"), patch("builtins.print"), \
                patch.object(arena, "fetch", side_effect=checks + [sample_export(matches=[m])
                                                                  for m in (first, both)]), \
                patch.object(arena, "api_json", side_effect=[login, team, {"debugId": "session"},
                                                            login, team]) as api:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "unverified"):
                arena.main()
            self.assertFalse((root / "models").exists())
            self.assertEqual(list((root / "export").glob("guandan-export-*")), [])
            receipt = root / "review" / ".arena-pending.json"
            self.assertEqual(json.loads(receipt.read_bytes())["debug_id"], "session")
            arena.main()
            self.assertFalse(receipt.exists())
            self.assertEqual(len([c for c in api.call_args_list if c.args[0].endswith("/debug")]), 1)
            for name in ("debug_opponents", "reserve", "counter_choices", "rollout_opponent"):
                data = json.loads((root / "models" / (name + ".json")).read_bytes())
                self.assertEqual(len(data["games"]), 2)

    def test_timeout_requires_explicit_id_for_an_offline_confirmation(self):
        checks = [json.dumps(dict(status="ok", profile="danlm", instance=i)) for i in ("A", "B")]
        match = dict(kind="DEBUG", debugId="id", games=[game(1), game(2, "WE")])
        with TemporaryDirectory() as tmp, patch.object(arena, "ROOT", Path(tmp)), \
                patch.object(arena, "fetch", side_effect=checks), patch("builtins.print"), \
                patch.object(arena, "api_json", side_effect=TimeoutError) as api:
            receipt = Path(tmp) / "review" / ".arena-pending.json"
            with self.assertRaises(TimeoutError):
                arena.play_one(self.team, "token", receipt=receipt)
            api.assert_called_once()
            self.assertNotIn("token", receipt.read_text())
            data = sample_export(matches=[match])
            with self.assertRaisesRegex(ValueError, "unverified"):
                arena.sync(data, None, receipt)
            self.assertTrue(receipt.exists())
            self.assertTrue(arena.sync(data, "id", receipt).exists())
            self.assertFalse(receipt.exists())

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
