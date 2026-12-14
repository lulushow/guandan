"""Fetch the team's export. Optionally submit one two-game DEBUG session."""
import argparse
from collections import Counter
from getpass import getpass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from shutil import rmtree
import sys
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review.sparring.pairs import session_games, summary, verify_sessions

API = "https://111.170.16.180/api/v1"
TEAM = "TEAM-2ec89dd62cfb4d22"
ENDPOINTS = {"http://39.106.163.193:8001": "A", "http://39.106.163.193:8002": "B"}
FILES = {"README.md", "games.csv", "matches.csv", "matches.json", "steps.csv"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class PlatformRejected(RuntimeError):
    """The platform returned a business error rather than an ambiguous failure."""


def fetch(url, body=None, token=None, timeout=15):
    headers = {}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
        data = json.dumps(body).encode()
    if token:
        headers.update(Authorization="Bearer " + token, **{"X-Arena-Token": token})
    request = Request(url, data=data, headers=headers)
    with build_opener(NoRedirect).open(request, timeout=timeout) as response:
        return response.read()


def api_json(path, body=None, token=None, timeout=15):
    try:
        result = json.loads(fetch(API + path, body, token, timeout))
    except HTTPError as exc:
        # An HTTP status alone cannot tell us whether a submission was accepted.
        if not 400 <= exc.code < 600:
            raise
        with exc:
            result = json.loads(exc.read())
        if not isinstance(result, dict) or result.get("code") == "E0000":
            raise
    code = result["code"]
    if not isinstance(code, str) or not code.strip() or code != code.strip():
        raise ValueError("No platform response code")
    if code != "E0000":
        raise PlatformRejected(f"Platform request {path} failed ({code})")
    return result["data"]


def save_export(payload, output, *, debug_id=None, unconfirmed=False):
    """Keep incomplete or unconfirmed sessions outside the profile scanner's glob."""
    with ZipFile(BytesIO(payload)) as archive:
        directory = archive.namelist()[0].split("/")[0]
        if not re.fullmatch(rf"guandan-export-{TEAM}-[0-9]{{8}}-[0-9]{{6}}", directory):
            raise ValueError("Unexpected team or archive directory")
        prefix = directory + "/"
        expected = {prefix + name for name in FILES | {"manifest.json"}}
        if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
            raise ValueError("Unexpected export members")
        manifest_bytes = archive.read(prefix + "manifest.json")
        manifest = json.loads(manifest_bytes)
        if (manifest["schemaVersion"] != "arena-match-export/1.0" or
                manifest["team"]["teamId"] != TEAM or not manifest["selection"]["includeSteps"] or
                {f["path"] for f in manifest["files"]} != FILES):
            raise ValueError("Unexpected team, export schema or missing steps")
        output.mkdir(parents=True, exist_ok=True)
        dest = output / directory
        # Inherit the project ACL. A private Windows temp directory can stay
        # inaccessible to the IDE after it is renamed into the export tree.
        stage = output / (".import-" + uuid4().hex)
        stage.mkdir()
        try:
            (stage / "manifest.json").write_bytes(manifest_bytes)
            for item in manifest["files"]:
                name = item["path"]
                data = archive.read(prefix + name)
                if len(data) != item["bytes"] or sha256(data).hexdigest() != item["sha256"]:
                    raise ValueError("Export checksum mismatch for " + name)
                (stage / name).write_bytes(data)
            issue = None
            try:
                if unconfirmed:
                    raise ValueError("The server did not confirm a debugId")
                verify_sessions(json.loads((stage / "matches.json").read_bytes())["matches"], debug_id)
            except (ValueError, KeyError, TypeError, IndexError) as error:
                issue = error
                dest = output / ".unverified" / directory
                dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                from review.replay_export import export_folder
                dest = export_folder(dest)
                if any((dest / f.name).read_bytes() != f.read_bytes() for f in stage.iterdir()):
                    raise FileExistsError("A different export exists with the same name")
            else:
                stage.rename(dest)
            if issue:
                raise ValueError(f"{issue}. Saved to {dest}. Sync again without --play-one. "
                                 "Use --debug-id ID to verify the session from the platform.") from issue
        finally:
            if stage.exists():
                rmtree(stage)
        return dest


def debug_summary(matches):
    """Use team points once per game and actual finishes for head-rate estimates."""
    rows = []
    seen = set()
    games = list(session_games(matches))
    pairs = verify_sessions(matches)
    for game in games:
        if game["kind"] != "DEBUG" or game["gameId"] in seen:
            continue
        seen.add(game["gameId"])
        steps = game.get("steps") or []
        seats = game["mySeats"]
        result = game.get("result") or {}
        own = [step for step in steps if step["seat"] in seats]
        first = next((s for s in steps if s["handCountAfter"][s["seat"]] == 0), None)
        complete = game["status"] == "FINISHED" and first is not None
        rows.append(dict(game=game["gameNo"], game_id=game["gameId"],
                         debug_id=game.get("debugId"), status=game["status"],
                         end_reason=game.get("endReason"), own_seats=seats,
                         points=result.get("myPoints"), against=result.get("opponentPoints"),
                         head=first["seat"] if complete else None,
                         head_step=first["seq"] if complete else None,
                         head_ours=first["seat"] in seats if complete else None,
                         max_ms=max((s.get("latencyMs") or 0 for s in own), default=None),
                         timeouts=sum(s.get("violationReason") == "TIMEOUT" for s in own),
                         violations=dict(Counter(s.get("violationReason") or "UNKNOWN" for s in own
                                                 if s.get("violation"))),
                         fallbacks=sum(s["source"] != "AGENT" for s in own)))
    rows.sort(key=lambda r: r["game"])
    complete = [r for r in rows if r["head_ours"] is not None]
    return dict(debug_games=len(rows), completed=len(complete), paired=summary(pairs),
                team_heads=sum(r["head_ours"] for r in complete),
                points=sum(r["points"] for r in rows if r["points"] is not None),
                against=sum(r["against"] for r in rows if r["against"] is not None), games=rows)


def play_one(team, token, *, receipt=None):
    if (not team["canDebug"] or team["debugUsed"] >= team["debugLimit"] or
            team["checkStatus"] != "PASSED"):
        raise RuntimeError("Team not eligible for a debug game or quota exhausted")
    urls = [item["url"].rstrip("/") for item in team["endpoints"]]
    if len(urls) != 2 or set(urls) != set(ENDPOINTS):
        raise RuntimeError("Check the team's registered endpoints before playing")
    for url in urls:
        status = json.loads(fetch(url + "/health", timeout=2))
        if (status.get("status"), status.get("instance"), status.get("profile")) != (
                "ok", ENDPOINTS[url], "danlm"):
            raise RuntimeError("Health check failed for instance " + ENDPOINTS[url])
    # Never retry a game creation request, even if the server disconnects.
    if receipt is not None:
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with receipt.open("x", encoding="utf8") as f:
            json.dump(dict(used_before=team["debugUsed"], debug_id=None), f)
    print("Submitting one DEBUG pair. If interrupted, sync without --play-one.", flush=True)
    # Send JSON so this is a POST. Leave the game's count to the platform's
    # paired default. Never try another payload if the response is ambiguous.
    try:
        result = api_json(f"/teams/{TEAM}/debug", {}, token, timeout=120)
    except PlatformRejected:
        # The request was definitively declined. A timeout, malformed reply
        # or missing ID must leave the receipt in place for a read-only sync.
        if receipt is not None:
            receipt.unlink(missing_ok=True)
        raise
    debug_id = result["debugId"]
    if not isinstance(debug_id, str) or not debug_id.strip():
        raise ValueError("Invalid debugId")
    if receipt is not None:
        temp = receipt.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(used_before=team["debugUsed"], debug_id=debug_id)), encoding="utf8")
        temp.replace(receipt)
    return debug_id


def sync(payload, debug_id, receipt):
    dest = save_export(payload, ROOT / "export", debug_id=debug_id,
                       unconfirmed=receipt.exists() and debug_id is None)
    if debug_id and receipt.exists():
        if json.loads(receipt.read_bytes())["debug_id"] in (None, debug_id):
            receipt.unlink(missing_ok=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play-one", action="store_true", help="Submit one DEBUG session with two mirrored games")
    mode.add_argument("--zip", type=Path, help="Import an already downloaded export offline")
    parser.add_argument("--debug-id", help="Only sync and verify this existing DEBUG pair")
    args = parser.parse_args()
    if args.debug_id is not None and (args.play_one or not args.debug_id.strip()):
        parser.error("--debug-id requires a nonempty ID and cannot be used with --play-one")
    receipt = ROOT / "review" / ".arena-pending.json"
    debug_id = args.debug_id
    if receipt.exists():
        pending = json.loads(receipt.read_bytes())["debug_id"]
        if pending and debug_id and pending != debug_id:
            parser.error(f"First sync the pending session {pending}")
        debug_id = pending or debug_id
        if args.play_one:
            print("Pending DEBUG submission. Syncing only. No additional submission.", flush=True)
            args.play_one = False
    if args.zip:
        payload = args.zip.read_bytes()
    else:
        user = input("Platform username: ").strip()
        password = getpass("Platform password: ")
        session = api_json("/auth/login", {"username": user, "password": password})
        token = session["token"]
        team_path = f"/teams/{TEAM}"
        team = api_json(team_path, token=token)
        if team["teamId"] != TEAM:
            raise RuntimeError("Team mismatch")
        print(f"Debug used {team['debugUsed']}/{team['debugLimit']}, checks {team['checkStatus']}")
        if args.play_one:
            try:
                debug_id = play_one(team, token, receipt=receipt)
                print("Debug result:", debug_id)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                print(f"Debug unavailable or unconfirmed ({error}). No retry. Syncing the export.")
        payload = fetch(API + team_path + "/exports",
                        {"matchIds": [], "all": True, "includeSteps": True, "includeDebug": True},
                        token, timeout=90)
    dest = sync(payload, debug_id, receipt)
    report = debug_summary(json.loads((dest / "matches.json").read_bytes())["matches"])
    print(dest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # Keep a successful download usable even on an export-only workstation.
    try:
        from review.build_opponents import build_profile
        games = build_profile(ROOT / "export", ROOT / "models" / "debug_opponents.json")
    except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Export saved. Opponent profile unchanged ({exc}).", file=sys.stderr)
    else:
        print(f"Opponent profile updated from {len(games)} DEBUG games.", file=sys.stderr)
        try:
            from review.build_counter_choices import build_choices
            choices = build_choices(ROOT / "export", ROOT / "models" / "counter_choices.json")
            total = sum(row[-1] for game in choices for row in game["rows"])
            print(f"Counter choices updated from {total} eligible responses.", file=sys.stderr)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Export saved. Counter choices unchanged ({exc}).", file=sys.stderr)
        try:
            from review.build_reserve import build
            reserve = build(ROOT / "export", ROOT / "models" / "reserve.json")
            print(f"Reserve model updated from {len(reserve)} DEBUG games.", file=sys.stderr)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Export saved. Reserve model unchanged ({exc}).", file=sys.stderr)
        try:
            from review.build_rollout_opponent import build as build_rollout
            profiles = build_rollout(ROOT / "export", ROOT / "models" / "rollout_opponent.json")
            print(f"Rollout opponent updated from {len(profiles)} DEBUG games.", file=sys.stderr)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Export saved. Rollout opponent unchanged ({exc}).", file=sys.stderr)
    if args.play_one and not debug_id:
        raise SystemExit("Check the results before starting another debug game.")


if __name__ == "__main__":
    main()
