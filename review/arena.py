"""Fetch the team's official export. Optionally play one checked debug game."""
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
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
API = "http://111.170.16.180:8000/api/v1"
TEAM = "TEAM-2ec89dd62cfb4d22"
ENDPOINTS = {"http://39.106.163.193:8001": "A", "http://39.106.163.193:8002": "B"}
FILES = {"README.md", "games.csv", "matches.csv", "matches.json", "steps.csv"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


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
    result = json.loads(fetch(API + path, body, token, timeout))
    if result["code"] != "E0000":
        raise RuntimeError(f"Platform request {path} failed ({result['code']})")
    return result["data"]


def save_export(payload, output):
    """Verify every expected file before making a new export visible."""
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
            if dest.exists():
                if any((dest / f.name).read_bytes() != f.read_bytes() for f in stage.iterdir()):
                    raise FileExistsError("A different export exists with the same name")
            else:
                stage.rename(dest)
        finally:
            if stage.exists():
                rmtree(stage)
        return dest


def debug_summary(matches):
    """Use team points once per game and actual finishes for head-rate estimates."""
    rows = []
    seen = set()
    for match in matches:
        for game in match["games"]:
            if game["kind"] != "DEBUG" or game["gameId"] in seen:
                continue
            seen.add(game["gameId"])
            steps = game["steps"]
            seats = game["mySeats"]
            own = [step for step in steps if step["seat"] in seats]
            first = next((s for s in steps if s["handCountAfter"][s["seat"]] == 0), None)
            complete = game["status"] == "FINISHED" and first is not None
            rows.append(dict(game=game["gameNo"], game_id=game["gameId"],
                             debug_id=match.get("debugId"), status=game["status"],
                             end_reason=game["endReason"], own_seats=seats,
                             points=game["result"]["myPoints"], against=game["result"]["opponentPoints"],
                             head=first["seat"] if complete else None,
                             head_step=first["seq"] if complete else None,
                             head_ours=first["seat"] in seats if complete else None,
                             max_ms=max((s["latencyMs"] or 0 for s in own), default=None),
                             timeouts=sum(s.get("violationReason") == "TIMEOUT" for s in own),
                             violations=dict(Counter(s["violationReason"] or "UNKNOWN" for s in own
                                                     if s["violation"])),
                             fallbacks=sum(s["source"] != "AGENT" for s in own)))
    rows.sort(key=lambda r: r["game"])
    complete = [r for r in rows if r["head_ours"] is not None]
    return dict(debug_games=len(rows), completed=len(complete),
                team_heads=sum(r["head_ours"] for r in complete),
                points=sum(r["points"] for r in rows if r["points"] is not None),
                against=sum(r["against"] for r in rows if r["against"] is not None), games=rows)


def play_one(team, token):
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
    print("Submitting one debug game. If interrupted, sync the export before playing again.", flush=True)
    result = api_json(f"/teams/{TEAM}/debug", {"games": 1}, token, timeout=120)
    return result["debugId"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play-one", action="store_true", help="Use one debug opportunity after health checks")
    mode.add_argument("--zip", type=Path, help="Import an already downloaded export offline")
    args = parser.parse_args()
    debug_id = None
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
                debug_id = play_one(team, token)
                print("Debug result:", debug_id)
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                print(f"Debug unavailable or unconfirmed ({error}). No retry. Syncing the export.")
        payload = fetch(API + team_path + "/exports",
                        {"matchIds": [], "all": True, "includeSteps": True, "includeDebug": True},
                        token, timeout=90)
    dest = save_export(payload, ROOT / "export")
    report = debug_summary(json.loads((dest / "matches.json").read_bytes())["matches"])
    print(dest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # Keep a successful download usable even on an export-only workstation.
    try:
        from review.build_opponents import build_profile
        games = build_profile(dest.parent, ROOT / "models" / "debug_opponents.json")
    except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Export saved. Opponent profile unchanged ({exc}).", file=sys.stderr)
    else:
        print(f"Opponent profile updated from {len(games)} DEBUG games.", file=sys.stderr)
        try:
            from review.build_counter_choices import build_choices
            choices = build_choices(dest.parent, ROOT / "models" / "counter_choices.json")
            total = sum(row[-1] for game in choices for row in game["rows"])
            print(f"Counter choices updated from {total} eligible responses.", file=sys.stderr)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Export saved. Counter choices unchanged ({exc}).", file=sys.stderr)
        try:
            from review.build_reserve import build
            reserve = build(dest.parent, ROOT / "models" / "reserve.json")
            print(f"Reserve model updated from {len(reserve)} DEBUG games.", file=sys.stderr)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Export saved. Reserve model unchanged ({exc}).", file=sys.stderr)
        try:
            from review.build_rollout_opponent import build as build_rollout
            profiles = build_rollout(dest.parent, ROOT / "models" / "rollout_opponent.json")
            print(f"Rollout opponent updated from {len(profiles)} DEBUG games.", file=sys.stderr)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Export saved. Rollout opponent unchanged ({exc}).", file=sys.stderr)
    if args.play_one and not debug_id:
        raise SystemExit("Check the results before starting another debug game.")
    if debug_id and not any(row["debug_id"] == debug_id for row in report["games"]):
        raise RuntimeError("Game not in export yet. Run again without --play-one to sync.")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
