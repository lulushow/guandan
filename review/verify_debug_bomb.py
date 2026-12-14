"""Run at most one registered DEBUG game and freeze the model inputs for scoring."""
import argparse
from getpass import getpass
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

from review.arena import API, TEAM, api_json, debug_summary, fetch, play_one, save_export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play-one", action="store_true")
    parser.add_argument("--expected-used", type=int)
    parser.add_argument("--user",required=True)
    args = parser.parse_args()
    token = api_json("/auth/login", {"username":args.user, "password":getpass("Platform password: ")})["token"]
    path = "/teams/" + TEAM
    def team():
        info = api_json(path,token=token)
        if info["teamId"] != TEAM:
            raise ValueError("Team mismatch")
        print("DEBUG",info["debugUsed"],"/",info["debugLimit"],info["checkStatus"],flush=True)
        return info
    def export():
        payload = fetch(API+path+"/exports",
                        {"matchIds":[],"all":True,"includeSteps":True,"includeDebug":True},token,timeout=90)
        folder = save_export(payload,ROOT/"export")
        summary = debug_summary(json.loads((folder/"matches.json").read_bytes())["matches"])
        print(folder,flush=True)
        return folder,summary["games"]
    info = team()
    requested = None
    if args.play_one:
        if info["debugUsed"] != args.expected_used:
            raise ValueError("Quota changed since preflight")
        # This receipt protects against submitting again after a timeout.
        receipt = ROOT/"review/bomb_debug_request.json"
        with receipt.open("x",encoding="utf8") as f:
            json.dump({"used_before":info["debugUsed"],"status":"pending"},f)
        try:
            requested = play_one(info,token)
            receipt.write_text(json.dumps({"used_before":info["debugUsed"],"debug_id":requested}))
            print("Submitted",requested,flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as exc:
            print("Submission not confirmed. Only querying the export.",type(exc).__name__,flush=True)
        info = team()
    _,games = export()
    if games:
        print(json.dumps(games[-1],ensure_ascii=True),flush=True)
    if args.play_one and (not requested or not any(g["debug_id"]==requested for g in games)):
        raise SystemExit("Run without --play-one to check the export again")


if __name__ == "__main__":
    main()
