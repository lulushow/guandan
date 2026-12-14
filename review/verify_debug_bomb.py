"""Run at most one registered DEBUG pair and freeze the model inputs for scoring."""
import argparse
from getpass import getpass
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

from review.arena import API, TEAM, api_json, debug_summary, fetch, play_one, sync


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
        folder = sync(payload, requested, pending)
        summary = debug_summary(json.loads((folder/"matches.json").read_bytes())["matches"])
        print(folder,flush=True)
        return summary
    info = team()
    pending = ROOT / "review" / ".arena-pending.json"
    requested = json.loads(pending.read_bytes())["debug_id"] if pending.exists() else None
    if args.play_one and not pending.exists():
        if info["debugUsed"] != args.expected_used:
            raise ValueError("Quota changed since preflight")
        try:
            requested = play_one(info, token, receipt=pending)
            print("Submitted",requested,flush=True)
        except (OSError,RuntimeError,ValueError,KeyError,TypeError) as exc:
            print("Submission not confirmed. Only querying the export.",type(exc).__name__,flush=True)
        info = team()
    report = export()
    games = [g for g in report["games"] if g["debug_id"] == requested] if requested else report["games"][-2:]
    print(json.dumps(dict(games=games, paired=report["paired"]),ensure_ascii=True),flush=True)
    if args.play_one and not requested:
        raise SystemExit("Run without --play-one to check the export again")


if __name__ == "__main__":
    main()
