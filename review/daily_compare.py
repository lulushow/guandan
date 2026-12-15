"""Local R1 paired comparison of the December 15 candidate against the deployed baseline."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
import json
from math import ceil
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import phase2_compare as runner


BASELINE = SCRIPT.with_name("reserve_acceptance.json")
RELEASE = SCRIPT.with_name("ecs-reserve-debug21-22.json")
CANDIDATE = SCRIPT.with_name("daily_candidate.py")
IDENTIFIER = ".release-reserve-9e8792329bf2"
SOURCE_HASHES = runner.sources


def sources():
    """Pin the control tree and weights to the last reserve acceptance run."""
    files = SOURCE_HASHES(SCRIPT, BASELINE, RELEASE, CANDIDATE)
    baseline = json.loads(BASELINE.read_text(encoding="utf8"))["hashes"]
    if json.loads(RELEASE.read_text(encoding="utf8"))["release"] != IDENTIFIER:
        raise ValueError("Different baseline release")
    mismatches = [k for k,v in baseline.items() if not k.startswith("review/") and files.get(k) != v]
    if mismatches:
        raise ValueError(f"Control differs from pinned files: {mismatches}")
    return files


def agent_template(enabled):
    base = runner.template()
    if not base.model.optimize_reserve_plan:
        raise ValueError("Expected the deployed reserve plan enabled")
    take = None
    if enabled:
        from review.daily_candidate import install, take_diagnostics
        install()
        take = take_diagnostics
    return base, take


def play(agent, req, take):
    from review.replay_export import signature
    from rules import table_target, validate
    if take:
        take()  # discard stale state even when the wrapper does not run on this turn
    move, d = runner.decision(agent, req, True, detail=True)
    extra = take() if take else None
    if extra:
        proposed = extra.get("applied_candidate")
        evidence = extra["evidence"]
        actions = evidence.get("actions", [])
        target = table_target(req["current_trick"])[0]
        if any(validate(req["hand"], action, target) for action in actions):
            raise ValueError("Illegal candidate action")
        if proposed and (proposed not in actions or extra["status"] != "complete"
                         or len(evidence["main"]["outcomes"]) != len(actions)
                         or len(evidence["confirmation"]["outcomes"]) != 2):
            raise ValueError("Incomplete candidate recommendation")
        adopted = bool(proposed and signature(move) == signature(proposed))
        d["daily"] = dict(extra, adopted=adopted, base_mode=d["mc"].get("mode"))
        if extra["status"] in ("timeout", "budget"):
            d["limits"].append("daily_candidate")
    for key in ("action", "endgame", "reserve_guard", "support", "mc", "adaptive_details", "candidate_count"):
        d.pop(key)
    agent.callback(dict({k: req[k] for k in ("round", "stage", "game_no", "seq", "seat")},
                        success=True, reason=None))
    return [move, d["ms"], d, d["tail"], d["fallback"], d["truncated"], d["limits"]]


def bot(enabled):
    import torch
    base, take = agent_template(enabled)
    flags = {k:v for k,v in vars(base.model).items() if k.startswith("optimize_")}
    meta = dict(pid=os.getpid(), candidate=enabled, torch=str(torch.__version__), flags=flags)
    print(json.dumps(meta), flush=True)
    seat = agent = None
    for line in sys.stdin:
        req = json.loads(line)
        if req == "reset":
            agent = deepcopy(base, {id(base.model.net): base.model.net})
            seat = None
        else:
            if not agent or seat not in (None, req["seat"]) or (req["stage"], req["round"]) != ("R1", 1):
                raise RuntimeError("Expected a single R1 seat per worker per game")
            seat = req["seat"]
            print(json.dumps(play(agent, req, take), separators=(",", ":"), allow_nan=False), flush=True)


@contextmanager
def interpreter(enabled):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    with subprocess.Popen([sys.executable, "-B", "-s", "-P", "-X", "utf8", "-u", str(SCRIPT),
                           "--bot", str(int(enabled))], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf8") as child:
        try:
            meta = json.loads(child.stdout.readline())
            flags = meta["flags"]
            if (meta["pid"] != child.pid or meta["candidate"] is not enabled
                    or not all(flags[k] for k in ("optimize_tail", "optimize_phase2", "optimize_reserve_plan"))):
                raise RuntimeError("Incorrect worker configuration")
            yield child, meta
        finally:
            child.stdin.close()
            try:
                child.wait(8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def collect(game, *args):
    result, path, times = game(*args)
    events = result["candidate_events"] = []
    for t in path:
        d = t["reason"]
        if "daily" in d:
            events.append(dict(step=t["step"], seat=t["seat"], version=t["version"],
                               phase=d["phase"], action=t["action"], detail=d["daily"]))
    return result, path, times


def summary(rows):
    by_mode, by_status, proposed, applied = Counter(), Counter(), Counter(), Counter()
    main, verification = Counter(), Counter()
    times = []
    origins = defaultdict(list)
    for row in rows:
        for game in row["games"]:
            for event in game["candidate_events"]:
                if event["version"] != "B":
                    raise RuntimeError("Candidate leaked into control")
                d = event["detail"]
                mode = d.get("mode") or "unspecified"
                by_mode[mode] += 1
                by_status[d["status"]] += 1
                if d["evidence"].get("main"):
                    main[mode] += 1
                if d["evidence"].get("confirmation"):
                    verification[mode] += 1
                if d.get("elapsed_ms") is not None:
                    times.append(d["elapsed_ms"])
                if d.get("applied_candidate"):
                    proposed[mode] += 1
                if d["adopted"]:
                    applied[mode] += 1
        if not row["first_difference"]:
            continue
        first = row["first_difference"]
        a, b = sorted(first, key=lambda x:x["version"])
        daily = b["diagnostics"].get("daily") or {}
        reason = (daily.get("mode") or "unspecified") if daily.get("adopted") else "other"
        if any(t["limits"] or t["diagnostics"]["fallback"] or t["diagnostics"]["truncated"] for t in first):
            reason = "limit"
        origins[reason].append(row)
    groups = {}
    for reason, deals in origins.items():
        margins = [[g["points"]["B"] - g["points"]["A"] for g in d["games"]] for d in deals]
        flat = [m for pair in margins for m in pair]
        groups[reason] = dict(deals=len(deals), seeds=[d["seed"] for d in deals],
                              head_delta=sum(1 if m > 0 else -1 for m in flat), points_delta=sum(flat),
                              doubles_delta=flat.count(3)-flat.count(-3),
                              points_gained=sum(sum(pair)>0 for pair in margins),
                              points_lost=sum(sum(pair)<0 for pair in margins))
    times.sort()
    latency = (dict(mean=sum(times)/len(times), p95=times[ceil(.95*len(times))-1], peak=times[-1])
               if times else None)
    return dict(checks=by_status.total(), by_status=by_status, by_mode=by_mode, proposed=proposed,
                evaluated=main, verified=verification, applied=applied, elapsed_ms=latency, first_difference=groups)


def run(args):
    # Scope all adapters to the offline comparison. The control workers do not import the candidate.
    wrapped = partial(collect, runner.p0.duel.game)
    with (patch.object(runner, "interpreter", interpreter), patch.object(runner, "sources", sources),
          patch.object(runner.p0.duel, "game", wrapped)):
        out = runner.run(args)
    out["baseline_release"] = IDENTIFIER
    flags = {tuple(sorted(m["flags"].items())) for group in out["groups"]
             for arm in "AB" for m in group[arm]}
    if len(flags) != 1:
        raise ValueError("Baseline strategy switches differ")
    out["summary"]["candidate"] = summary(out["results"])
    out["definitions"][0] = ("A uses the local reserve acceptance baseline. B adds the daily wrapper "
                             "unless mirror. All other settings are shared.")
    out["definitions"].append("First-difference groups are descriptive. Later moves also influence scores.")
    out["definitions"].append("Proposed means the wrapper returned an action. Applied means the final "
                              "action has the same cards and wildcard declaration, independent of order.")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", choices=("0", "1"))
    parser.add_argument("--start", type=int, default=9523000)
    parser.add_argument("--deals", type=int, default=192)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bot is not None:
        bot(args.bot == "1")
    else:
        if (not args.output or args.output.exists() or args.start < 1 or
                not 1 <= args.workers <= min(args.deals, 4)):
            parser.error("Require an unused output path, positive start and 1-4 active groups")
        report = run(args)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(report["summary"])
