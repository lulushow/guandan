"""Same-deal R1 crossover. A = deployed settings, B = those settings plus optimize_phase2."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import p0_compare as p0

BUDGET = .85
PHASES = ("head_race", "partner_first", "opponent_first")


def sources(*extras):
    hashes = p0.sources()
    for path in (SCRIPT, *extras):
        hashes[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return hashes


def template():
    import torch
    from agent import Agent
    torch.set_num_threads(1)
    a = Agent(BUDGET, "danlm")
    for name in ("agent", "rules", "danlm_policy", "counter_model", "mc_rollout", "mc_search"):
        if Path(sys.modules[name].__file__).resolve().parent != ROOT:
            raise RuntimeError(f"Unexpected source for {name}")
    if not a.model.optimize_phase2 or not a.model.optimize_tail:
        raise ValueError("Expected both phase2 and tail to default to enabled")
    return a


def phase(req):
    from rules import PARTNER
    if not req["finished"]:
        return "head_race"
    winner = req["finished"][0]["seat"]
    return "partner_first" if winner == PARTNER[req["seat"]] else "opponent_first"


def decision(a, req, enabled, *, detail=False):
    """Check final action, trace consistency, and every scored MC candidate."""
    from rules import table_target, validate
    trace = {}
    start = perf_counter()
    move = a.act(req, trace)
    ms = round((perf_counter() - start) * 1000, 4)
    if not a.model.optimize_tail or a.model.optimize_phase2 is not enabled:
        raise RuntimeError("Strategy flags changed")
    if not a.model.history.complete or trace.get("history_events") != req["seq"] - 1:
        raise RuntimeError(f"Incomplete prefix at {req['game_no']}/{req['seq']}")
    mc = trace.get("monte_carlo") or {}
    adaptive = mc.get("adaptive") or {}
    guard = trace.get("reserve_guard") or {}
    endgame = trace.get("endgame") or {}
    check = mc.get("confirmation") or {}
    reason = (trace.get("override") or {}).get("reason", trace.get("reason"))
    target, _ = table_target(req["current_trick"])
    candidates = mc.get("candidates") or []
    options = [move] + [x["action"] for x in candidates]
    if guard.get("selected"):
        options.append(guard["selected"])
    for option in options:
        error = validate(req["hand"], option, target)
        if error:
            raise ValueError(f"Invalid move at {req['game_no']}/{req['seq']}: {error}")
    if mc.get("status") == "complete":
        if len(candidates) != mc["width"] or not 0 < mc["samples"] <= mc["requested"]:
            raise ValueError("Incomplete MC result marked complete")
        reduced = mc["samples"] < mc["requested"]
        if bool(adaptive.get("reduced")) != reduced or (adaptive and
                (not adaptive["batches"] or adaptive["batches"][-1] != mc["samples"])):
            raise ValueError("MC sample count does not match a completed batch")
        if check and check["samples"] != adaptive.get("verify_requested", min(16, mc["samples"])):
            raise ValueError("Incomplete confirmation")
    if mc.get("applied") and (mc.get("status") != "complete" or mc["selected"] != move):
        raise ValueError("Applied MC result disagrees with response")
    if guard.get("applied") and guard["selected"] != move:
        raise ValueError("Applied reserve guard disagrees with response")
    # The control already has a narrower secure_third solver.
    if not enabled and (guard.get("applied") or reason == "reserve_guard"
                        or adaptive.get("reduced")):
        raise ValueError("Phase 2 applied to control")
    cuts = []
    for key in ("monte_carlo", "handoff", "continuation", "pressure", "support",
                "reserve_guard", "secure_third", "endgame", "delivery"):
        v = trace.get(key)
        if isinstance(v, dict) and (v.get("status") in ("budget", "timeout")
                                   or v.get("reason") in ("budget", "timeout") or v.get("timeout")):
            cuts.append(key)
    if trace.get("counter_timeout"):
        cuts.append("counter_timeout")
    report = dict(phase=phase(req), reason=reason, ms=ms, limits=cuts,
                  fallback=trace.get("fallback_reason"), tail=trace.get("five_card_samples") or 0,
                  truncated=bool(trace.get("generation_budget_reached") or trace.get("truncated")),
                  guard="reserve_guard" in trace, guarded=bool(guard.get("applied")),
                  guard_changed=bool(guard.get("changed")), endgame_status=endgame.get("status"),
                  secure_checked="endgame" in trace or reason == "secure_third",
                  secure_third=reason == "secure_third", mc_status=mc.get("status"),
                  mc_samples=mc.get("samples", 0), requested=mc.get("requested", 0),
                  mc_changed=bool(mc.get("changed")), mc_applied=bool(mc.get("applied")),
                  adaptive="adaptive" in mc, reduced=bool(adaptive.get("reduced")),
                  strong_finish=any(x.get("strong_finish") for x in candidates),
                  strong_applied=any(x.get("strong_finish") and x["action"] == move
                                     and mc.get("applied") for x in candidates),
                  net_loss=any(x.get("reason") == "net_loss" for x in candidates),
                  confirmed=bool(check.get("supported")), confirmation=bool(check))
    if detail:
        report.update(action=move, candidate_count=trace.get("candidate_count"),
                      reserve_guard=guard, endgame=endgame,
                      support=trace.get("support"), adaptive_details=adaptive,
                      mc={k: mc[k] for k in ("mode", "width", "elapsed_ms", "original", "selected",
                                            "confirmation", "candidates") if k in mc})
    return move, report


def metrics(report):
    """Only integer counts, additive over steps and game phases."""
    flags = ("guard", "guarded", "guard_changed", "secure_checked", "secure_third", "mc_changed", "mc_applied",
             "adaptive", "reduced", "confirmation", "confirmed", "strong_finish", "strong_applied", "net_loss")
    stats = Counter({k: int(report[k]) for k in flags})
    stats.update(over_budget=int(report["ms"] >= 1000 * BUDGET), five_card_models=report["tail"])
    if report["endgame_status"]:
        stats["endgame_" + report["endgame_status"]] += 1
    if report["mc_status"]:
        stats["mc_" + report["mc_status"]] += 1
        if report["mc_status"] == "complete":
            stats.update(completed_samples=report["mc_samples"], requested_for_complete=report["requested"])
    stats.update("limit_" + k for k in report["limits"])
    return stats


def bot(enabled):
    import torch
    base = template()
    base.model.optimize_phase2 = enabled
    print(json.dumps(dict(pid=os.getpid(), phase2=enabled, tail=base.model.optimize_tail,
                          torch=str(torch.__version__))), flush=True)
    a = actor = None
    for line in sys.stdin:
        req = json.loads(line)
        if req == "reset":
            a = deepcopy(base, {id(base.model.net): base.model.net})
            actor = None
            continue
        if not a or actor not in (None, req["seat"]) or (req["stage"], req["round"]) != ("R1", 1):
            raise RuntimeError("Expected a single R1 seat per process per game")
        actor = req["seat"]
        move, d = decision(a, req, enabled)
        a.callback(dict({k: req[k] for k in ("round", "stage", "game_no", "seq", "seat")},
                        success=True, reason=None))
        # Use the reason slot of the existing seven-field duel protocol for diagnostics.
        print(json.dumps([move, d["ms"], d, d["tail"], d["fallback"], d["truncated"], d["limits"]],
                         separators=(",", ":"), allow_nan=False), flush=True)


@contextmanager
def interpreter(enabled):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    child = subprocess.Popen([sys.executable, "-B", "-s", "-P", "-X", "utf8", "-u", str(SCRIPT),
                              "--bot", str(int(enabled))], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, encoding="utf8")
    try:
        meta = json.loads(child.stdout.readline())
        if meta["pid"] != child.pid or meta["phase2"] is not enabled or not meta["tail"]:
            raise ValueError("Incorrect interpreter configuration")
        yield child, meta
    finally:
        child.stdin.close()
        try:
            child.wait(8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()


def batch(seeds, mirror):
    from review.evaluate_head import deal
    results, times = [], {"A": [], "B": []}
    by_phase = {k: {phase: Counter() for phase in PHASES} for k in "AB"}
    with ExitStack() as stack:
        seats = {k: [stack.enter_context(interpreter(k == "B" and not mirror))
                     for _ in range(2)] for k in "AB"}
        meta = {k: [m for _, m in seats[k]] for k in seats}
        if len({m["pid"] for group in meta.values() for m in group}) != 4:
            raise RuntimeError("Seats are not isolated")
        bots = {k: p0.SeatPipes([p for p, _ in seats[k]]) for k in seats}
        for i, seed in enumerate(seeds, 1):
            games, paths = [], []
            hands = deal(seed)
            for side in ("AB" if seed % 2 == 0 else "BA"):
                number = seed * 2 + (side == "B")
                game, path, latencies = p0.duel.game(hands, number, side, "R1", bots)
                alerts = []
                for k in "AB":
                    times[k].extend(latencies[k])
                for t in path:
                    d = t.pop("reason")
                    t["reason"], t["diagnostics"] = d["reason"], d
                    k = t["version"]
                    counts = metrics(d)
                    game["calls"][k].update(counts)
                    phase_counts = by_phase[k][d["phase"]]
                    phase_counts.update(counts)
                    phase_counts.update(decisions=1, over2s=int(d["ms"] >= 2000),
                                        internal_limits=int(bool(d["limits"])))
                    if d["ms"] >= 850 or d["truncated"] or d["fallback"] or d["limits"]:
                        alerts.append(t)
                games.append(dict(game, alerts=alerts))
                paths.append(path)
            diff = next(([x, y] for x, y in zip(*paths) if x["action"] != y["action"]), None)
            if not diff and len(paths[0]) != len(paths[1]):
                raise ValueError("Paths differed in length but not in moves")
            results.append(dict(seed=seed, games=games, first_difference=diff))
            if i % 8 == 0 or i == len(seeds):
                print(seeds[0], i, "/", len(seeds), flush=True)
    return results, times, meta, by_phase


def run(args):
    frozen, start = sources(), perf_counter()
    seeds = list(range(args.start, args.start + args.deals))
    results, groups, times = [], [], {"A": [], "B": []}
    by_phase = {k: {key: Counter() for key in PHASES} for k in "AB"}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(batch, seeds[i::args.workers], args.mirror) for i in range(args.workers)]
        for job in jobs:
            rows, latency, meta, phases = job.result()
            results.extend(rows)
            groups.append(meta)
            for k in "AB":
                times[k].extend(latency[k])
                for name, counts in phases[k].items():
                    by_phase[k][name].update(counts)
    if frozen != sources():
        raise RuntimeError("Sources or weights changed during crossover")
    results.sort(key=lambda r: r["seed"])
    summary = p0.duel.summarize(results, times)
    for k in "AB":
        stat = summary["by_version"][k]
        n = len(times[k])
        if n != stat["calls"]["decisions"] or n != sum(d["decisions"] for d in by_phase[k].values()):
            raise ValueError("Decision count mismatch")
        stat.update(p99_ms=sorted(times[k])[ceil(.99 * n) - 1], illegal=0, by_phase=by_phase[k])
    diffs = [row["first_difference"] for row in results if row["first_difference"]]
    for k in "AB":
        summary["by_version"][k]["first_difference_reasons"] = Counter(
            t["reason"] for diff in diffs for t in diff if t["version"] == k)
    summary.update(first_difference_with_limit=sum(any(t["limits"] for t in d) for d in diffs),
                   first_difference_phase=Counter(d[0]["diagnostics"]["phase"] for d in diffs))
    return dict(summary=summary, results=results, groups=groups, hashes=frozen,
                stage="R1", workers=args.workers, hash_seed=0, start=args.start, mirror=args.mirror,
                budget=BUDGET, elapsed_s=round(perf_counter() - start, 2),
                definitions=[
                    "Four isolated seats. A disables phase2, B enables phase2 unless mirror. Both retain tail and all other defaults.",
                    "Each deal is played twice with South leading. B minus A paired deltas use deals as the independent units.",
                    "Guard and adaptive indicate trace presence. Guarded and mc_applied indicate adoption. First divergence is by response.",
                    "Limits are internal module cutoffs, counted once per decision in internal_limits. Invalid actions abort.",
                    "Only local Agent.act wall time is measured, excluding transport and startup. Opponents are local DanLM."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", choices=("0", "1"))
    parser.add_argument("--start", type=int, default=9512000)
    parser.add_argument("--deals", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bot is not None:
        bot(args.bot == "1")
    else:
        if (not args.output or args.output.exists() or args.start < 1 or
                not 1 <= args.workers <= min(4, args.deals)):
            parser.error("Require unused output path, positive start and 1-4 active groups")
        report = run(args)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(report["summary"])
