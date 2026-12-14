"""Compare DanLM with and without Monte Carlo on identical recorded public prefixes."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from agent import Agent
from review.build_opponents import sample
from review.debug1_branches import ReplayState
from review.replay_export import read_export, recorded_action, signature
from rules import classify, table_target, validate


EXPORT = ROOT / "export" / "guandan-export-TEAM-2ec89dd62cfb4d22-20261213-101420"
VERSIONS = ("baseline", "candidate")
PROFILES = ("opponents", "counter_choices", "reserve_model")


def fingerprints():
    from review.compare_pressure import fingerprints as previous
    hashes = {name: digest for name, digest in previous().items() if not name.startswith("review/compare_")}
    for name in ("mc_search.py", "mc_rollout.py", "review/replay_mc.py",
                 "review/build_opponents.py", "review/replay_export.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def load_games(directory, numbers=None):
    """Only accept complete, validated fixed-baseline games. No labels enter the model."""
    games = {}
    for game in read_export(directory):
        no = game["gameNo"]
        if numbers is not None and no not in numbers:
            continue
        if no in games or sample(game) is None:
            raise ValueError(f"Duplicate or ineligible DEBUG game {no}")
        games[no] = game
    if not games or (numbers is not None and set(games) != set(numbers)):
        raise ValueError("Missing requested DEBUG games")
    return [games[n] for n in sorted(games)]


def players(template, no, seats):
    """Fresh instances per game, seat and switch. Share only the immutable network."""
    net = template.model.net
    if not hasattr(template.model, "optimize_mc"):
        raise ValueError("DanLMPolicy has no optimize_mc switch")
    result = {}
    for seat in seats:
        result[seat] = {}
        for version in VERSIONS:
            agent = deepcopy(template, {id(net): net})
            model = agent.model
            model.optimize_mc = version == "candidate"
            model.optimize_team = False  # Isolate the original search comparison.
            model.opponents.carry_debug = False
            for name in PROFILES:
                profile = getattr(model, name)
                profile.games = tuple((n, data) for n, data in profile.games if 0 < n < no)
            result[seat][version] = agent
    return result


def action_kind(action):
    return ("PASS" if action["action"] == "pass"
            else classify(action["cards"], action.get("wildcard")).kind)


def complete_batch(report):
    """A downshift must stop on a full systematic grid, never a partial prefix."""
    done, requested = report["samples"], report["requested"]
    adaptive = report.get("adaptive")
    if not adaptive:
        return done == requested and done > 0
    sizes = [requested]
    while sizes[0] % 2 == 0 and sizes[0] >= 16:
        sizes.insert(0, sizes[0] // 2)
    return (done >= 8 and done in sizes and adaptive.get("reduced") is (done < requested)
            and adaptive.get("batches") == sizes[:sizes.index(done) + 1])


def search_log(report, hand, target):
    # Explicit allowlist. Do not export sampled hands or the player's remaining cards.
    data = {k: report[k] for k in ("mode", "status", "post_bomb", "single_enemy", "changed",
                                  "applied", "samples", "requested", "width", "unique_deals",
                                  "elapsed_ms", "original", "selected", "reason") if k in report}
    data["candidates"] = []
    budget = report.get("adaptive")
    if budget:
        data["adaptive"] = {k: budget[k] for k in ("cap_ms", "reduced", "batches", "verify_requested", "verify_width")
                            if k in budget}
    check = report.get("confirmation")
    if check:
        data["confirmation"] = {k:check[k] for k in ("action","supported","samples","unique_deals")}
        data["confirmation"]["outcomes"] = [
            {k:x[k] for k in ("head","sweep","swept","points","against","bomb_cut","enemy_exit","control")}
            for x in check["outcomes"]]
    for row in report.get("candidates", ()):
        error = validate(hand, row["action"], target)
        if error:
            raise ValueError(f"Illegal Monte Carlo candidate: {error}")
        item = {k: row[k] for k in ("action", "head", "sweep", "swept", "points", "against",
                                    "bomb_cut", "plain_cut", "enemy_exit", "control", "head_gained",
                                    "head_lost", "points_better", "points_worse", "next_exit",
                                    "value", "q", "main", "short_tail", "reason",
                                    "strong_finish", "paired_tail") if k in row}
        item["kind"] = action_kind(row["action"])
        data["candidates"].append(item)
    return data


def decide(agent, request, prefix):
    req = deepcopy(request)
    trace = {}
    start = perf_counter()
    response = agent.act(req, trace)
    elapsed = round(1000 * (perf_counter() - start), 3)
    history = agent.model.history
    if not history.complete or [(e.seat, signature(e.response)) for e in history.events] != prefix:
        raise ValueError(f"Public prefix mismatch at step {request['seq']}")
    target, _ = table_target(request["current_trick"])
    error = validate(request["hand"], response, target)
    if error:
        raise ValueError(f"Illegal response at step {request['seq']}: {error}")
    data = dict(action=response, kind=action_kind(response), elapsed_ms=elapsed,
                reason=trace.get("override", {}).get("reason", trace.get("reason")))
    for flag in ("fallback_reason", "truncated", "generation_budget_reached", "counter_timeout"):
        if trace.get(flag):
            data[flag] = trace[flag]
    if "monte_carlo" in trace:
        if not agent.model.optimize_mc:
            raise ValueError("Monte Carlo ran with the switch disabled")
        search = data["monte_carlo"] = search_log(trace["monte_carlo"], request["hand"], target)
        if data.get("fallback_reason"):
            search["applied"] = False
    return data


def timings(values):
    if not values:
        return None
    ordered = sorted(values)
    return dict(n=len(values), mean=round(sum(values) / len(values), 3),
                p95=ordered[ceil(.95 * len(values)) - 1], maximum=ordered[-1])


def summarize(decisions, budget):
    searches = [d["candidate"]["monte_carlo"] for d in decisions if "monte_carlo" in d["candidate"]]
    result = dict(decisions=len(decisions), differences=sum(d["different"] for d in decisions),
                  searches=len(searches), statuses=dict(Counter(r["status"] for r in searches)),
                  modes=dict(Counter(r.get("mode") for r in searches)),
                  timeouts=sum(r["status"] == "timeout" for r in searches),
                  samples=sum(r.get("samples", 0) for r in searches if r["status"] == "complete"),
                  confirmations=sum("confirmation" in r for r in searches),
                  verification_rollouts=sum(r.get("adaptive",{}).get("verify_width",2) *
                                            r.get("confirmation",{}).get("samples",0) for r in searches),
                  rollouts=sum(r["samples"] * len(r["candidates"]) for r in searches
                               if r["status"] == "complete"),
                  proposed_changes=sum(bool(r.get("changed")) for r in searches),
                  applied=sum(bool(r.get("applied")) for r in searches),
                  search_ms=timings([r["elapsed_ms"] for r in searches if "elapsed_ms" in r]))
    for version in VERSIONS:
        calls = [d[version] for d in decisions]
        result[version] = dict(
            act_ms=timings([c["elapsed_ms"] for c in calls]),
            over_budget=sum(c["elapsed_ms"] >= budget * 1000 for c in calls),
            fallbacks=sum("fallback_reason" in c for c in calls),
            truncated=sum("truncated" in c or "generation_budget_reached" in c for c in calls),
            counter_timeouts=sum("counter_timeout" in c for c in calls),
            matched_record=sum(signature(c["action"]) == signature(d["actual"])
                               for c, d in zip(calls, decisions)))
    return result


def replay(game, template, through=None):
    """The referee validates hidden cards. Both agents see only their seat's live request."""
    no, seats = game["gameNo"], game["mySeats"]
    agents = players(template, no, seats)
    model = agents[seats[0]]["candidate"].model
    priors = {k: [n for n, _ in getattr(model, k).games] for k in PROFILES}
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    prefix, decisions = [], []
    for row in game["steps"]:
        seat, seq = state.seat, state.seq
        if through is not None and seq > through:
            break
        if (row["seat"], row["seq"]) != (seat, seq):
            raise ValueError(f"Unexpected turn at step {seq}")
        if seat in agents:
            req = dict(state.request(), game_no=no, round=game["round"], stage=game["stage"])
            # Alternate execution order to avoid charging all cold starts to the baseline.
            order = VERSIONS if len(decisions) % 2 == 0 else VERSIONS[::-1]
            calls = {v: decide(agents[seat][v], req, prefix) for v in order}
            different = signature(calls["baseline"]["action"]) != signature(calls["candidate"]["action"])
        # No action, hidden cards, or trace from the next turn enters either decision.
        actual = recorded_action(row)
        if seat in agents:
            decisions.append(dict(seq=seq, seat=seat, counts=row["handCountBefore"], actual=actual,
                                  different=different, **calls))
            for agent in agents[seat].values():
                agent._save(deepcopy(actual))
        prefix.append((seat, signature(actual)))
        state.advance(actual)
    return dict(game_no=no, game_id=game["gameId"], prior_games=priors, steps=len(prefix),
                complete=state.over, summary=summarize(decisions, template.budget), decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, nargs="?", default=EXPORT)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--games", nargs="+", type=int, default=[10])
    select.add_argument("--all", action="store_true")
    parser.add_argument("--budget", type=float, default=.85, help="Seconds per Agent.act")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not isfinite(args.budget) or args.budget <= 0:
        parser.error("Budget must be positive and finite")
    matches = load_games(args.export, None if args.all else args.games)
    hashes = fingerprints()
    import torch
    torch.set_num_threads(1)
    template = Agent(args.budget, "danlm")
    games = []
    for game in matches:
        data = replay(game, template)
        games.append(data)
        print(f"DEBUG {data['game_no']}", data["summary"], flush=True)
    summary = summarize([d for game in games for d in game["decisions"]], args.budget)
    print("Total", summary)
    if args.output:
        if hashes != fingerprints():
            raise RuntimeError("Source, checkpoint or profile changed during replay")
        directory = args.export if args.export.is_dir() else args.export.parent
        report = dict(description="Recorded prefixes only. Action differences do not measure win rate.",
                      matches_sha256=sha256((directory / "matches.json").read_bytes()).hexdigest(),
                      hash_seed=os.getenv("PYTHONHASHSEED"), budget_seconds=args.budget, source_sha256=hashes,
                      summary=summary, games=games)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
