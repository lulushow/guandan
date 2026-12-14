"""Compare MC with and without the team switch on identical recorded public prefixes."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from mc_team import TEAM_FIELDS
from review import replay_mc as mc
from review.debug1_branches import ReplayState
from review.replay_export import recorded_action, signature
from rules import table_target, validate


PROFILES = (*mc.PROFILES, "rollout_opponent")
CASES = {(2, 59), (3, 59), (4, 27), (6, 65), (8, 9), (10, 15), (10, 33)}


def fingerprints():
    files = mc.fingerprints()
    for name in ("rollout_opponent.py", "mc_team.py", "models/rollout_opponent.json",
                 "review/replay_team.py", "review/debug1_branches.py"):
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def players(template, no, seats):
    if not hasattr(template.model, "optimize_team"):
        raise ValueError("Missing optimize_team switch")
    agents = mc.players(template, no, seats)
    for team in agents.values():
        for version, agent in team.items():
            model = agent.model
            model.optimize_mc = True
            model.optimize_team = version == "candidate"
            model.optimize_support = False
            for name in PROFILES:
                profile = getattr(model, name)
                last = 10 if name == "rollout_opponent" else 9
                limit = min(last, no-1)
                profile.games = tuple((n, data) for n, data in profile.games if 1 <= n <= limit)
                if [n for n, _ in profile.games] != list(range(1, limit+1)):
                    raise ValueError(f"Missing or duplicate earlier games in {name}")
    return agents


def _control_counts(candidates, source, samples, *, rates):
    """Paired counts are integers. Only the primary control field is a rate."""
    def count(row):
        return round(row["control"] * samples) if rates else row["control"]

    for index, (result, row) in enumerate(zip(candidates, source)):
        gain, loss = row["control_gained"], row["control_lost"]
        if (type(gain) is not int or type(loss) is not int or min(gain, loss) < 0
                or gain + loss > samples or (not index and (gain or loss))
                or gain - loss != count(row) - count(source[0])):
            raise ValueError("Invalid paired control counts")
        result.update(control_gained=gain, control_lost=loss)


def decide(agent, request, prefix):
    trace = {}
    req = deepcopy(request)
    start = perf_counter()
    action = agent.act(req, trace)
    ms = round(1000 * (perf_counter()-start), 3)
    history = agent.model.history
    if not history.complete or [(e.seat, signature(e.response)) for e in history.events] != prefix:
        raise ValueError(f"Incorrect public prefix at {request['seq']}")
    target, _ = table_target(request["current_trick"])
    error = validate(request["hand"], action, target)
    if error:
        raise ValueError(f"Illegal decision at {request['seq']}: {error}")
    call = dict(action=action, elapsed_ms=ms, kind=mc.action_kind(action),
                reason=trace.get("override", {}).get("reason", trace.get("reason")))
    for flag in ("fallback_reason", "truncated", "generation_budget_reached", "counter_timeout"):
        if trace.get(flag):
            call[flag] = trace[flag]
    if "monte_carlo" in trace:
        info = trace["monte_carlo"]
        if not agent.model.optimize_mc or info.get("team") != agent.model.optimize_team:
            raise ValueError("MC trace and team switch disagree")
        log = call["monte_carlo"] = mc.search_log(info, request["hand"], target)
        log["team"] = info["team"]
        log["after_retake"] = info["after_retake"]
        if log["status"] == "complete" and (log["samples"] != log["requested"]
                                             or len(log["candidates"]) != log["width"]):
            raise ValueError("Incomplete MC batch")
        if log["team"]:
            _control_counts(log["candidates"], info["candidates"], log["samples"], rates=True)
            if "confirmation" in log:
                check = log["confirmation"]
                _control_counts(check["outcomes"], info["confirmation"]["outcomes"],
                                check["samples"], rates=False)
            for row, src in zip(log["candidates"], info["candidates"]):
                if src.get("guard"):
                    row["guard"] = src["guard"]
                for k in TEAM_FIELDS:
                    if not 0 <= src[k] <= 1:
                        raise ValueError(f"Invalid prediction: {k}")
                    row[k] = src[k]
        if call.get("fallback_reason"):
            log["applied"] = False
        if log.get("applied") and log["selected"] != action:
            raise ValueError("Applied action mismatches final response")
    return call


def summarize(rows, budget):
    data = mc.summarize(rows, budget)
    for v in mc.VERSIONS:
        searches = [r[v]["monte_carlo"] for r in rows if "monte_carlo" in r[v]]
        data[v].update(statuses=Counter(s["status"] for s in searches),
                       applied=sum(bool(s.get("applied")) for s in searches),
                       over_2s=sum(r[v]["elapsed_ms"] >= 2000 for r in rows))
    by_mode, retakes = {}, Counter()
    for r in rows:
        search = r["candidate"].get("monte_carlo")
        if not search:
            continue
        groups = [by_mode.setdefault(search["mode"], Counter())]
        if search["after_retake"]:
            groups.append(retakes)
        for group in groups:
            group["attempts"] += 1
            group["completed"] += search["status"] == "complete"
            group["applied"] += bool(search.get("applied"))
            group["differences"] += r["different"]
    data["team_modes"] = by_mode
    data["after_retake"] = retakes
    return data


def replay(game, template):
    no, seats = game["gameNo"], game["mySeats"]
    agents = players(template, no, seats)
    model = agents[seats[0]]["candidate"].model
    priors = {k: [n for n, _ in getattr(model, k).games] for k in PROFILES}
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    prefix, decisions = [], []
    for step in game["steps"]:
        s, i = state.seat, state.seq
        if (step["seat"], step["seq"]) != (s, i):
            raise ValueError("Bad turn sequence")
        if s in agents:
            req = dict(state.request(), game_no=no, round=game["round"], stage=game["stage"])
            order = mc.VERSIONS if len(decisions) % 2 == 0 else mc.VERSIONS[::-1]
            calls = {v: decide(agents[s][v], req, prefix) for v in order}
        actual = recorded_action(step)
        if s in agents:
            diff = signature(calls["baseline"]["action"]) != signature(calls["candidate"]["action"])
            decisions.append(dict(game=no, seq=i, seat=s, owner=state.owner, before_first=not state.finished,
                                  actual=actual, different=diff, **calls))
            # Do not let a hypothetical action alter the next prefix.
            for agent in agents[s].values():
                agent._save(deepcopy(actual))
        prefix.append((s, signature(actual)))
        state.advance(actual)
    return dict(game_no=no, prior_games=priors, complete=state.over,
                summary=summarize(decisions, template.budget), decisions=decisions)


def run(template, folder=mc.EXPORT):
    hashes = fingerprints()
    matches = sha256((folder / "matches.json").read_bytes()).hexdigest()
    games = [replay(game, template) for game in mc.load_games(folder, range(1, 11))]
    rows = [row for game in games for row in game["decisions"]]
    if not all(g["complete"] for g in games):
        raise ValueError("Incomplete replay")
    if hashes != fingerprints() or matches != sha256((folder / "matches.json").read_bytes()).hexdigest():
        raise RuntimeError("Input or source changed during replay")
    return dict(matches_sha256=matches, source_sha256=hashes, budget_seconds=template.budget,
                hash_seed=os.getenv("PYTHONHASHSEED"), summary=summarize(rows, template.budget), games=games,
                note="Both MC policies observe the actual public prefix. Only optimize_team differs. "
                     "Search estimates and changed actions are not empirical changes in wins.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("Start Python with PYTHONHASHSEED=0")
    import torch
    torch.set_num_threads(1)
    result = run(mc.Agent(.85, "danlm"))
    if args.output:
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if not args.details:
        for game in result["games"]:
            game["decisions"] = [r for r in game["decisions"] if r["different"] or (r["game"], r["seq"]) in CASES]
    print(json.dumps(result, allow_nan=False))
