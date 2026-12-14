"""Post-match simulations of the five public MC candidates at DEBUG 10, step 33."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import replay_mc as mc
from review.debug1_branches import observed_action
from rules import SEATS


OPPONENTS = ("danlm", "greedy", "balanced")
SIDE = ("S", "N")


def agents_for(template, opponent):
    agents = {}
    for seat in SEATS:
        if seat not in SIDE and opponent != "danlm":
            agents[seat] = mc.Agent(template.budget, opponent)
            continue
        agent = deepcopy(template, {id(template.model.net): template.model.net})
        agent.model.optimize_mc = agent.model.opponents.carry_debug = False
        for source in mc.PROFILES:
            profile = getattr(agent.model, source)
            profile.games = tuple((n, rows) for n, rows in profile.games if 1 <= n <= 9)
            if sorted(n for n, _ in profile.games) != list(range(1, 10)):
                raise ValueError(f"Expected games 1-9 for {source}")
        agents[seat] = agent
    return agents


def branch(template, hands, prefix, root, opponent):
    """Only the offline referee holds the deal. This function has no recorded suffix."""
    agents = agents_for(template, opponent)
    state = mc.ReplayState(hands)
    history = []
    for action in (*prefix, root):
        seat = state.seat
        if state.seq == 33 and (seat != "S" or state.target is not None or state.finished):
            raise ValueError("Expected a South free lead before first place")
        req = dict(state.request(), game_no=10)
        observed_action(deepcopy(req), agents[seat], deepcopy(action))
        history.append((seat, mc.signature(action)))
        state.advance(action)
    if state.seq != 34 or state.finished:
        raise ValueError("Unexpected prefix or root")
    response = control = first_exit = None
    plays = []
    while not state.over:
        seq, seat, owner = state.seq, state.seat, state.owner
        agent, trace = agents[seat], {}
        action = agent.act(deepcopy(dict(state.request(), game_no=10)), trace)
        if any(trace.get(k) for k in ("fallback_reason", "truncated", "generation_budget_reached",
                                      "counter_timeout", "monte_carlo")):
            raise ValueError(f"Incomplete or non-baseline action at {seq} by {seat}")
        if agent.model is not None:
            seen = agent.model.history
            if not seen.complete or [(e.seat, mc.signature(e.response)) for e in seen.events] != history:
                raise ValueError(f"Unverified public history at {seq} by {seat}")
        history.append((seat, mc.signature(action)))
        state.advance(action)
        if action["action"] == "pass":
            continue
        out = seat in state.finished
        if not plays and owner is not None:
            response = dict(seq=seq, seat=seat, kind=mc.action_kind(action))
        if out and first_exit is None:
            first_exit = seq
        if control is None and (owner is None or out):
            control = dict(seq=seq, seat=seat, ours=seat in SIDE, exit=out)
        plays.append(dict(seq=seq, seat=seat, kind=mc.action_kind(action), action=action))
    points, against = state.score()
    return dict(opponent=opponent, points=points, against=against, head=state.finished[0] in SIDE,
                finishers=state.finished, first_exit_step=first_exit, direct_reply=response,
                control=control, simulated_calls=state.seq - 34, first_plays=plays[:6])


def run(directory, replay):
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 before starting Python")
    raw = replay.read_bytes()
    source = json.loads(raw)
    if (source["source_sha256"] != mc.fingerprints() or source["hash_seed"] != "0"
            or source["matches_sha256"] != sha256((directory / "matches.json").read_bytes()).hexdigest()):
        raise ValueError("Rebuild mc_replay.json using these sources and this export")
    saved, = (g for g in source["games"] if g["game_no"] == 10)
    turn, = (d for d in saved["decisions"] if d["seq"] == 33)
    search = turn["candidate"]["monte_carlo"]
    roots = [row["action"] for row in search["candidates"]]
    if (turn["seat"] != "S" or search["status"] != "complete" or len(roots) != 5
            or len({json.dumps(r, sort_keys=True) for r in roots}) != 5
            or turn["baseline"]["action"] not in roots or turn["candidate"]["action"] not in roots):
        raise ValueError("Missing or invalid candidate list at step 33")
    game, = (g for g in mc.read_export(directory) if g["gameNo"] == 10)
    if (game["gameId"] != saved["game_id"] or game["firstSeat"] != "S"
            or set(game["mySeats"]) != set(SIDE)):
        raise ValueError("Mismatched replay")
    prefix = [mc.recorded_action(step) for step in game["steps"][:32]]
    hands, game_id = game["initialHands"], game["gameId"]
    del game, source, saved
    import torch
    torch.set_num_threads(1)
    template = mc.Agent(.85, "danlm")
    rows = []
    for root in roots:
        cases = [branch(template, hands, prefix, root, opponent) for opponent in OPPONENTS]
        rows.append(dict(action=root, kind=mc.action_kind(root), original=root == turn["baseline"]["action"],
                         selected=root == turn["candidate"]["action"], simulations=cases))
        print(root["cards"], [(c["opponent"], c["finishers"], c["points"], c["against"]) for c in cases])
    hashes = mc.fingerprints()
    if hashes != json.loads(raw)["source_sha256"]:
        raise ValueError("Inputs changed during the simulations")
    return dict(protocol=[
        "Local simulations only. Each branch uses the same deal and recorded plays 1-32, then forces "
        "one step-33 action. All subsequent actions come from independent local agents.",
        "South and North always use DanLM with optimize_mc disabled. East and West use the indicated "
        "proxy. All DanLM seats have only DEBUG 1-9 profiles, their own cards and public observations.",
        "Control means the first free lead or earlier exit following step 33. The three proxies share "
        "one deal and do not provide independent win-rate samples or platform results."],
        game_no=10, game_id=game_id, root_step=33, simulations=len(rows) * len(OPPONENTS),
        hash_seed=0, budget_seconds=template.budget, replay_sha256=sha256(raw).hexdigest(),
        source_sha256={**hashes, "review/mc_debug10_branches.py": sha256(Path(__file__).read_bytes()).hexdigest()},
        branches=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=mc.EXPORT)
    parser.add_argument("--replay", type=Path, default=ROOT / "review/mc_replay.json")
    parser.add_argument("--output", type=Path, default=ROOT / "review/mc_debug10_branches.json")
    args = parser.parse_args()
    result = run(args.export, args.replay)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
