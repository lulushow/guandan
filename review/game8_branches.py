"""Matched hidden-card rollouts through first place for DEBUG 8."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

from debug1_branches import Agent, ROOT, ReplayState, observed_action
from debug4_branches import sample_hands
from review.replay_export import read_export, recorded_action
from rules import SEATS


EXPORT = ROOT / "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-072947"
GAME = "GAME-43c7077483b34868"
OPTIONS = {
    43: ("CA DA HA H3 H3", "CA DA HA D10 S10", ""),
    47: ("D10 S10 HJ SJ CQ DQ", "D3 H4 C5 S6 D7", "HJ SJ CQ DQ DK HK"),
    53: ("C8 D9 H10 CJ HQ", ""),
    57: ("H8 H8", "C5 S5"),
    61: ("C2 D2", ""),
}


def setup():
    global template
    import torch
    torch.set_num_threads(1)
    template = Agent(.85, "danlm")


def first(hands, prefix, choice):
    state = ReplayState(hands)
    net = template.model.net
    agents = {s: deepcopy(template, {id(net): net}) for s in SEATS}
    forced = {"action": "play", "cards": choice.split()} if choice else {"action": "pass"}
    for response in [*prefix, forced]:
        agent = agents[state.seat]
        req = dict(state.request(), game_no=8)
        observed_action(req, agent, response)
        state.advance(response)
    while not state.finished:
        req = dict(state.request(), game_no=8)
        trace = {}
        agent = agents[state.seat]
        response = agent.act(req, trace)
        if trace.get("fallback_reason") or trace.get("truncated") or trace.get("generation_budget_reached"):
            raise ValueError(f"Incomplete DanLM decision at {state.seq}")
        if agent.model.opponents.prior_games != 7:
            raise ValueError("DEBUG 8 requires exactly seven previous matches")
        state.advance(response)
    return state.finished[0]


def trial(task):
    hands, prefix, seq = task
    return [first(hands, prefix, choice) for choice in OPTIONS[seq]]


def summary(seq, rows):
    alternatives = {}
    for i, choice in enumerate(OPTIONS[seq]):
        deltas = [int(row[i] in "SN") - int(row[0] in "SN") for row in rows]
        alternatives[choice or "pass"] = dict(firsts=sum(row[i] in "SN" for row in rows),
                                                gain=deltas.count(1), loss=deltas.count(-1))
    return dict(choices=list(alternatives), results=alternatives, first_seats=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--seed", type=int, default=820241)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    game, = [g for g in read_export(EXPORT) if g["gameId"] == GAME]
    assert game["gameNo"] == 8 and game["firstSeat"] == "S" and game["mySide"] == "SN"
    actions = [recorded_action(row) for row in game["steps"]]
    sources = ("agent.py", "danlm_policy.py", "danlm_history.py", "headrace.py", "head_threat.py",
               "endgame.py", "rules.py", "opponent_model.py", "bomb_timing.py", "models/debug_opponents.json",
               "models/DanLM_v1/dansformer_v1_best_eval.pt", "review/game8_branches.py")
    report = dict(game_id=GAME, export=EXPORT.name, prior_games=7, stage="DEBUG", game_no=8,
                  samples=args.samples, seed=args.seed, hash_seed=os.getenv("PYTHONHASHSEED"),
                  design="At each step use seed + step to draw uniform physical cards for the three "
                         "unseen hands, keeping public actions and remaining counts fixed. No weighting "
                         "by earlier choices. For each draw force one move then use independent DanLM "
                         "on all seats until someone finishes. First choice is the recorded action.",
                  sha256={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}, steps={})
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup) as pool:
        for seq, choices in OPTIONS.items():
            assert Counter(actions[seq - 1]["cards"]) == Counter(choices[0].split())
            deals = sample_hands(game, seq, args.samples, args.seed + seq)
            tasks = ((hands, actions[:seq - 1], seq) for hands in deals)
            rows = list(pool.map(trial, tasks))
            report["steps"][seq] = summary(seq, rows)
            print(seq, report["steps"][seq]["results"], flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
