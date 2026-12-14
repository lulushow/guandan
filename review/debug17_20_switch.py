"""Frozen paired action audit on recorded DEBUG 17-20 prefixes, with no profile updates."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from agent import Agent
from review.debug1_branches import ReplayState
from review.p0_compare import sources
from review.replay_export import read_export, recorded_action, signature
from review.replay_mc import decide
from rules import DECK

ARCHIVE = ROOT / "export" / "guandan-export-TEAM-2ec89dd62cfb4d22-20261214-135156"
FROZEN = HERE.with_name("p0_ablation_supplement.json")
NUMBERS = (17, 18, 19, 20)
ARMS = ("off", "on")


def summarize(rows):
    return dict(n=len(rows), changes=[r["seq"] for r in rows if r["changed"]],
                differs_actual={k: [r["seq"] for r in rows if not r[k]["matches"]] for k in ARMS},
                issues={k: [r["seq"] for r in rows if r[k]["issues"]] for k in ARMS})


def replay(game, template):
    no = game["gameNo"]
    initial = game["initialHands"]
    if (game["kind"], game["stage"], game["round"], str(game["level"])) != ("DEBUG", "DEBUG", 0, "2"):
        raise ValueError("Wrong game metadata")
    if Counter(c for h in initial.values() for c in h) != Counter(DECK):
        raise ValueError("Wrong deck")
    state = ReplayState(initial)
    state.seat = game["firstSeat"]
    agents = {}
    for seat in game["mySeats"]:
        for arm in ARMS:
            a = deepcopy(template, {id(template.model.net): template.model.net})
            a.model.optimize_tail = arm == "on"
            a.model.opponents.carry_debug = False
            agents[seat, arm] = a
    rows, prefix = [], []
    head_step = None
    for turn in game["steps"]:
        seq, seat = state.seq, state.seat
        if (seq, seat) != (turn["seq"], turn["seat"]) or turn["handCountBefore"] != {
                s: len(h) for s, h in state.hands.items()}:
            raise ValueError("Wrong replay position")
        actual = recorded_action(turn)
        if seat in game["mySeats"]:
            req = dict(state.request(), game_no=no)
            row = dict(seq=seq, seat=seat, actual=actual, before_first=not state.finished,
                       source=turn["source"], counts=turn["handCountBefore"], owner=state.owner)
            for arm in ARMS:
                agent = agents[seat, arm]
                # decide verifies every prefix entry and the legality of the proposal.
                decision = decide(agent, req, prefix)
                mc = decision.get("monte_carlo", {})
                issues = [key for key in ("fallback_reason", "truncated", "generation_budget_reached",
                                           "counter_timeout") if decision.get(key)]
                if mc.get("status") == "timeout":
                    issues.append("mc_timeout")
                choice = decision["action"]
                record = dict(action=choice, matches=signature(choice) == signature(actual),
                              reason=decision["reason"], kind=decision["kind"], issues=issues,
                              elapsed_ms=decision["elapsed_ms"], mc_status=mc.get("status"))
                row[arm] = record
                # On-policy proposals never replace an observation in the next prefix.
                agent._save(actual)
            row["changed"] = signature(row["off"]["action"]) != signature(row["on"]["action"])
            rows.append(row)
        state.advance(actual)
        prefix.append((seat, signature(actual)))
        if head_step is None and state.finished:
            head_step = seq
        if turn["handCountAfter"] != {s: len(h) for s, h in state.hands.items()}:
            raise ValueError("Wrong remaining cards")
    ranks = [r["seat"] for r in sorted(game["ranks"], key=lambda x: x["rank"])]
    points = state.score() if game["mySide"] == "SN" else state.score()[::-1]
    if (state.finished != ranks[:len(state.finished)] or
            points != (game["result"]["myPoints"], game["result"]["opponentPoints"])):
        raise ValueError("Rank or points mismatch")
    return dict(game=no, side=game["mySide"], ranks=ranks, head_step=head_step, points=points,
                all=summarize(rows), before_first=summarize([r for r in rows if r["before_first"]]),
                rows=rows)


def main():
    archive = read_export(ARCHIVE)
    selected = sorted((g for g in archive if g["gameNo"] in NUMBERS), key=lambda g: g["gameNo"])
    if tuple(g["gameNo"] for g in selected) != NUMBERS:
        raise ValueError("Missing or duplicate DEBUG games")
    frozen = json.loads(FROZEN.read_text(encoding="utf8"))["hashes"]
    if sources() != frozen:
        raise ValueError("Expected the frozen ablation source and models")
    profiles = {p.name: max(g["no"] for g in json.loads(p.read_text(encoding="utf8"))["games"])
                for p in (ROOT / "models").glob("*.json")}
    if max(profiles.values()) >= min(NUMBERS):
        raise ValueError("Profiles include evaluation games")
    template = Agent(.85, "danlm")
    games = []
    for game in selected:
        result = replay(game, template)
        print(result["game"], result["all"], result["before_first"], flush=True)
        for row in result["rows"]:
            if row["changed"] or not row["on"]["matches"]:
                print(row, flush=True)
        games.append(result)
    if sources() != frozen or read_export(ARCHIVE) != archive:
        raise RuntimeError("Frozen files changed during replay")
    files = (HERE, FROZEN, HERE.with_name("replay_mc.py"), HERE.with_name("replay_export.py"),
             ARCHIVE / "manifest.json", ARCHIVE / "matches.json")
    out = dict(games=games, hashes={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                                  for p in files}, profiles_through=profiles,
               note="Ablation source, checkpoint and profiles verified against p0_ablation_supplement. "
               "Fresh per seat/game/arm, no DEBUG carry-over. Only optimize_tail toggled. "
               "850 ms budget. Each proposal uses its seat's observations, then consumes the archived action. "
               "Comparison ignores card order and retains wildcard declaration. Before first includes the winning move. "
               "Points belong to the recorded game only, not to either counterfactual action.")
    with HERE.with_suffix(".json").open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
