"""Score each actually played bomb once, with no same-game or future-game labels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from counter_model import CounterChoices, CounterRisk
from review.build_counter_choices import choice_sample
from review.debug1_branches import ReplayState
from review.evaluate_opponents import evaluate
from review.replay_export import read_export, recorded_action
from rules import DECK, beats, classify, generate


def metrics(rows):
    if not rows:
        return {"n": 0}
    def error(key, actual="played"):
        return sum((r[key] - r[actual])**2 for r in rows)/len(rows)
    return dict(n=len(rows), could_counter=sum(r["possible"] for r in rows),
                counters=sum(r["played"] for r in rows), previous_brier=error("previous"),
                two_stage_brier=error("counter_risk"), capacity_brier=error("capacity", "possible"),
                mean_risk=sum(r["counter_risk"] for r in rows)/len(rows))


def audit(folder):
    old = evaluate(folder)["offline_audit"]["own_bomb_events"]
    events = {(b["game"], b["step"]): b for b in old}
    model = CounterChoices()
    model.games = ()
    results = []
    scenarios = []
    seen = set()
    for g in sorted(read_export(folder), key=lambda game: game["gameNo"]):
        eligible = choice_sample(g)
        if not eligible or g["gameId"] in seen:
            continue
        seen.add(g["gameId"])
        number = g["gameNo"]
        state = ReplayState(g["initialHands"])
        state.seat = g["firstSeat"]
        stock = Counter(DECK)
        for row in g["steps"]:
            action = recorded_action(row)
            event = events.get((number, state.seq))
            hypothetical = g["gameId"] == "GAME-d765b86b632e4a04" and state.seq in (61,63,77)
            if event or hypothetical:
                req = dict(state.request(), game_no=number)
                pool = stock - Counter(req["hand"])
                if hypothetical:
                    bomb, = [m for m in generate(req["hand"]) if m.tier > 1 and beats(m, state.target)]
                else:
                    bomb = classify(action["cards"], action.get("wildcard"))
                prediction = CounterRisk(model, req, row["handCountBefore"], pool).estimate(bomb)
                assert 0 <= prediction["counter_risk"] <= prediction["capacity"] <= 1
                prediction.update(game=number, step=state.seq, cards=bomb.cards)
                if event:
                    prediction.update(previous=event["risks"]["model"], played=event["counter_played"],
                                      possible=event["counter_possible"])
                    results.append(prediction)
                else:
                    scenarios.append(prediction)
            stock.subtract(action.get("cards", []))
            state.advance(action)
        model.games += ((number, eligible["rows"]),)
    assert len(results) == len(events)
    sources = ["counter_model.py", "review/build_counter_choices.py", "review/evaluate_counters.py",
               "review/evaluate_opponents.py", "rules.py", "bomb_timing.py", "opponent_model.py"]
    return dict(export=folder.name, matches_sha256=sha256((folder/"matches.json").read_bytes()).hexdigest(),
                source_sha256={k:sha256((ROOT/k).read_bytes()).hexdigest() for k in sources},
                method="History before each DEBUG game only. Each non-finishing bomb before first place "
                       "is one trial. The alternative plays are excluded. Historical data informed design.",
                all=metrics(results), first_four=metrics([r for r in results if r["game"] <= 4]),
                later=metrics([r for r in results if r["game"] > 4]),
                events=results, hypothetical=scenarios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("counter_audit.json"))
    args = parser.parse_args()
    data = audit(args.folder)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(data["all"], data["first_four"], data["later"])
