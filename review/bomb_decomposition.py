"""Separate hidden-menu and conditional-response misses in the adjacent-seat bomb forecasts."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import team_hidden as hidden
from review.debug1_branches import ReplayState
from rules import beats, classify, generate


MENUS = ("none", "plain_only", "bomb_only", "both")
SOURCE = ROOT / "review/team_hidden.json"
OUTPUT = ROOT / "review/bomb_decomposition.json"


def menu(moves, n, target):
    legal = [m for m in moves if beats(m, target)]
    code = int(any(m.tier == 1 for m in legal)) + 2 * int(any(m.tier > 1 for m in legal))
    finish = next((m for m in legal if m.n == n), None)
    return code, ("bomb" if finish.tier > 1 else "plain") if finish else None


def bomb_rate(code, finish, rates):
    return float(finish == "bomb") if finish else rates[code]


def forecast(req, events, target, old, new):
    """No actual menu enters this function. Compute rates for every possible menu."""
    counts, pool = hidden.public_remainder(req, events)
    risk = hidden.make_risk(old.choices, req, counts, pool, events, old.profile)
    n, left = risk.sizes[risk.first], len(req["hand"]) - target.n
    rates = [0., 0.]
    for ordinary in (False, True):
        rates.append(new.rates(n, left, target, ordinary, True)[2])
    cache, menus, contributions, exits = {}, Counter(), Counter(), Counter()
    total = uniform = 0.
    for _, allocation in risk.scenarios():
        bits, weight = allocation[risk.first], allocation[2]
        if bits not in cache:
            hand = hidden.cards(bits)
            cache[bits] = menu(hidden._Menu(hand, float("inf")).moves, n, target)
        code, finish = cache[bits]
        p = bomb_rate(code, finish, rates)
        menus[code] += weight
        contributions[code] += weight * p
        exits[finish] += weight
        total += weight
        uniform += p
    if not total > 0 or len(risk.allocations) != 128:
        raise ValueError("Incomplete posterior")
    return dict(game=req["game_no"], step=req["seq"], seat=req["seat"], kind=target.kind,
                counter=target.tier > 1, left=left, responder=n, next_seat=risk.enemies[risk.first],
                menus=[menus[i] / total for i in range(4)], if_menu=rates,
                contributions=[contributions[i] / total for i in range(4)],
                expected=sum(contributions.values()) / total, unweighted=uniform / 128,
                finishes={k: exits[k] / total for k in ("plain", "bomb")})


def predict(seat, initial, no, steps, old, new):
    hand, events = Counter(initial), []
    for step in steps:
        if min(step["handCountAfter"].values()) == 0:
            break
        action = hidden.recorded_action(step)
        if step["seat"] == seat and action["action"] == "play":
            req = dict(seat=seat, seq=step["seq"], hand=list(hand.elements()), finished=[],
                       round=0, game_no=no, stage="DEBUG", level="2")
            move = classify(action["cards"], action.get("wildcard"))
            yield forecast(req, events, move, old, new)
            hand.subtract(action["cards"])
        events.append(hidden.Event(step["seat"], action, False))


def label(game, rows):
    """Post-game labels only. No rate or posterior fitting occurs in this pass."""
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    for step in game["steps"]:
        action = hidden.recorded_action(step)
        row = rows.get((game["gameNo"], state.seq - 1))
        if row:
            hand = state.hands[state.seat]
            if state.seat != row["next_seat"] or len(hand) != row["responder"]:
                raise ValueError("Wrong adjacent responder")
            exact = menu(generate(hand, variants=None), len(hand), state.target)
            fast = menu(hidden._Menu(hand, float("inf")).moves, len(hand), state.target)
            code, finish = exact
            move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
            actual = "pass" if not move else "ordinary" if move.tier == 1 else "bomb"
            if actual != row["actual"] or (actual == "bomb" and not code & 2):
                raise ValueError("Inconsistent reply label")
            row.update(true_menu=MENUS[code], shortcut_mismatch=fast != exact,
                       finish=finish, oracle=bomb_rate(code, finish, row["if_menu"]))
        state.advance(action)


def summarize(rows):
    actual = sum(r["actual"] == "bomb" for r in rows)
    expected = sum(r["expected"] for r in rows)
    oracle = sum(r["oracle"] for r in rows)
    result = dict(n=len(rows), observed_bombs=actual,
                  uniform_bombs=round(sum(r["unweighted"] for r in rows), 5),
                  expected_bombs=round(expected, 5), oracle_bombs=round(oracle, 5),
                  menu_gap=round(oracle - expected, 5), response_gap=round(actual - oracle, 5),
                  exact_vs_shortcut_misses=sum(r["shortcut_mismatch"] for r in rows),
                  observed_exits={k: sum(r["finish"] == k for r in rows) for k in ("plain", "bomb")},
                  estimated_exits={k: round(sum(r["finishes"][k] for r in rows), 5) for k in ("plain", "bomb")})
    for i, kind in enumerate(MENUS):
        subset = [r for r in rows if r["true_menu"] == kind]
        result[kind] = dict(n=len(subset), predicted_n=round(sum(r["menus"][i] for r in rows), 5),
                            observed=dict(Counter(r["actual"] for r in subset)),
                            predicted_bombs=round(sum(r["contributions"][i] for r in rows), 5),
                            oracle_bombs=round(sum(r["oracle"] for r in subset), 5))
    return result


def run():
    source = json.loads(SOURCE.read_bytes())
    directory = hidden.EXPORT
    if source["matches_sha256"] != sha256((directory / "matches.json").read_bytes()).hexdigest():
        raise ValueError("Reference forecast exported from another snapshot")
    games = hidden.verified_games(directory)
    rows = {}
    for g in games:
        no = g["gameNo"]
        old, new = hidden.earlier(no, g["opponentSeats"])
        new.calibrate_bombs = False  # Reproduce the pre-calibration reference.
        for seat in g["mySeats"]:
            for row in predict(seat, g["initialHands"][seat], no, g["steps"], old, new):
                rows[no, row["step"]] = row
        print("DEBUG", no, len(rows), flush=True)
    if len(rows) != len(source["forecasts"]):
        raise ValueError("Incomplete coverage")
    for ref in source["forecasts"]:
        row = rows[ref["game"], ref["step"]]
        if not isclose(row["expected"], ref["new"][2], abs_tol=1e-10):
            raise ValueError(f"Historical forecast mismatch at {ref['game']}/{ref['step']}")
        row["actual"] = ref["actual"]
    for g in games:
        if hidden.sample(g) is None:
            raise ValueError("Invalid historical game")
        label(g, rows)
    data = [rows[k] for k in sorted(rows)]
    files = [*source["source_sha256"], "review/bomb_decomposition.py", "review/team_hidden.json"]
    return dict(matches_sha256=source["matches_sha256"], menu_order=MENUS,
                source_sha256={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                protocol=[
                    "Every probability is frozen before attaching action and full-menu labels. Each forecast "
                    "matches the public-information team_hidden audit using 128 weighted allocations.",
                    "Predicted menu counts and their bomb contributions sum over all forecasts. Oracle "
                    "applies the same frozen probabilities to the actual legal menu and direct exits offline.",
                    "The difference observed minus expected equals menu_gap plus response_gap. This is a "
                    "descriptive count decomposition on the same deals, not a causal attribution."],
                all=summarize(data), first_five=summarize([r for r in data if r["game"] <= 5]),
                after_five=summarize([r for r in data if r["game"] > 5]),
                ordinary=summarize([r for r in data if not r["counter"]]),
                counter=summarize([r for r in data if r["counter"]]),
                short_responder=summarize([r for r in data if r["responder"] <= 6]),
                short_owner=summarize([r for r in data if r["left"] <= 6]),
                games=[dict(game=g["gameNo"], **summarize([r for r in data if r["game"] == g["gameNo"]]))
                       for g in games], rows=data)


if __name__ == "__main__":
    report = run()
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8")
    print(report["all"])
