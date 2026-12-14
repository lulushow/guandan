"""Walk-forward audit of actual team bombs and their next free leads."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from chain_risk import can_follow_plain, make_risk, response_risk
from counter_model import CounterChoices, CounterRisk, strength
from danlm_history import ObservedHistory
from endgame import public_remainder
from hold_belief import HoldBelief
from initiative import _survives
from reserve_model import ReserveModel
from review.build_counter_choices import choice_sample
from review.build_opponents import training_games
from review.build_reserve import reserve_sample
from review.control_audit import EXPORT
from review.debug1_branches import ReplayState
from review.replay_export import export_folder, read_export, recorded_action
from rules import PARTNER, beats, classify, generate
from tail_belief import for_decision


# Use the same event definitions as compare_chain without loading the policy.
LEAD_PATHS = {"exit": "first_exit", "free": "second_lead", "partner": "partner_take",
              "ordinary": "ordinary_cut", "bomb": "bomb_cut"}
CHAIN = {"first_exit", "second_lead"}


def old_capacities(model, lead):
    """The previous policy predicted ability to reply, not actual interruption."""
    total = bombs = plain = 0.
    for (x, y), (a, b, weight) in model.scenarios():
        total += weight
        if max(x, y) > strength(lead):
            bombs += weight
        if lead.tier == 1 and (can_follow_plain(a, lead) or can_follow_plain(b, lead)):
            plain += weight
    return dict(ability=1. - _survives(lead, None, model),
                bomb_capacity=bombs / total, plain_capacity=plain / total)


def predict(req, events, move, choices, profile, *, lead, joint=False):
    """Accept only one seat's observations and a proposed legal action."""
    position = public_remainder(req, events)
    if position is None:
        raise ValueError("Incomplete public game prefix")
    counts, pool = position
    if joint:
        old = make_risk(choices, req, counts, pool, events, profile)
        req = for_decision(req, True)
    else:
        old = CounterRisk(choices, req, counts, pool, belief=HoldBelief(req, events))
    new = make_risk(choices, req, counts, pool, events, profile)
    row = dict(step=req["seq"], seat=req["seat"], action=move.response(),
               left=len(req["hand"]) - move.n)
    if lead:
        # All intervening passes are already observed. Do not condition on
        # declining the previous bomb again.
        row["old"] = (response_risk(old,move) if joint else
                      old_capacities(old, move) if row["left"] else None)
        risk = response_risk(new, move)
        row["new"] = {k:risk[k] for k in ("ability", "bomb_capacity", "plain_capacity",
                                          "bomb_cut", "plain_cut", "survive", "immediate_exit")}
        if not isclose(sum(risk[k] for k in ("bomb_cut", "plain_cut", "survive")), 1.):
            raise ValueError("Invalid first-response distribution")
    else:
        for name, model in (("old", old), ("new", new)):
            result = model.estimate(move)
            row[name] = {k:result[k] for k in ("capacity", "counter_risk")}
            if joint:
                row[name].update({k:result[k] for k in ("uniform_capacity","willingness","method","samples")})
            if name == "new":
                row.update(reserve_odds=result["reserve_odds"], reserve_samples=result["reserve_samples"])
    return row


def predictions(game, choices, profile, *, joint=False):
    """Collect real proposed actions without looking at how the opponents answered."""
    rows = {}
    observers = {s: ObservedHistory() for s in game["mySeats"]}
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    number = game["gameNo"]
    for step in game["steps"]:
        if state.finished:
            break
        action = recorded_action(step)
        observer = observers.get(state.seat)
        if observer is not None:
            req = dict(state.request(), game_no=number)
            events = observer.update(req)
            if action["action"] == "play":
                move = classify(action["cards"], action.get("wildcard"))
                # Still four active seats. A bomb can be both a free lead
                # following an earlier bomb and the start of a new trial.
                previous = rows.get(state.seq - 4)
                if previous and previous["seat"] == state.seat and state.owner is None:
                    previous["lead"] = predict(req, events, move, choices, profile, lead=True,joint=joint)
                if move.tier > 1 and move.n < len(req["hand"]):
                    row = predict(req, events, move, choices, profile, lead=False,joint=joint)
                    rows[state.seq] = dict(row, game=number, lead=None,
                                           earlier_games=len(profile.games))
            observer.remember(action)
        state.advance(action)
    return list(rows.values())


def labels(game, wanted):
    """Use revealed private hands solely to label forecasts after the game."""
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    truth, plays = {}, []
    for step in game["steps"]:
        action = recorded_action(step)
        if action["action"] == "play":
            move = classify(action["cards"], action.get("wildcard"))
            if state.seq in wanted:
                replies = [r for s in game["opponentSeats"]
                           for r in generate(state.hands[s], variants=None) if beats(r, move)]
                truth[state.seq] = dict(ability=bool(replies),
                                        bomb_capacity=any(r.tier > 1 for r in replies),
                                        plain_capacity=any(r.tier == 1 for r in replies))
            plays.append((state.seq, state.seat, state.owner, move, move.n == len(state.hands[state.seat])))
        state.advance(action)
    for i, (seq, seat, _, _, out) in enumerate(plays):
        if seq not in truth:
            continue
        if out:
            # A response after the lead emptied the hand cannot prevent first place.
            truth[seq] = dict(outcome="exit")
            continue
        j, next_seat, owner, reply, finished = plays[i+1]
        if next_seat == seat and owner is None:
            outcome = "free"
        elif next_seat == PARTNER[seat]:
            outcome = "partner"
        else:
            outcome = "bomb" if reply.tier > 1 else "ordinary"
            if not truth[seq]["bomb_capacity" if outcome == "bomb" else "plain_capacity"]:
                raise ValueError("Reply missing from legal actions")
        truth[seq].update(outcome=outcome, next_step=j, next_seat=next_seat,
                          next_action=reply.response(), next_out=finished)
    return truth


def attach_labels(game, rows):
    wanted = {item["step"] for row in rows for item in (row, row["lead"]) if item}
    actual = labels(game, wanted)
    winner = min(game["ranks"], key=lambda rank: rank["rank"])["seat"]
    for row in rows:
        row["team_first"] = winner in game["mySeats"]
        row["actual"] = actual[row["step"]]
        if (row["actual"]["outcome"] == "free") != bool(row["lead"]):
            raise ValueError("Missing or unexpected free-lead prediction")
        if row["lead"]:
            lead = row["lead"]
            lead["actual"] = actual[lead["step"]]
            row["path"] = LEAD_PATHS[lead["actual"]["outcome"]]
        else:
            row["path"] = "countered" if row["actual"]["outcome"] == "bomb" else "partner_counter"


def first_associations(rows, games):
    """A game counts once per game group, regardless of how many bombs were played."""
    groups = {key:[] for key in ("chain", "no_chain", "open_second", "open_cut",
                                 "game_chain", "game_no_chain", "game_no_bomb")}
    for row in rows:
        groups["chain" if row["path"] in CHAIN else "no_chain"].append(row["team_first"])
        if row["lead"] and row["lead"]["left"] and not row["lead"]["actual"]["next_out"]:
            key = "open_second" if row["path"] == "second_lead" else "open_cut"
            groups[key].append(row["team_first"])
    for number, won in games.items():
        batch = [r for r in rows if r["game"] == number]
        if not batch:
            key = "game_no_bomb"
        else:
            key = "game_chain" if any(r["path"] in CHAIN for r in batch) else "game_no_chain"
        groups[key].append(won)
    return {k:dict(n=len(v), team_first=sum(v)) for k,v in groups.items()}


def score(rows, key, label, compare=True):
    if not rows:
        return dict(n=0)
    result = dict(n=len(rows), hits=sum(label(r["actual"]) for r in rows))
    for method in (("old", "new") if compare else ("new",)):
        probs = [row[method][key] for row in rows]
        if not all(-1e-12 <= p <= 1. + 1e-12 for p in probs):
            raise ValueError("Invalid response probability")
        result[method] = dict(mean=sum(probs) / len(rows), brier=sum(
            (p - label(r["actual"])) ** 2 for p, r in zip(probs, rows)) / len(rows))
    return result


def summarize(rows, *, joint=False):
    leads = [row["lead"] for row in rows if row["lead"]]
    at_risk = [r for r in leads if r["left"]]
    # A partner may take the lead before the second enemy can decide.
    observed = [r for r in at_risk if r["actual"]["outcome"] != "partner"]
    counters = [r for r in rows if r["actual"]["outcome"] != "partner"]
    paths = Counter(r["path"] for r in rows)
    return dict(
        bomb=dict(capacity=score(rows, "capacity", lambda a:a["bomb_capacity"]),
                  counter_risk=score(counters, "counter_risk", lambda a:a["outcome"] == "bomb"),
                  declined_legal=sum(r["actual"]["bomb_capacity"] for r in rows if r["lead"])),
        lead=dict(n=len(leads), exit=len(leads) - len(at_risk), at_risk=len(at_risk),
                  lower_bomb_only=sum(not r["actual"]["bomb_capacity"] and r["lead"]["actual"]["bomb_capacity"]
                                      for r in rows if r["lead"] and r["lead"]["left"]),
                  partner_censored=len(at_risk) - len(observed),
                  **{key:score(at_risk, key, lambda a:a[key])
                     for key in ("ability", "bomb_capacity", "plain_capacity")},
                  bomb_cut=score(observed, "bomb_cut", lambda a:a["outcome"] == "bomb", joint),
                  plain_cut=score(observed, "plain_cut", lambda a:a["outcome"] == "ordinary", joint),
                  survive=score(observed, "survive", lambda a:a["outcome"] == "free", joint),
                  immediate_exit=score(observed, "immediate_exit",
                                       lambda a:a["outcome"] != "free" and a["next_out"], joint)),
        paths={path:dict(n=paths[path], team_first=sum(r["team_first"] for r in rows if r["path"] == path))
               for path in ("countered", "partner_counter", *LEAD_PATHS.values())})


def run(folder, *, joint=False):
    choices, profile = CounterChoices(), ReserveModel()
    choices.games = profile.games = ()  # Rebuild both priors step by step, ignoring local model files.
    ids, rows, games = set(), [], {}
    if folder is not None:
        folder = export_folder(folder)
    source = training_games(folder) if joint else read_export(folder)
    for game in sorted(source, key=lambda g:g["gameNo"]):
        record = choice_sample(game)
        if not record or record["id"] in ids:
            continue
        no = record["no"]
        if choices.games and choices.games[-1][0] >= no:
            raise ValueError("Ambiguous DEBUG game order")
        ids.add(record["id"])
        batch = predictions(game, choices, profile, joint=True) if joint else predictions(game, choices, profile)
        attach_labels(game, batch)
        winner = min(game["ranks"], key=lambda rank: rank["rank"])["seat"]
        games[no] = winner in game["mySeats"]
        rows.extend(batch)
        choices.games += ((no, record["rows"]),)
        profile.games += ((no, reserve_sample(game)),)
    if not rows:
        raise ValueError("No eligible bombs")
    sources = ("chain_risk.py", "counter_model.py", "reserve_model.py", "hold_belief.py",
               "danlm_history.py", "rules.py", "initiative.py", "endgame.py", "hand_plan.py",
               "opponent_model.py", "review/build_counter_choices.py", "review/build_reserve.py",
               "review/build_opponents.py", "review/replay_export.py", "review/debug1_branches.py",
               "review/audit_chain.py")
    if joint:
        sources += ("tail_belief.py","bomb_belief.py","review/sparring/pairs.py")
    return dict(export=folder.name, games=[no for no, _ in choices.games],
                matches_sha256=sha256((folder / "matches.json").read_bytes()).hexdigest(),
                source_sha256={s:sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
                protocol=[
                    "Each actual non-final team bomb before first place is one trial. Prior games only. "
                    "Each forecast uses the acting seat's public prefix, hand and actual candidate move.",
                    "Lead forecasts use the actual first free lead after the confirmed passes. An exit on "
                    "that lead is already a first place and is excluded from interruption denominators.",
                    "Both arms use revealed hands only for labels. Old is the original control and new is "
                    "the shared posterior. The five-card prior was designed using these same games."
                    if joint else
                    "Capacity labels check both revealed opponent hands after prediction. Old lead ability "
                    "uses the previous survival estimate. Its ordinary and bomb capacity components are "
                    "reconstructed on the old weighted deals. Only the new model scores actual post-bomb choices.",
                    "Partner takeover censors behavior, not capacity. Otherwise use the first non-pass reply. "
                    "A free lead means the same player led again. Immediate exit means the rival reply went out.",
                    "Declined legal means a bomb held despite an eligible enemy counter. Lower bomb only "
                    "counts lead trials with a legal bomb reply but no enemy capable of beating the original bomb.",
                    "Brier is binary squared error, lower is better. Paths are associations with the final "
                    "team first, not causal gains. Multiple events per game share that result. Chain means "
                    "first exit or second free lead. Open groups exclude already settled outcomes. Groups "
                    "prefixed game_ count each verified game once."
                ], summary=summarize(rows,joint=joint), associations=first_associations(rows, games), events=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=EXPORT)
    parser.add_argument("--joint",action="store_true",help="Compare current --tail-belief off and on")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("chain_audit.json"))
    args = parser.parse_args()
    data = run(args.folder,joint=args.joint)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(json.dumps(data["summary"], indent=2))
