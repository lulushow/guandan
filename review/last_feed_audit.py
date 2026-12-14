"""Audit one-card partner decisions and replay old forced-single regressions offline."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "review"))

from danlm_history import Event
from endgame import public_remainder
from headrace import _threats
from review.debug1_branches import Agent, ReplayState
from review.head_candidate_feed import deal, feed_candidate
from review.replay_export import recorded_action
from review.replay_mc import load_games
from rules import PARTNER, SEATS, beats, card_key, classify, generate, rank, strength, table_target


EXPORT = ROOT / "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-141609"
ARCHIVE = Path(__file__).with_name("head_candidate_feed_results.json")


def public_options(req, events):
    """No dealer hands or future labels. These checks are necessary, not sufficient."""
    position = public_remainder(req, events)
    if position is None:
        raise ValueError("Missing or inconsistent public history")
    counts, pool = position
    seat, hand = req["seat"], req["hand"]
    mate = PARTNER[seat]
    if counts[mate] != 1:
        return None
    target, owner = table_target(req["current_trick"])
    enemies = [s for s in SEATS if s not in (seat, mate) and counts[s]]
    threats = _threats(pool, max(counts[s] for s in enemies))
    following = SEATS[(SEATS.index(seat) + 1) % 4]
    legal = [m for m in generate(hand, variants=None) if beats(m, target)]
    finish = any(m.n == len(hand) for m in legal)
    singles = []
    for card in sorted(set(hand), key=card_key):
        move = classify([card])
        if not beats(move, target):
            continue
        # Even a rival who just passed may answer a new play.
        danger = [s for s in enemies if any(r.n == counts[s] and beats(r, move) for r in threats)]
        higher = sum(n for c, n in pool.items() if strength(c) > move.main)
        grouped = sum(rank(c) == rank(card) for c in hand)
        intercept = any(r.n <= counts[following] and beats(r, move) for r in threats)
        singles.append(dict(card=card, copies_of_rank=grouped, enemy_exit_possible=danger,
                            intervening_enemy_can_answer=intercept, higher_unseen=higher,
                            all_unseen_higher=higher == pool.total(),
                            passes_basic_screen=bool(owner is None and not finish and not danger
                                                     and higher and grouped == 1 and card != "H2")))
    return dict(seq=req["seq"], seat=seat, pre_head=not req["finished"], counts=counts,
                hand=hand, owner=owner, target=target.kind if target else None,
                owner_is_partner=owner == mate, own_exit=finish, unseen=pool.total(),
                legal_kinds=sorted({m.kind for m in legal}), singles=singles)


def hindsight(state, options):
    """Score an already frozen public decision from post-match cards only."""
    seat = state.seat
    last, = state.hands[PARTNER[seat]]
    following = SEATS[(SEATS.index(seat) + 1) % 4]
    intervening = state.hands[following]
    replies = generate(intervening, variants=None) if intervening else []
    lower = [m["card"] for m in options["singles"] if strength(m["card"]) < strength(last)]
    final = classify([last])
    # A tie beats the offered card and leaves the partner unable to overcall.
    # A rival playing their own last card wins the race even below the partner.
    blockable = [c for c in lower if any(
        beats(r, classify([c])) and (r.n == len(intervening) or not beats(final, r))
        for r in replies)]
    return dict(partner_card=last, below_partner=lower, intervening_can_deny=blockable)


def audit(game):
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    events, cases = [], []
    for row in game["steps"]:
        seat = state.seat
        if (row["seq"], row["seat"]) != (state.seq, seat):
            raise ValueError("Unexpected turn")
        options = public_options(state.request(), events) if seat in game["mySeats"] else None
        action = recorded_action(row)
        if options:
            if options["counts"] != row["handCountBefore"]:
                raise ValueError("Public counts disagree with the referee")
            cases.append(dict(game=game["gameNo"], public=options, recorded=action,
                              hindsight=hindsight(state, options)))
        state.advance(action)
        events.append(Event(seat, action, seat in state.finished))
    ranks = [r["seat"] for r in sorted(game["ranks"], key=lambda x: x["rank"])]
    if not state.over or ranks[:len(state.finished)] != state.finished:
        raise ValueError("Unfinished or inconsistent recorded match")
    return cases


def summary(cases):
    leads = [c for c in cases if c["public"]["owner"] is None]
    return dict(decisions=len(cases), games=dict(Counter(c["game"] for c in cases)),
                single_legal=sum(bool(c["public"]["singles"]) for c in cases),
                partner_on_top=sum(c["public"]["owner_is_partner"] for c in cases),
                free_leads=len(leads), nonclosing_leads=sum(not c["public"]["own_exit"] for c in leads),
                screened_leads=sum(any(m["passes_basic_screen"] for m in c["public"]["singles"])
                                   for c in leads),
                hindsight_lower_leads=sum(bool(c["hindsight"]["below_partner"]) for c in leads))


def play(template, case, mode):
    """Reconstruct the archived experiment without reading the other seats' hands."""
    state = ReplayState(deal(case["seed"]))
    agents = {s: deepcopy(template, {id(template.model.net): template.model.net}) for s in SEATS}
    changes, turns, first = [], [], None
    while not state.finished:
        seat, seq = state.seat, state.seq
        agent = agents[seat]
        req = dict(state.request(), game_no=case["seed"])
        trace = {}
        action = agent.act(req, trace)
        if any(trace.get(k) for k in ("fallback_reason", "truncated", "generation_budget_reached")):
            raise RuntimeError(f"Incomplete replay at step {seq}")
        if seat in case["team"] and (mode == "repeat" or mode == "once" and not changes):
            alt = feed_candidate(req, agent.model, action)
            if alt:
                if not changes:
                    options = public_options(req, agent.model.history.events)
                    first = dict(public=options, hindsight=hindsight(state, options))
                changes.append(dict(seq=seq, seat=seat, default=action, candidate=alt))
                action = alt
                agent._save(action)
        if seq >= case["changes"][0]["seq"]:
            turns.append(dict(seq=seq, seat=seat, action=action))
        state.advance(action)
    return dict(winner=state.finished[0], changes=changes, first=first, turns=turns)


def old_flips():
    import torch
    torch.set_num_threads(1)
    template = Agent(float("inf"), "danlm")
    flags = [k for k in vars(template.model) if k.startswith("optimize_")]
    for k in flags:
        setattr(template.model, k, False)
    data = json.loads(ARCHIVE.read_bytes())
    rows = []
    for case in data["examples"]:
        team = case["team"]
        if (case["old"] in team) == (case["new"] in team):
            continue
        old = play(template, case, "old")
        repeat = play(template, case, "repeat")
        once = play(template, case, "once") if len(repeat["changes"]) > 1 else repeat
        matches = (old["winner"] == case["old"] and repeat["winner"] == case["new"]
                   and repeat["changes"] == case["changes"])
        rows.append(dict(archived=case, matches_saved_changes_and_winners=matches,
                         archived_harm=case["old"] in team, current_reconstruction=repeat["first"],
                         winners=dict(old=old["winner"], once=once["winner"], repeat=repeat["winner"]),
                         changes=repeat["changes"], baseline_turns=old["turns"],
                         repeat_turns=repeat["turns"], once_turns=once["turns"] if once != repeat else None))
    return dict(deals=data["deals"], totals=data["totals"], disabled=flags, flips=rows)


def run():
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Run with PYTHONHASHSEED=0")
    games = load_games(EXPORT, range(1, 14))
    cases = [c for game in games for c in audit(game)]
    return dict(matches_sha256=sha256((EXPORT / "matches.json").read_bytes()).hexdigest(),
                archive_sha256=sha256(ARCHIVE.read_bytes()).hexdigest(),
                protocol=[
                    "Only our actual turns with a live one-card partner. Free leads exclude overcalling an ally.",
                    "The public screen preserves own exits, excludes split ranks and possible immediate enemy exits. It cannot guarantee delivery.",
                    "Hindsight labels only. An intervening rival can deny priority by tying or beating the partner, bombing or finishing first.",
                    "Simulations are selected old experiments, not competition data. Once changes just the first eligible lead. Repeat allows later changes.",
                    "Matches compare saved overrides and winners only. Prefixes were not archived. Drift is marked explicitly."
                ], all_turns=summary(cases), pre_head=summary([c for c in cases if c["public"]["pre_head"]]),
                official=cases, selected_old_simulations=old_flips())


if __name__ == "__main__":
    result = run()
    print(result["all_turns"], result["pre_head"])
    with Path(__file__).with_suffix(".json").open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
