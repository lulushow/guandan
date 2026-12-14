"""Unique ordinary retakes, their next free leads and public-only paired alternatives."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import torch
import danlm_policy as dan
from chain_risk import make_risk
from counter_model import strength
from danlm_history import Event
from endgame import public_remainder
from mc_rollout import simulate
from review import live_bomb_audit as live, team_audit as audit
from review.late_bomb_audit import EXPORT
from review.replay_export import recorded_action
from review.replay_mc import load_games
from rules import PARTNER, SEATS, classify, contains, generate, mask
from support_play import SupportOpponent


SAMPLES = 64
OUTPUT = ROOT / "review/retake_audit.json"


def observed(game):
    """Return the broader final-ordinary-reply cohort and stricter event counts."""
    turns = audit._turns(game)
    data = audit.events(game)
    leads = {r["step"]: dict(r, sources=[]) for r in data["retakes"]}
    # Match compare_team.team_counts: one original attack may share its
    # recovered lead with other attacks exchanged in the same trick.
    for row in data["ordinary"]:
        if not row.get("repress") or not row["secure"]:
            continue
        j = row["settled_at"]
        if turns[j-1]["owner"] is not None:
            continue  # Finished by replying, no subsequent free lead.
        if any(t["bomb"] for t in turns[row["cut_step"]:j-1]):
            continue
        leads[j]["sources"].append(row["step"])
    for i, row in leads.items():
        stop = row["settled_at"]
        contest = [r for r in turns[i:stop] if r["kind"] and r["owner"] is not None]
        initial = contest[0] if contest else None
        row["cut"] = ("free" if not initial else "partner" if initial["ours"]
                      else "bomb" if initial["bomb"] else "ordinary")
        row["enemy_bomb"] = any(t["bomb"] and not t["ours"] for t in contest)
        row["first_ours"] = game["ranks"][0]["seat"] in game["mySeats"]
        row["contest"] = [[r["step"], r["seat"], r["kind"], r["main"]] for r in contest]
    return leads


@torch.inference_mode()
def shortlist(net, req, events, root):
    """Fixed menu for every eligible lead, independent of what happened next."""
    tokens = torch.tensor([dan.history_tokens(req["seat"], events)], dtype=torch.long)
    context = net.encode_seq(tokens, torch.tensor([tokens.shape[1]]))
    hand = req["hand"]
    vector = dan.card2array([dan.MODEL_CARD[c] for c in hand])
    moves = generate(hand)
    scored = []
    if root not in moves:
        moves.append(root)
    for i in range(0, len(moves), 64):
        batch = moves[i:i+64]
        feats = dan.decision_feats([dan.model_move(m) for m in batch], vector, False)
        q = net.q_values(context, torch.from_numpy(feats).unsqueeze(0))[0].tolist()
        scored.extend(zip(batch, q))
    bombs = [m for m in moves if m.tier > 1]
    high = max(map(strength, bombs), default=None)
    reserve = [m.bits for m in bombs if strength(m) == high]
    full = mask(hand)
    def keep(m):
        return not reserve or any(contains(full - m.bits, bits) for bits in reserve)
    choices = [(root, next(q for m, q in scored if m == root))]
    used = {(root.kind, root.main)}
    ordinary = [(m, q) for m, q in scored if m.tier == 1 and keep(m)]
    def add(item):
        m, q = item
        if (m.kind, m.main) not in used:
            choices.append(item)
            used.add((m.kind, m.main))
    for kind in sorted({m.kind for m, _ in ordinary}):
        group = [(m, q) for m, q in ordinary if m.kind == kind]
        add(max(group, key=lambda x: x[1]))
        if kind in (root.kind, "PAIR", "SINGLE"):
            add(max(group, key=lambda x: (x[0].main, x[1])))
    return choices


def paired(net, req, events, root):
    counts, pool = public_remainder(req, events)
    no = req["game_no"]
    enemies = [s for s in SEATS if s not in (req["seat"], PARTNER[req["seat"]])]
    old, rival, _ = live._models(no, enemies, True)
    risk = make_risk(old.choices, req, counts, pool, events, old.profile)
    menu = shortlist(net, req, events, root)
    actions = [m for m, q in menu]
    rows = [dict(action=m.response(), kind=m.kind, main=m.main, q=round(q, 6),
                 q_gap=round(menu[0][1] - q, 6)) for m, q in menu]
    for stress in (False, True):
        key = "stress" if stress else "primary"
        result = simulate(req, risk, actions, float("inf"), SAMPLES, stress=stress,
                          team_model=SupportOpponent(rival, req))
        for row, outcome in zip(rows, result["outcomes"], strict=True):
            row[key] = {k:outcome[k] for k in ("control", "continuation", "head", "points",
                                              "against", "bomb_cut", "plain_cut", "enemy_exit",
                                              "control_gained", "control_lost", "head_gained", "head_lost")}
    return rows


def run_game(game, net):
    leads = observed(game)
    state = audit.ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    events = []
    for step in game["steps"]:
        if state.finished:
            break
        action = recorded_action(step)
        if state.seq in leads:
            if state.owner is not None:
                raise ValueError("Expected a free lead")
            req = dict(state.request(), game_no=game["gameNo"])
            root = classify(action["cards"], action.get("wildcard"))
            # The paired comparison receives only the actor's hand and public prefix.
            rows = paired(net, req, events, root)
            leads[state.seq].update(options=rows, remaining=len(req["hand"]),
                                    counts=step["handCountBefore"])
        state.advance(action)
        events.append(Event(step["seat"], action, bool(state.finished)))
    return list(leads.values())


def summary(rows):
    lost = [r for r in rows if not r["secure"]]
    return dict(n=len(rows), lost=len(lost), retained=len(rows)-len(lost),
                missed_over_14=sum(r["remaining"] > 14 for r in lost),
                losses_by_first_cut=Counter(r["cut"] for r in lost),
                losses_with_enemy_bomb=sum(r["enemy_bomb"] for r in lost),
                by_kind={kind:dict(n=sum(r["kind"] == kind for r in rows),
                                   lost=sum(r["kind"] == kind for r in lost))
                         for kind in sorted({r["kind"] for r in rows})})


def run():
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0")
    torch.set_num_threads(1)
    games = load_games(EXPORT, list(range(1, 14)))
    net = dan.DanLMPolicy().net
    rows = []
    for game in games:
        rows.extend(run_game(game, net))
        print("DEBUG", game["gameNo"], len(rows), flush=True)
    strict = [r for r in rows if r["sources"]]
    files = ("mc_team.py", "mc_rollout.py", "support_play.py", "danlm_policy.py", "review/team_audit.py",
             "review/retake_audit.py", "review/live_bomb_audit.py", "models/rollout_opponent.json",
             "models/reserve.json", "models/counter_choices.json", "models/DanLM_v1/dansformer_v1_best_eval.pt")
    return dict(matches_sha256=sha256((EXPORT/"matches.json").read_bytes()).hexdigest(),
                source_sha256={f:sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
                protocol=[
                    "One unique lead per seat after beating an opponent with an ordinary reply and three "
                    "passes before first place. Retained means our team took the next free lead or exited first.",
                    "Strict also requires our earlier ordinary play, an opposing ordinary response, our "
                    "ordinary answer and no bomb before regaining the lead. Sources list the earlier plays. "
                    "Event counts can repeat the very same lead.",
                    "Paired simulations start with the recorded lead, then the highest DanLM Q per ordinary "
                    "shape and strongest single, pair and root shape preserving a strongest bomb if present. "
                    "Use the actor's own cards, public actions to date and earlier profiles capped at 9/10.",
                    "Primary uses the support response model. Stress uses the original posterior and "
                    "bomb-conserving play. All values are counts or summed points, per arm and per candidate. "
                    "Control evaluates the regained lead. Continuation looks one trick further. "
                    "All deals are retrospective and choices are exploratory, not platform outcomes."],
                samples_per_arm=SAMPLES, unique=summary(rows), strict_unique=summary(strict),
                event_weighted=summary([r for r in strict for _ in r["sources"]]), rows=rows)


if __name__ == "__main__":
    report = run()
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(report["unique"], report["strict_unique"], report["event_weighted"])
