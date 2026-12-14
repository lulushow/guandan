"""Retrospective labels for ordinary leads and replies before a team's first exit."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review.arena import FILES, TEAM
from review.build_opponents import sample
from review.debug1_branches import ReplayState
from review.replay_export import read_export, recorded_action
from rules import PARTNER, Move, beats, classify, generate


EXPORT = ROOT / "export" / f"guandan-export-{TEAM}-20261213-072947"


@dataclass(frozen=True)
class Play:
    step: int
    seat: str
    owner: str | None
    move: Move
    left: int

    def public(self):
        return dict(step=self.step, seat=self.seat, action=self.move.response(),
                    shape=self.move.kind, left=self.left, free=self.owner is None)


def _band(n):
    return "1-3" if n <= 3 else "4-6" if n <= 6 else "7-12" if n <= 12 else "13+"


def _menu(hand):
    """Only the strongest declaration per type and size is needed to test ability."""
    groups = {}
    for move in generate(hand, variants=None):
        key = move.kind, move.n
        if beats(move, groups.get(key)):
            groups[key] = move
    return tuple(groups.values())


def _legal(moves, target, *, bombs=False):
    return any((m.tier > 1) == bombs and beats(m, target) for m in moves)


def _rows(game):
    """After full replay verification, collect candidate actions and legal reply labels."""
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    menus = {s: _menu(hand) for s, hand in state.hands.items()}
    plays, positions = [], {}
    for step in game["steps"]:
        if state.finished:
            break
        action = recorded_action(step)
        actor, owner = state.seat, state.owner
        state.advance(action)
        if action["action"] != "play":
            continue
        move = classify(action["cards"], action.get("wildcard"))
        left = len(state.hands[actor])
        plays.append(Play(step["seq"], actor, owner, move, left))
        if not left:
            break
        menus[actor] = _menu(state.hands[actor])
        if actor in game["mySeats"] and move.tier == 1:
            positions[len(plays)-1] = menus.copy()
    if not state.finished:
        raise ValueError("Missing first finisher")
    return plays, positions, state.finished[0]


def events(game):
    """One row per actual non-finishing ordinary team action through first place."""
    plays, positions, first = _rows(game)
    team = set(game["mySeats"])
    result = []
    for i, menus in positions.items():
        start = plays[i]
        actor = start.seat
        mate = PARTNER[actor]
        # A play that wins first place ends observation even when the new trick
        # would otherwise be led by the opposing finisher's partner.
        end = next(j for j in range(i+1, len(plays))
                   if plays[j].owner is None or plays[j].left == 0)
        boundary, immediate = plays[end], plays[i+1]
        if immediate.owner is None:
            if immediate.seat != actor:
                raise ValueError("Unexpected lead while all seats active")
            outcome = "self_lead"
        elif immediate.seat == mate:
            outcome = "partner_take"
        else:
            outcome = "bomb_cut" if immediate.move.tier > 1 else "ordinary_cut"
        # Exclude the next free lead itself, include the first finisher if they
        # exited while responding to the same trick.
        contest = plays[i+1:end + int(boundary.owner is not None)]
        next_reply = contest[1] if len(contest) > 1 else None
        after_bomb = bool(i and start.owner is None and plays[i-1].seat == actor and plays[i-1].move.tier > 1)
        row = dict(game=game["gameNo"], mode="lead" if start.owner is None else
                   "over_partner" if start.owner == mate else "over_enemy",
                   **start.public(), band=_band(start.left), after_bomb=after_bomb,
                   own_bomb=any(m.tier > 1 for m in menus[actor]),
                   own_higher_plain=_legal(menus[actor], start.move),
                   outcome=outcome, immediate=immediate.public(),
                   next_reply=next_reply.public() if next_reply else None,
                   team_secure=boundary.seat in team, boundary=boundary.public(),
                   team_first=first in team, first=first,
                   team_bombs=sum(p.move.tier > 1 and p.seat in team for p in contest),
                   enemy_bombs=sum(p.move.tier > 1 and p.seat not in team for p in contest))
        if outcome == "ordinary_cut":
            row.update(own_plain_above_reply=_legal(menus[actor], immediate.move),
                       plain_repress=bool(next_reply and next_reply.seat in team and next_reply.move.tier == 1),
                       own_repress=bool(next_reply and next_reply.seat == actor and next_reply.move.tier == 1))
        # Only the seats actually facing this action are eligible. Stop
        # counting as soon as a teammate or the other opponent answers.
        row["opportunities"] = []
        for reply in game["steps"][start.step:immediate.step]:
            seat = reply["seat"]
            if seat in team:
                continue
            row["opportunities"].append(dict(seat=seat, bomb=_legal(menus[seat],start.move,bombs=True),
                    plain=_legal(menus[seat],start.move),
                    used=outcome=="bomb_cut" and seat==immediate.seat))
        if outcome == "bomb_cut":
            row.update(early=start.left > 3,
                       bomber_had_plain=_legal(menus[immediate.seat], start.move),
                       own_can_counter=_legal(menus[actor], immediate.move, bombs=True),
                       partner_can_counter=_legal(menus[mate], immediate.move, bombs=True),
                       own_counter=bool(next_reply and next_reply.seat == actor),
                       team_counter=bool(next_reply and next_reply.seat in team))
        result.append(row)
    return result


def _fraction(rows, flag):
    hits = sum(bool(row[flag]) for row in rows)
    return dict(hits=hits, total=len(rows), rate=round(hits/len(rows), 6) if rows else None)


def _summary(rows):
    counts = Counter(r["outcome"] for r in rows)
    ordinary = [r for r in rows if r["outcome"] == "ordinary_cut"]
    bombs = [r for r in rows if r["outcome"] == "bomb_cut"]
    early = [r for r in bombs if r["early"]]
    has_bomb = [op for r in rows for op in r["opportunities"] if op["bomb"]]
    return dict(n=len(rows), outcomes={k:counts[k] for k in
                ("self_lead","partner_take","ordinary_cut","bomb_cut")},
                bomb_only_used=_fraction([x for x in has_bomb if not x["plain"]],"used"),
                bomb_and_plain_used=_fraction([x for x in has_bomb if x["plain"]],"used"),
                team_secure=_fraction(rows,"team_secure"), team_first=_fraction(rows,"team_first"),
                ordinary_repress=_fraction(ordinary,"plain_repress"),
                own_ordinary_repress=_fraction(ordinary,"own_repress"),
                secure_after_repress=_fraction([r for r in ordinary if r["plain_repress"]],"team_secure"),
                counter_available=_fraction(bombs,"own_can_counter"),
                counter_played_when_available=_fraction([r for r in bombs if r["own_can_counter"]],"own_counter"),
                team_counter=_fraction(bombs,"team_counter"),
                secure_after_bomb=_fraction(bombs,"team_secure"),
                first_after_bomb=_fraction(bombs,"team_first"),
                secure_after_early_bomb=_fraction(early,"team_secure"),
                first_after_early_bomb=_fraction(early,"team_first"))


def _groups(rows, field):
    return {str(k):_summary([r for r in rows if r[field] == k])
            for k in sorted({r[field] for r in rows})}


def summarize(rows):
    bombs = [r for r in rows if r["outcome"] == "bomb_cut"]
    ordinary = [r for r in rows if r["outcome"] == "ordinary_cut"]
    return dict(all=_summary(rows), by_shape=_groups(rows,"shape"), by_left=_groups(rows,"band"),
                by_own_bomb=_groups(rows,"own_bomb"), after_bomb=_groups(rows,"after_bomb"),
                by_higher_plain=_groups(rows,"own_higher_plain"),
                ordinary_reply_by_repress_available=_groups(ordinary,"own_plain_above_reply"),
                bomb_reply_by_counter_available=_groups(bombs,"own_can_counter"),
                bomb_reply_by_bomber_had_plain=_groups(bombs,"bomber_had_plain"))


def run(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if manifest["team"]["teamId"] != TEAM or {f["path"] for f in manifest["files"]} != FILES:
        raise ValueError("Wrong team or missing files")
    games, seen, rows = [], {}, []
    for game in sorted(read_export(folder), key=lambda g:g["gameNo"]):
        verified = sample(game)
        if not verified:
            continue
        game_id, number = verified["id"], verified["no"]
        if game_id in seen:
            if seen[game_id] != game:
                raise ValueError("Conflicting copies of the same game")
            continue
        if games and number <= games[-1]:
            raise ValueError("Ambiguous game number")
        seen[game_id] = game
        games.append(number)
        rows.extend(events(game))
    if not games:
        raise ValueError("No verified games")
    groups = {k:[r for r in rows if r["mode"] == k] for k in ("lead","over_enemy","over_partner")}
    sources = ("rules.py", "review/build_opponents.py", "review/replay_export.py",
               "review/debug1_branches.py", "review/arena.py", "review/audit_pressure.py")
    return dict(export=folder.name, games=games, all_actions=_summary(rows),
                matches_sha256=sha256((folder / "matches.json").read_bytes()).hexdigest(),
                source_sha256={s:sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
                protocol=[
                    "Only verified complete DEBUG games. Each non-finishing ordinary team action before "
                    "first place is one event. Lead, over_enemy and over_partner are separate denominators.",
                    "Outcomes use the first non-pass play. A direct bomb_cut means an opponent bombed "
                    "that ordinary action. It does not establish intent or prove a counterfactual.",
                    "Bomb_only_used and bomb_and_plain_used count rival decisions facing our ordinary "
                    "action before the first reply, including eligible passes. Denominators count seats.",
                    "Early uses more than three cards remaining after the ordinary action. Grouping uses "
                    "the same remaining count. After_bomb means the actor's own prior bomb held.",
                    "Ordinary_repress means the next non-pass response to a rival's ordinary cut was "
                    "an ordinary team reply in the same trick. An intervening rival play breaks the chain.",
                    "Team_secure means our team made the next free lead or took first place before it. "
                    "Team_first is the final first-place team. These outcomes may differ.",
                    "Own_bomb checks the post-action hand. Own_can_counter means that hand could beat "
                    "the actual direct bomb by strength, not that a turn to play it was guaranteed. "
                    "Opponent and partner card availability are post-game labels only.",
                    "Team_bombs and enemy_bombs count remaining bombs played within the trick before "
                    "first place. A single trick can include several ordinary action events.",
                    "Multiple events per deal share one winner. Rates are empirical associations.",
                ], summary={k:summarize(v) for k,v in groups.items()}, events=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=EXPORT)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("pressure_audit.json"))
    args = parser.parse_args()
    data = run(args.folder)
    args.output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v["all"] for k,v in data["summary"].items()},indent=2))
