"""Post-game attribution of ordinary retakes, continued leads and team handoffs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from counter_model import strength
from review.debug1_branches import ReplayState
from review.replay_export import recorded_action
from review.replay_mc import EXPORT, load_games
from rules import PARTNER, SEATS, beats, classify, contains, generate, mask


def _options(menu, hand, target):
    """Retrospective opportunity at the actual actor's turn, never a future player's hand."""
    legal = [m for m in menu if beats(m, target)]
    plain = [m for m in legal if m.tier == 1]
    bombs = [m for m in menu if m.tier > 1]
    safe = plain
    if bombs and plain:
        strongest = max(map(strength, bombs))
        keep = [b.bits for b in bombs if strength(b) == strongest]
        full = mask(hand)
        safe = [m for m in plain if any(contains(full - m.bits, b) for b in keep)]
    return dict(can_reply=bool(legal), can_finish=any(m.n == len(hand) for m in legal),
                can_plain=bool(plain), can_bomb=any(m.tier > 1 for m in legal),
                holds_bomb=bool(bombs), safe_plain=bool(safe),
                safe_main=min((m.main for m in safe), default=None))


def _turns(game):
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    team = game["mySeats"]
    menus = {}
    turns = []
    for step in game["steps"]:
        s, owner = state.seat, state.owner
        if (step["seq"], step["seat"]) != (state.seq, s):
            raise ValueError("Turn order mismatch")
        action = recorded_action(step)
        m = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
        row = dict(game=game["gameNo"], step=state.seq, seat=s, ours=s in team, owner=owner,
                   before_first=not state.finished, mate_left=len(state.hands[PARTNER[s]]),
                   owner_left=len(state.hands[owner]) if owner else None,
                   target=state.target.kind if owner else None, target_main=state.target.main if owner else None,
                   kind=m.kind if m else None, main=m.main if m else None, bomb=bool(m and m.tier > 1))
        if s in team and owner:
            hand = state.hands[s]
            key = mask(hand)
            if key not in menus:
                menus[key] = generate(hand, variants=None)
            row.update(_options(menus[key], hand, state.target))
        state.advance(action)
        row.update(left=len(state.hands[s]), out=not state.hands[s], over=state.over)
        turns.append(row)
    if not state.finished:
        raise ValueError("Missing first exit")
    return turns


def _boundary(turns, step):
    # Step numbers are one-based. An exit while replying settles priority
    # before any later wind can give a different player a new lead.
    return next(t for t in turns[step:] if not t["owner"] or t["out"])


def events(game):
    turns = _turns(game)
    team = game["mySeats"]
    result = dict(ordinary=[], leads=[], retakes=[], yields=[], blocks=[], wind=[], wind_decisions=[])
    for t in turns:
        if t["over"]:
            continue
        i, seat, owner = t["step"], t["seat"], t["owner"]
        mate = PARTNER[seat]
        next_play = next(r for r in turns[i:] if r["kind"])
        if t["out"]:
            result["wind"].append(dict(t, received=next_play["owner"] is None and next_play["seat"] == mate,
                                       taken_by=next_play["seat"], next_step=next_play["step"]))
        if not t["ours"]:
            continue
        if owner and not t["owner_left"] and t["can_reply"]:
            result["wind_decisions"].append(dict(t, receiver=owner == mate, replied=bool(t["kind"])))
        if t["before_first"] and not owner and i >= 5:
            # The observed live target on the previous turn excludes free
            # openings and answers over our own partner.
            reply = turns[i-5]
            if (reply["seat"] == seat and reply["owner"] not in (None, mate)
                    and reply["kind"] and not reply["bomb"]):
                end = t if t["out"] else _boundary(turns, i)
                result["retakes"].append(dict(t, reply_step=reply["step"], secure=end["ours"],
                                              repeat=not t["out"] and end["ours"] and not end["owner"],
                                              settled_at=end["step"], winner=end["seat"]))
        if not t["before_first"] or t["out"]:
            continue
        end = _boundary(turns, i)
        observed = dict(t, secure=end["ours"], settled_at=end["step"], winner=end["seat"])
        if owner is None:
            repeat = end["ours"] and end["owner"] is None
            result["leads"].append(dict(observed, repeat=repeat, same=repeat and end["seat"] == seat,
                                        twice=repeat and (end["out"] or _boundary(turns, end["step"])["ours"])))
        if owner and t["can_reply"] and not t["can_finish"]:
            if owner == mate:
                result["yields"].append(dict(observed, passed=not t["kind"],
                                             mate_leads=not next_play["owner"] and next_play["seat"] == mate))
            elif t["owner_left"] <= 3 or t["mate_left"] <= 3:
                result["blocks"].append(dict(observed, replied=bool(t["kind"]),
                                             last=SEATS[(SEATS.index(seat)+1) % 4] == owner))
        if not t["kind"] or t["bomb"]:
            continue
        cut = ("free" if next_play["owner"] is None else "partner" if next_play["ours"]
               else "bomb" if next_play["bomb"] else "plain")
        row = dict(observed, cut=cut, cut_step=next_play["step"])
        if cut == "plain":
            # Stop at the first intervening non-pass. Credit a chance only to
            # a teammate actually asked to answer this exact opposing play.
            chances = []
            answer = None
            if not next_play["out"]:
                for reply in turns[next_play["step"]:]:
                    if reply["owner"] is None:
                        break
                    if reply["ours"] and reply["can_plain"]:
                        chances.append(reply)
                    if reply["kind"]:
                        answer = reply
                        break
            repress = bool(answer and answer["ours"] and not answer["bomb"])
            if repress and not chances:
                raise ValueError("Missing legal ordinary reply")
            row.update(chances=chances, repress=repress,
                       reply_by=answer["seat"] if repress else None,
                       keep_possible=any(r["safe_plain"] for r in chances))
        result["ordinary"].append(row)
    return result


def summarize(data):
    ordinary = data["ordinary"]
    cut = [r for r in ordinary if r["cut"] == "plain"]
    chances = [r for r in cut if r["chances"]]
    replies = [r for r in chances if r["repress"]]
    missed = [r for r in chances if not r["repress"]]
    yields = data["yields"]
    passed = [r for r in yields if r["passed"]]
    short = [r for r in data["blocks"] if r["owner_left"] <= 3]
    last = [r for r in short if r["last"]]
    cover = [r for r in data["blocks"] if r["mate_left"] <= 3]
    own_wind = [r for r in data["wind"] if r["ours"]]
    rival_wind = [r for r in data["wind"] if not r["ours"]]
    deny = [r for r in data["wind_decisions"] if not r["receiver"]]

    def n(rows, key):
        return sum(bool(r[key]) for r in rows)

    def blocks(rows):
        return dict(opportunities=len(rows), answered=n(rows, "replied"),
                    secure=n(rows, "secure"), passed_lost=sum(not r["replied"] and not r["secure"] for r in rows))

    return dict(
        ordinary=dict(total=len(ordinary), direct=Counter(r["cut"] for r in ordinary),
                      secure=n(ordinary, "secure"), can_repress=len(chances), repressed=len(replies),
                      self_repress=sum(r["reply_by"] == r["seat"] for r in replies),
                      secure_after_repress=n(replies, "secure"), missed=len(missed),
                      missed_keep_possible=n(missed, "keep_possible"), secure_after_missing=n(missed, "secure")),
        leads=dict(total=len(data["leads"]), **{k: n(data["leads"], k) for k in ("secure","repeat","same","twice")}),
        after_retake=dict(total=len(data["retakes"]), immediate_finish=n(data["retakes"], "out"),
                          repeat=n(data["retakes"], "repeat"), secure=n(data["retakes"], "secure")),
        yielding=dict(opportunities=len(yields), passed=len(passed), mate_leads=n(passed, "mate_leads"),
                      team_secure=n(passed, "secure"), overtake_secure=n([r for r in yields if not r["passed"]], "secure")),
        block_short=blocks(short), last_to_block=blocks(last), cover_short_partner=blocks(cover),
        wind=dict(ours=len(own_wind), received=n(own_wind, "received"),
                  first_chances=n(own_wind, "before_first"),
                  first_received=n([r for r in own_wind if r["before_first"]], "received"),
                  rival=len(rival_wind), rival_received=n(rival_wind, "received"),
                  deny_turns=len(deny), denied=n(deny, "replied")))


def run(folder=EXPORT, numbers=range(1, 11)):
    games = load_games(folder, numbers)
    groups = [events(g) for g in games]
    data = {key: [row for group in groups for row in group[key]] for key in groups[0]}
    return dict(games=[g["gameNo"] for g in games], summary=summarize(data),
                matches_sha256=sha256((folder / "matches.json").read_bytes()).hexdigest(),
                notes=[
                    "Ordinary, lead, yield and block events precede first place. One event per actual team turn.",
                    "Secure means the next free lead or first exit belonged to the team. Events can share a trick.",
                    "A repeat is a new free lead for our side. Twice requires securing that second trick or exiting on its lead.",
                    "After retake counts free leads after this actor's ordinary reply over a rival survived three passes. It includes immediate finishes on the new lead.",
                    "An ordinary reply opportunity requires a team turn before another play or a new trick. Keep means a legal ordinary reply preserving the strongest bomb, if present.",
                    "Yields and blocks require a legal reply without a direct finish. Short means 1-3 cards. Blocks and covers can overlap.",
                    "Wind is separate, covering every nonterminal exit. Only a partner's immediate free lead counts as receiving it. A direct winning reply is not a wind.",
                    "Actions and opportunities are retrospective. Counts do not establish gains from alternative choices."],
                events=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.output:
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if not args.details:
        result.pop("events")
    print(json.dumps(result, indent=2))
