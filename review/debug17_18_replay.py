"""Audit games 17 and 18 from the 20261214-135156 snapshot. Offline only.

Run python -B -X utf8 review/debug17_18_replay.py to print the report.
The two-seat proof searches all legal plays returned by the local referee.
Game 18 checks opportunities before first place and, separately, proves a
post-match defense against a sweep using the recorded hidden hands.
"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from danlm_history import ObservedHistory
from review.debug1_branches import ReplayState
from review.replay_export import read_matches, recorded_action
from review.sparring.pairs import verify_sessions
from rules import DECK, beats, card_key, generate, strength


EXPORT = ROOT / "export" / "guandan-export-TEAM-2ec89dd62cfb4d22-20261214-135156"
DEBUG_ID = "DBG-0f8d638392444f3a"
PASS = {"action": "pass"}


def before(game, seq):
    """Reconstruct the seat's visible history from individual historical requests."""
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    seat = game["steps"][seq - 1]["seat"]
    history = ObservedHistory()
    for step in game["steps"]:
        assert (state.seq, state.seat) == (step["seq"], step["seat"])
        action = recorded_action(step)
        if state.seat == seat:
            history.update(dict(state.request(), game_no=game["gameNo"]))
            if state.seq == seq:
                assert history.complete and len(history.events) == seq - 1
                return state, history.events, action
            history.remember(action)
        state.advance(action)
    raise ValueError("Requested position is missing")


def replies(hand, target):
    return [m for m in generate(hand, variants=None) if beats(m, target)]


@lru_cache(None)
def options(hand):
    """Keep all physical variants, merging identical copies only."""
    moves = []
    for m in generate(hand, variants=None):
        left = list(hand)
        for card in m.cards:
            left.remove(card)
        moves.append((m, tuple(left)))
    return sorted(moves, key=lambda p: (len(p[1]), p[0].tier, p[0].main, p[0].cards))


@lru_cache(None)
def force_finish(own, other, target=None):
    """Two active seats from different teams. Whoever exits next earns third."""
    for move, left in options(own):
        if beats(move, target) and (not left or not force_finish(other, left, move)):
            return True
    # A pass in this two-seat subgame gives the outstanding player a new lead.
    return target is not None and not force_finish(other, own)


def third_place(game):
    state, events, actual = before(game, 83)
    assert state.finished == ["N", "E"] and state.owner == "E" and state.seat == "S"
    own = tuple(state.hands["S"])
    unseen = Counter(DECK)
    unseen.subtract(own)
    for event in events:
        unseen.subtract(event.response.get("cards", []))
    assert min(unseen.values()) >= 0
    west = tuple(sorted(unseen.elements(), key=card_key, reverse=True))
    assert west == tuple(state.hands["W"])  # Audit only. Search uses the inferred hand.
    assert [m.response() for m in replies(own, state.target)] == [actual]
    passed = deepcopy(state)
    passed.advance(PASS)
    assert passed.seat == "W" and passed.target is None
    protected = sum(bool(left) and force_finish(own, left, m) for m, left in options(west))
    assert protected == len(options(west)) and not force_finish(west, own)

    state.advance(actual)
    assert state.seat == "W" and not replies(west, state.target)
    state.advance(PASS)
    assert state.seat == "S" and state.target is None
    remaining = tuple(state.hands["S"])
    winning_leads = [m.response() for m, left in options(remaining)
                     if not left or not force_finish(west, left, m)]
    assert not winning_leads and not force_finish(remaining, west)
    return dict(seq=83, finished=state.finished, own=own, public_events=len(events),
                inferred_west=west, actual=actual, actual_remaining=remaining,
                winning_followup_leads=winning_leads, pass_gives_lead_to="W",
                west_leads=len(options(west)), south_can_answer=protected,
                guaranteed_points_under_optimal_play=dict(bomb=1, pass_and_defend=2))


def after(state, action):
    branch = deepcopy(state)
    branch.advance(action)
    return branch


def play(cards):
    return {"action": "play", "cards": cards.split()}


def north_wins(state):
    """Certificate after W covers TT with KK. Fix N's route, branch on every E/W action."""
    if state.over:
        assert state.finished[:2] == ["S", "N"]
        return 1
    hand, target = state.hands[state.seat], state.target
    if state.seat != "N":
        actions = [m.response() for m in replies(hand, target)]
        if target:
            actions.append(PASS)
        assert actions
        return sum(north_wins(after(state, action)) for action in actions)
    if target and target.kind == "PAIR":
        choice = PASS
    elif target and target.kind == "SINGLE":
        choice = play({"RJ": "DQ DQ HQ SQ", "C2": "BJ"}.get(target.cards[0], "S2"))
    else:
        route = ("CK DK HK CA DA SA", "D5 S5 C6 D6 S7 S7", "CJ CJ HJ C4 H4",
                 "BJ", "S2", "DQ DQ HQ SQ", "D9")
        choice = next(play(cards) for cards in route if cards.split()[0] in hand)
    return north_wins(after(state, choice))


def east_defends(forced, bomb, east, east_leads=False):
    """Prove E's 2 + red joker can finish, with W always passing.

    N is granted free disposal of every card except its unavoidable singles.
    Legal multi-card groups only disappear as cards are removed. All N's 2s
    and jokers here are unavoidable singles. N can interrupt once with QQQQ
    even if other low singles would have consumed it. Playing a bomb on a
    free lead cannot be better than discarding it without spending a turn.
    """
    def responds(value, rest, remaining):
        if not remaining:  # East has just gone out.
            return True
        assert len(remaining) == 1
        # Passing gives E the final lead. Beating E with a single lets E
        # finish when it has a higher one and N did not finish first.
        if any(card > value and (len(rest) == 1 or card >= remaining[0]) for card in rest):
            return False
        return not bomb or east_defends(rest, False, remaining)

    if not forced:  # Allow N to exit at the earliest possible moment.
        return False
    if east_leads:
        return responds(east[0], forced, east[1:])
    leads = [(card, forced[:i] + forced[i+1:]) for i, card in enumerate(forced)]
    leads.append((strength("SA"), forced))  # Any extra single strictly below the 2.
    for card, left in leads:
        if not left:
            return False
        i = next((i for i, value in enumerate(east) if value > card), None)
        if i is None:
            assert left != forced
            if not east_defends(left, bomb, east):
                return False
        elif not responds(east[i], left, east[:i] + east[i+1:]):
            return False
    return True


def prevent_sweep(game):
    """Post-match only. West could not see East's KK or North's singletons."""
    state, _, actual = before(game, 54)
    assert state.finished == ["S"] and state.seat == "W" and state.target.kind == "PAIR"
    assert actual == play("DK SK")
    actual_lines = north_wins(after(state, actual))
    branch = after(state, PASS)
    assert branch.seat == "E"
    cover, = replies(branch.hands["E"], branch.target)
    branch.advance(cover.response())
    assert branch.seat == "N" and set(branch.hands["E"]) == {"C2", "RJ"}
    east = (strength("C2"), strength("RJ"))
    verified = []
    for reply in [PASS] + [m.response() for m in replies(branch.hands["N"], branch.target)]:
        leaf = after(branch, reply)
        assert leaf.seat == "W"
        leaf.advance(PASS)
        assert leaf.seat == "E"
        leads = leaf.target is None
        if not leads:
            leaf.advance(PASS)
            assert leaf.seat == "N" and leaf.target is None
        hand = leaf.hands["N"]
        choices = replies(hand, None)
        multis = {card for m in choices if m.n > 1 for card in m.cards}
        forced = [card for card in hand if card not in multis]
        assert all(strength(c) < strength("C2") for c in multis)
        bombs = [m for m in choices if m.tier > 1]
        assert len(bombs) <= 1 and all(m.kind == "BOMB" and m.n == 4 for m in bombs)
        assert east_defends(tuple(map(strength, forced)), bool(bombs), east, leads)
        verified.append(dict(north_reply=reply, forced_singles=forced,
                             north_bombs=len(bombs), east_leads=leads))
    return dict(seq=54, actual=actual, north_sweep_strategy_against_ew_lines=actual_lines,
                alternative=[PASS, cover.response()], east_left=["C2", "RJ"],
                north_replies_checked=verified, west_continues_passing=True,
                east_can_guarantee_second_in_recorded_position=True)


def head_race(game):
    state, events, actual = before(game, 38)
    hand = state.hands["E"]
    moves = replies(hand, state.target)
    flush, = [m for m in moves if m.kind == "STRAIGHT_FLUSH"]
    preserve = [m for m in moves if not (set(flush.cards) & set(m.cards))]
    assert not preserve and flush.response()["wildcard"] == {"H2": "H8"}
    earlier, _, _ = before(game, 34)
    assert flush in replies(earlier.hands["E"], earlier.target)
    visible_counts = Counter(event.seat for event in events
                             for _ in event.response.get("cards", []))
    counts = {s: 27 - visible_counts[s] for s in state.hands}
    assert counts == game["steps"][37]["handCountBefore"]
    # Post-match only: the agent could not know these particular opponent cards.
    bomb = recorded_action(game["steps"][40])
    direct = deepcopy(state)
    direct.advance(flush.response())
    for seat in ("N", "W", "S"):
        assert direct.seat == seat and not replies(direct.hands[seat], direct.target)
        direct.advance(PASS)
    assert direct.seat == "E" and direct.target is None
    delayed = deepcopy(state)
    for _ in range(3):
        delayed.advance(PASS)
    assert delayed.seat == "S" and delayed.target is None
    delayed.advance(bomb)
    lead = delayed.target
    assert delayed.seat == "E" and flush in replies(hand, lead)
    delayed.advance(flush.response())
    later, _, _ = before(game, 42)
    assert later.target == lead and not replies(later.hands["E"], lead)
    assert not replies(later.hands["W"], lead)
    return dict(seq=38, public_counts=counts, actual=actual, legal_nonpass=len(moves),
                types=Counter(m.kind for m in moves), flush=flush.response(),
                nonpass_preserving_flush=len(preserve),
                post_match_only=dict(south=state.hands["S"], at_42_our_legal_counters=0,
                                     immediate_flush_takes_lead=True,
                                     delayed_flush_beats_bomb_if_south_leads_it=True,
                                     head_outcome_of_alternatives="unknown"))


def metrics(game):
    own = [step for step in game["steps"] if step["mine"]]
    first = next(step for step in game["steps"] if not step["handCountAfter"][step["seat"]])
    return dict(game=game["gameNo"], game_id=game["gameId"], side=game["mySide"],
                points=game["result"], first=first["seat"], first_step=first["seq"],
                calls=len(own), peak_ms=max(step["latencyMs"] for step in own),
                fallbacks=sum(step["source"] != "AGENT" for step in own))


def main():
    pairs = verify_sessions(read_matches(EXPORT), expected=DEBUG_ID)
    (a, b), = [p for p in pairs if p[0]["debugId"] == DEBUG_ID]
    assert (a["gameNo"], b["gameNo"]) == (17, 18)
    diff = next(i for i, (x, y) in enumerate(zip(a["steps"], b["steps"]), 1)
                if recorded_action(x) != recorded_action(y))
    assert diff == 4
    print(json.dumps(dict(matches_sha256=sha256((EXPORT / "matches.json").read_bytes()).hexdigest(),
                          debug_id=DEBUG_ID, games=[metrics(a), metrics(b)],
                          first_difference=dict(seq=diff, west=[recorded_action(g["steps"][diff - 1])
                                                               for g in (a, b)]),
                          game17=third_place(a), game18=head_race(b),
                          game18_post_head=prevent_sweep(b)), indent=2))


if __name__ == "__main__":
    main()
