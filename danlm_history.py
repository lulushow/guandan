"""Recover public actions from the competition's per-seat trick snapshots."""
from collections import Counter
from dataclasses import dataclass

from rules import PARTNER, SEATS, beats, table_target


@dataclass(frozen=True)
class Event:
    seat: str
    response: dict
    finished: bool


def _play(row):
    response = {"action": "play", "cards": list(row["cards"])}
    if row.get("wildcard"):
        response["wildcard"] = dict(row["wildcard"])
    return response


def _plays(req):
    return {row["seat"]: _play(row) for row in req["current_trick"] if row["action"] == "play"}


def _after(seat):
    i = SEATS.index(seat)
    return SEATS[i + 1:] + SEATS[:i + 1]


def _own_action(previous, current, proposed):
    old, new = Counter(previous["hand"]), Counter(current["hand"])
    if new - old:
        return None
    removed = old - new
    if not removed:
        return {"action": "pass"}
    if proposed and proposed.get("action") == "play" and Counter(proposed["cards"]) == removed:
        return _play(proposed)
    # The referee can replace an invalid lead with the smallest natural single.
    if removed.total() == 1:
        return {"action": "play", "cards": list(removed.elements())}
    return None


def _recover(previous, req, proposed):
    """Replay the short interval, checking final seats, finishers and visible plays.

    Before this seat acts again, a new opponent play cannot be cleared: ending
    that trick would require this seat to pass. An older trick can still end
    (and hand the lead to a finisher's partner), hiding intervening passes.
    """
    me = req["seat"]
    final_plays = _plays(req)
    final_done = {item["seat"] for item in req.get("finished", [])}
    if previous is None:
        steps = req["seq"] - 1
        actor, owner, target, passes = "S", None, None, 0
        done, plays, own = set(), {}, None
    else:
        steps = req["seq"] - previous["seq"]
        actor, own = me, _own_action(previous, req, proposed)
        if own is None:
            return None
        done = {item["seat"] for item in previous.get("finished", [])}
        plays = _plays(previous)
        target, owner = table_target(previous["current_trick"])
        passes = 0
        if owner is not None:
            for seat in _after(owner):
                if seat == me:
                    break
                passes += seat not in done

    # At most one handoff can precede our next turn; larger gaps missed turns.
    if steps < 0 or steps > 2 * len(SEATS) or not done <= final_done:
        return None

    matches = []

    def replay(left, seat, owner, target, passes, done, plays, events):
        if left == 0:
            visible = {s: p for s, p in plays.items() if s != me}
            if seat == me and done == final_done and visible == final_plays:
                matches.append(events)
            return

        if seat == me:
            if previous is None or left != steps:
                return  # A turn for this instance went unobserved.
            choices = [own]
        else:
            choices = [{"action": "pass"}]
            if seat in final_plays:
                choices.append(final_plays[seat])

        for response in choices:
            next_plays = plays.copy()
            next_done = done
            last, best = owner, target
            finished = False
            if response["action"] == "play":
                move, _ = table_target([dict(response, seat=seat)])
                if not beats(move, target):
                    continue
                last, best, count = seat, move, 0
                next_plays[seat] = response
                if seat in final_done:
                    finished = True
                    next_done = done | {seat}
            else:
                if target is None:
                    continue
                count = passes + 1
                next_plays.pop(seat, None)
            next_seat = next(s for s in _after(seat) if s not in next_done)
            if count >= len(SEATS) - len(next_done) - (last not in next_done):
                next_seat = PARTNER[last] if last in next_done else last
                last, best, count, next_plays = None, None, 0, {}
            event = Event(seat, response, finished)
            replay(left - 1, next_seat, last, best, count, next_done, next_plays, events + [event])

    replay(steps, actor, owner, target, passes, done, plays, [])
    if not matches:
        return None
    return [group[0] for group in zip(*matches) if all(e == group[0] for e in group)]


class ObservedHistory:
    def __init__(self):
        self.events = []
        self.complete = True
        self._key = None
        self._previous = None
        self._proposed = None

    def remember(self, response):
        """Record our proposed action until the referee supplies the next hand."""
        self._proposed = response

    def update(self, req):
        key = (req["round"], req["stage"], req["game_no"], req["seat"])
        if key != self._key:
            self._key = key
            self.events = []
            self.complete = True
            self._previous = self._proposed = None
        previous = self._previous
        if previous is not None and req["seq"] <= previous["seq"]:
            return self.events

        observed = _recover(previous, req, self._proposed)
        expected = req["seq"] - (previous["seq"] if previous is not None else 1)
        if observed is None or len(observed) != expected:
            self.complete = False
        if observed is None:
            # Sequence gaps hide who passed or led. Only record newly visible
            # plays; an unchanged row may still represent the earlier action.
            before = _plays(previous) if previous is not None else {}
            done = {item["seat"] for item in req.get("finished", [])}
            observed = [
                Event(seat, response, seat in done)
                for seat, response in _plays(req).items()
                if before.get(seat) != response
            ]
        self.events.extend(observed)
        self._previous = req
        self._proposed = None
        return self.events
