"""Offline-only pass discount, retained for the controlled replay comparison."""
from time import perf_counter

from chain_risk import can_follow_plain
from counter_model import _COPIES, _strongest, strength
from hold_belief import _restore
from rules import PARTNER, SEATS, table_target
from support_play import SupportOpponent


def _passes(req, events):
    """Reconstruct the target at each pass, excluding passes on an ally.

    Only later *public* actions, up to the current request, are restored to
    a sampled hand. They prevent treating a spent bomb as hidden today.
    """
    if (req.get("stage") != "DEBUG" or req.get("finished") or
            len(events) != req.get("seq",0)-1):
        return {}
    team = (req["seat"], PARTNER[req["seat"]])
    left = {s:27 for s in SEATS}
    recent = {}
    owner = target = None
    for i,e in enumerate(events):
        if e.finished:
            return {}
        if e.seat == owner:
            target = owner = None
        if e.response["action"] == "play":
            target,owner = table_target([dict(e.response,seat=e.seat)])
            left[e.seat] -= target.n
        elif (e.seat not in team and owner in team and 0 < left[owner] <= 14
              and left[e.seat] >= 4 and target.tier < 6):
            recent.setdefault(e.seat,[]).append((i,target,left[owner]))
    evidence = {}
    for seat, rows in recent.items():
        if left[seat] < 4:
            continue
        for i,move,remaining in rows[-2:]:
            later = 0
            for event in events[i+1:]:
                if event.seat == seat:
                    for card in event.response.get("cards") or ():
                        lo,hi = _COPIES[card]
                        later |= hi if later & lo else lo
            if later and (_strongest(later) > strength(move) or
                          (move.tier == 1 and can_follow_plain(later,move))):
                continue
            evidence.setdefault(seat,[]).append((move,remaining,later))
    return evidence


class PassAblation(SupportOpponent):
    def __init__(self,base,req,events):
        super().__init__(base,req)
        self.evidence = _passes(req,events) if self.active else {}

    def reweight(self,model,allocations,cutoff):
        if not self.evidence:
            return allocations
        adjusted = []
        for index,allocation in enumerate(allocations):
            if index % 8 == 0 and perf_counter() >= cutoff:
                raise TimeoutError
            a,b,w = allocation
            for seat,rows in self.evidence.items():
                bits = allocation[model.enemies.index(seat)]
                discount = 1.
                for target,left,later in rows:
                    prior = _restore(bits,later) if later else bits
                    if _strongest(prior) <= strength(target):
                        continue
                    if target.tier == 1 and can_follow_plain(prior,target):
                        continue
                    discount *= .5 if left <= 10 else .75 if left <= 12 else .92
                w *= max(.35,discount)
            adjusted.append((a,b,w))
        return adjusted
