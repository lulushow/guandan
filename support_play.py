"""Cost-sensitive opponent responses and partner-cover candidates."""
from rules import INDEX, PARTNER, beats, rank


_SHIFTS = {r: tuple(3*i for c,i in INDEX.items() if c != "H2" and rank(c) == r)
           for r in {rank(c) for c in INDEX}}


def cheap_reply(ordinary, hand):
    """Can this actor answer without spending H2 or breaking a natural bomb?"""
    sizes = {}
    for move in ordinary:
        if move.wild_used:
            continue
        used = {}
        for card in move.cards:
            r = rank(card)
            used[r] = used.get(r,0) + 1
        for r,n in used.items():
            if r not in sizes:
                sizes[r] = sum((hand >> shift) & 3 for shift in _SHIFTS[r])
            if sizes[r] >= 4 and sizes[r]-n < 4:
                break
        else:
            return True
    return False


def prefer_natural(bomb, alternatives, target, ordinary, hand):
    """Preserve two wildcards if a same-sized natural bomb can do the job."""
    if not bomb or bomb.wild_used < 2 or not ordinary or cheap_reply(ordinary,hand):
        return bomb
    return min((m for m in alternatives if m.tier == bomb.tier and m.n == bomb.n
                and not m.wild_used and beats(m,target)),
               key=lambda m: (m.main,m.suit), default=bomb)


class SupportOpponent:
    """Per-request adapter. No simulation state persists between hands."""
    support = True

    def __init__(self, base, req):
        self.base = base
        self.active = req.get("stage") == "DEBUG" and base.calibrate_bombs
        self.calibrate_bombs = base.calibrate_bombs

    def prepare(self,stage,game_no):
        self.base.prepare(stage,game_no)

    def lead_weight(self,n,kind):
        return self.base.lead_weight(n,kind)

    def response_rates(self,remaining,left,target,ordinary,bomb,hand):
        plain, explosive = bool(ordinary), bool(bomb)
        rates = self.base.rates(remaining,left,target,plain,explosive)
        if not self.active or not explosive:
            return rates
        if not plain:
            # Only smooth the urgency of bombing an ordinary play. Counter-bombs
            # have their own historical frequencies and tactical costs.
            if target.tier == 1 and 10 < left <= 12 and remaining > 6:
                far = self.base.rates(remaining,13,target,False,True)[2]
                p = rates[2] + (far-rates[2]) * ((left-10)/3.)
                return (1.-p,0.,p)
            return rates
        if cheap_reply(ordinary,hand):
            return rates
        # A legal ordinary reply is not a free alternative. Transfer part
        # of its mass to holding, and a smaller part to a natural bomb.
        hold, answer, use = rates
        costly = min(m.wild_used for m in ordinary)
        released = answer * (.60 if costly >= 2 else .45)
        share = .35 if costly >= 2 and not bomb.wild_used else .10
        return hold + released*(1.-share), answer-released, use+released*share


def support_mode(req, counts, target, owner, best, scored):
    """Contest a rival's lead when a nearly finished teammate needs help."""
    me = req["seat"]
    mate = PARTNER[me]
    if (req.get("finished") or target is None or owner in (me,mate) or
            not 1 <= counts[mate] <= 6 or not 2 <= counts[me] <= 24 or
            best["action"] != "pass" or not any(m and m.tier > 1 for m,q in scored)
            or any(m and m.tier == 1 for m,q in scored)):
        return False
    opponents = (owner, PARTNER[owner])
    if min(counts[s] for s in opponents) <= 1:
        return False
    # A long holding can protect a partner without having its own two-turn exit.
    return (counts[mate] <= 2 or counts[owner] <= 6 or
            (target.tier > 1 and counts[owner] <= 12))


def cover_guard(base, row):
    """Only compare the extra bomb if it plausibly helps the whole team."""
    if (row["control"] < .5 or row["control"] <= base["control"] or
            row["bomb_cut"] > .4 or row["enemy_exit"] > base["enemy_exit"]):
        return "exposed_cover"
    if row["partner_first"] < base["partner_first"]:
        return "weak_relay"
    if row["head"] <= base["head"] or row["points"] < base["points"]:
        return "no_head_gain"
    return None


def can_save_joker(req,counts,target,owner,best,scored,highest):
    """A high singleton can be our only re-entry after an intervening bomb."""
    me = req["seat"]
    mate = PARTNER[me]
    if (req.get("finished") or target is None or target.kind != "SINGLE" or
            owner in (me,mate) or counts[mate] <= 3 or not 5 <= counts[me] <= 10
            or min(counts[owner],counts[PARTNER[owner]]) <= 6):
        return False
    replies = [m for m,q in scored if m]
    return (len(replies)==1 and replies[0].kind=="SINGLE" and
            replies[0].main >= max(16,highest) and replies[0].response()==best)
