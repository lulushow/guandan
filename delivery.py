"""Evaluate a last-card handoff and the next response to a failed offer."""
from collections import Counter
from math import ceil, isfinite
from time import monotonic, perf_counter

from chain_risk import make_risk
from continuation import _last_pass
from endgame import public_remainder
from mc_rollout import simulate
from mc_search import MIN_SECONDS, RESERVE_SECONDS, _short_tail
from mc_team import Exchange
from rules import CODES, PARTNER, SEATS, beats, contains, generate, mask, rank, strength, table_target
from support_play import SupportOpponent


def last_card_weights(req, events, pool, deadline=float("inf")):
    """Likelihood per physical copy. A prior chance to finish is soft evidence."""
    mate = PARTNER[req["seat"]]
    cap = _last_pass(events,mate)
    i = next((i for i in range(len(events)-1,-1,-1) if events[i].seat == mate
              and events[i].response["action"] == "play"),None)
    prior, last = None, []
    if i is not None:
        last = events[i].response["cards"]
        prior = table_target([dict(e.response,seat=e.seat)
                              for e in events[max(0,i-3):i]])[0]
    weights = {}
    for card,count in pool.items():
        if not count:
            continue
        if monotonic() >= deadline:
            raise TimeoutError
        power = strength(card)
        # A player often keeps a controlling singleton. Use a bounded prior
        # rather than assuming the last card is uniformly random or a joker.
        w = 3.5 if power >= 16 else 2. if power == 15 else 1.2 if power >= 13 else 1.
        if power > cap:
            w *= .03
        if last and len(last) < 10:
            hand = [*last,card]
            # Could the previous move have included that final card and
            # legally finished over the target then on the table?
            if any(m.n == len(hand) and beats(m,prior) for m in generate(hand,deadline)):
                w *= .05
        weights[card] = w
    return weights


def rank_mass(weighted):
    total = sum(weighted.values())
    if total <= 0:
        raise ValueError("Missing last-card mass")
    mass = Counter()
    for card,w in weighted.items():
        mass[rank(card)] += w/total
    return {r:round(p,6) for r,p in mass.items()}


class BlockingOpponent(SupportOpponent):
    """The intervening actor knows its hand and that the next seat has one card."""
    delivery = True

    @staticmethod
    def intercept(plan,ordinary,bomb,draw):
        # Plan.choose has already taken any direct finish. Do not reveal
        # the next seat's sampled singleton to this choice.
        if not ordinary:
            return bomb if draw < .86 else None
        if draw < .02:
            return None
        if bomb and draw < .32:
            return bomb
        if draw < (.44 if bomb else .20):
            return min(ordinary,key=lambda m:m.main+plan.split(m))
        return max(ordinary,key=lambda m:m.main)


class DeliveryExchange(Exchange):
    """Only the observer measures whether an actual response prevented an exit."""
    def __init__(self,seat,totals,sizes,opening,partner):
        super().__init__(seat,totals,sizes)
        for key in ("reachable","can_block","answered","blocked","delivered","reclaimed","plain_reclaimed"):
            totals.setdefault(key,0)
        self.middle = SEATS[(SEATS.index(seat)+1)%4]
        self.offer = opening is not None and opening.kind == "SINGLE"
        self.opening = opening
        self.partner = partner
        self.reachable = self.offer and partner > opening.main
        totals["reachable"] += self.reachable
        self.intervened = self.blocked = False
        self.counter = None
        self.started = False

    def observe_menu(self,menu):
        """Measure capability only. Neither actor is told the other's hand."""
        if self.reachable:
            self.totals["can_block"] += any(
                m.tier > 1 or (m.kind=="SINGLE" and m.main>self.opening.main and
                               (m.main>=self.partner or m.bits==menu.hand))
                for m in menu.moves)

    def play(self,actor,move,owner,target,out):
        if self.round == 0 and self.offer:
            if not self.started:
                self.started = True
            elif not self.intervened:
                # If that seat passed, a later answer to our counter is not
                # an interception of the opening single.
                self.intervened = True
                if actor == self.middle:
                    self.totals["answered"] += 1
                    self.blocked = self.reachable and (out or move.tier > 1 or move.main >= self.partner)
                    self.totals["blocked"] += self.blocked
            if actor == self.team[1] and out and self.reachable and not self.blocked:
                self.totals["delivered"] += 1
            elif actor == self.team[0] and self.blocked:
                self.counter = move
        super().play(actor,move,owner,target,out)

    def close(self,actor,out=False):
        if self.round == 0 and actor == self.team[0] and self.counter is not None:
            self.totals["reclaimed"] += 1
            self.totals["plain_reclaimed"] += self.counter.tier == 1
        super().close(actor,out)


class DeliveryBelief:
    def __init__(self,weights):
        self.weights = weights
        self.posterior = {}

    def condition(self,model,allocations,cutoff):
        stock = sum(model.stock)
        mass, adjusted = Counter(), []
        for i,(a,b,w) in enumerate(allocations):
            if i%16 == 0 and perf_counter() >= cutoff:
                raise TimeoutError
            bit = stock ^ a ^ b
            if bit.bit_count() != 1:
                raise ValueError("Partner must have exactly one physical card")
            face = CODES[(bit.bit_length()-1)%len(CODES)]
            value = w*self.weights[face]
            adjusted.append((a,b,value))
            mass[face] += value
        self.posterior = rank_mass(mass)
        return adjusted

    @staticmethod
    def exchange(seat,totals,sizes,move,menu):
        # This is evaluated by the referee, never passed to a rollout player.
        return DeliveryExchange(seat,totals,sizes,move,menu.moves[0].main)


def failed_offer(events,me,owner):
    """A free single followed by partner passing and either rival taking over."""
    if len(events)<4 or owner in (None,me,PARTNER[me]):
        return False
    original,intervening,mate,last = events[-4:]
    if (original.seat != me or mate.seat != PARTNER[me] or mate.response["action"] != "pass"
            or len(original.response.get("cards") or []) != 1
            or not any(e.seat==owner and e.response["action"]=="play" for e in (intervening,last))):
        return False
    return not any(e.response["action"]=="play" for e in events[-7:-4])


def candidates(hand,scored,best,mode,sizes,ceiling):
    ranked = sorted(((m,q) for m,q in scored if isfinite(q)),key=lambda p:-p[1])
    incumbent = next((p for p in ranked if (p[0].response() if p[0] else {"action":"pass"}) == best),None)
    if not incumbent:
        return []
    first,high = incumbent
    whole = mask(hand)
    groups = {m.bits for m,q in ranked if m}
    if first and (first.bits == whole or (mode=="offer" and whole-first.bits in groups)):
        return []
    if mode=="offer" and (not first or first.tier > 1):
        return []
    preserved = whole-first.bits if first else whole
    reserve = max((m for m,q in ranked if m and m.tier > 1 and contains(preserved,m.bits)),
                  key=lambda m:(m.tier,m.n,m.main,m.suit),default=None)
    freq = Counter(map(rank,hand))
    opts = [incumbent]
    def add(item):
        if item and len(opts)<4 and not any(m and item[0].kind==m.kind and item[0].main==m.main
                                           and item[0].n==m.n for m,q in opts):
            opts.append(item)
    singles,groups_out,bombs = [],[],[]
    for move,q in ranked:
        if not move or move==first or move.bits==whole:
            continue
        if move.tier>1:
            if mode=="recover" and (len(hand)-move.n <= 12 or min(sizes)<=3):
                bombs.append((move,q))
            continue
        if reserve and not contains(whole-move.bits,reserve.bits):
            continue
        if move.kind=="SINGLE":
            if min(sizes)==1 and move.main<ceiling:
                continue
            if mode=="offer" and (move.wild_used or freq[rank(move.cards[0])]!=1
                                  or first.n>=5 and contains(first.bits,move.bits)):
                continue
            singles.append((move,q))
        elif mode=="offer" and first.n==1 and move.n not in sizes and not move.wild_used:
            groups_out.append((move,q))
    if mode == "offer":
        if singles:
            add(min(singles,key=lambda p:p[0].main))
        if groups_out:
            add(groups_out[0])
        if singles:
            add(singles[0])
            add(max(singles,key=lambda p:p[0].main))
    else:
        if singles:
            add(min(singles,key=lambda p:p[0].main))
            add(max(singles,key=lambda p:p[0].main))
        if bombs:
            add(bombs[0])
        if singles:
            add(singles[0])
    return opts


_METRICS = ("head","points","against","swept","control","enemy_exit","single_exit",
            "continuation","partner_first","bomb_cut","reachable","can_block","answered","blocked",
            "delivered","reclaimed","plain_reclaimed")


def _judge(mode, a, b, n, move, gap, verify=False, original=None):
    head = b["head"]-a["head"]
    gain = b["control"]-a["control"]
    sent = b["delivered"]-a["delivered"]
    if b["enemy_exit"]>a["enemy_exit"] or b["single_exit"]>a["single_exit"]:
        return "exit_risk"
    if head<0 or b["points"]<a["points"] or b["swept"]>a["swept"]+1:
        return "head_or_points"
    if mode=="recover":
        # When both replies keep the lead, value the reserve that can
        # protect the next trick. Do not trade control or heads to keep it.
        if (original and original.tier>1 and move.tier==1 and gain>=0
                and b["continuation"]>=a["continuation"] and b["against"]<=a["against"]
                and b["swept"]<=a["swept"] and b["control"]>=ceil(.7*n)
                and (verify or b["points"]-a["points"]>=ceil(.10*n))):
            return None
        if (gain>=0 and head>0 and b["continuation"]-a["continuation"]>=ceil(.20*n)
                and b["against"]<=a["against"] and b["points"]>a["points"]):
            return None
        if gain < 0 or (not verify and gain < ceil(.12*n) and head < ceil(.15*n)):
            return "no_recovery"
        if move.tier>1 and (head<=0 or b["continuation"]<a["continuation"]):
            return "reserve"
    elif move.n == 1:
        # Reward a real exit, never just leading below the partner's rank.
        # A denied offer with no way back needs a stronger improvement.
        exposed = b["blocked"]-b["reclaimed"]-a["blocked"]+a["reclaimed"]
        if exposed > ceil(.08*n) and sent <= exposed:
            return "intercepted"
        if head == 0 and b["partner_first"] < a["partner_first"]:
            return "no_delivery"
        if not verify and sent < ceil(.08*n) and head < ceil(.16*n):
            return "no_delivery"
        if verify and sent<0 and head==0:
            return "no_delivery"
    elif head <= 0 or gain < 0:
        return "weak_delay"
    if verify:
        return None
    value = (head+.36*gain+.50*sent+.10*(b["points"]-a["points"]))/n
    if value < .075+.16*max(0.,gap):
        return "q_cost"
    return None


def _evaluate(options,result,mode,verify):
    rows = []
    n = result["samples"]
    original = result["outcomes"][0]
    for i,((move,q),out) in enumerate(zip(options,result["outcomes"],strict=True)):
        reason = (_judge(mode,original,out,n,move,options[0][1]-q,verify,options[0][0])
                  if i else "incumbent")
        row = dict(action=move.response() if move else {"action":"pass"}, q=round(q,5),
                   reason=reason or "supported",**{k:out[k] for k in _METRICS})
        if move and move.kind=="SINGLE":
            row.update(reach_rate=round(out["reachable"]/n,5),
                       capacity_given_reach=(round(out["can_block"]/out["reachable"],5)
                                             if out["reachable"] else None),
                       block_given_capacity=(round(out["blocked"]/out["can_block"],5)
                                             if out["can_block"] else None),
                       block_given_reach=(round(out["blocked"]/out["reachable"],5)
                                          if out["reachable"] else None),
                       delivery_rate=round(out["delivered"]/n,5),
                       regain_given_block=(round(out["reclaimed"]/out["blocked"],5)
                                           if out["blocked"] else None))
        rows.append(row)
    return rows


def review_delivery(req, events, scored, best, deadline, search_stop, choices, profile, opponent, trace=None):
    """Rank only complete paired trials inside the existing shared search budget."""
    stop = min(search_stop,deadline-RESERVE_SECONDS)
    if (req.get("finished") or req["stage"]=="CHECK" or len(events)!=req["seq"]-1 or
            len(events)<4 or stop-monotonic()<MIN_SECONDS or len(req["hand"])<2):
        return None
    me = req["seat"]
    mate = PARTNER[me]
    if sum(len(e.response.get("cards") or ()) for e in events if e.seat==mate)!=26:
        return None
    target,owner = table_target(req["current_trick"])
    if target is not None and not failed_offer(events,me,owner):
        return None
    position = public_remainder(req,events)
    if position is None:
        return None
    counts,pool = position
    mode = "recover" if target else "offer"
    sizes = [counts[s] for s in SEATS if s not in (me,mate)]
    started = perf_counter()
    info = dict(mode=mode,original=best,selected=best,reason="no_candidate",
                changed=False,applied=False,partner_left=1)
    if target:
        info["cut_by"] = owner
        info["middle_played"] = events[-3].response["action"]=="play"
    if trace is not None:
        trace["delivery"] = info
    try:
        weights = last_card_weights(req,events,pool,stop)
        info["last_rank"] = rank_mass({c:w*pool[c] for c,w in weights.items()})
        ceiling = max(map(strength,weights))
        options = candidates(req["hand"],scored,best,mode,sizes,ceiling)
        if not options:
            return None
        if mode=="recover":
            # Be willing to use a reserve when it opens a short route or
            # a rival is about to finish. A lost offer alone is not enough.
            options = options[:1]+[(m,q) for m,q in options[1:] if m.tier==1 or
                                   min(sizes)<=3 or _short_tail(req["hand"],m,stop)]
        if len(options)==1 and (mode=="recover" or not options[0][0] or options[0][0].n!=1):
            return None
        total = sum(counts.values())
        n = 40 if total<=24 else 28 if total<=40 else 16 if total<=56 else 8
        if stop-monotonic()<MIN_SECONDS:
            raise TimeoutError
        belief = DeliveryBelief(weights)
        risk = make_risk(choices,req,counts,pool,events,profile,perf_counter()+stop-monotonic())
        policy = BlockingOpponent(opponent,req)

        def compare(batch,size,verify=False):
            result = simulate(req,risk,[m for m,q in batch],stop,size,stress=verify,
                              team_model=policy,delivery=belief)
            if (result["samples"] != size or len(result["outcomes"])!=len(batch)
                    or monotonic()>=stop):
                raise TimeoutError
            return _evaluate(batch,result,mode,verify)

        rows = compare(options,n)
        info.update(samples=n,candidates=rows,posterior=belief.posterior)
        accepted = [i for i,r in enumerate(rows) if r["reason"]=="supported"]
        if not accepted:
            info["reason"] = rows[1]["reason"] if len(rows)>1 else "no_candidate"
            return None
        idx = max(accepted,key=lambda i:(rows[i]["head"],rows[i]["delivered"],rows[i]["control"]))
        if stop-monotonic()<.015:
            raise TimeoutError
        k = min(16,n)
        a,b = compare([options[0],options[idx]],k,True)
        info["verification"] = dict(samples=k,candidates=[a,b])
        # If head is tied, a resource-saving reply must improve the
        # expected team score and retain control under both policies.
        save = bool(mode=="recover" and options[0][0] and options[0][0].tier>1
                    and options[idx][0].tier==1 and rows[idx]["points"]>rows[0]["points"]
                    and rows[idx]["control"]>=rows[0]["control"]
                    and rows[idx]["continuation"]>=rows[0]["continuation"]
                    and b["points"]>=a["points"] and b["control"]>=a["control"]
                    and b["continuation"]>=a["continuation"])
        if b["reason"]!="supported" or (not save and b["head"]==a["head"]
                                        and rows[idx]["head"]<=rows[0]["head"]):
            info["reason"] = "sensitive"
            return None
        if monotonic()>=stop:
            raise TimeoutError
        info.update(changed=True,selected=rows[idx]["action"],reason="supported",
                    saved_bomb=save)
        return info["selected"]
    except TimeoutError:
        info["reason"] = "budget"
        return None
    finally:
        info["elapsed_ms"] = round((perf_counter()-started)*1000,2)
