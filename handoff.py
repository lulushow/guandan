"""One-card partner inference and action comparisons using only public information."""
from collections import Counter, defaultdict
from math import ceil, exp
from random import Random
from time import monotonic, perf_counter

from bomb_belief import retained_allocations
from chain_risk import make_risk
from counter_model import _strongest
from delivery import (BlockingOpponent, DeliveryBelief, DeliveryExchange, _evaluate, candidates,
                      failed_offer, last_card_weights, rank_mass)
from endgame import public_remainder
from head_rollout import cards
from mc_rollout import simulate
from mc_search import MIN_SECONDS, RESERVE_SECONDS
from recovery import compare_returns, condition_exit, with_pass
from rules import CODES, PARTNER, SEATS, contains, generate, mask, strength, table_target


# Regularized conditional rank model. The offline fit only uses completed self-play.
COEFFICIENTS = (.999468,.257683,.491039,.104547,1.231674,.577032,.286356)


def last_single(events,mate):
    for i in range(len(events)-1,-1,-1):
        e = events[i]
        if e.seat != mate or e.response["action"]!="play":
            continue
        if len(e.response["cards"])!=1:
            break
        led = not any(t.response["action"]=="play" for t in events[max(0,i-3):i])
        return strength(e.response["cards"][0]),led
    return None,False


def last_features(card,context):
    previous,led = context
    r = strength(card)
    return (r==17,r==16,r==15,r in (13,14),
            led and r>previous,not led and r==previous,
            previous is not None and not led and r>previous)


def _adjusted(req,events,base):
    context = last_single(events,PARTNER[req["seat"]])
    return {c:w*exp(sum(b for b,x in zip(COEFFICIENTS,last_features(c,context)) if x))
            for c,w in base.items()}


def last_weights(req,events,pool,deadline=float("inf")):
    return _adjusted(req,events,last_card_weights(req,events,pool,deadline))


def _probabilities(low,high,bomb,finishes):
    """Pass, bomb, low and high probabilities from the acting seat's menu."""
    if finishes:
        return (0.,1.,0.,0.) if bomb else (0.,0.,0.,1.)
    if high is None:
        return (.14,.86,0.,0.) if bomb else (1.,0.,0.,0.)
    # Players are more likely to keep a joker than a high ordinary card.
    use = (.22 if high>=16 else .34) if bomb else 0.
    ordinary = .98-use
    # Shrink cheap replies toward a second policy which protects the
    # threatened seat with its highest single. Both use only this menu.
    hold = (.18 if high>=16 else .09) if high!=low else 0.
    return .02,use,ordinary*hold,ordinary*(1.-hold)


def _replies(levels,lead):
    """When saving a joker, block with the highest available non-joker."""
    replies = [r for r in levels if r>lead]
    if not replies:
        return None,None
    high = max(replies)
    low = min(replies)
    if high>=16:
        low = max((r for r in replies if r<16),default=low)
    return low,high


class MiddleSeat(BlockingOpponent):
    @staticmethod
    def intercept(plan,ordinary,bomb,draw):
        # Plan has already taken a legal finish. No access to the receiver.
        by_rank = {m.main:m for m in ordinary}
        low,high = _replies(by_rank,0)
        skip,use,cheap,_ = _probabilities(low,high,bool(bomb),False)
        if draw < skip:
            return None
        if draw < skip+use:
            return bomb
        return by_rank.get(low if draw < skip+use+cheap else high)


def _face(bit):
    if bit.bit_count()!=1:
        raise ValueError("Exactly one unseen partner card required")
    return CODES[(bit.bit_length()-1)%len(CODES)]


class StratifiedBelief(DeliveryBelief):
    """Combine the rank prior with the public likelihood of the enemy hands."""
    def __init__(self,weights,recover=False,base=None):
        super().__init__(weights)
        self.recover = recover
        self.base = base

    def exchange(self,seat,totals,sizes,move,menu):
        # A reply to an existing trick is not a fresh lead to the partner.
        return CounterTrace(seat,totals,sizes,None if self.recover else move,menu.moves[0].main)

    def condition(self,model,allocations,cutoff):
        if getattr(self,"model",None) is model:
            return self.joint
        stock = sum(model.stock)
        prior, groups, evidence = defaultdict(list),defaultdict(list),Counter()
        for bit in model.stock:
            face = _face(bit)
            prior[strength(face)].append(bit)
        for i,(a,b,w) in enumerate(allocations):
            if i%16==0 and perf_counter()>=cutoff:
                raise TimeoutError
            face = _face(stock^a^b)
            power = strength(face)
            groups[power].append((a,b,w*self.weights[face]))
            if self.base:
                evidence[power] += w*self.base[face]
        joint, mass = [],Counter()
        # Shrink the empirical marginal, not individual hand samples. Both
        # components share valid physical deals. Sparse ranks retain support.
        prior_total = sum(self.weights[_face(bit)] for bit in model.stock)
        observed = sum(evidence.values())
        for power,bits in sorted(prior.items()):
            if perf_counter()>=cutoff:
                raise TimeoutError
            section = groups[power]
            if not section:
                # Complete missing rare ranks without putting the same physical
                # card in two seats. Preserve all three public hand sizes.
                rng = Random(stock ^ (power<<120))
                for _ in range(8):
                    last = rng.choice(bits)
                    rest = [v for v in model.stock if v!=last]
                    rng.shuffle(rest)
                    a = sum(rest[:model.sizes[0]])
                    b = stock^last^a
                    w = model.belief.weight(dict(zip((*model.enemies,model.mate),(a,b,last))))
                    section.append((a,b,w*self.weights[_face(last)]))
            weight = sum(self.weights[_face(bit)] for bit in bits)
            if observed:
                weight = (2.*weight + prior_total*evidence[power]/observed)/3.
            scale = weight/sum(w for a,b,w in section)
            mass[_face(bits[0])] += weight
            joint.extend((a,b,w*scale) for a,b,w in section)
        self.posterior = rank_mass(mass)
        self.joint = joint
        self.model = model
        return joint


def _integrate(risk,belief,moves,cutoff,calibrate=True):
    """Average the response law over all joint deals before sampling long games."""
    if risk.allocations is None:
        risk.scenarios()
    draws = (retained_allocations(risk,cutoff)
             if calibrate and not getattr(risk, "settings", None) else risk.allocations)
    joint = belief.condition(risk,draws,cutoff)
    leads = sorted({m.main for m in moves if m and m.kind=="SINGLE"})
    if not leads:
        return {}
    stock = sum(risk.stock)
    scores = {v:Counter() for v in leads}
    total = 0.
    for i,deal in enumerate(joint):
        if i%8==0 and perf_counter()>=cutoff:
            raise TimeoutError
        a,b,w = deal
        middle = deal[risk.first]
        mate = strength(_face(stock^a^b))
        levels = {strength(c) for c in cards(middle)}
        bomb = _strongest(middle)
        has = bomb[0]>1
        size = middle.bit_count()
        closing = has and size==bomb[1]
        total += w
        for lead,row in scores.items():
            low,high = _replies(levels,lead)
            finish = closing or (size==1 and high is not None)
            skip,use,cheap,strong = _probabilities(low,high,has,finish)
            row["answered"] += w*(1.-skip)
            if mate<=lead:
                continue
            row["reachable"] += w
            if has or finish or (high and high>=mate):
                row["can_block"] += w
            block = 1. if finish else (use + (cheap if low and low>=mate else 0.)
                                       + (strong if high and high>=mate else 0.))
            row["blocked"] += w*block
            row["delivered"] += w*(1.-block)
    return {k:{name:row[name]/total for name in
               ("reachable","answered","can_block","blocked","delivered")} for k,row in scores.items()}


def forecast(req,events,move,risk,opponent):
    """Offline evaluation of exactly the live opening forecast."""
    counts,pool = public_remainder(req,events)
    if counts[PARTNER[req["seat"]]]!=1 or move.kind!="SINGLE":
        raise ValueError("Expected a single to a one-card partner")
    base = last_card_weights(req,events,pool)
    belief = StratifiedBelief(_adjusted(req,events,base),base=base)
    row = _integrate(risk,belief,[move],float("inf"),
                     req["stage"]=="DEBUG" and opponent.calibrate_bombs)[move.main]
    return dict(posterior=belief.posterior,**row)


class CounterTrace(DeliveryExchange):
    """Follow the entire opening contest, even when partner could not beat the lead."""
    def __init__(self,*args):
        super().__init__(*args)
        self.replied = self.spent = False
        for key in ("attempted_return","returned","ordinary_return","used_reserve"):
            self.totals.setdefault(key,0)

    def play(self,actor,move,owner,target,out):
        if self.round==0 and actor==self.team[0] and owner is not None and owner not in self.team:
            if not self.replied:
                self.totals["attempted_return"] += 1
            self.replied = True
            if move.tier>1 and not self.spent:
                self.spent = True
                self.totals["used_reserve"] += 1
        super().play(actor,move,owner,target,out)

    def close(self,actor,out=False):
        if self.round==0 and self.replied and actor==self.team[0]:
            self.totals["returned"] += 1
            self.totals["ordinary_return"] += not self.spent
        super().close(actor,out)


def _routes(hand,options,mode,pool,stop):
    """Legal immediate replies or a compact exit after retaking the lead."""
    groups = set()
    if mode=="recover":
        groups = {m.bits for m in generate(hand,stop)}
    state = mask(hand)
    highest = max(strength(c) for c,n in pool.items() if n)
    rows = []
    for move,q in options:
        if monotonic()>=stop:
            raise TimeoutError
        turns = None
        if move and mode=="recover":
            tail = state-move.bits
            if tail in groups:
                turns = 1
            elif len(hand)-move.n<=12 and any(contains(tail,x) and tail-x in groups for x in groups):
                turns = 2
        rows.append(dict(tail_turns=turns,ordinary_stop=bool(move and move.kind=="SINGLE"
                         and move.main>=highest)))
    return rows


def _guard(mode,a,b,n,move,gap,root,verify=False):
    head = b["head"]-a["head"]
    gain = b["control"]-a["control"]
    net = b["points"]-a["points"]+a["against"]-b["against"]
    if b["enemy_exit"]>a["enemy_exit"] or b["single_exit"]>a["single_exit"]:
        return "exit_risk"
    if head<0 or b["swept"]>a["swept"]+1 or net<0:
        return "head_or_points"
    keep = root and root.tier>1 and move.tier==1
    chain = b["continuation"]-a["continuation"]
    if mode=="recover":
        # A second, deliberately different policy must confirm the direction
        # of a strong retake. Do not demand the primary effect size twice.
        if (verify and head>0 and gain>0 and chain>0 and net>0 and
                b["control"]>=ceil(.75*n) and b["points"]>=a["points"]-1):
            return None
        if gain<0 or b["points"]<a["points"] or (move.tier>1 and head==0 and chain<=0):
            return "no_recovery"
        if move.tier>1 and (chain<0 or (not b["tail_turns"] and head<ceil(.18*n))):
            return "reserve"
        if keep and chain>=0 and b["control"]>=ceil(.70*n) and (net>=1 or verify):
            return None
        if not verify and gain<ceil(.10*n) and chain<ceil(.16*n) and head<ceil(.10*n):
            return "no_recovery"
    else:
        # Control includes a partner exit. Do not count the same successful
        # handoff again as compensation for losing a protected trick.
        if gain <= -ceil(.15*n) and head < ceil(.10*n):
            return "lost_control"
        if b["points"]<a["points"] and head<ceil(.12*n):
            return "head_or_points"
        if verify:
            return None
        if move.n==1:
            before = a.get("forecast",{})
            after = b["forecast"]
            sent = after["delivered"]-before.get("delivered",0.)
            exposed = after["blocked"]-before.get("blocked",0.)
            back = (b["reclaimed"]-a["reclaimed"])/n
            if exposed-back>.12 and sent<exposed-back and head<ceil(.14*n):
                return "intercepted"
            if sent<.06 and head<ceil(.12*n) and gain<ceil(.20*n):
                return "no_delivery"
            if head==0 and (sent<=0 or b["partner_first"]<a["partner_first"]):
                return "no_delivery"
        elif gain<0 or head<=0:
            return "weak_delay"
    if verify:
        return None
    score = (head+.32*gain+.10*net+.10*chain)/n
    if mode=="offer" and move.n==1:
        score += .40*sent + .15*(b["returned"]-a["returned"])/n
    if score<.075+.15*max(0.,gap):
        return "q_cost"
    return None


def _rows(batch,simulation,mode,routes,estimates,verify=False):
    rows = _evaluate(batch,simulation,mode,verify)
    for i,(row,stats,(move,q)) in enumerate(zip(rows,simulation["outcomes"],batch,strict=True)):
        row.update(routes[i])
        for key in ("attempted_return","returned","ordinary_return","used_reserve"):
            row[key] = stats[key]
        if mode=="offer" and not verify and move and move.kind=="SINGLE":
            row["forecast"] = {k:round(v,6) for k,v in estimates[move.main].items()}
        if i:
            row["reason"] = _guard(mode,rows[0],row,simulation["samples"],move,
                                  batch[0][1]-q,batch[0][0],verify) or "supported"
    return rows


def review_handoff(req,events,scored,best,deadline,search_stop,choices,profile,opponent,trace=None,
                   *,optimize_recovery=True):
    """Replace the previous delivery comparison, sharing its deadline and protections."""
    stop = min(search_stop,deadline-RESERVE_SECONDS)
    if (req.get("finished") or req["stage"]=="CHECK" or len(events)!=req["seq"]-1 or
            len(events)<4 or stop-monotonic()<MIN_SECONDS or len(req["hand"])<2):
        return None
    me = req["seat"]
    mate = PARTNER[me]
    if sum(len(e.response.get("cards") or ()) for e in events if e.seat==mate)!=26:
        return None
    target,owner = table_target(req["current_trick"])
    if target and not failed_offer(events,me,owner):
        return None
    position = public_remainder(req,events)
    if not position:
        return None
    counts,pool = position
    mode = "recover" if target else "offer"
    sizes = [counts[s] for s in SEATS if s not in (me,mate)]
    started = perf_counter()
    info = dict(mode=mode,original=best,selected=best,reason="no_candidate",
                changed=False,applied=False,partner_left=1)
    if trace is not None:
        trace["handoff"] = info
    try:
        base = last_card_weights(req,events,pool,stop)
        weights = _adjusted(req,events,base)
        info["last_rank"] = rank_mass({c:w*pool[c] for c,w in weights.items()})
        options = candidates(req["hand"],scored,best,mode,sizes,max(map(strength,weights)))
        if mode=="recover":
            info.update(cut_by=owner,middle_played=events[-3].response["action"]=="play")
            if optimize_recovery:
                info["recovery_policy"] = "paired_head"
                options = with_pass(options,scored,sizes)
        if len(options)<2 and (not options or mode=="recover" or options[0][0].n!=1):
            return None
        routes = _routes(req["hand"],options,mode,pool,stop)
        if stop-monotonic()<.025:
            raise TimeoutError
        total = sum(counts.values())
        n = 40 if total<=24 else 28 if total<=40 else 16 if total<=56 else 8
        risk = make_risk(choices,req,counts,pool,events,profile,perf_counter()+stop-monotonic())
        belief = StratifiedBelief(weights,recover=mode=="recover",base=base)
        policy = MiddleSeat(opponent,req)
        leads = [m for m,q in options] if mode=="offer" else []
        estimates = _integrate(risk,belief,leads,risk.cutoff,policy.active)
        if monotonic()>=stop:
            raise TimeoutError
        if mode=="recover" and optimize_recovery:
            condition_exit(risk,belief,target,owner,info)
            info["posterior"] = belief.posterior
            return compare_returns(req,risk,belief,policy,options,routes,stop,n+n//2,info)
        info["posterior"] = belief.posterior

        def compare(indices,size,verify=False):
            batch = [options[j] for j in indices]
            result = simulate(req,risk,[m for m,q in batch],stop,size,stress=verify,
                              team_model=policy,delivery=belief)
            if (monotonic()>=stop or result["samples"]!=size or
                    len(result["outcomes"])!=len(batch)):
                raise TimeoutError
            return _rows(batch,result,mode,[routes[j] for j in indices],estimates,verify)

        rows = compare(range(len(options)),n)
        info.update(candidates=rows,samples=n)
        approved = [i for i,r in enumerate(rows) if r["reason"]=="supported"]
        if not approved:
            info["reason"] = rows[1]["reason"] if len(rows)>1 else "no_candidate"
            return None
        idx = max(approved,key=lambda i:(rows[i]["head"],rows[i]["control"],
                                          rows[i]["points"]-rows[i]["against"]))
        if stop-monotonic()<.015:
            raise TimeoutError
        k = min(n,16)
        a,b = compare([0,idx],k,True)
        info["verification"] = dict(samples=k,candidates=[a,b])
        gain = rows[idx]["head"]-rows[0]["head"] + b["head"]-a["head"]
        save = bool(mode=="recover" and options[0][0] and options[0][0].tier>1
                    and options[idx][0].tier==1 and rows[idx]["points"]>rows[0]["points"]
                    and rows[idx]["continuation"]>=rows[0]["continuation"]
                    and b["continuation"]>=a["continuation"])
        if b["reason"]!="supported" or (gain<1 and not save):
            info["reason"]="sensitive"
            return None
        if monotonic()>=stop:
            raise TimeoutError
        info.update(selected=rows[idx]["action"],changed=True,reason="supported",saved_bomb=save)
        return info["selected"]
    except TimeoutError:
        info["reason"]="budget"
        return None
    finally:
        info["elapsed_ms"]=round((perf_counter()-started)*1000,2)
