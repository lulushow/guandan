"""Evaluate a return after an interrupted single by paired team-first outcomes."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import ceil, comb, isfinite, prod, sqrt
from random import Random
from time import monotonic, perf_counter

from chain_risk import can_follow_plain
from head_rollout import cards
from mc_rollout import simulate
from rules import RANKS, WINDOW, contains, generate, mask, rank


# K-or-higher intercepts in six fixed local archives. See recovery_prior.py.
# The correction is relative to the uniform physical population, not the
# already reweighted belief. Four-card bomb retention is modeled separately.
EXIT_ODDS = {2:3.267720,3:6.638358,5:9.656457}
FIVE_RATE = .186362


@lru_cache(maxsize=32)
def finish_templates(size,wild):
    """Rank multisets for a free lead. Each physical hand counts only once."""
    specs = [(r,)*size for r in (RANKS if size<=2 else RANKS[:13])]
    if size==4:
        specs.append(("BJ","BJ","RJ","RJ"))
    if size==5:
        specs.extend((a,a,a,b,b) for a in RANKS[:13] for b in RANKS if a!=b)
    for length,copies in ((5,1),(3,2),(2,3)):
        if size==length*copies:
            specs.extend(WINDOW[i:i+length]*copies for i in range(len(WINDOW)-length+1))
    patterns = set()
    for spec in specs:
        possible = [i for i,r in enumerate(spec) if r not in ("BJ","RJ")]
        for holes in combinations(possible,wild):
            ranks = Counter(r for i,r in enumerate(spec) if i not in holes)
            patterns.add(tuple(sorted(ranks.items())))
    return tuple(sorted(patterns))


def _bucket(face):
    return face if face=="H2" else rank(face)


def finish_population(stock,size):
    buckets = defaultdict(list)
    for bit in stock:
        buckets[_bucket(cards(bit)[0])].append(bit)
    patterns = {}
    for w in range(min(size,len(buckets["H2"]))+1):
        for spec in finish_templates(size,w):
            key = tuple(sorted((*spec,("H2",w)))) if w else spec
            ways = prod(comb(len(buckets[r]),n) for r,n in key)
            if ways:
                patterns[key] = ways
    return buckets,patterns


def _exit_rate(size,uniform):
    if not 0 < uniform < 1:
        return uniform
    adjusted = uniform*EXIT_ODDS[size]
    adjusted /= 1.-uniform+adjusted
    # A selected five-card tail is often a full house or a straight. Pool
    # its sparse conditional estimate with the observed shrinkage estimate.
    return max(uniform,(adjusted+FIVE_RATE)/2) if size==5 else adjusted


def condition_exit(risk,belief,target,owner,info):
    """Add joint deals where the interceptor can clear if given a free lead."""
    index = risk.enemies.index(owner)
    size = risk.sizes[index]
    if target.kind!="SINGLE" or target.main<13 or size not in EXIT_ODDS:
        return
    buckets,patterns = finish_population(risk.stock,size)
    uniform = sum(patterns.values())/comb(len(risk.stock),size)
    estimate = _exit_rate(size,uniform)
    info["owner_exit"] = dict(left=size,uniform=round(uniform,6),estimate=round(estimate,6))
    if not patterns:
        return
    stock = sum(risk.stock)
    base = belief.joint
    mass = sum(w for a,b,w in base)
    def finishes(deal):
        signature = tuple(sorted(Counter(map(_bucket,cards(deal[index]))).items()))
        return signature in patterns
    current = sum(d[2] for d in base if finishes(d))/mass
    info["owner_exit"].update(before=round(current,6),after=round(max(current,estimate),6))
    if current>=estimate:
        return
    # Add only missing mass. The other rival and the partner get disjoint
    # subsets of the remaining stock, never the opener's private cards.
    rng = Random(stock ^ (size<<112) ^ (index<<124))
    proposals = []
    for spec in rng.choices(tuple(patterns),weights=tuple(patterns.values()),k=48):
        if perf_counter()>=risk.cutoff:
            raise TimeoutError
        held = sum(sum(rng.sample(buckets[r],n)) for r,n in spec)
        remaining = [bit for bit in risk.stock if not bit&held]
        mate = rng.choice(remaining)
        other = stock ^ held ^ mate
        a,b = (other,held) if index else (held,other)
        w = risk.belief.weight({owner:held,risk.enemies[1-index]:other,risk.mate:mate})
        proposals.append((a,b,w*belief.weights[cards(mate)[0]]))
    fraction = (estimate-current)/(1.-current)
    scale = fraction*mass/sum(w for a,b,w in proposals)
    joint = [(a,b,w*(1.-fraction)) for a,b,w in base if fraction<1.]
    joint.extend((a,b,w*scale) for a,b,w in proposals)
    posterior = Counter()
    for a,b,w in joint:
        posterior[rank(cards(stock^a^b)[0])] += w/mass
    belief.joint = joint
    belief.posterior = {r:round(p,6) for r,p in posterior.items()}


def with_pass(options,scored,sizes):
    """Only consider a legal pass on a costly incumbent, outside short-seat guards."""
    if (not options or len(options)>=4 or min(sizes)<=3 or
            not options[0][0] or (options[0][0].tier==1 and options[0][0].main<15)):
        return options
    skip = next(((m,q) for m,q in scored if m is None and isfinite(q)),None)
    return options+[skip] if skip else options


def plan_leads(hand,options,routes,joint,stop):
    """Pick one public two-play exit order per root, shared across all deals."""
    if not any(r["tail_turns"]==2 for r in routes):
        return [None]*len(options)
    legal = generate(hand,stop)
    groups = {m.bits for m in legal}
    whole = mask(hand)
    cache = {}
    def pressure(move):
        key = move.kind,move.tier,move.main,move.n,move.suit
        if key not in cache:
            risk = 0.
            if move.tier==1:
                for i,(a,b,w) in enumerate(joint):
                    if i%32==0 and monotonic()>=stop:
                        raise TimeoutError
                    if can_follow_plain(a,move) or can_follow_plain(b,move):
                        risk += w
            # All ordinary shapes face the same set of bombs. A bomb lead
            # is at least as strong and never has an ordinary counter.
            cache[key] = (move.tier==1,risk,-move.tier,-move.n,-move.main)
        return cache[key]
    plans = []
    for (move,_),route in zip(options,routes,strict=True):
        lead = None
        if route["tail_turns"]==2:
            rest = whole-move.bits
            candidates = (m for m in legal if contains(rest,m.bits) and rest-m.bits in groups)
            lead = min(candidates,key=pressure,default=None)
            if lead:
                route["next_lead"] = lead.response()
        plans.append(lead)
    if monotonic()>=stop:
        raise TimeoutError
    return plans


_METRICS = ("head","head_gained","head_lost","control","control_gained","control_lost",
            "control_head_gained","control_head_lost","control_no_head","head_after_control",
            "points","against","swept","enemy_exit","single_exit","continuation","partner_first",
            "bomb_cut","attempted_return","returned","ordinary_return","used_reserve")


def judge(root,move,a,b,n,shortest,verify):
    """A trick won only matters to this comparison through the eventual finish."""
    gained,lost = b["head_gained"],b["head_lost"]
    edge = gained-lost
    net = b["points"]-b["against"]-a["points"]+a["against"]
    spent = move is not None and (move.tier>1 or move.main>=16)
    tail = b["tail_turns"]
    secured = (tail and b["control"]>=ceil(.8*n) and b["continuation"]>=ceil(.65*n))
    preserve = bool(root and root.tier>1 and move and move.tier==1)
    if b["enemy_exit"]>a["enemy_exit"] or b["single_exit"]>a["single_exit"]:
        return "exit_risk"
    if b["control_head_lost"]>b["control_head_gained"] and edge<=0:
        return "control_trap"
    if edge<0 or b["swept"]>a["swept"]+1 or net<0:
        return "head_or_points"
    if spent and not tail and shortest<=3 and b["continuation"]<ceil(.4*n):
        if edge<ceil(.15*n):
            return "exposed_tail"
    # A nominal two-play exit is useless if the bomb usually gets beaten.
    # Retain the reserve unless the paired result is decisive in this regime.
    if (move and move.tier>1 and b["bomb_cut"]*2>=n and b["control"]*2<n and
            (edge<ceil(.20*n) or gained<3*lost)):
        return "fragile_counter"
    if preserve and lost==0 and b["control"]>=a["control"] and b["continuation"]>=a["continuation"]:
        if verify or b["points"]>a["points"]:
            return "supported"
    if verify:
        return "supported" if edge>0 or (not lost and net>=0) else "uncertain_head"
    # Shrink a small lead when many paired outcomes move in both directions.
    # A high control rate alone cannot overcome a zero or negative head gain.
    margin = .5*sqrt(gained+lost)
    if move is None:
        margin += .08*n
    elif spent and not secured:
        margin += .075*n
    if edge<=margin or b["control_head_lost"]>b["control_head_gained"]:
        return "uncertain_head"
    return "supported"


def guard_pass(rows,n):
    """Declining must beat the strongest playable candidate, not only the root."""
    skip = next((r for r in rows[1:] if r["action"]["action"]=="pass"),None)
    if not skip or skip["reason"]!="supported":
        return
    rival = max((r for r in rows if r["action"]["action"]=="play"),
                key=lambda r:(r["head"],r["points"]-r["against"]))
    if (skip["head"]-rival["head"]<ceil(.08*n) or
            skip["points"]-skip["against"]<rival["points"]-rival["against"]):
        skip["reason"]="pass_margin"


def compare_returns(req,risk,belief,policy,options,routes,stop,samples,info):
    plans = plan_leads(req["hand"],options,routes,belief.joint,stop)

    def compare(indices,n,verify=False):
        moves = [options[i][0] for i in indices]
        leads = [plans[i] for i in indices]
        sim = simulate(req,risk,moves,stop,n,stress=verify,team_model=policy,
                       delivery=belief,recovery_leads=leads)
        if (monotonic()>=stop or sim["samples"]!=n or len(sim["outcomes"])!=len(indices)):
            raise TimeoutError
        rows = []
        for i,stats in zip(indices,sim["outcomes"],strict=True):
            move,q = options[i]
            row = {k:stats[k] for k in _METRICS}
            row.update(routes[i])
            row.update(action=move.response() if move else {"action":"pass"},q=round(q,5),
                       head_rate=round(row["head"]/n,6),head_delta=round((row["head_gained"]-row["head_lost"])/n,6))
            row["reason"] = (judge(moves[0],move,rows[0],row,n,min(risk.sizes),verify)
                             if rows else "incumbent")
            rows.append(row)
        guard_pass(rows,n)
        return dict(samples=n,unique_deals=sim["unique_deals"],candidates=rows)

    info.update(compare(range(len(options)),samples))
    rows = info["candidates"]
    approved = [i for i,r in enumerate(rows) if r["reason"]=="supported"]
    if not approved:
        info["reason"] = rows[1]["reason"]
        return None
    idx = max(approved,key=lambda i:(rows[i]["head"],-rows[i]["head_lost"],
              rows[i]["points"]-rows[i]["against"],rows[i]["q"]))
    if stop-monotonic()<.015:
        raise TimeoutError
    check = compare([0,idx],min(samples,24),True)
    info["verification"] = check
    a,b = check["candidates"]
    root,move = options[0][0],options[idx][0]
    save = bool(root and root.tier>1 and move and move.tier==1
                and rows[idx]["points"]>rows[0]["points"] and b["points"]>=a["points"]
                and rows[idx]["head_lost"]==b["head_lost"]==0)
    if b["reason"]!="supported" or (b["head"]==a["head"] and
            rows[idx]["head"]-rows[0]["head"]<ceil(.10*samples) and not save):
        info["reason"]="sensitive"
        return None
    if monotonic()>=stop:
        raise TimeoutError
    info.update(selected=rows[idx]["action"],changed=True,reason="supported",saved_bomb=save)
    return info["selected"]
