"""Hindsight diagnostics for two disjoint natural-control archives. No policy fitting."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from mc_rollout import _Menu
from mc_team import Plan
from review.delivery_calibration import feed, rank_brier
from rules import DECK, PARTNER, SEATS, beats, classify, generate, mask, rank, strength

HERE = ROOT / "review"
SOURCES = dict(natural="delivery_v2_initial_calibration", test="delivery_final_calibration")


@lru_cache(maxsize=8192)
def options(hand):
    return generate(hand, variants=None)


def features(card, turns):
    """Each hypothesis uses public moves and the candidate physical singleton."""
    plays = [(i,m,t) for i,(m,t) in enumerate(turns) if m]
    i, last, target = plays[-1]
    prior = plays[-2][1] if len(plays)>1 else None
    power = strength(card)
    suffix = []
    evidence = set()
    for k in range(len(turns)-1,-1,-1):
        move, table = turns[k]
        if move:
            suffix.extend(move.cards)
        if len(suffix)>9:
            break
        possible = options(tuple(sorted(suffix+[card])))
        if any(m.n==len(suffix)+1 and beats(m,table) for m in possible):
            evidence.add("earlier_exit" if k<i else "last_exit" if k==i else "pass_exit")
        if k==i:
            # Could this card have joined a legal alternative to the last play?
            # Do not count swapping two physical copies of a single or a suit.
            for m in possible:
                if m.n<2 or card not in m.cards or not beats(m, table):
                    continue
                if Counter(map(rank,m.cards)) == Counter(map(rank,last.cards)):
                    continue
                evidence.add("last_group")
                if m.n == last.n:
                    evidence.add("same_size_switch")
                if m.n > last.n:
                    evidence.add("larger_group")
        if prior and move is prior:
            # Grouping this singleton with the previous two plays would have
            # left another complete move. Include only legal two-turn finishes.
            all_bits = {m.bits for m in possible}
            whole = mask(suffix+[card])
            if any(card in m.cards and m.n>=2 and beats(m,table) and whole-m.bits in all_bits
                   for m in possible):
                evidence.add("earlier_two_move")
    return dict(high=power>=13, level=power==15, joker=power>=16, big=power==17, small=power==16,
                above=power>last.main, same_rank=rank(card) in set(map(rank,last.cards)),
                prior_rank=bool(prior and rank(card) in set(map(rank,prior.cards))),
                **{k:k in evidence for k in ("earlier_exit","last_exit","pass_exit","last_group",
                                            "larger_group","same_size_switch","earlier_two_move")})


def partner(req, prefix, weighted):
    mate = PARTNER[req["seat"]]
    unseen = Counter(DECK)
    unseen.subtract(req["hand"])
    turns = []
    for seat, move, target in prefix:
        if seat == mate:
            turns.append((move, target))
        if move:
            unseen.subtract(move.cards)
    pool = +unseen
    last, target = next((m,t) for m,t in reversed(turns) if m)
    feats = {c:features(c, turns) for c in pool}
    # Replay the archived V2 prior per physical copy and compare rank mass before
    # evaluating hypothetical earlier exits. Flags below use only public evidence.
    p = {}
    for c,n in pool.items():
        x=feats[c]
        w = 3.5 if x["joker"] else 2. if x["level"] else 1.2 if x["high"] else 1.
        p[c] = n*w*(.03 if x["pass_exit"] else 1.)*(.05 if x["last_exit"] else 1.)
    def ranks(weights):
        mass=Counter()
        for c,w in weights.items():
            mass[rank(c)]+=w/sum(weights.values())
        return mass
    if any(abs(v-weighted.get(r,0))>1.e-6 for r,v in ranks(p).items()):
        raise ValueError("V2 marginal mismatch")
    predicted = {k:sum(p[c]*f[k] for c,f in feats.items())/sum(p.values())
                 for k in next(iter(feats.values()))}
    earlier = ranks({c:w*(.05 if feats[c]["earlier_exit"] else 1.) for c,w in p.items()})
    return dict(n=last.n+1, kind=last.kind, lead=target is None, high_play=last.main>=13,
                predicted=predicted), feats, earlier


class FrozenV2:
    """Recorded V2 intercept cutoffs, for exact integration given the middle seat hand."""
    delivery = True

    @staticmethod
    def intercept(plan, ordinary, bomb, draw):
        if not ordinary:
            return bomb if draw < .86 else None
        if draw < .02:
            return None
        if bomb and draw < .32:
            return bomb
        if draw < (.44 if bomb else .20):
            return min(ordinary,key=lambda m:m.main+plan.split(m))
        return max(ordinary,key=lambda m:m.main)


def middle(state, prefix, path, saved):
    """All true hand features below are offline labels, not forecast inputs."""
    owner = state.seat
    seat = SEATS[(SEATS.index(owner)+1)%4]
    last, = state.hands[PARTNER[owner]]
    cards = state.hands[seat]
    target = classify(path[0]["action"]["cards"])
    a = path[1]["action"]
    reply = classify(a["cards"],a.get("wildcard")) if a["action"]=="play" else None
    menu = _Menu(cards, float("inf"))
    plan = Plan(menu.hand,menu.moves)
    legal = [m for m in menu.moves if beats(m,target)]
    singles = [m for m in legal if m.tier==1]
    highest = max(singles,key=lambda m:m.main,default=None)
    levels = {m.main for m in singles}
    sizes = {s:len(h) for s,h in state.hands.items()}
    sizes[owner] -= 1
    def action(m):
        return dict(passed=m is None, bomb=bool(m and m.tier>1),
                    top=bool(m and m.tier==1 and m.main==highest.main),
                    lower=bool(m and m.tier==1 and m.main<highest.main),
                    blocked=bool(m and strength(last)>target.main and
                                 (m.n==len(cards) or m.tier>1 or m.main>=strength(last))))
    actual = action(reply)
    if actual["blocked"]!=saved["actual"]["blocked"]:
        raise ValueError("Interception label mismatch")
    expected = Counter()
    bounds = (0.,.02,.20,.32,.44,.86,1.)
    for lo,hi in zip(bounds,bounds[1:]):
        decision = plan.choose(seat,target,owner,sizes,FrozenV2(),(lo+hi)/2)
        expected.update({k:v*(hi-lo) for k,v in action(decision).items()})
    recent = [(m,t) for s,m,t in prefix if s==seat and m][-3:]
    rival = [(m,t) for s,m,t in prefix if s in (owner,PARTNER[owner]) and m][-3:]
    def high(history, lead=False):
        return any(m.n==1 and m.main>=13 and (not lead or t is None) for m,t in history)
    return dict(n=len(cards), legal=bool(legal), direct=any(m.n==len(cards) for m in legal),
                choices=len(levels), has_bomb=any(m.tier>1 for m in legal),
                high=bool(highest and highest.main>=13), top_split=bool(highest and plan.split(highest)>0),
                top_close=bool(highest and highest.bits in plan.exits),
                low_close=any(m.bits in plan.exits and m.main<highest.main for m in singles),
                recent_high=high(recent),recent_lead_high=high(recent,True),
                joker=bool(highest and highest.main>=16), level=bool(highest and highest.main==15),
                same_rank_split=bool(highest and plan.width.get(highest.main,1)>1),
                rival_high=high(rival),rival_lead_high=high(rival,True),
                offered_high=target.main>=13, can_block=saved["actual"]["can_block"],
                actual=actual, predicted=expected, public_block=saved["new"]["blocked"])


def extract(record,saved):
    state = feed.ReplayState(feed.deal(record["seed"]))
    prefix, one = [], None
    path = record["baseline_path"]
    for i,t in enumerate(path):
        seat = state.seat
        if (seat,state.seq) != (t["seat"],t["step"]):
            raise ValueError("Invalid replay")
        if i+1 == saved["rank"]["step"]:
            prior = saved["rank"]
            row, feats, earlier = partner(state.request(),prefix,prior["weighted"])
            last, = state.hands[PARTNER[seat]]
            if rank(last) != prior["actual"]:
                raise ValueError("Incorrect last rank")
            row.update(actual=feats[last], v2=rank_brier(prior["weighted"],rank(last)),
                       earlier=rank_brier(earlier,rank(last)))
        if i+1 == saved.get("single",{}).get("step"):
            one = middle(state,prefix,path[i:],saved["single"])
            break
        target = state.target
        state.advance(t["action"])
        prefix.append((seat,state.target if t["action"]["action"]=="play" else None,target))
    return row, one


def metrics(rows):
    if not rows:
        return dict(n=0)
    keys = rows[0]["actual"]
    out = dict(n=len(rows), observed={k:sum(r["actual"][k] for r in rows) for k in keys},
               conditional_v2={k:round(sum(r["predicted"][k] for r in rows),3) for k in keys})
    if "v2" in rows[0]:
        out["brier"] = {k:round(sum(r[k] for r in rows)/len(rows),6) for k in ("v2","earlier")}
    else:
        out["public_block"] = round(sum(r["public_block"] for r in rows),3)
    return out


def summarize(pairs):
    rankrows = [r for r,_ in pairs]
    singles = [s for _,s in pairs if s]
    active = [s for s in singles if s["legal"] and not s["direct"]]
    choice = [s for s in active if s["choices"]>1]
    partner_rows = dict(all=metrics(rankrows))
    for n in range(2,9):
        partner_rows[str(n)] = metrics([r for r in rankrows if r["n"]==n])
    for label, pred in (("bomb",lambda r:r["kind"]=="BOMB"),("single",lambda r:r["n"]==2),
                        ("pair",lambda r:r["n"]==3),("group",lambda r:r["n"]>2)):
        for lead in (True,False):
            subset=[r for r in rankrows if r["lead"]==lead and pred(r)]
            key=label+("_lead" if lead else "_follow")
            partner_rows[key]=metrics(subset)
            if label=="single":
                for high in (True,False):
                    partner_rows[key+("_high" if high else "_low")]=metrics([r for r in subset if r["high_play"]==high])
    mid = dict(all=metrics(singles), active=metrics(active), choice=metrics(choice),
               forced_pass=metrics([s for s in singles if not s["legal"]]),
               direct=metrics([s for s in singles if s["direct"]]),
               can_block=metrics([s for s in singles if s["can_block"]]))
    for group, rows in (("active",active),("choice",choice)):
        for key in ("recent_high","recent_lead_high","rival_high","rival_lead_high",
                    "joker","level","same_rank_split",
                    "top_split","low_close","top_close","has_bomb","high","offered_high","can_block"):
            mid[group+"_"+key] = metrics([r for r in rows if r[key]])
        for lo,hi in ((1,3),(4,6),(7,10),(11,27)):
            mid[f"{group}_{lo}_{hi}"] = metrics([r for r in rows if lo<=r["n"]<=hi])
    return dict(partner=partner_rows, middle=mid)


def audit():
    groups, allrows, seeds, hashes = {}, [], set(), {}
    for key, report in SOURCES.items():
        def read(name):
            raw = (HERE/(name+".json")).read_bytes()
            hashes[name] = sha256(raw).hexdigest()
            return json.loads(raw)
        archive, calibration = read("delivery_"+key), read(report)
        if calibration["sha256"]!=hashes["delivery_"+key] or archive["replay_of"]:
            raise ValueError("Mismatched natural calibration")
        rows = {r["seed"]:r for r in calibration["rows"]}
        pairs=[]
        for record in archive["results"]:
            seed = record["seed"]
            if seed in seeds:
                raise ValueError("Repeated deal")
            seeds.add(seed)
            if record["cases"]:
                pairs.append(extract(record,rows.pop(seed)))
        if rows:
            raise ValueError("Partial coverage")
        groups[key] = summarize(pairs)
        allrows.extend(pairs)
    return dict(sha256=hashes, total_deals=len(seeds), definitions=[
        "Descriptive diagnostics only. Two natural self-play cohorts. First eligible lead per deal for rank, separately first observed single per deal for interceptions.",
        "Partner n before last play, high >= K. Same/prior rank means matching a physical rank in the latest/penultimate play. Grouping means a different legal multi-card alternative containing the retained card. Earlier two-move alternatives include the retained card in the first group and leave a complete second group.",
        "V2 for rank uses all unknown physical copies weighted by the public prefix. Earlier applies one additional factor of 0.05 if any turn before the last play offered a legal full exit in at most 10 cards. Brier over 15 ranks.",
        "Middle active = legal response and no direct finish. Choice additionally requires 2+ distinct replying single ranks. Top is highest ordinary rank, lower is an ordinary response below top. Top split uses V2 Plan.split. Close leaves a single legal play.",
        "Recent high means a K+ single among the middle seat's last three non-pass actions, rival means the sender team instead. Lead high requires a free lead.",
        "Middle conditional_v2 integrates the frozen V2 behavior on that acting seat's true hand for diagnostics. Only the referee scores block against the retained card. public_block is the original 128-sample V2 prediction with hidden cards unknown. No hand information goes back to a policy."
    ], pooled=summarize(allrows), **groups)


if __name__ == "__main__":
    result=audit()
    with (HERE/"handoff_audit.json").open("x",encoding="utf8") as out:
        out.write(json.dumps(result, indent=2,allow_nan=False)+"\n")
