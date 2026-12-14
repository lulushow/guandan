"""Offline audit of an opponent's ability to exit on winning the current trick."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import comb, prod
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))

from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from recovery import finish_templates
from rules import DECK, PARTNER, generate, rank


FILES = ("feed_dev", "feed_holdout", "delivery_natural", "delivery_test",
         "handoff_test", "handoff_holdout", "handoff_verified_trials")


def exact(public, n):
    """Physical subsets of the publicly unseen pool that can lead out, all equiprobable."""
    total = comb(sum(public.values()), n)
    if n>10:
        return 0,total
    wild = public["H2"]
    ranks = Counter(rank(c) for c in public.elements() if c!="H2")
    ways = sum(comb(wild,w) * prod(comb(ranks[r],count) for r,count in pat)
               for w in range(min(wild,n)+1) for pat in finish_templates(n,w))
    if not 0<=ways<=total or not total:
        raise ValueError("Invalid subset counts")
    return ways,total


def collect(seed,path):
    state = ReplayState(deal(seed))
    remaining = Counter(DECK)
    sizes = dict.fromkeys(state.hands,27)
    for i,t in enumerate(path):
        me,owner = state.seat,state.owner
        mate = PARTNER[me]
        if state.finished or (t["step"],t["seat"],t["lead"])!=(state.seq,me,owner is None):
            raise ValueError("Invalid replay prefix")
        if (i>=4 and len(path[i-4]["action"].get("cards") or ())==1
                and path[i-2]["action"]["action"]=="pass" and owner not in (None,me,mate)):
            if path[i-4]["seat"]!=me or path[i-2]["seat"]!=mate:
                raise ValueError("Wrong seating order")
            n = sizes[owner]
            pool = remaining - Counter(state.request()["hand"])
            if sum(pool.values())!=sum(sizes.values())-sizes[me]:
                raise ValueError("Public pool inconsistent")
            ways,total = exact(pool,n)
            prior = dict(seed=seed,step=state.seq,seat=me,owner=owner,left=n,
                         partner_left=sizes[mate],lead=path[i-4]["lead"],
                         middle=owner==path[i-3]["seat"],
                         single=state.target.main if state.target.kind=="SINGLE" else None,
                         uniform_ways=ways,uniform_total=total)
            # Only the offline referee reads the label, after fixing the public prior.
            hand = state.hands[owner]
            shapes = {m.kind for m in generate(hand,variants=None) if m.n==n} if n<=10 else set()
            if len(hand)!=n or bool(exact(Counter(hand),n)[0])!=bool(shapes):
                raise ValueError("Template count disagrees with engine")
            yield dict(prior,can_finish=bool(shapes),shapes=sorted(shapes))
        state.advance(t["action"])
        cards = t["action"].get("cards") or ()
        remaining.subtract(cards)
        sizes[me] -= len(cards)
    if not state.finished:
        raise ValueError("Truncated path")


def summarize(rows):
    groups = {}
    for k in ("1","2","3","4","5","6","7+","all"):
        items = [x for x in rows if k=="all" or k==("7+" if x["left"]>6 else str(x["left"]))]
        if not items:
            continue
        n = len(items)
        observed = sum(x["can_finish"] for x in items)
        expected = sum(x["uniform_ways"]/x["uniform_total"] for x in items)
        groups[k] = dict(events=n,deals=len({x["seed"] for x in items}),observed=observed,
                         rate=round(observed/n,7),uniform_expected=round(expected,6),
                         uniform_rate=round(expected/n,7),
                         shapes=Counter(s for x in items for s in x["shapes"]))
    return groups


def summaries(rows):
    leads = [x for x in rows if x["lead"] and x["partner_left"]==1]
    singles = [x for x in rows if x["single"]]
    high = [x for x in singles if x["single"]>=13]
    return dict(one_card_lead=summarize(leads),
                one_card_lead_middle=summarize([x for x in leads if x["middle"]]),
                one_card_lead_high=summarize([x for x in leads if (x["single"] or 0)>=13]),
                any_single=summarize(singles),high_single=summarize(high),
                high_free_lead=summarize([x for x in high if x["lead"]]),
                high_single_middle=summarize([x for x in high if x["middle"]]),
                level_or_joker=summarize([x for x in high if x["single"]>=15]))


def calibrate(events):
    supported = [x for x in events if x["uniform_ways"]]
    if not supported:
        return dict(feasible=0,odds_ratio=1.)
    count = len(supported)
    observed = sum(x["can_finish"] for x in supported)
    rate = sum(x["uniform_ways"]/x["uniform_total"] for x in supported)/count
    shrunk = (observed+10*rate)/(count+10)
    lift = shrunk*(1-rate)/(rate*(1-shrunk)) if 0<rate<1 else 1.
    return dict(feasible=count,observed=observed,uniform_rate=rate,shrunk=shrunk,odds_ratio=lift)


def folds(rows):
    report = {}
    for n in range(2,7):
        sample = [x for x in rows if x["left"]==n and (x["single"] or 0)>=13]
        fits = {file:calibrate([x for x in sample if x["archive"]!=file]) for file in FILES}
        loss = Counter()
        for row in sample:
            fit = fits[row["archive"]]
            p = row["uniform_ways"]/row["uniform_total"]
            odds = fit["odds_ratio"]
            q = p*odds/(1-p+p*odds)
            adjusted = max(p,(q+fit["shrunk"])/2) if n==5 and 0<p<1 else q
            for k,pred in (("uniform",p),("odds",q),("adjusted",adjusted)):
                loss[k] += (pred-row["can_finish"])**2/len(sample)
        report[str(n)] = dict(events=len(sample),earlier=fits[FILES[-1]],all=calibrate(sample),
                              leave_one_archive_out_brier={k:round(v,8) for k,v in loss.items()})
    return report


def run():
    inputs,rows,seen = {},[],set()
    for name in FILES:
        raw = (HERE/(name+".json")).read_bytes()
        source = json.loads(raw)["results"]
        batch = []
        for item in source:
            seed = item["seed"]
            if seed in seen:
                raise ValueError("Repeated seed")
            seen.add(seed)
            if item["baseline_path"]:
                batch.extend(dict(archive=name,**row) for row in collect(seed,item["baseline_path"]))
        inputs[name] = dict(sha256=sha256(raw).hexdigest(),deals=len(source),
                            paths=sum(bool(x["baseline_path"]) for x in source),
                            one_card_lead=summaries(batch)["one_card_lead"])
        rows.extend(batch)
    return dict(inputs=inputs,deals=len(seen),paths=sum(v["paths"] for v in inputs.values()),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                definitions=[
                    "Offline self-play. Only archived baseline paths are observable. Other deals are not negative labels.",
                    "Before first place, the previous action of the current actor was a single, partner passed, a rival now owns the trick. Each return opportunity counts once. Events from a deal are correlated.",
                    "one_card_lead additionally requires a free lead and one card in partner's hand. The rival may have played a single or a bomb. Middle means the next player after the sender holds the trick.",
                    "any_single and high_single allow any partner size and either a free lead or a follow. High means K, A, 2, BJ or RJ. high_free_lead also requires a free lead.",
                    "can_finish means the current owner could legally lead their whole hand if the trick ended now, regardless of subsequent choices. Multiple valid shapes count once.",
                    "Uniform probability is the exact fraction of physical subsets of size left among cards unseen by this actor. It uses own cards, all prior public plays and public sizes only.",
                    "Earlier omits handoff_verified_trials. Latest contains only that archive. All records are diagnostic, not independent tests of a model trained from these data.",
                    "Calibration is exploratory for K+ single owners. Among physically possible exits, shrink empirical frequency toward mean uniform risk using ten prior events. Multiply uniform odds by the shrunk-to-uniform odds ratio. In each archive fold estimate the multiplier only on the other six archives. Brier includes structurally impossible zero risks.",
                    "For five cards, adjusted averages odds-based and empirical shrinkage forecasts with a floor at physical probability. The live policy uses the earlier six archives for parameters for two, three and five cards only."
                ],calibration=folds(rows),summary=summaries(rows),earlier=summaries([x for x in rows if x["archive"]!=FILES[-1]]),
                latest=summaries([x for x in rows if x["archive"]==FILES[-1]]),rows=rows)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    report = run()
    with args.output.open("x",encoding="utf8") as out:
        json.dump(report,out,allow_nan=False,separators=(",",":"))
    for mode in ("one_card_lead","high_single"):
        print(mode,report["summary"][mode])
