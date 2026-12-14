"""Fit seven small corrections to the existing per-copy prior on fixed, local games."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

from danlm_history import Event
from delivery import last_card_weights
from endgame import public_remainder
from handoff import last_features, last_single
from review.evaluate_head import deal
from review.debug1_branches import ReplayState
from rules import PARTNER, RANKS, rank

DATA = ("feed_dev","feed_holdout","delivery_natural","delivery_test")


def example(row):
    case = row["cases"][0]
    state = ReplayState(deal(row["seed"]))
    events = []
    for step in row["baseline_path"][:case["step"]-1]:
        if step["seat"] != state.seat or state.finished:
            raise ValueError("Invalid training prefix")
        events.append(Event(state.seat,step["action"],False))
        state.advance(step["action"])
    req = state.request()
    counts,pool = public_remainder(req,events)
    mate = PARTNER[state.seat]
    if counts[mate]!=1 or state.seat!=case["seat"]:
        raise ValueError("Not a one-card position")
    weights = last_card_weights(req,events,pool)
    context = last_single(events,mate)
    prior = np.zeros(len(RANKS))
    features = np.zeros((len(RANKS),7))
    for c,w in weights.items():
        i = RANKS.index(rank(c))
        prior[i] += w*pool[c]
        features[i] = last_features(c,context)
    # Only the training label uses the unobserved card.
    actual, = state.hands[mate]
    if actual!=case["hindsight_partner"]:
        raise ValueError("Wrong label")
    return prior,features,np.eye(len(RANKS))[RANKS.index(rank(actual))]


def fit(rows):
    prior,x,y = (np.stack(items) for items in zip(*rows))
    beta = np.zeros(x.shape[-1])
    reg = 4.
    for _ in range(30):
        p = prior*np.exp(x@beta)
        p /= p.sum(axis=1,keepdims=True)
        grad = np.einsum("ijk,ij->k",x,y-p)-reg*beta
        centered = x-(x*p[:,:,None]).sum(axis=1,keepdims=True)
        h = np.einsum("ijk,ijl,ij->kl",centered,centered,p)+reg*np.eye(len(beta))
        beta += np.linalg.solve(h,grad)
        if max(abs(grad))<1e-8:
            break
    return beta.round(6).tolist()


def brier(rows,beta):
    prior,x,y = (np.stack(items) for items in zip(*rows))
    p = prior*np.exp(x@beta)
    p /= p.sum(axis=1,keepdims=True)
    return round(float(((p-y)**2).sum(axis=1).mean()),7)


def run():
    batches,hashes,seen = {},{},set()
    for name in DATA:
        raw = (ROOT/"review"/(name+".json")).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        batch = []
        for row in json.loads(raw)["results"]:
            if row["seed"] in seen:
                raise ValueError("Duplicate deal")
            seen.add(row["seed"])
            if row["cases"]:
                batch.append(example(row))
        batches[name] = batch
    leave_out = {}
    for name,test in batches.items():
        train = [row for k,rows in batches.items() if k!=name for row in rows]
        leave_out[name] = dict(count=len(test),old=brier(test,[0]*7),new=brier(test,fit(train)))
    all_rows = sum(batches.values(),[])
    return dict(source_sha256=hashes,deals=len(seen),first_opportunities=len(all_rows),
                penalty=4.,leave_one_archive_out=leave_out,coefficients=fit(all_rows))


if __name__=="__main__":
    result = run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["coefficients"],result["leave_one_archive_out"])
