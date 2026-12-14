"""Compare frozen V2 with V3 at the same natural lead, once per deal per metric."""
import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))

from review import delivery_calibration as v2
from rules import PARTNER, SEATS, classify, rank


FROZEN = {"delivery_natural": "delivery_v2_initial_calibration",
          "delivery_test": "delivery_final_calibration"}
SAMPLES = 128


def validate(probabilities, pool):
    out = {k:probabilities[k] for k in (*v2.FIELDS, "posterior")}
    marginal = out["posterior"]
    if (any(not isfinite(p) or not 0 <= p <= 1 for p in marginal.values()) or
            not isclose(sum(marginal.values()), 1., abs_tol=1.e-5) or
            any(p and r not in {rank(c) for c in +pool} for r,p in marginal.items())):
        raise ValueError("Invalid or physically impossible V3 marginal")
    if (not 0 <= out["blocked"] <= out["can_block"] <= out["reachable"] <= 1
            or not out["blocked"] <= out["answered"] <= 1
            or not 0 <= out["delivered"] <= 1
            or not isclose(out["blocked"]+out["delivered"], out["reachable"], abs_tol=2.e-5)):
        raise ValueError("Inconsistent V3 event probabilities")
    return out


def candidate(seed, path, model):
    """Freeze V3 before running the V2 scorer or reading any post-game labels."""
    events, result = [], {}
    state = v2.feed.ReplayState(v2.feed.deal(seed))
    for t in path:
        action, seat = t["action"], state.seat
        if (state.finished or
                (t["step"],t["seat"],t["lead"]) != (state.seq,seat,state.owner is None)):
            raise ValueError("Invalid baseline prefix")
        if v2.feed.eligible(state) and (not result or len(action["cards"])==1):
            req = dict(state.request(), game_no=seed+1_000_001)
            prior = tuple(events)
            counts, pool = v2.public_remainder(req, prior)
            if not result:
                weights = model.last_weights(req, prior, pool)
                if any(not isfinite(weights[c]) or weights[c] < 0 for c in +pool):
                    raise ValueError("Invalid V3 singleton weights")
                result["rank"] = state.seq, v2.rank_mass({c:weights[c]*n for c,n in (+pool).items()})
            if len(action["cards"])==1:
                move = classify(action["cards"], action.get("wildcard"))
                enemies = tuple(s for s in SEATS if s not in (seat, PARTNER[seat]))
                base, opponent, _ = v2._models(req["game_no"], enemies, True)
                risk = v2.make_risk(base.choices, req, counts, pool, prior, base.profile)
                pred = model.forecast(req, prior, move, risk, opponent)
                result["single"] = state.seq, validate(pred, pool)
                break
        state.advance(action)
        events.append(v2.Event(seat, action, bool(state.finished)))
    return result


def replay(record, model, frozen=None):
    proposed = candidate(record["seed"], record["baseline_path"], model)
    # V2 replay independently recovers both turns and validates the entire path.
    ref = v2.replay(record, SAMPLES)
    if frozen is not None and ref != frozen:
        raise ValueError(f"V2 forecast drift on deal {record['seed']}")
    if (set(proposed) != set(ref)-{"seed"} or
            any(ref[k]["step"] != step for k,(step,_) in proposed.items())):
        raise ValueError("Different opportunities in the two arms")
    # Adapt to the original scorer's field names only internally.
    ref["rank"]["uniform"] = ref["rank"]["weighted"]
    ref["rank"]["weighted"] = proposed["rank"][1]
    if "single" in proposed:
        row = ref["single"]
        row["old"] = {k:row["new"][k] for k in (*v2.FIELDS,"posterior")}
        row["new"] = proposed["single"][1]
    return ref


def rename(value):
    if isinstance(value,dict):
        keys = {"uniform":"v2","weighted":"v3","old":"v2","new":"v3"}
        return {keys.get(k,k):rename(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rename(v) for v in value]
    return value


def training():
    raw = (HERE/"fit_handoff.json").read_bytes()
    profile = json.loads(raw)
    seeds, archives = set(), {}
    for name, digest in profile["source_sha256"].items():
        source = (HERE/(name+".json")).read_bytes()
        if sha256(source).hexdigest() != digest:
            raise ValueError("Changed training archive: "+name)
        rows = json.loads(source)["results"]
        seeds.update(r["seed"] for r in rows)
        archives[digest] = (name, {r["seed"]:r["baseline_path"] for r in rows if r["cases"]})
    if len(seeds)!=profile["deals"]:
        raise ValueError("Incomplete training archive")
    return seeds, archives, sha256(raw).hexdigest()


def check(data, seen, train, archive=None):
    rows = data["results"]
    seeds = {r["seed"] for r in rows}
    if (not seeds or len(seeds) != len(rows) or (seen & seeds)
            or len(rows)!=data["summary"]["deals"] or data.get("complete") is False
            or any(bool(r["cases"]) != bool(r["baseline_path"]) for r in rows)):
        raise ValueError("Incomplete or duplicate natural deals")
    if archive:
        if {r["seed"]:r["baseline_path"] for r in rows if r["cases"]} != archive[1]:
            raise ValueError("Archived prefixes changed")
    elif data["replay_of"] is not None or seeds & train:
        raise ValueError("Unaudited replay or overlap with training")
    seen.update(seeds)


def fingerprints():
    values = v2.fingerprints()
    for path in (HERE.parent/"handoff.py", HERE/"delivery_calibration.py",
                 HERE/"live_bomb_audit.py", Path(__file__)):
        values[path.resolve().relative_to(HERE.parent).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return values


def run(inputs):
    import handoff
    code = fingerprints()
    train, archives, fit = training()
    seen, reports, rows = set(), [], []
    for source in inputs:
        raw = source.read_bytes()
        data = json.loads(raw)
        digest = sha256(raw).hexdigest()
        original = (data["replay_of"] or {}).get("sha256", digest)
        archive = archives.get(original)
        check(data, seen, train, archive)
        name = archive[0] if archive else None
        frozen, pinned = {}, None
        if name in FROZEN:
            saved = (HERE/(FROZEN[name]+".json")).read_bytes()
            prior = json.loads(saved)
            if prior["sha256"] != original or prior["samples_per_arm"] != SAMPLES:
                raise ValueError("Wrong V2 reference")
            frozen = {r["seed"]:r for r in prior["rows"]}
            pinned = sha256(saved).hexdigest()
        batch = [replay(r, handoff, frozen.pop(r["seed"]) if pinned else None)
                 for r in data["results"] if r["cases"]]
        if frozen:
            raise ValueError("Missing V2 opportunities")
        reports.append(dict(file=source.name, sha256=digest, training_archive=name,
                            deals=len(data["results"]), reference_sha256=pinned,
                            frozen_matches=len(batch) if pinned else 0,
                            summary=rename(v2.summarize(batch))))
        rows.extend(batch)
    if len({bool(r["training_archive"]) for r in reports}) != 1:
        raise ValueError("Do not pool training and independent trials")
    if code!=fingerprints():
        raise RuntimeError("Runtime changed during calibration")
    return dict(deals=len(seen), training=bool(seen & train), training_deals=len(train),
                fit_sha256=fit, v2_samples=SAMPLES, source_sha256=code,
                inputs=reports, summary=rename(v2.summarize(rows)), rows=rename(rows),
                definitions=[
                    "Natural self-play. Score the first eligible lead per deal for rank and independently the first actual single per deal for intervention. No candidate branch or future observation enters prediction.",
                    "At a fixed observed single the reference is delivery_calibration.forecast's V2 arm with 128 draws, and V3 is handoff.forecast on the same public prefix. Frozen matches require exact reproduction of archived reference rows.",
                    "Rank Brier sums squared errors over 15 ranks. Binary Brier averages squared error. Deltas are V3 minus V2. Paired SE uses one observation per included deal.",
                    "Reachable means partner could beat the lead. Can_block also requires a legal denial. Answered is the middle seat playing. Blocked is actual denial. Delivered is an immediate partner exit.",
                    "Conditional metrics divide predicted joint probabilities and score only realized conditions with support in both arms. Training samples are descriptive only. No arena win rate is measured."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED")!="0":
        parser.error("Require PYTHONHASHSEED=0")
    if args.output.exists():
        parser.error("Choose an unused report path")
    report = run(args.input)
    with args.output.open("x", encoding="utf8") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["summary"],indent=2))
