"""Estimate uncertainty by resampling entire deal pairs, including all their turns."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


# Multiple attempts may share a trick. Never treat them as independent games.
MEASURES = {
    "first": ("wins", "games"),
    "points": ("points", "games"),
    "ordinary_control": ("answer_control", "plain_answer"),
    "chain_given_lead": ("answer_chain", "answer_lead"),
    "chain_per_answer": ("answer_chain", "plain_answer"),
    "chain_without_bomb": ("plain_chain", "plain_retake_lead"),
    "partner_answer_control": ("partner_answer_control", "partner_answer"),
    "yield_lead": ("yield_lead", "yield_pass"),
    "short_yield_lead": ("short_yield_lead", "short_yields"),
    "cover_control": ("cover_control", "cover"),
    "receive_wind": ("receive_wind", "wind_chances"),
    "feed_exit": ("feed_exit", "feed_chances"),
}


def paired_counts(report):
    rows = report["results"]
    if (not report["complete"] or len(rows) != report["summary"]["deals"] or
            len({r["seed"] for r in rows}) != len(rows) or not rows):
        raise ValueError("Expected complete, unique paired deals")
    result = []
    for row in rows:
        legs = row["games"]
        if len(legs) != 2 or {g["side"] for g in legs} != {"SN","EW"}:
            raise ValueError("Each deal must swap teams once")
        sides = []
        for name in ("baseline", "candidate"):
            counts = {"games": 2, "points": 0, "wins": 0}
            for leg in legs:
                counts["points"] += leg["points" if name == "candidate" else "baseline_points"]
                counts["wins"] += (leg["first"] in leg["side"]) == (name == "candidate")
                for key, value in leg["calls"][name].items():
                    if key not in ("games","points","wins"):
                        counts[key] = counts.get(key,0) + value
            sides.append([(counts.get(a,0),counts.get(b,0)) for a,b in MEASURES.values()])
        result.append(sides)
    return np.array(result, dtype=np.float64)


def intervals(report, repetitions=10000, seed=7341):
    values = paired_counts(report)
    n = len(values)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1/n), size=repetitions)
    # Reuse each resample for both policies and every metric.
    sampled = (weights @ values.reshape(n,-1)).reshape((repetitions,)+values.shape[1:])
    totals = values.sum(axis=0)
    results = {}
    for j, key in enumerate(MEASURES):
        both = sampled[:,:,j,1].min(axis=1) > 0
        if not both.any() or not totals[:,j,1].all():
            results[key] = None
            continue
        rates = sampled[both,:,j,0] / sampled[both,:,j,1]
        sample_diff = rates[:,1] - rates[:,0]
        old, new = totals[:,j,0] / totals[:,j,1]
        ci = np.quantile(sample_diff, [.025,.975])
        results[key] = dict(baseline=float(old), candidate=float(new), difference=float(new-old),
                            interval95=ci.tolist(), valid_samples=int(both.sum()))
    return dict(deals=n, seed=seed, samples=repetitions, measures=MEASURES, results=results,
                note="Paired percentile bootstrap of candidate minus baseline. Rates are fractions. "
                     "Intervals describe deal variation only, without adjustment for multiple comparisons. "
                     "Conditional events and the number of opportunities can change between policies.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    source = args.input.read_bytes()
    stats = intervals(json.loads(source))
    stats.update(input_sha256=sha256(source).hexdigest(),
                 script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for name, item in stats["results"].items():
        if item:
            print(name, *(round(k,5) for k in (item["difference"], *item["interval95"])))
