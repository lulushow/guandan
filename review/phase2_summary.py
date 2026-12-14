"""Pool non-overlapping paired comparisons after checking versions and seats."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import mean, stdev


def paired(rows, metric):
    # One observation per deal. A swap is not an independent draw.
    delta = [sum(metric(g["points"]["B"]) - metric(g["points"]["A"])
                 for g in row["games"]) for row in rows]
    won, lost = sum(x > 0 for x in delta), sum(x < 0 for x in delta)
    n = won + lost
    p = min(1., 2 * sum(comb(n, i) for i in range(min(won, lost) + 1)) / (1 << n))
    return dict(delta=sum(delta), gained=won, lost=lost, tied=len(rows)-n,
                per_game=mean(delta)/2, paired_se=stdev(delta)/(2*len(rows)**.5) if len(rows)>1 else None,
                sign_test_p=p)


def combine(paths):
    batches = []
    source = None
    seen = set()
    groups = defaultdict(list)
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        if data["stage"] != "R1" or data["mirror"] or data["budget"] != .85:
            raise ValueError("Require standard R1 strategy comparisons")
        if source is None:
            source = data["hashes"]
        if not source or source != data["hashes"]:
            raise ValueError("Different source or model versions")
        if len(data["results"]) != data["summary"]["deals"]:
            raise ValueError("Partial batch")
        for row in data["results"]:
            if row["seed"] in seen or sorted(g["south"] for g in row["games"]) != ["A", "B"]:
                raise ValueError("Duplicate deal or incomplete seat swap")
            seen.add(row["seed"])
            if any(sorted(g["points"].values()) not in ([0, 1], [0, 2], [0, 3]) for g in row["games"]):
                raise ValueError("Invalid scoring")
            diff = row["first_difference"]
            if diff:
                b, = [turn for turn in diff if turn["version"] == "B"]
                name = b["reason"]
                if name in ("monte_carlo", "support"):
                    name = "search"
            else:
                name = "same"
            groups[name].append(row)
        batches.append(dict(file=path.name, sha256=sha256(raw).hexdigest(), data=data))
    rows = [row for batch in batches for row in batch["data"]["results"]]
    games = [g for row in rows for g in row["games"]]
    versions = {}
    for side in "AB":
        scores = [g["points"][side] for g in games]
        calls = Counter()
        for game in games:
            calls.update(game["calls"][side])
        stats = [b["data"]["summary"]["by_version"][side] for b in batches]
        if calls["decisions"] != sum(s["calls"]["decisions"] for s in stats):
            raise ValueError("Mismatched decision count")
        versions[side] = dict(heads=sum(x > 0 for x in scores), points=sum(scores),
                              doubles=scores.count(3), calls=calls, peak_ms=max(s["peak_ms"] for s in stats),
                              illegal=sum(s["illegal"] for s in stats))
    def stats(part):
        return dict(deals=len(part), head=paired(part, bool), points=paired(part, int),
                    doubles=paired(part, lambda n: n == 3))
    return dict(inputs=[dict(file=b["file"], sha256=b["sha256"]) for b in batches],
                hashes=source, games=len(games), totals=versions, overall=stats(rows),
                first_difference={name:stats(part) for name, part in groups.items()},
                note="B minus A. First differences are descriptive, not causal estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = combine(args.paths)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["overall"])
