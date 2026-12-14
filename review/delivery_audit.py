"""Observed one-card partners and intervening replies on unmodified self-play paths."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from math import log
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from rules import DECK, PARTNER, SEATS, beats, classify, generate, strength


FILES = {k: ROOT / f"review/feed_{k}.json" for k in ("dev", "holdout")}
OUTPUT = ROOT / "review/delivery_audit.json"
MODELS = ("uniform", "capped", "no_finish", "high", "tiered")


def move(action):
    return classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None


@lru_cache(maxsize=32768)
def could_finish(cards, target):
    return any(m.n == len(cards) and beats(m, target) for m in generate(cards, variants=None))


def distribution(pool, weight):
    mass = Counter()
    for card, n in pool.items():
        if n:
            power = strength(card)
            mass[power] += n * weight(power)
    if not mass.total():
        raise ValueError("No physically eligible partner card")
    return [mass[x] / mass.total() for x in range(3, 18)]


def predict(req, past):
    """Build the entire prediction before reading the actual last card or offer."""
    mate = PARTNER[req["seat"]]
    pool = Counter(DECK)
    pool.subtract(req["hand"])
    for _, play, _ in past:
        if play:
            pool.subtract(play.cards)
    if min(pool.values()) < 0:
        raise ValueError("Impossible public card counts")
    # Every earlier hand is the hypothesized remaining card plus the cards
    # actually played since that point, all within the observed prefix.
    cap, passes = 17, 0
    last = last_target = None
    suffix, prior_hands = [], []
    for seat, play, target in reversed(past):
        if seat != mate:
            continue
        if play:
            if last is None:
                last, last_target = play, target
            suffix.extend(play.cards)
        elif not suffix:
            passes += 1
            if target and target.kind == "SINGLE":
                cap = min(cap, target.main)
        if len(suffix) >= 10:
            break
        if suffix:
            prior_hands.append((tuple(suffix), target))
    if last is None:
        raise ValueError("No prior play from the one-card teammate")
    capped = {c:n for c, n in pool.items() if n and strength(c) <= cap}
    allowed = {c:n for c,n in capped.items()
               if not any(could_finish(tuple(sorted(known + (c,))), target) for known, target in prior_hands)}
    flat = lambda x: 1.
    probabilities = {
        "uniform": distribution(pool, flat),
        "capped": distribution(capped, flat),
        "no_finish": distribution(allowed, flat),
        "high": distribution(allowed, lambda x: 2. if x >= 13 else 1.25 if x >= 10 else 1.),
        "tiered": distribution(allowed, lambda x: 4. if x >= 16 else 2.5 if x == 15
                               else 1.5 if x >= 13 else 1.25 if x >= 10 else 1.)}
    return dict(kind=last.kind, lead=last_target is None, power=last.main, cap=cap, passes=passes,
                pool=pool.total(), capped=sum(capped.values()), allowed=sum(allowed.values()),
                probabilities=probabilities), set(allowed)


def interception(hand, offer, reply, last):
    """Hindsight only. A reply weaker than the teammate may still end the game immediately."""
    legal = [m for m in generate(hand, variants=None) if beats(m, offer)]
    levels = {m.main for m in legal if m.tier == 1}
    bomb = any(m.tier > 1 for m in legal)
    if reply is None:
        policy = "voluntary_pass" if legal else "forced_pass"
    elif reply.tier > 1:
        policy = "bomb"
    elif len(levels) == 1:
        policy = "unique_rank"
    else:
        policy = "highest" if reply.main == max(levels) else "lowest" if reply.main == min(levels) else "middle"
    def blocks(m):
        return m.n == len(hand) or m.tier > 1 or m.main >= last
    lower = offer.main < last
    denied = lower and reply is not None and blocks(reply)
    return dict(remaining=len(hand), policy=policy, plain=bool(levels), bomb=bomb, lower=lower,
                can_deny=lower and any(blocks(m) for m in legal), denied=denied,
                immediate=lower and not denied, enemy_exit=bool(reply and reply.n == len(hand)))


def examples(source, record):
    if not record["cases"]:
        return []
    path = record["baseline_path"]
    cases = {c["step"]: c for c in record["cases"]}
    if len(cases) != len(record["cases"]):
        raise ValueError("Repeated turn in source")
    seed = record["seed"]
    state = ReplayState(deal(seed))
    past, rows = [], []
    for i, turn in enumerate(path):
        seat = state.seat
        if state.finished or (turn["step"], turn["seat"], turn["lead"]) != (state.seq, seat, state.owner is None):
            raise ValueError("Invalid baseline path")
        played = move(turn["action"])
        if state.seq in cases:
            case = cases.pop(state.seq)
            if state.owner is not None or case["baseline"] != turn["action"] or case["seat"] != seat:
                raise ValueError("Mismatched natural lead")
            row, feasible = predict(state.request(), past)
            mate = PARTNER[seat]
            last, = state.hands[mate]
            if last != case["hindsight_partner"] or case["hand"] != state.hands[seat]:
                raise ValueError("Incorrect post-game label")
            row.update(source=source, seed=seed, step=state.seq, mate=mate, actual=strength(last),
                       excluded_face=last not in feasible)
            if played.n == 1:
                rival = SEATS[(SEATS.index(seat)+1) % 4]
                if path[i+1]["seat"] != rival:
                    raise ValueError("Adjacent reply missing")
                label = interception(state.hands[rival], played, move(path[i+1]["action"]), row["actual"])
                if (label["denied"] != case["old"]["denied"]
                        or label["immediate"] != case["old"]["partner_immediate"]):
                    raise ValueError("Reply label differs from archive")
                row["reply"] = label
            rows.append(row)
        past.append((seat, played, state.target))
        state.advance(turn["action"])
    if cases or not state.finished:
        raise ValueError("Incomplete baseline path")
    return rows


def first(rows, fields=("seed",)):
    unique = {}
    for row in rows:
        unique.setdefault(tuple(row[f] for f in fields), row)
    return list(unique.values())


def ranks(rows):
    if not rows:
        return dict(n=0)
    n = len(rows)
    actual = [r["actual"] for r in rows]
    result = dict(n=n, mean=round(sum(actual)/n, 4), actual_high=sum(x >= 13 for x in actual),
                  jokers=sum(x >= 16 for x in actual), with_cap=sum(r["cap"] < 17 for r in rows),
                  excluded_face=sum(r["excluded_face"] for r in rows),
                  violated_cap=sum(r["actual"] > r["cap"] for r in rows),
                  finish_screen_active=sum(r["allowed"] < r["capped"] for r in rows),
                  strengths=[actual.count(x) for x in range(3, 18)])
    for k in MODELS:
        ps = [r["probabilities"][k] for r in rows]
        expected = [sum(x) for x in zip(*ps)]
        hits = [p[x-3] for p, x in zip(ps, actual)]
        result[k] = dict(mean=round(sum((i+3)*v for i,v in enumerate(expected))/n, 4),
                         high=round(sum(expected[10:]), 4), jokers=round(sum(expected[13:]), 4),
                         excluded=sum(x == 0 for x in hits),
                         rank_log_loss=round(-sum(log(x) for x in hits)/n, 6) if min(hits) > 0 else None,
                         rank_brier=round(sum(sum(x*x for x in p) + 1 - 2*h for p,h in zip(ps, hits))/n, 6),
                         strengths=[round(v, 4) for v in expected])
    return result


def replies(rows):
    return dict(n=len(rows), choices=Counter(r["policy"] for r in rows),
                both=sum(r["plain"] and r["bomb"] for r in rows),
                both_used_bomb=sum(r["plain"] and r["policy"] == "bomb" for r in rows),
                **{k:sum(r[k] for r in rows) for k in ("lower","can_deny","denied","immediate","enemy_exit")})


def describe(rows, deals):
    unique = first(rows)
    singles = [r for r in rows if "reply" in r]
    chosen = [r["reply"] for r in first(singles)]
    return dict(deals=deals, opportunities=len(rows), first_per_deal=ranks(unique),
                first_per_receiver=ranks(first(rows, ("seed","mate"))), all_slots=ranks(rows),
                last_kind={k:ranks([r for r in unique if r["kind"] == k]) for k in sorted({r["kind"] for r in unique})},
                previous={k:ranks([r for r in unique if test(r)]) for k,test in (
                    ("lead", lambda r:r["lead"]), ("reply", lambda r:not r["lead"]),
                    ("at_least_K", lambda r:r["power"] >= 13), ("below_K", lambda r:r["power"] < 13),
                    ("one_pass", lambda r:r["passes"] == 1), ("multiple_passes", lambda r:r["passes"] > 1),
                    ("bounded", lambda r:r["cap"] < 17), ("open", lambda r:r["cap"] == 17))},
                natural_single_slots=len(singles), first_single=replies(chosen),
                by_remaining={f"{lo}-{hi}":replies([r for r in chosen if lo <= r["remaining"] <= hi])
                              for lo,hi in ((1,1),(2,3),(4,6),(7,12),(13,27))})


def run():
    data = {name:json.loads(path.read_bytes()) for name,path in FILES.items()}
    all_rows, reports, seen = [], {}, set()
    for name, block in data.items():
        if block["replay_of"] is not None:
            raise ValueError("Use natural trajectories only")
        rows = []
        for record in block["results"]:
            if record["seed"] in seen:
                raise ValueError("Overlapping seeds")
            seen.add(record["seed"])
            rows.extend(examples(name, record))
        if len(rows) != block["summary"]["opportunities"] or len(first(rows)) != block["summary"]["opportunity_deals"]:
            raise ValueError("Archive totals do not match")
        reports[name] = describe(rows, len(block["results"]))
        all_rows.extend(rows)
    reports["pooled"] = describe(all_rows, len(seen))
    files = (*FILES.values(), Path(__file__), ROOT/"rules.py", ROOT/"review/evaluate_head.py",
             ROOT/"review/debug1_branches.py")
    return dict(source_sha256={f.relative_to(ROOT).as_posix():sha256(f.read_bytes()).hexdigest() for f in files},
                protocol=[
                    "Natural baseline paths of synthetic self-play only. Repeat leads within deals are "
                    "correlated. Primary rank estimates use the first opportunity per seed. Replies use "
                    "the first observed single per seed, which may occur later.",
                    "Unseen cards count physical copies. Capped applies single passes while on one card. "
                    "No_finish also eliminates cards that would have permitted a direct exit at a prior "
                    "partner turn. This relies on the simulated policy always taking a legal exit.",
                    "High weights 10-Q by 1.25, K and above by 2. Tiered weights 10-Q by 1.25, K-A by 1.5, "
                    "2 by 2.5 and jokers by 4. Both use No_finish eligibility. Ascending strengths 3 to 17 "
                    "end at 2, small joker, big joker. Both datasets informed diagnostics.",
                    "Only the actor's own hand and public prefix enter predictions. Actual remaining cards "
                    "label outcomes afterward. A rival denies a lower offer by finishing, bombing, or playing "
                    "at or above the partner card. Unique, lowest, middle and highest refer to distinct "
                    "eligible ordinary point values. There are no forced alternative branches here."],
                **reports)


if __name__ == "__main__":
    result = run()
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(result["pooled"]["first_per_deal"], result["pooled"]["first_single"])
