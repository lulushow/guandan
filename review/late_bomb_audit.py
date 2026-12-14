"""Contrast frozen adjacent-seat forecasts and post-match legal bomb decisions in DEBUG 1-13."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import live_bomb_audit as live
from review.debug1_branches import ReplayState
from review.replay_export import recorded_action
from rules import PARTNER, beats, classify, generate, mask, rank


EXPORT = ROOT / "export" / "guandan-export-TEAM-2ec89dd62cfb4d22-20261213-141609"
SAVED = (ROOT / "review/bomb_weighted_history.json", ROOT / "review/live_bomb_11_13.json")
OUTPUT = ROOT / "review/late_bomb_audit.json"


def inputs():
    games, digest = live._read_export(EXPORT)
    early, early_digest = live._read_export(live.hidden.EXPORT)
    first, last = [json.loads(path.read_bytes()) for path in SAVED]
    if (early_digest != first["matches_sha256"] or digest != last["matches_sha256"]
            or first["source_sha256"] != last["source_sha256"]
            or [g["gameNo"] for g in games] != list(range(1, 14))):
        raise ValueError("Mismatched provenance, forecast versions or game numbers")
    for a, b in zip(games[:10], early, strict=True):
        if any(a[k] != b[k] for k in ("gameId", "initialHands", "firstSeat", "steps")):
            raise ValueError("Updated export has different historical steps")
    saved = {}
    for source in (first, last):
        for g in source["games"]:
            if not g["eligible"] or any(no >= g["game"] for prior in g["prior_games"].values() for no in prior):
                raise ValueError("Dirty game or non-causal profile")
        for row in source["forecasts"]:
            key = row["game"], row["reply_step"]
            if key in saved:
                raise ValueError("Duplicate forecast")
            saved[key] = row
    files = ("rollout_opponent.py", "models/rollout_opponent.json")
    matching = all(first["source_sha256"][k] == sha256((ROOT / k).read_bytes()).hexdigest() for k in files)
    return games, saved, digest, matching


def legal_labels(hand, target):
    """Full hand is used only for retrospective labels, never as a forecast input."""
    moves = generate(hand, variants=None)
    legal = [m for m in moves if beats(m, target)]
    ordinary = [m for m in legal if m.tier == 1]
    bombs = [m for m in legal if m.tier > 1]
    menu = ("both" if ordinary else "bomb_only") if bombs else ("plain_only" if ordinary else "none")
    finish = next((m for m in legal if m.n == len(hand)), None)
    natural = {r: n for r, n in Counter(rank(c) for c in hand if c != "H2").items() if n >= 4}
    def breaks(move):
        used = Counter(rank(c) for c in move.cards if c != "H2")
        return any(n - used[r] < 4 for r, n in natural.items())
    groups = {m.bits for m in moves}
    bits = mask(hand)
    return dict(menu=menu, direct_exit=("bomb" if finish.tier > 1 else "ordinary") if finish else None,
                only_flush=bool(bombs) and all(m.kind == "STRAIGHT_FLUSH" for m in bombs),
                only_wild_bomb=bool(bombs) and all(m.wild_used for m in bombs),
                bomb_leaves_one_play=any(bits - b.bits in groups for b in bombs),
                min_plain_wild=min((m.wild_used for m in ordinary), default=None),
                plain_always_breaks_natural=bool(ordinary) and all(breaks(m) for m in ordinary),
                plain_preserves=any(not m.wild_used and not breaks(m) for m in ordinary))


def labels(game, saved, matching):
    if live.hidden.sample(game) is None:
        raise ValueError("Incomplete or invalid game")
    no = game["gameNo"]
    model = live._models(no, game["opponentSeats"], True)[1] if matching else None
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    last = 0
    rows = []
    for step in game["steps"]:
        if state.finished:
            break
        seq, seat, target, owner = state.seq, state.seat, state.target, state.owner
        action = recorded_action(step)
        move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
        if seat in game["opponentSeats"] and owner in game["mySeats"]:
            hand = state.hands[seat]
            actual = "pass" if not move else "ordinary" if move.tier == 1 else "bomb"
            row = dict(game=no, step=seq, seat=seat, owner=owner, owner_step=last,
                       left=len(state.hands[owner]), remaining=len(hand), target=target.kind,
                       main=target.main, counter=target.tier > 1, adjacent=seq == last + 1,
                       actual=actual, **legal_labels(hand, target))
            if actual == "pass" and row["adjacent"]:
                # Only two other seats can reply before the present trick closes.
                next_play = next((s for s in game["steps"][seq:seq+2] if s["action"] == "play"), None)
                row["partner_covered"] = bool(next_play and next_play["seat"] == PARTNER[seat])
            if row["adjacent"]:
                f = saved.pop((no, seq))
                if ((f["step"], f["seat"], f["next_seat"], f["actual"], f["kind"], f["left"]) !=
                        (last, owner, seat, actual, target.kind, row["left"])):
                    raise ValueError("Recorded reply differs from frozen forecast")
                row.update(old=f["old"], new=f["new"])
                # Post-match diagnostic only. Scores of the frozen predictions remain unchanged.
                if model is not None:
                    row["oracle"] = (int(row["direct_exit"] == "bomb") if row["direct_exit"] else
                                     model.rates(len(hand), row["left"], target,
                                                 row["menu"] in ("plain_only", "both"),
                                                 row["menu"] in ("bomb_only", "both"))[2])
            rows.append(row)
        if move:
            last = seq
        state.advance(action)
    return rows


def behavior(rows):
    def stats(items):
        return dict(n=len(items), observed=dict(Counter(r["actual"] for r in items)))
    available = [r for r in rows if r["menu"] in ("both", "bomb_only")]
    only = [r for r in available if r["menu"] == "bomb_only"]
    both = [r for r in available if r["menu"] == "both"]
    passes = [r for r in available if r["adjacent"] and r["actual"] == "pass"]
    return dict(total=stats(rows), bomb_available=stats(available), both=stats(both),
                both_preserving=stats([r for r in both if r["plain_preserves"]]),
                both_costly=stats([r for r in both if not r["plain_preserves"]]),
                bomb_only=stats(only), counters=stats([r for r in only if r["counter"]]),
                only_wild=stats([r for r in only if r["only_wild_bomb"]]),
                only_flush=stats([r for r in only if r["only_flush"]]),
                bomb_then_exit=stats([r for r in only if r["bomb_leaves_one_play"]]),
                owner_remaining={f"{lo}-{hi}": stats([r for r in only if lo <= r["left"] <= hi])
                                 for lo, hi in ((1, 6), (7, 10), (11, 12), (13, 27))},
                adjacent_passes=len(passes), partner_covered=sum(r["partner_covered"] for r in passes))


def group(rows):
    adjacent = [r for r in rows if r["adjacent"]]
    metrics = live.scores(adjacent)
    if all("oracle" in r for r in adjacent):
        oracle = sum(r["oracle"] for r in adjacent)
        metrics.update(oracle_bombs=round(oracle, 4), menu_gap=round(oracle - sum(r["new"][2] for r in adjacent), 4),
                       choice_gap=round(metrics["bombs"] - oracle, 4))
    return dict(forecast=metrics, all_responses=behavior(rows), adjacent=behavior(adjacent),
                by_menu={menu:live.scores([r for r in adjacent if r["menu"] == menu])
                         for menu in ("none", "plain_only", "bomb_only", "both")})


def run():
    games, saved, digest, matching = inputs()
    rows = [r for g in games for r in labels(g, saved, matching)]
    if saved:
        raise ValueError("Unmatched adjacent reply forecasts")
    early, late = [r for r in rows if r["game"] <= 10], [r for r in rows if r["game"] > 10]
    sources = (*SAVED, Path(__file__), ROOT/"rules.py", ROOT/"review/live_bomb_audit.py")
    return dict(matches_sha256=digest,
                source_sha256={f.relative_to(ROOT).as_posix():sha256(f.read_bytes()).hexdigest() for f in sources},
                protocol=[
                    "Frozen probabilities on the next adjacent seat after a non-finishing team play before first "
                    "place. Legal menus are labeled separately using each opponent's actual hand after play.",
                    "All responses include the other opposing seat if both intervening actors passed. These "
                    "observations may share a target and should not be counted as independent forecasts.",
                    "Owner remaining counts refer to bomb-only menus. Plain preserves means at least one "
                    "ordinary reply uses no wild and preserves all natural four-of-a-kind rank groups.",
                    "Oracle counts apply the same rates to true legal menus after replay, only if the original "
                    "rate model and profile hashes still match. Menu gap plus choice gap equals actual minus expected.",
                    "Earlier games informed calibration. The three later games are descriptive evidence. "
                    "Legal alternatives cannot establish why an opponent declined a particular action."],
                first_ten=group(early), later_three=group(late),
                by_game={g["gameNo"]:group([r for r in rows if r["game"] == g["gameNo"]]) for g in games},
                late_responses=late)


if __name__ == "__main__":
    report = run()
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for label in ("first_ten", "later_three"):
        print(label, report[label]["forecast"], report[label]["all_responses"])
