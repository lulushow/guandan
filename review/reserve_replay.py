"""Check the 66 archived reserve choices with the new switch off/on."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
if not __package__:
    sys.path.insert(0, str(SCRIPT.parents[1]))

from review.debug1_branches import ReplayState, observed_action
from review.evaluate_head import deal
from review.phase2_compare import decision, sources, template
from reserve_guard import _reserve
from reserve_plan import Routes, _encode, free_cards


def check_layout(row):
    # Independent suit-enumerated reference retained by reserve_audit.py.
    routes = Routes(Counter(row["hand"]), float("inf"))
    for key in ("A", "B"):
        ref = row[key]
        cards = Counter(ref["hand_left"])
        if routes.solve(_encode(cards))[:2] != (ref["turns"], ref["singles"]):
            raise ValueError("Free partition mismatch")
        if ref["locked"]:
            free = free_cards(cards, _reserve(cards.elements()))
            t, s, _ = routes.solve(_encode(free))
            if (t + 1, s) != (ref["locked"]["turns"], ref["locked"]["singles"]):
                raise ValueError("Reserved partition mismatch")


def replay(row, base):
    check_layout(row)
    seed, seat = row["seed"], row["seat"]
    game = ReplayState(deal(seed))
    def request():
        return dict(game.request(), stage="R1", round=1, game_no=seed*2+int(seat in "EW"))
    def clone(agent):
        return deepcopy(agent, {id(base.model.net):base.model.net})
    agent = clone(base)
    for actor, move in row["prefix"]:
        if actor != game.seat:
            raise ValueError("Wrong prefix")
        if actor == seat:
            observed_action(request(), agent, deepcopy(move))
        game.advance(move)
    if game.seat != seat or game.hands[seat] != row["hand"] or game.seq != row["step"]:
        raise ValueError("Wrong seat or cards")
    results = []
    for enabled in (False, True):
        player = clone(agent)
        player.model.optimize_reserve_plan = enabled
        action, report = decision(player, request(), True, detail=True)
        if report["fallback"] or report["truncated"] or report["limits"]:
            raise RuntimeError((seed, report["limits"], report["fallback"]))
        results.append((action, report["reserve_guard"]))
    (prior, old), (move, new) = results
    if prior != row["B"]["action"] or old["original"] != row["A"]["action"]:
        raise ValueError(f"Archived choice changed at {seed}")
    return dict(seed=seed, step=game.seq, category=row["category"], original=old["original"],
                prior=prior, current=move, guard=new, changed=prior != move)


def run():
    archive = SCRIPT.with_name("reserve_audit.json")
    frozen = sources(SCRIPT, archive)
    data = json.loads(archive.read_bytes())
    for name, digest in data["inputs"].items():
        if sha256(SCRIPT.with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Archived comparison changed")
    base = template()
    rows = [replay(row, base) for row in data["rows"]]
    if sources(SCRIPT, archive) != frozen:
        raise ValueError("Inputs changed")
    return dict(hashes=frozen, cases=len(rows), changed=sum(r["changed"] for r in rows),
                reasons=Counter(r["guard"]["reason"] for r in rows), rows=rows,
                note="Fixed archived prefixes. No continuation is scored. Prior = phase2 with reserve plan off.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SCRIPT.with_suffix(".json"))
    args = parser.parse_args()
    report = run()
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["cases"], report["changed"], report["reasons"])
