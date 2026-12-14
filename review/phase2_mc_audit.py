"""Inspect all MC first divergences on their reconstructed shared R1 prefixes."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from mc_search import _confirm
from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from review.phase2_compare import decision, sources, template
from review.replay_export import signature
from rules import validate

SOURCE = SCRIPT.with_name("phase2_combined.json")


def projection(row, scale):
    """Main trace has per-sample means. Stress trace already has raw counts."""
    return dict(head=round(row["head"] * scale), net=round((row["points"] - row["against"]) * scale))


def comparison(incumbent, choice, n, *, main=False):
    scale = n if main else 1
    x, y = projection(incumbent, scale), projection(choice, scale)
    return dict(samples=n, head=[x["head"], y["head"]], net=[x["net"], y["net"]],
                delta_head=y["head"]-x["head"], delta_net=y["net"]-x["net"],
                tie=x == y, mean_net_delta=round((y["net"]-x["net"])/n, 6))


def inspect_arm(agent, req, enabled, target, expected):
    agent.model.optimize_phase2 = enabled
    trace = {}
    action = agent.act(deepcopy(req), trace)
    mc = trace["monte_carlo"]
    if (signature(action) != signature(expected) or validate(req["hand"], action, target)
            or trace.get("fallback_reason") or trace.get("truncated") or mc["status"] != "complete"
            or not agent.model.history.complete or trace["history_events"] != req["seq"] - 1):
        raise RuntimeError(f"Mismatch at {req['game_no']}/{req['seq']}/{enabled}")
    return mc


def evaluate(item, base):
    def clone(a):
        return deepcopy(a, {id(base.model.net): base.model.net})
    seed, seq, seat = item["seed"], item["step"], item["seat"]
    state = ReplayState(deal(seed))
    players = {s: clone(base) for s in "SENW"}
    game_no = seed * 2 + (seat in "SN")
    while state.seq < seq:
        req = dict(state.request(), stage="R1", round=1, game_no=game_no)
        action, d = decision(players[state.seat], req, False)
        if d["limits"] or d["fallback"] or d["truncated"]:
            raise RuntimeError(f"Unexpected prefix limit at {seed}/{state.seq}")
        state.advance(action)
    if state.seat != seat:
        raise RuntimeError(f"Wrong seat at {seed}/{seq}")
    req = dict(state.request(), stage="R1", round=1, game_no=game_no)
    old = inspect_arm(clone(players[seat]), req, False, state.target, item["old"])
    new = inspect_arm(clone(players[seat]), req, True, state.target, item["new"])
    x, y = old["candidates"], new["candidates"]
    if any(a[k] != b[k] for a, b in zip(x, y, strict=True) for k in
           ("action", "head", "points", "against", "q", "head_gained", "head_lost")):
        raise RuntimeError("Different candidate set or primary simulation outcomes")
    i = next(i for i, c in enumerate(x) if c["action"] == item["old"])
    j = next(j for j, c in enumerate(y) if c["action"] == item["new"])
    reason = x[j]["reason"]
    cause = "candidate_order" if reason == "supported" and i != j else reason
    stress = new["confirmation"]
    if stress["action"] != y[j]["action"] or not stress["supported"] or not new["applied"]:
        raise ValueError("Unexpected stress result")
    check = comparison(*stress["outcomes"], stress["samples"])
    keep_tempo = new["mode"] == "return_lead" or (new["mode"] == "relay" and
               y[j]["partner_first"] <= y[0]["partner_first"])
    no_strong = _confirm(stress, new["mode"] == "placement", new["post_bomb"],
                         retake=new["after_retake"], preserve_tempo=keep_tempo, strong=False)
    check["passes_without_strong"] = no_strong
    # When both policies switch, each stress comparison uses the original incumbent.
    # The same control sample allows a separate comparison of the two alternatives.
    direct_stress = check.copy() if not i else None
    if i:
        ref = old["confirmation"]
        if (ref["samples"] == stress["samples"] and ref["outcomes"][0] == stress["outcomes"][0]
                and ref["action"] == x[i]["action"]):
            direct_stress = comparison(ref["outcomes"][1], stress["outcomes"][1], ref["samples"])
    return dict(item, cause=cause, mode=new["mode"], samples=new["samples"], unique=new["unique_deals"],
                old_index=i, new_index=j, old_reason_for_new=reason, strong=y[j].get("strong_finish", False),
                paired_tail=y[j].get("paired_tail"), q_gap=round(y[0]["q"]-y[j]["q"], 6),
                value_delta_old=round(x[j]["value"]-x[0]["value"], 6),
                value_delta_new=round(y[j]["value"]-y[0]["value"], 6),
                main=comparison(y[0], y[j], new["samples"], main=True), stress=check,
                final_actions_main=comparison(y[i], y[j], new["samples"], main=True),
                final_actions_stress=direct_stress, old_trace=old, new_trace=new)


def summarize(rows):
    return dict(deals=len(rows), head=sum(r["delta"]["head"] for r in rows),
                points=sum(r["delta"]["points"] for r in rows),
                doubles=sum(r["delta"]["doubles"] for r in rows),
                gained=sum(r["delta"]["points"] > 0 for r in rows),
                lost=sum(r["delta"]["points"] < 0 for r in rows),
                strong=sum(r["strong"] for r in rows),
                tied=sum(r["stress"]["tie"] for r in rows),
                needs_strong=sum(not r["stress"]["passes_without_strong"] for r in rows),
                seeds=[r["seed"] for r in rows])


def main():
    raw = json.loads(SOURCE.read_text(encoding="utf8"))
    inputs = [SCRIPT.with_name(k) for k in raw["batch_sha256"]]
    frozen = sources(SCRIPT, SOURCE, *inputs)
    for p in inputs:
        if frozen[p.relative_to(ROOT).as_posix()] != raw["batch_sha256"][p.name]:
            raise RuntimeError("Input batch changed")
        if any(frozen[k] != h for k, h in json.loads(p.read_text(encoding="utf8"))["hashes"].items()):
            raise RuntimeError("Evaluate the same frozen policy as the original batches")
    base = template()
    base.model.optimize_phase2 = False
    rows, groups = [], defaultdict(list)
    for item in raw["combined"]["differences"]:
        if "mc" not in item["origin"]:
            continue
        row = evaluate(item, base)
        rows.append(row)
        groups["cause_" + row["cause"]].append(row)
        groups["stress_tie" if row["stress"]["tie"] else "stress_improved"].append(row)
        groups["needs_strong" if not row["stress"]["passes_without_strong"] else "passes_without_strong"].append(row)
        print(row["seed"], row["cause"], row["main"]["head"], row["main"]["net"],
              row["stress"]["head"], row["stress"]["net"], row["stress"]["passes_without_strong"],
              row["delta"]["points"], flush=True)
    if frozen != sources(SCRIPT, SOURCE, *inputs) or len(rows) != raw["combined"]["mc_all"]["deals"]:
        raise RuntimeError("Incomplete audit or modified files")
    out = dict(summary=summarize(rows), groups={k:summarize(v) for k,v in groups.items()},
               rows=rows, hashes=frozen, definitions=[
                   "Primary and stress [incumbent, selected] are counts of team heads and sums of team points minus opponent points.",
                   "A tie requires equal head counts and net sums. The incumbent is the pre-search action. Four pairs also change the old search winner.",
                   "final_actions_* compares actual A and B root choices, only when their stress control samples match.",
                   "passes_without_strong reruns the confirmation gate with strong=False on the same new winner, without changing the main ranking.",
                   "delta is observed over the pair, including all later moves. Grouped results do not establish causal effects."])
    with SCRIPT.with_suffix(".json").open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(out["summary"], out["groups"])


if __name__ == "__main__":
    main()
