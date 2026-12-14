"""Loopback check of two actual delivery decisions and a blocked-offer response."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

from review import http_mc, http_support
from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from review.replay_export import signature
from rules import validate


def run():
    source = http_support.fingerprints()
    path = ROOT / "review/delivery_followup.json"
    raw = path.read_bytes()
    examples = {r["seed"]:r for r in json.loads(raw)["results"]}
    rows, probes = [], []
    server = http_support.Instance("A",http_mc.ports()[0])
    try:
        server.ready()
        for seed,stop in [(6550141,48),(6550146,80)]:
            sample = examples[seed]
            case = next(c for c in sample["cases"] if c["root_changed"])
            moves = sample["baseline_path"][:case["step"]-1]+case["alternative_path"]
            state = ReplayState(deal(seed))
            for t in moves[:stop]:
                if t["step"] != state.seq or t["seat"] != state.seat:
                    raise AssertionError("Incorrect public prefix")
                if state.seat == case["seat"]:
                    req = dict(state.request(),game_no=seed+1_000_001)
                    action,row = http_mc.Instance.act(server,req)
                    info = server.decision.get("delivery")
                    if signature(action)!=signature(t["action"]) or row["history_events"]!=state.seq-1:
                        raise AssertionError(f"Replay drift at {seed} step {state.seq}")
                    if info:
                        if any(validate(req["hand"],c["action"],state.target)
                               for c in info.get("candidates",())):
                            raise AssertionError("Invalid root in delivery trace")
                        if info["applied"] and signature(info["selected"])!=signature(action):
                            raise AssertionError("Delivery action not used")
                        probes.append(dict(seed=seed,step=state.seq,seat=state.seat,
                                           response=action,delivery=info))
                    rows.append(row)
                state.advance(t["action"])
    finally:
        server.close()
    summary = http_mc.summary(rows)
    if (server.errors or summary["fallbacks"] or summary["truncated"] or
            summary["act_over_2s"] or summary["callbacks_over_2s"] or
            source != http_support.fingerprints() or
            {(p["seed"],p["step"],p["delivery"]["mode"]) for p in probes} !=
            {(6550141,48,"offer"),(6550146,76,"offer"),(6550146,80,"recover")}):
        raise AssertionError("Incomplete or failed HTTP exercise")
    return dict(source_sha256=source,fixture_sha256=sha256(raw).hexdigest(),summary=summary,probes=probes)


if __name__=="__main__":
    result = run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["summary"])
