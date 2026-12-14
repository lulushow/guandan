"""Replay offer changes and ordinary, bomb, and pass recoveries over local HTTP."""
from argparse import ArgumentParser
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


def run(paths):
    source = http_support.fingerprints()
    examples,fixtures = {},{}
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        if any(source[name]!=sha for name,sha in data["source_sha256"].items() if name in source):
            raise ValueError("Rebuild the development examples with this policy first")
        examples.update({r["seed"]:r for r in data["results"]})
        fixtures[path.name] = sha256(raw).hexdigest()
    rows, probes = [], []
    server = http_support.Instance("A",http_mc.ports()[0])
    try:
        server.ready()
        for seed,lead,stop in [(6550146,76,80),(6550166,71,75),(7510310,54,58),(7510353,65,65)]:
            sample = examples[seed]
            case = next(c for c in sample["cases"] if c["step"]==lead)
            expected = {item["step"]:item["trace"] for item in case["handoff"] if item["step"]<=stop}
            suffix = case["alternative_path"] or case.get("baseline_suffix") or sample["baseline_path"][lead-1:]
            moves = sample["baseline_path"][:lead-1]+suffix
            state = ReplayState(deal(seed))
            for t in moves[:stop]:
                if (state.seq,state.seat)!=(t["step"],t["seat"]):
                    raise AssertionError("Incorrect public prefix")
                if state.seat==case["seat"]:
                    req = dict(state.request(),game_no=seed+1_000_001)
                    action,row = http_mc.Instance.act(server,req)
                    info = server.decision.get("handoff")
                    if signature(action)!=signature(t["action"]) or row["history_events"]!=state.seq-1:
                        raise AssertionError(f"Replay drift at {seed} step {state.seq}")
                    if info:
                        if state.seq in expected:
                            ref = expected.pop(state.seq)
                            if (any(ref[k]!=info[k] for k in ("mode","applied","reason","selected"))
                                    or len(info.get("candidates",()))<2):
                                raise AssertionError("Handoff trace differs from the recorded choice")
                        for section in (info,info.get("verification",{})):
                            if any(validate(req["hand"],c["action"],state.target)
                                   for c in section.get("candidates",())):
                                raise AssertionError("Invalid candidate in handoff trace")
                        if info["applied"] and signature(info["selected"])!=signature(action):
                            raise AssertionError("Final action mismatch")
                        probes.append(dict(seed=seed,step=state.seq,seat=state.seat,
                                           http_ms=row["http_ms"],response=action,handoff=info))
                    rows.append(row)
                state.advance(t["action"])
            if expected or not probes or (probes[-1]["seed"],probes[-1]["step"])!=(seed,stop):
                raise AssertionError("Missing live handoff trace")
    finally:
        server.close()
    summary = http_mc.summary(rows)
    if (server.errors or summary["fallbacks"] or summary["truncated"] or summary["server_over_budget"]
            or summary["act_over_2s"] or summary["callbacks_over_2s"]
            or source != http_support.fingerprints()):
        raise AssertionError("Failed local HTTP check")
    return dict(source_sha256=source,fixture_sha256=fixtures,summary=summary,probes=probes)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,nargs="+",default=[ROOT/"review/handoff_tuned_natural.json",
                                                               ROOT/"review/handoff_tuned_recheck.json"])
    parser.add_argument("--output",type=Path,default=ROOT/"review/handoff_verified_probe.json")
    args = parser.parse_args()
    result = run(args.input)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(result["summary"])
