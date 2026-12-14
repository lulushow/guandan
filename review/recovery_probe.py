"""Match the original decisions by prefix and exercise the four key cases on localhost."""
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


def original_cases(reference,comparison):
    current = {(c["seed"],c["step"]):c for c in comparison["cases"]}
    rows = []
    for old in reference["cases"]:
        seed,step = old["seed"],old["step"]
        c = current[seed,step]
        if (old["prefix_sha256"]!=c["prefix_sha256"] or old["seat"]!=c["seat"]
                or c["source"] in ("upstream","budget")):
            raise ValueError("Prefix or upstream mismatch")
        results = [c["options"][c[k]] for k in ("old_index","new_index")]
        trap = any(o["control_delta"]>0 and o["head_delta"]<0 for o in old["options"])
        row = dict(seed=seed,step=step,trap=trap,prefix_sha256=c["prefix_sha256"],
                   v4_reason=c["v4"]["reason"])
        for name,item in zip(("v3","v4"),results):
            row[name] = dict(action=item["action"],head=item["outcome"]["team_first"],
                             control=item["outcome"]["trick_control"])
        rows.append(row)
    return rows


def run(archive,reference,comparison):
    files = [archive,reference,comparison]
    raw = [f.read_bytes() for f in files]
    data,old,trial = [json.loads(b) for b in raw]
    digests = {p.name:sha256(b).hexdigest() for p,b in zip(files,raw)}
    if digests[archive.name]!=old["input_sha256"] or digests[archive.name]!=trial["inputs"][0]["sha256"]:
        raise ValueError("Different source trajectory")
    hashes = http_support.fingerprints()
    if any(hashes[k]!=v for k,v in trial["source_sha256"].items() if k in hashes):
        raise ValueError("Rebuild the regression report for this runtime")
    cases = original_cases(old,trial)
    paths = {r["seed"]:r["baseline_path"] for r in data["results"]}
    source = {(r["seed"],r["step"]):r for r in trial["cases"]}
    server = http_support.Instance("A",http_mc.ports()[0])
    rows,probes = [],[]
    try:
        server.ready()
        for row in cases:
            if not row["trap"] and row["v3"]["head"]==row["v4"]["head"]:
                continue
            seed,step = row["seed"],row["step"]
            case = source[seed,step]
            state = ReplayState(deal(seed))
            chosen = case["options"][case["new_index"]]
            # For a head flip, also check that the next leads work in the real policy.
            tail = chosen["path"] if row["v3"]["head"]!=row["v4"]["head"] else chosen["path"][:1]
            for t in paths[seed][:step-1]+tail:
                if (t["step"],t["seat"])!=(state.seq,state.seat):
                    raise ValueError("Invalid archived prefix")
                if state.seat==case["seat"]:
                    req = dict(state.request(),game_no=seed+1_000_001)
                    action,call = http_mc.Instance.act(server,req)
                    if signature(action)!=signature(t["action"]) or call["history_events"]!=state.seq-1:
                        raise AssertionError(f"Action or history mismatch at {seed} step {state.seq}")
                    rows.append(call)
                    if t["step"]==step:
                        info = server.decision["handoff"]
                        if (info.get("recovery_policy")!="paired_head" or info["reason"]!=row["v4_reason"]
                                or info["applied"]!=case["v4"]["applied"]):
                            raise AssertionError("Unexpected recovery result")
                        for section in (info,info.get("verification",{})):
                            for item in section.get("candidates",[]):
                                if validate(req["hand"],item["action"],state.target):
                                    raise AssertionError("Illegal recovery candidate")
                                if (item["control_head_gained"]+item["control_head_lost"]
                                        +item["control_no_head"]!=item["control_gained"]):
                                    raise AssertionError("Paired counts do not add up")
                        probes.append(dict(seed=seed,step=step,http_ms=call["http_ms"],
                                           response=action,handoff=info))
                state.advance(t["action"])
    finally:
        server.close()
    summary = http_mc.summary(rows)
    if (len(cases)!=16 or sum(c["trap"] for c in cases)!=3 or len(probes)<3 or
            server.errors or summary["act_over_2s"] or summary["callbacks_over_2s"] or
            summary["fallbacks"] or summary["server_over_budget"] or summary["truncated"]
            or hashes!=http_support.fingerprints()):
        raise RuntimeError("Incomplete or failed local HTTP check")
    return dict(source_sha256=hashes,files=digests,cases=cases,summary=summary,probes=probes)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--comparison",type=Path,default=ROOT/"review/recovery_final_regression.json")
    parser.add_argument("--output",type=Path,default=ROOT/"review/recovery_final_probe.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    result=run(ROOT/"review/handoff_verified_trials.json",ROOT/"review/handoff_verified_replies.json",
               args.comparison)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(result["summary"])
