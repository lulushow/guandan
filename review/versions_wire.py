"""Manual 4.4.2 wire check and localhost HTTP comparison of two unmodified agents."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations, product
import json
import os
from pathlib import Path
from queue import Queue
from random import Random
import subprocess
import sys
from threading import Thread
from time import perf_counter

import psutil

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

from review import http_mc as http

SEED = 11340000
FACES = "2 3 4 5 6 7 8 9 10 J Q K A".split()
SUITS = "SHDC"
CARDS = [s+r for s in SUITS for r in FACES]
STOCK = [c for c in (CARDS+["BJ","RJ"])*2 if c!="H2"]
ORDER = ["A",*FACES]
RUNS = {tuple(ORDER[i:i+5]):i+5 for i in range(10)}
STRAIGHTS = ("STRAIGHT","STRAIGHT_FLUSH")
HOLES = tuple(positions for n in range(3) for positions in combinations(range(5),n))


def ordered(hand,action):
    """Only public wire fields. Do not use rules.expand/classify/validate for order."""
    cards = action["cards"]
    if action["action"]!="play" or len(cards)!=5 or Counter(cards)-Counter(hand):
        raise ValueError("Invalid physical subset")
    if any(c not in CARDS or n>2 for c,n in Counter(cards).items()):
        raise ValueError("Unknown or overused card")
    effective = list(cards)
    if "wildcard" in action:
        wild = action["wildcard"]
        if set(wild)!={"H2"}:
            raise ValueError("Non-H2 wildcard")
        targets = wild["H2"].split(",")
        if len(targets)!=cards.count("H2") or any(c not in CARDS for c in targets):
            raise ValueError("Invalid target count or face")
        it = iter(targets)
        effective = [next(it) if c=="H2" else c for c in cards]
    high = RUNS.get(tuple(c[1:] for c in effective))
    if not high:
        raise ValueError("Out of sequence after substitutions")
    flush = len({c[0] for c in effective})==1
    return ("STRAIGHT_FLUSH" if flush else "STRAIGHT"),high


def manual_cases():
    return [
        ("manual", "H4 H5 H6 H7 H2", "H8"),
        ("ace_low", "SA C2 D3 S4 C5", None),
        ("ace_high", "S10 CJ DQ SK HA", None),
        ("two_substitutions", "H2 S8 S9 S10 H2", "S7,SJ"),
        ("one_natural_one_wild", "HA H2 H3 H4 H2", "H2,H5"),
        ("natural_H2", "SA H2 D3 S4 C5", None),
    ]


def positions_check(engine):
    """Exhaustive natural suit choices and substitution positions for five-card sequences."""
    counts = Counter()
    for ranks,highest in RUNS.items():
        for suits in product(SUITS,repeat=5):
            effective = [s+r for s,r in zip(suits,ranks)]
            want = "STRAIGHT_FLUSH" if len(set(suits))==1 else "STRAIGHT"
            for holes in HOLES:
                hand = ["H2" if i in holes else c for i,c in enumerate(effective)]
                if hand.count("H2")>2:
                    counts["physically_impossible"]+=1
                    continue
                targets = [c for h,c in zip(hand,effective) if h=="H2"]
                wild = {"H2":",".join(targets)} if hand!=effective else None
                move = engine.classify(hand,wild)
                wire = move.response()
                if ((want,highest)!=ordered(hand,wire) or (move.kind,move.main)!=(want,highest)
                        or wire["cards"]!=hand or wire.get("wildcard")!=wild):
                    raise AssertionError((hand,wild,wire))
                counts["checked"]+=1
                counts[want]+=1
                counts["wild"]+=int(bool(wild))
                counts["double_H2"]+=int(bool(wild) and len(targets)==2)
    return counts


def directed_hands():
    for _,text,_ in manual_cases():
        yield text.split()
    for ranks in RUNS:
        for suits in ("SSSSS","SHDCS"):
            for holes in HOLES:
                hand = ["H2" if i in holes else s+r for i,(s,r) in enumerate(zip(suits,ranks))]
                if hand.count("H2")<=2:
                    yield hand


def natural_hands(n):
    rng = Random(SEED)
    for i in range(n):
        hand = rng.sample(STOCK,27-i%3)+["H2"]*(i%3)
        rng.shuffle(hand)
        yield hand


def check_module(engine):
    directed = list(directed_hands())
    generated = Counter()
    for i,hand in enumerate(directed+list(natural_hands(512))):
        found = False
        for move in engine.generate(hand):
            if move.kind not in STRAIGHTS:
                continue
            found = True
            action = move.response()
            if ordered(hand,action)!=(move.kind,move.main):
                raise AssertionError(action)
            if engine.validate(hand,action,None):
                raise AssertionError("Rule validator rejected sequence")
            generated[move.kind]+=1
            generated["checked"]+=1
            generated["ace_low"]+=int(move.main==5)
            generated["ace_high"]+=int(move.main==14)
            generated["wild"]+=int(bool(move.targets))
            generated["double_H2"]+=int(move.cards.count("H2")==2)
        if i<len(directed) and not found:
            raise AssertionError(("Missing straight",hand))
    rejected = 0
    for _,text,targets in manual_cases():
        hand = text.split()
        action = dict(action="play",cards=hand)
        if targets:
            action["wildcard"]={"H2":targets}
        ordered(hand,action)
        if engine.validate(hand,action,None):
            raise AssertionError(action)
        for i,j in combinations(range(5),2):
            if hand[i]==hand[j]:
                continue
            moved = hand.copy()
            moved[i],moved[j] = moved[j],moved[i]
            bad = dict(action,cards=moved)
            try:
                ordered(hand,bad)
            except ValueError:
                pass
            else:
                raise AssertionError(bad)
            if engine.validate(hand,bad,None)!="INVALID_COMBINATION":
                raise AssertionError(("Incorrect order accepted",bad))
            rejected+=1
    return dict(exhaustive=positions_check(engine),directed=len(directed),random_hands=512,
                generated=generated,negative_tests=rejected)


class Instance(http.Instance):
    def __init__(self,root):
        self.name,self.port="A",http.ports()[0]
        self.events,self.errors=Queue(),0
        self.started=perf_counter()
        self.process=subprocess.Popen(
            [sys.executable,"-B",str(root/"server.py"),"--host",http.HOST,"--port",str(self.port),
             "--instance",self.name,"--profile","danlm","--budget",str(http.BUDGET),"--trace-decisions"],
            cwd=root,env=dict(os.environ,PYTHONHASHSEED="0",PYTHONIOENCODING="utf-8"),
            stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,encoding="utf8")
        self.reader=Thread(target=self._read,daemon=True)
        self.reader.start()
        self.memory=psutil.Process(self.process.pid)

    def private_mib(self):
        memory=self.memory.memory_info()
        return round((memory.private if hasattr(memory,"private") else self.memory.memory_full_info().uss)/2**20,2)


def query(hand,index):
    return dict(round=0,stage="DEBUG",game_no=SEED+index,seq=61 if len(hand)==5 else 1,
                seat="S",hand=hand,level="2",finished=[],
                current_trick=[dict(seat=s,action="pass",cards=None,card_type=None) for s in "ENW"])


def check_http(root,engine):
    # The early lead workload exercises DanLM. The five-card challenge must
    # exercise direct finishes, even for the low-A and two-H2 boundaries.
    server=Instance(root)
    challenge,initial,examples,counts,actions=[],[],[],Counter(),[]
    memory={}
    try:
        warm=server.ready()["ready_ms"]
        for i,hand in enumerate(natural_hands(160),1):
            action,log=server.act(query(hand,i))
            if engine.validate(hand,action,None):
                raise AssertionError(action)
            move=engine.classify(action["cards"],action.get("wildcard"))
            if move.kind in STRAIGHTS:
                ordered(hand,action)
                counts["opening_sequences"]+=1
            initial.append(log)
            actions.append(action)
            if i in (16,64,112,160):
                memory[str(i)]=server.private_mib()
        for i,hand in enumerate(directed_hands(),1):
            action,log=server.act(query(list(reversed(hand)),1000+i))
            kind,high=ordered(hand,action)
            if engine.validate(hand,action,None):
                raise AssertionError(action)
            if i==1 and action!={"action":"play","cards":hand,"wildcard":{"H2":"H8"}}:
                raise AssertionError("Manual example differs")
            if i<=6:
                examples.append(dict(input=list(reversed(hand)),action=action,highest_position=high))
            counts[kind]+=1
            counts["wild"]+=int("wildcard" in action)
            counts["double_H2"]+=int(hand.count("H2")==2)
            counts["ace_low"]+=int(high==5)
            counts["ace_high"]+=int(high==14)
            challenge.append(log)
            actions.append(action)
    finally:
        server.close()
    all_calls=http.summary(initial+challenge)
    return dict(ready_ms=warm,initial=http.summary(initial),challenge=http.summary(challenge),
                all_calls=all_calls,stderr_errors=server.errors,private_mib_by_opening_request=memory,
                private_growth_mib=round(memory["160"]-memory["16"],2),
                counts=counts,examples=examples),actions


def fingerprints(root):
    files = list(root.glob("*.py")) + list((root/"models").glob("*.json"))
    files += list((root/"models"/"DanLM_v1").glob("*.pt"))+list((root/"vendor"/"danlm").glob("*.py"))
    return {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def run(other):
    results,choices={},{}
    for name,root in (("workspace",ROOT),("claude",other)):
        digest=fingerprints(root)
        spec=spec_from_file_location(name+"_wire_rules",root/"rules.py")
        engine=spec.loader and module_from_spec(spec)
        sys.modules[spec.name]=engine
        spec.loader.exec_module(engine)
        rules=check_module(engine)
        print(name,rules,flush=True)
        live,choices[name]=check_http(root,engine)
        if digest!=fingerprints(root):
            raise RuntimeError("Code changed during the probe")
        results[name]=dict(root=str(root),sha256=digest,rules=rules,http=live)
        print(name,live["all_calls"],live["private_mib_by_opening_request"],flush=True)
    differences = [i+1 for i,(a,b) in enumerate(zip(choices["workspace"],choices["claude"],strict=True)) if a!=b]
    return dict(seed=SEED,python=sys.version,host=http.HOST,platform=sys.platform,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                definitions=[
                    "Manual 4.4.2 order is checked independently by applying comma-separated H2 targets in appearance order and looking for an exact ascending window in A23456789 10 JQKA.",
                    "Exhaustive cases include all ten consecutive windows, suit choices and zero, one or two H2 substitution positions. Physically impossible triples of H2 are skipped. Distinct constructions may encode the same message.",
                    "The generator sample uses 512 hands without replacement, with exactly 0/1/2 H2 by rotation. Negative tests swap two different cards.",
                    "Both real server processes listen only on loopback. Each receives the same 160 synthetic 27-card first decisions, then synthetic five-card finishing snapshots at seq 61 without history. All requests have a corresponding callback.",
                    "Initial memory growth is Windows private bytes after opening 160 minus opening 16. This single-process workload is not a Linux ECS benchmark. Neither server received an arena match.",
                    "The outgoing order for mixed natural and substituted H2 was tested locally. Remote acceptance of wildcard syntax was not measured."],
                initial_differences=[i for i in differences if i<=160],
                challenge_differences=[i-160 for i in differences if i>160],versions=results)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--other",type=Path,default=Path("D:/code/guandan_agents"))
    parser.add_argument("--output",type=Path,default=Path(__file__).with_suffix(".json"))
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    result=run(args.other.resolve())
    with args.output.open("x",encoding="utf8") as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
    print("Differences:",result["initial_differences"],result["challenge_differences"])
