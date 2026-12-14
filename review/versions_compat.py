"""Offline interface and hidden-hand diagnostics for two local agents."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]


def probe(root):
    sys.path.insert(0, str(root))
    from review import arena
    import counter_model as cm
    from chain_risk import make_risk
    from reserve_model import ReserveModel
    from rules import generate, classify, DECK, SEATS
    from mc_rollout import _deals
    from head_rollout import cards
    assert Path(arena.__file__).resolve() == root / "review" / "arena.py"
    assert Path(cm.__file__).resolve() == root / "counter_model.py"
    team = dict(canDebug=True, debugUsed=0, debugLimit=10, checkStatus="PASSED",
                endpoints=[dict(url=u) for u in arena.ENDPOINTS])

    def health(url, **kwargs):
        assert url.endswith("/health")
        return json.dumps(dict(status="ok", instance=arena.ENDPOINTS[url[:-7]], profile="danlm")).encode()

    # No platform or ECS requests. Also fail closed if the mock boundary moves.
    with patch("socket.socket.connect", side_effect=AssertionError("network disabled")), \
            patch.object(arena, "fetch", side_effect=health), \
            patch.object(arena, "api_json", return_value=dict(debugId="local")) as submit, \
            redirect_stdout(io.StringIO()):
        assert arena.play_one(team, "offline") == "local"
        submit.assert_called_once()
    out = dict(api=arena.API, debug_request=submit.call_args.args[1],
               follows_redirects=arena.NoRedirect().redirect_request(None, None, 302, "", {}, "/") is not None)
    req = dict(stage="R1",game_no=1,seat="S")
    if (root / "tail_belief.py").exists():
        import tail_belief as tail
        from review.sparring.pairs import pair_up
        if hasattr(tail, "for_decision"):
            req = tail.for_decision(req,True)
        else:
            tail.ACTIVE = tail.applies("R1")  # previous D-tree implementation
        out["stages"] = {s:tail.applies(s) for s in ("R1","R1P1","R2","CHECK","DEBUG")}
        hands = {s:list(DECK[i::4]) for i,s in enumerate(SEATS)}

        def mock_game(i, kind, debug):
            return dict(initialHands=hands, mySeats=list("SN" if i==1 else "EW"), gameNo=i,
                        result=dict(myPoints=0,opponentPoints=1), gameId=str(i), kind=kind,
                        debugId=debug, status="FINISHED")

        out["pair_counts"] = {scenario:len(pair_up([mock_game(1,"DEBUG","a"),g])[0])
                              for scenario,g in (("same_session",mock_game(2,"DEBUG","a")),
                                                 ("other_session",mock_game(2,"DEBUG","b")),
                                                 ("other_kind",mock_game(2,"R1",None)))}
        out["single_play"] = {}
        for text in ["D10 D10 H10 H2 S10", "S3 H3 D3 BJ BJ", "S3 H3 D3 S4 H4"]:
            bits = [b for c,n in Counter(text.split()).items() for b in cm._COPIES[c][:n]]
            legal = sorted({m.kind for m in generate(text.split(),variants=None) if m.n==5})
            drawn = (tail.FiveCardHands(bits).draw(Random(1)) if hasattr(tail,"FiveCardHands")
                     else tail.draw(bits,5,Random(1)))
            out["single_play"][text] = dict(legal=legal, forced_available=bool(drawn))
    # One 5-card counter and no competing full house or sequence. No history weights.
    stock = "S10 H10 D10 C10 S10 C3 H4 D6 S8 CK DA"
    bomb = classify("S5 H5 D5 C5 S5".split())
    key = cm.strength(bomb)
    out["counter"] = dict(stock=stock, target="S5 H5 D5 C5 S5")
    for own in (8,9):
        model = make_risk(cm.CounterChoices(),req,dict(S=own,N=3,E=5,W=3),
                          Counter(stock.split()),[],ReserveModel())
        full = sum(max(x,y)>key for (x,y),_ in model.scenarios())
        seed = sum(model.stock) ^ (own << 112) ^ (model.sizes[0] << 120) ^ (model.sizes[1] << 128)
        sample = list(_deals(model,32,Random(seed),float("inf"),calibrated=False))
        hits = sum(max(cm._strongest(a),cm._strongest(b))>key for a,b in sample)
        estimate = model.estimate(bomb)
        out["counter"][str(own)] = dict(estimate, full_of_128=full,sample_of_32=hits)
    stock = "S3 H3 D3 S4 H4 H5 S7 D9 HJ DA RJ"
    model = make_risk(cm.CounterChoices(),req,dict(S=8,N=1,E=5,W=5),Counter(stock.split()),[],ReserveModel())
    hands = [h for _,h in model.scenarios()]
    out["symmetric"] = dict(stock=stock, total=len(hands), whole_by_seat={
        s:sum(any(m.n==5 for m in generate(cards(h[i]),variants=None)) for h in hands)
        for i,s in enumerate(model.enemies)})
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",type=Path)
    cli.add_argument("--other",type=Path,default=Path("D:/code/guandan_agents"))
    cli.add_argument("--output",type=Path,default=HERE.with_suffix(".json"))
    args = cli.parse_args()
    if args.check:
        print(json.dumps(probe(args.check.resolve())))
    else:
        env = dict(os.environ,PYTHONHASHSEED="0",PYTHONPATH="")
        env.pop("ARENA_API",None)
        result = dict(script=sha256(HERE.read_bytes()).hexdigest())
        for k,root in (("A",ROOT),("B",args.other.resolve())):
            cmd = [sys.executable,"-B","-s","-P","-X","utf8",str(HERE),"--check",str(root)]
            result[k] = json.loads(subprocess.check_output(cmd,cwd=root,env=env))
        with args.output.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2)
        print(json.dumps(result))
