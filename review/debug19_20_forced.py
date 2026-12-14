"""Game 20 after step 57. Retrospective proof using the deal, not a live policy."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
folder=ROOT/Path('export/guandan-export-TEAM-2ec89dd62cfb4d22-20261214-135156')
from review.replay_export import read_export,recorded_action
from review.debug1_branches import ReplayState
games=sorted((g for g in read_export(folder) if g['gameNo'] in (19,20)),key=lambda g:g['gameNo'])
from copy import deepcopy
from rules import generate,beats
g=games[1]
state=ReplayState(g['initialHands'])
for t in g['steps'][:57]:
 assert state.seat==t['seat'] and not state.finished
 state.advance(recorded_action(t))
assert state.seat=='E' and state.seq==58
def prove(s):
 if s.finished:
    assert s.finished==['S']
    return 1
 seat=s.seat
 if seat=='S':
    action={'action':'play','cards':'C4 D4 D4 H4 S4'.split()} if len(s.hands['S'])==9 else {'action':'play','cards':'D7 H7 S7 H2'.split(),'wildcard':{'H2':'C7'}}
    opts=[action]
 elif seat=='N':
    opts=[{'action':'pass'}]
 else:
    opts=[m.response() for m in generate(s.hands[seat]) if beats(m,s.target)]
    assert s.target is not None
    opts.append({'action':'pass'})
 paths=0
 for a in opts:
    u=deepcopy(s)
    u.advance(a)
    paths+=prove(u)
 return paths
if __name__=="__main__":
 print("Number of legal East/West branches ending with South first if North passes:",prove(state))
