from functools import lru_cache
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from review.replay_export import read_export, recorded_action
from review.debug1_branches import ReplayState
from rules import generate, beats, rank, classify

SEATS = ('N','W','E')
def hand(cards):
    return tuple(sorted(rank(c) if c!='H2' else c for c in cards))

@lru_cache(None)
def moves(cards):
    # These specific positions cannot form a straight of any suit.
    data=[r if r in ('H2','BJ','RJ') else 'S'+r for r in cards]
    actions={}
    for m in generate(data,variants=None):
        assert m.kind not in ('TRIPLE_PAIR','STRAIGHT','STRAIGHT_FLUSH')
        actions[hand(m.cards),m.main]=(m,tuple(sorted((Counter(cards)-Counter(hand(m.cards))).elements())))
    return tuple(actions.values())

def placed(hands):
    return sum(not h for h in hands)

def after(hands,actor):
    for i in range(1,4):
        if hands[(actor+i)%3]:return (actor+i)%3

def apply(hands,actor,target,leader,passes,newmove,rest,second):
    if newmove is None:
        left=3-placed(hands)
        if passes+1>=left-int(bool(hands[leader])):
            nxt=leader if hands[leader] else 3-leader
            return search(hands,nxt,None,None,0,second)
        return search(hands,after(hands,actor),target,leader,passes+1,second)
    if not rest:
        if actor==0:return 3-placed(hands)
        if second or placed(hands)>0:return 1 if placed(hands)>0 else 2
    states=list(hands)
    states[actor]=rest
    return search(tuple(states),after(states,actor),newmove,actor,0,second)

@lru_cache(None)
def search(hands,actor,target,leader,passes,second):
    values=[]
    for move, rest in moves(hands[actor]):
        if not beats(move,target): continue
        value=apply(hands,actor,target,leader,passes,move,rest,second)
        if actor==0 and value==3-placed(hands): return value
        if actor!=0 and value==1: return value
        values.append(value)
    if target is not None:
        values.append(apply(hands,actor,target,leader,passes,None,None,second))
    return (max if actor==0 else min)(values)

def root(hands,target):
    answers={}
    for move,rest in moves(hands[0]):
        if beats(move,target):
            answers[' '.join(hand(move.cards))]=apply(hands,0,target,2,0,move,rest,False)
    if target is not None:
        answers['pass']=apply(hands,0,target,2,0,None,None,False)
    return answers

def analyse(st):
    actual=tuple(hand(st.hands[s]) for s in SEATS)
    print(st.seq,actual,root(actual,st.target),flush=True)
    pool=actual[1]+actual[2]
    scenarios=Counter(tuple(sorted(w)) for w in combinations(pool,len(actual[1])))
    stats=defaultdict(Counter)
    for w,num in scenarios.items():
        e=tuple(sorted((Counter(pool)-Counter(w)).elements()))
        values=root((actual[0],w,e),st.target)
        for action,result in values.items():stats[action][result]+=num
    print(st.seq,'score upper bounds by omniscient minimax weighted counts, n',sum(scenarios.values()),dict(stats),search.cache_info(),flush=True)
for g in read_export(max(Path('export').glob('guandan-*'))):
    if g['gameNo'] not in (5,7):continue
    st=ReplayState(g['initialHands'])
    for row in g['steps']:
        if st.seq in ([87,90] if g['gameNo']==5 else [73]):analyse(st)
        st.advance(recorded_action(row))
