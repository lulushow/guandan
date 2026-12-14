"""Competition rule engine. Physical cards and substituted cards are separate."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
from time import monotonic

SUITS = 'SHDC'
RANKS = ('3','4','5','6','7','8','9','10','J','Q','K','A','2','BJ','RJ')
POWER = {r:i+3 for i,r in enumerate(RANKS)}
CODES = tuple(s+r for r in RANKS[:13] for s in SUITS)+('BJ','RJ')
CODESET = set(CODES)
DECK = tuple(c for c in CODES for _ in range(2))
INDEX = {c:i for i,c in enumerate(CODES)}
GUARD = sum(4 << (3*i) for i in range(len(CODES)))
WINDOW = ('A','2','3','4','5','6','7','8','9','10','J','Q','K','A')
SEATS = ('S','E','N','W')
PARTNER = {s:SEATS[(i+2)%4] for i,s in enumerate(SEATS)}

def rank(c): return c if c in ('BJ','RJ') else c[1:]
def strength(c): return POWER[rank(c)]
def card_key(c): return strength(c), 4-SUITS.index(c[0]) if c[0] in SUITS and c not in ('BJ','RJ') else 0

def mask(cards): return sum(1 << (3*INDEX[c]) for c in cards)
def contains(state, sub): return ((state | GUARD)-sub)&GUARD == GUARD

def expand(cards, wild=None):
    if not cards or any(c not in CODESET for c in cards): raise ValueError('INVALID_COMBINATION')
    if not wild: return tuple(cards)
    if not isinstance(wild,dict) or set(wild) != {'H2'} or not isinstance(wild['H2'],str): raise ValueError('WILDCARD_MISSING')
    targets=wild['H2'].split(',')
    if len(targets)!=cards.count('H2') or not targets or any(c not in CODESET or c in ('BJ','RJ') for c in targets): raise ValueError('WILDCARD_MISSING')
    it=iter(targets)
    return tuple(next(it) if c=='H2' else c for c in cards)

@dataclass(frozen=True, slots=True)
class Move:
    cards: tuple
    targets: tuple
    kind: str
    tier: int
    main: int
    suit: int=0
    bits: int=0
    @property
    def n(self): return len(self.cards)
    @property
    def wild_used(self): return self.cards.count('H2')
    def response(self):
        d={'action':'play','cards':list(self.cards)}
        if self.targets: d['wildcard']={'H2':','.join(self.targets)}
        return d

def classify(cards, wild=None):
    cards=tuple(cards)
    effective=expand(cards,wild)
    ranks=tuple(map(rank,effective)); n=len(cards); counts=Counter(ranks)
    targets=tuple(wild['H2'].split(',')) if wild else ()
    def m(kind,tier,main,suit=0): return Move(cards,targets,kind,tier,main,suit,mask(cards))
    if n==4 and counts=={'BJ':2,'RJ':2}: return m('FOUR_JOKERS',6,0)
    if len(counts)==1:
        r=ranks[0]; p=POWER[r]
        if n==1: return m('SINGLE',1,p)
        if n==2: return m('PAIR',1,p)
        if n==3 and r not in ('BJ','RJ'): return m('TRIPLET',1,p)
        if 4<=n<=10 and r not in ('BJ','RJ'): return m('BOMB',2 if n==4 else 3 if n==5 else 5,p)
    if n==5 and sorted(counts.values())==[2,3]: return m('TRIPLET_WITH_PAIR',1,POWER[next(r for r,v in counts.items() if v==3)])
    # Ordered wire representation: A may occupy low OR high position, never wrap.
    for k,reps,kind in ((5,1,'STRAIGHT'),(3,2,'TRIPLE_PAIR'),(2,3,'STEEL_PLATE')):
        if n!=k*reps: continue
        for start in range(15-k):
            expected=tuple(r for r in WINDOW[start:start+k] for _ in range(reps))
            if ranks==expected:
                if kind=='STRAIGHT' and len({c[0] for c in effective})==1:
                    return m('STRAIGHT_FLUSH',4,start+k,4-SUITS.index(effective[0][0]))
                return m(kind,1,start+k)
    raise ValueError('INVALID_COMBINATION')

def beats(a,b):
    if b is None: return True
    if a.tier!=b.tier: return a.tier>b.tier
    if a.tier==1: return a.kind==b.kind and a.n==b.n and a.main>b.main
    if a.tier==6: return False
    if a.tier==5: return (a.n,a.main)>(b.n,b.main)
    if a.tier==4: return (a.main,a.suit)>(b.main,b.suit)
    return a.main>b.main

def table_target(trick):
    best=None; owner=None
    for row in trick:
        if row.get('action')=='play':
            cards=row.get('cards') or []
            try: a=classify(cards,row.get('wildcard') or {})
            except ValueError:
                # Incoming plays are already accepted by the referee. Try canonical
                # rank order only for noncanonical incoming representation.
                effective=expand(tuple(cards),row.get('wildcard') or {})
                if len(cards) not in (5,6): raise
                a=None
                for low in (True,False):
                    idx=sorted(range(len(cards)), key=lambda i: (1 if rank(effective[i])=='A' and low else 2 if rank(effective[i])=='2' else POWER[rank(effective[i])]))
                    cc=tuple(cards[i] for i in idx); tt=tuple(effective[i] for i in idx if cards[i]=='H2')
                    try: a=classify(cc,{'H2':','.join(tt)} if row.get('wildcard') else None); break
                    except ValueError: continue
                if a is None: raise ValueError('unrecognized table play')
            if best is None or beats(a,best): best,owner=a,row['seat']
    return best,owner

def validate(hand,response,target):
    if not isinstance(response,dict): return 'INVALID_JSON'
    if response.get('action')=='pass': return 'LEADING_PASS' if target is None else None
    if response.get('action')!='play' or not isinstance(response.get('cards'),list): return 'INVALID_JSON'
    cards=response['cards']
    if any(not isinstance(c,str) or c not in CODESET for c in cards): return 'CARD_NOT_IN_HAND'
    if Counter(cards)-Counter(hand): return 'CARD_NOT_IN_HAND'
    try: m=classify(cards,response.get('wildcard'))
    except ValueError as e: return str(e)
    return None if beats(m,target) else 'CANNOT_BEAT'

def fallback(hand, target):
    return {'action':'pass'} if target is not None else {'action':'play','cards':[min(hand,key=card_key)]}

def generate(hand, deadline=float('inf'), variants=12):
    """Template enumeration, bounded suit variants. Includes natural singles always.
    All rank templates, selected physical realizations. With variants=None a
    natural hand is enumerated without limiting suit combinations.
    """
    by={r:[] for r in RANKS}; wilds=hand.count('H2')
    for c in sorted(hand,key=card_key):
        if c!='H2': by[rank(c)].append(c)
    result={}
    def add(cards,targets=()):
        w={'H2':','.join(targets)} if targets and any(t!='H2' for t in targets) else None
        try: m=classify(tuple(cards),w)
        except ValueError: return
        # Keep alternate declarations if they affect effective classification/strength.
        key=(m.bits,m.kind,m.main,m.suit)
        result.setdefault(key,m)
    for c in set(hand): add((c,))
    # Dedicated same-suit templates (including natural H2 and two wildcards).
    for s in SUITS:
        for start in range(10):
            need=[s+r for r in WINDOW[start:start+5]]
            missing=[c for c in need if c=='H2' or c not in hand]
            if len(missing)<=wilds:
                cc=tuple('H2' if c in missing else c for c in need)
                add(cc,tuple(missing))
    def group_options(r,n):
        natural=by[r]; out=[]
        for w in range(max(0,n-len(natural)),min(n,wilds if r not in ('BJ','RJ') else 0)+1):
            k=n-w
            if not 0<=k<=len(natural): continue
            # Prefer few wildcards, then retain several suit choices.
            combos=sorted(set(combinations(natural,k)))
            if variants is not None and len(combos)>4: combos=[combos[0],combos[len(combos)//3],combos[2*len(combos)//3],combos[-1]]
            for c in combos:
                out.append((c+('H2',)*w,tuple(('H2' if r=='2' else 'C'+r) for _ in range(w)),w))
        return out
    options={(r,n):group_options(r,n) for r in RANKS for n in range(1,min(10,len(by[r])+wilds)+1)}
    def emit(spec):
        if monotonic()>=deadline: return
        opts=[options.get((r,n),[]) for r,n in spec]
        if any(not o for o in opts): return
        emitted=0
        # Enumerate in total wildcard-count order to avoid arbitrary early pruning.
        for budget in range(wilds+1):
            count=0
            def parts_for(i,left,parts):
                if i==len(opts):
                    if left==0: yield parts
                    return
                for opt in opts[i]:
                    if opt[2]<=left:
                        yield from parts_for(i+1,left-opt[2],parts+(opt,))
            for parts in parts_for(0,budget,()):
                if monotonic()>=deadline: return
                cc=tuple(c for p in parts for c in p[0]); tt=tuple(c for p in parts for c in p[1])
                add(cc,tt); count+=1; emitted+=1
                if variants is not None and (count>=max(2,variants//(wilds+1)) or emitted>=variants): break
            if variants is not None and emitted>=variants: break
    # Bombs and all same-rank groups first, then multi-rank structures.
    for r in RANKS:
        for n in range(2,min(10,len(by[r])+wilds)+1): emit(((r,n),))
    if hand.count('BJ')==2 and hand.count('RJ')==2: add(('BJ','BJ','RJ','RJ'))
    for k,reps in ((5,1),(3,2),(2,3)):
        for start in range(15-k): emit(tuple((r,reps) for r in WINDOW[start:start+k]))
    for r in RANKS[:13]:
        for q in RANKS:
            if q!=r: emit(((r,3),(q,2)))
    return list(result.values())
