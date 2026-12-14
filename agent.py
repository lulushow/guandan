"""Independent observation, constrained inference and deadline-bounded policy."""
from collections import Counter, defaultdict
from copy import copy
from math import comb
from time import monotonic
from danlm_history import ObservedHistory
from rules import *

class History:
    def __init__(self): self.reset(None)
    def reset(self,key):
        self.key=key; self.last_seq=-1; self.prev_hand=None; self.prev_finished=set()
        self.seen={s:Counter() for s in SEATS}; self.actions={}; self.uncertain=0
        self.last_rows={}; self.finished=set(); self.last_response=None
    def update(self,req):
        key=(req['round'],req['stage'],req['game_no'],req['seat'])
        if key!=self.key: self.reset(key)
        seq=req['seq']; seat=req['seat']; hand=Counter(req['hand'])
        if seq<=self.last_seq: return
        self.finished={x['seat'] for x in req.get('finished',[])}
        if self.prev_hand is not None: self.seen[seat].update(self.prev_hand-hand)
        self.prev_hand=hand
        # Normal rotation: infer chronological IDs from seat order. In the endgame,
        # skipped seats / trick reset can make IDs ambiguous; do not invent actions.
        active=[s for s in SEATS if s not in self.finished]
        stable=self.finished==self.prev_finished
        order=SEATS[SEATS.index(seat)+1:]+SEATS[:SEATS.index(seat)]
        recent=[s for s in order if s in active]
        inferred={s:seq-len(recent)+i for i,s in enumerate(recent)}
        gap=seq-self.last_seq
        expected= self.last_seq<0 or gap==len(active)
        for row in req['current_trick']:
            s=row['seat']; sig=(row.get('action'),tuple(row.get('cards') or []),str(row.get('wildcard') or {}))
            if row.get('action')!='play':
                # PASS may be a placeholder; only store as unknown/pass, not a hard constraint.
                self.last_rows[s]=sig; continue
            aid=inferred.get(s,0)
            if stable and expected and aid>max(0,self.last_seq):
                key=(aid,s)
            elif sig!=self.last_rows.get(s):
                key=('observed',seq,s); self.uncertain+=1
            else:
                self.uncertain+=1; continue
            if key not in self.actions:
                cc=Counter(row.get('cards') or [])
                if all(c in CODESET for c in cc):
                    total=Counter()
                    for v in self.seen.values(): total.update(v)
                    # Physical conservation; never double-count impossible observations.
                    if all(total[c]+hand[c]+n<=2 for c,n in cc.items()) and sum(self.seen[s].values())+sum(cc.values())<=27:
                        self.seen[s].update(cc); self.actions[key]=sig
                    else: self.uncertain+=1
            self.last_rows[s]=sig
        self.last_seq=seq; self.prev_finished=set(self.finished)
    def remaining(self,seat):
        return 0 if seat in self.finished else max(1,27-sum(self.seen[seat].values()))
    def unseen(self,hand):
        pool=Counter(DECK); pool.subtract(hand)
        for c in self.seen.values(): pool.subtract(c)
        return +pool

class Inference:
    """Conservative unknown pool, hypergeometric risk proxy (not exact belief)."""
    def __init__(self,history,hand,seat):
        self.pool=history.unseen(hand); self.n=sum(self.pool.values()); self.h=history
        self.seat=seat; self.partner=PARTNER[seat]; self.enemies=[s for s in SEATS if s not in (seat,self.partner) and s not in history.finished]
        self.ranks=Counter(); self.cache={}
        for c,n in self.pool.items(): self.ranks[rank(c)]+=n
    def prob(self,k,d,n):
        if k<=0:return 1.
        d=min(d,self.n); n=min(n,self.n)
        if d<k or n<k or not self.n:return 0.
        key=(k,d,n)
        if key not in self.cache:
            # P(X>=k) for one randomly allocated hidden hand; ignores observed policy.
            low=max(0,d-(self.n-n)); high=min(d,n); den=comb(self.n,d)
            self.cache[key]=sum(comb(n,i)*comb(self.n-n,d-i) for i in range(max(k,low),high+1))/den
        return self.cache[key]
    def risk(self,m):
        if m.tier==6 or not self.enemies:return 0.
        size=max(self.h.remaining(s) for s in self.enemies)
        wc=self.pool['H2']; chances=[]
        if m.kind in ('SINGLE','PAIR','TRIPLET','TRIPLET_WITH_PAIR'):
            k=1 if m.kind=='SINGLE' else 2 if m.kind=='PAIR' else 3
            for r in RANKS:
                if POWER[r]>m.main:
                    cnt=self.ranks[r]+(wc if r not in ('2','BJ','RJ') and k>1 else 0)
                    chances.append(self.prob(k,size,cnt))
        elif m.kind=='BOMB':
            for r in RANKS[:13]:
                k=m.n if POWER[r]>m.main else m.n+1
                chances.append(self.prob(k,size,self.ranks[r]+(wc if r!='2' else 0)))
        elif m.kind in ('STRAIGHT','TRIPLE_PAIR','STEEL_PLATE','STRAIGHT_FLUSH'):
            chances.append(.25 if m.main>=13 else .55 if m.main>=10 else .75)
        # Probability proxy, not independent events. Bomb possibility remains.
        if m.tier<=4:
            b=max((self.prob(4 if m.tier==1 else 6 if m.tier==4 else m.n+1,size,self.ranks[r]+(wc if r!='2' else 0)) for r in RANKS[:13]),default=0.)
            chances.append(b*.65)
        return min(1.,max(chances,default=0.))

class PartitionSearch:
    """Deadline/node-bounded memoized partition over physical multiset masks."""
    def __init__(self,moves,hand,deadline,nodes=3500):
        self.deadline=deadline; self.nodes=nodes; self.memo={0:0}; self.by={INDEX[c]:[] for c in set(hand)}
        for m in sorted(moves,key=lambda m:(-m.n,m.wild_used,m.tier,m.main)):
            for c in set(m.cards): self.by[INDEX[c]].append(m)
        self.order=sorted(self.by,key=lambda i:len(self.by[i]))
    def count(self,state):
        return sum((state>>(3*i))&3 for i in self.order)
    def options(self,state):
        i=next((i for i in self.order if (state>>(3*i))&3),None)
        if i is None:return []
        return (m for m in self.by[i] if contains(state,m.bits))
    def greedy(self,state):
        n=0
        while state:
            if monotonic()>=self.deadline:return n+self.count(state)
            m=next(self.options(state),None)
            if m is None:return n+self.count(state)
            state-=m.bits;n+=1
        return n
    def solve(self,state,depth=4):
        if state in self.memo:return self.memo[state]
        if self.nodes<=0 or monotonic()>=self.deadline:return self.greedy(state)
        self.nodes-=1; upper=self.greedy(state)
        if upper<=1 or depth==0:return upper
        lower=(self.count(state)+9)//10
        if upper==lower:return upper
        tried=set()
        for m in self.options(state):
            if m.bits in tried:continue
            tried.add(m.bits)
            if len(tried)>5 or self.nodes<=0 or monotonic()>=self.deadline:break
            upper=min(upper,1+self.solve(state-m.bits,depth-1))
            if upper<=lower:break
        self.memo[state]=upper; return upper

def rough(hand):
    r=Counter(map(rank,hand)); singles=sum(v==1 for v in r.values()); groups=len(r)
    return groups+.30*singles-.22*sum(v>=4 for v in r.values())

def residual(hand,m):
    return list((Counter(hand)-Counter(m.cards)).elements())

class Agent:
    def __init__(self,budget=.85,profile='danlm'):
        self.history=History(); self.budget=budget; self.profile=profile
        self.model = None
        if profile == 'danlm':
            from danlm_policy import DanLMPolicy
            self.model = DanLMPolicy()
    def act(self,req,trace=None):
        if req['stage'] == 'CHECK':
            # Checks reuse game_no=seq=0 and can arrive during a game. Isolate
            # both histories and the response cache while sharing the loaded net.
            check = copy(self)
            check.history = History()
            if self.model is not None:
                check.model = copy(self.model)
                check.model.history = ObservedHistory()
            return check._act(req, trace)
        return self._act(req, trace)

    def _act(self, req, trace):
        start=monotonic(); end=start+self.budget
        hand=req['hand']; seat=req['seat']; trick=req['current_trick']
        target,owner=table_target(trick); safe=fallback(hand,target)
        try:
            key=(req['round'],req['stage'],req['game_no'],seat)
            if self.history.key==key and req['seq']==self.history.last_seq and self.history.last_response is not None:
                if trace is not None:
                    trace['reason'] = 'duplicate_request'
                return self.history.last_response
            if self.history.key == key and req['seq'] < self.history.last_seq:
                if trace is not None:
                    trace['fallback_reason'] = 'out_of_order_request'
                return safe
            self.history.update(req)
            generation_deadline = start + self.budget * .37
            if trace is not None:
                generation_start = monotonic()
            moves=generate(hand,generation_deadline)
            generated_at = monotonic()
            if trace is not None:
                trace.update(generated_count=len(moves), generation_ms=round((generated_at-generation_start)*1000, 2),
                             generation_budget_reached=generated_at >= generation_deadline, target_seat=owner)
            legal=[m for m in moves if beats(m,target)]
            if self.model is not None:
                response = self.model.choose(req, legal, target is not None, end - .015, trace=trace,
                                             generated_all=generated_at < generation_deadline)
                rejection = validate(hand, response, target)
                if rejection is not None:
                    if trace is not None:
                        trace.update(fallback_reason=rejection, rejected_response=response)
                    response = safe
                return self._save(response)
            if not legal: return self._save(safe)
            finish=[m for m in legal if m.n==len(hand)]
            if finish: return self._save(max(finish,key=lambda m:(m.tier,m.main,m.suit)).response())
            h=self.history; mate=PARTNER[seat]; teammate=owner==mate
            enemies=[s for s in SEATS if s not in (seat,mate) and s not in h.finished]
            danger=min((h.remaining(s) for s in enemies),default=27)
            mate_n=h.remaining(mate); enemy_won=any(x['rank']==1 and x['seat'] in enemies+list(h.finished-{seat,mate}) for x in req.get('finished',[]))
            own_won=any(x['rank']==1 and x['seat']==mate for x in req.get('finished',[]))
            if self.profile=='greedy':
                if teammate: return self._save(safe)
                m=max(legal,key=lambda m:(m.n,-m.tier,-m.main)) if target is None else min(legal,key=lambda m:(m.tier,m.n,m.main,m.wild_used))
                return self._save(m.response())
            infer=Inference(h,hand,seat); base=rough(hand); original=Counter(hand)
            def static(m):
                rem=residual(hand,m); remaining=Counter(rem)
                ranks=Counter(map(rank,hand)); rr=Counter(map(rank,rem))
                bomb_break=sum(1 for r,v in ranks.items() if v>=4 and 0<rr[r]<4)
                score=1.7*(base-rough(rem))+.52*m.n-.12*(m.main-3)-.65*m.wild_used-1.05*bomb_break
                risk=infer.risk(m)
                score+=(1-risk)*(1.1+max(0,9-len(rem))*.23)
                if m.tier>1:
                    score-= (1.6 if target is None else 2.3)+.17*m.tier
                    if danger<=5 and not teammate:score+=2.5
                    if len(rem)<=6:score+=1.5
                if teammate:
                    score-=3.7 + (1.1 if mate_n<=7 else 0) + (1.2 if m.tier>1 else 0)
                    if len(rem)<=5 and mate_n>=12:score+=2.2
                    if danger<=3 and risk>.55:score-=.6
                elif target is not None:
                    score+=.8+(2.5 if danger<=4 else 0)
                if target is None:
                    # Small leads are useful when the teammate appears close to empty.
                    if mate_n<=5 and mate not in h.finished and m.tier==1 and m.n<=mate_n:score+=.8+(17-m.main)*.06
                    if danger<=2 and m.n<=danger:score-=2*risk
                if own_won:score+=.20*m.n
                if enemy_won:score+=.13*m.n
                return score
            scores=[]
            for m in legal:
                if monotonic()>start+self.budget*.70:break
                scores.append((static(m),m))
            if not scores:return self._save(legal[0].response())
            scores.sort(key=lambda x:x[0],reverse=True)
            best_score,best=scores[0]; best_response=best.response()
            # Compare PASS to a neutral score (preserve teammate lead / conserve resources).
            pass_score=(2.1 if teammate else -.4) if target else -float('inf')
            if target and teammate and mate_n<=5:pass_score+=1.4
            if target and not teammate and danger<=4:pass_score-=2.4
            if pass_score>best_score:best_score,best_response=pass_score,safe
            search=PartitionSearch(moves,hand,end-.015)
            state=mask(hand)
            baseline=search.greedy(state)
            # Refine top distinct physical actions. Use a common greedy baseline,
            # and never discard an already safe answer when the deadline expires.
            seen=set(); refined=[]
            for value,m in scores:
                if monotonic()>=end-.02 or len(seen)>=14:break
                if m.bits in seen:continue
                seen.add(m.bits)
                n=search.solve(state-m.bits,4)
                refined.append((value+1.35*(baseline-n-1),m))
            if refined:
                v,m=max(refined,key=lambda x:x[0]); best_response=m.response() if v>=pass_score else safe
            rejection = validate(hand,best_response,target)
            if rejection is not None:
                if trace is not None:
                    trace.update(fallback_reason=rejection, rejected_response=best_response)
                best_response=safe
            return self._save(best_response)
        except Exception as exc:
            # Caller logs unexpected errors; fail closed with a legal action.
            import logging; logging.exception('policy failure; legal fallback')
            if trace is not None:
                trace['fallback_reason'] = 'policy_error:' + type(exc).__name__
            return self._save(safe)
    def _save(self,response):
        if self.model is not None:
            self.model.history.remember(response)
        self.history.last_response=response
        return response
    def callback(self,req):
        # Never mutate hand here; use next /act as authority.
        pass
