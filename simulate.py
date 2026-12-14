"""Local approximate referee with independent per-seat agents and seeded deals."""
import argparse, random, time, json, statistics
from collections import Counter
from rules import *
from agent import Agent

TRANSPORT_FAILURES = {"TIMEOUT", "TRANSPORT_FAILURE", "HTTP_ERROR"}


def record_result(team_id, error, violations, consecutive):
    """Track failures across both seats of a team, independent of the other team."""
    if error:
        violations[team_id] += 1
    if error in TRANSPORT_FAILURES:
        consecutive[team_id] += 1
    else:
        consecutive[team_id] = 0
    # Manual §4.9 covers consecutive failed requests. The platform export
    # README specifies the separate accumulated-violation threshold.
    return consecutive[team_id] >= 3 or violations[team_id] >= 5


def simulate(seed,game_no,team_a,budget,profile='danlm',opponent='greedy',opponent_budget=None):
    rng=random.Random(seed);deck=list(DECK);rng.shuffle(deck)
    hands={s:sorted(deck[i*27:(i+1)*27],key=card_key,reverse=True) for i,s in enumerate(SEATS)}
    if opponent_budget is None:
        opponent_budget = budget
    agents = {
        seat: Agent(budget, profile) if seat in team_a else Agent(opponent_budget, opponent)
        for seat in SEATS
    }
    finished=[];rows={};owner=None;target=None;passes=0;seat='S';seq=1;violations=Counter();latencies=[];points=[0,0]
    consecutive = Counter()
    def team(s):return 0 if s in team_a else 1
    def next_seat(s):
        i=SEATS.index(s)
        for step in range(1,5):
            n=SEATS[(i+step)%4]
            if n not in finished:return n
    def rank_finish():
        winner=team(finished[0]);mate=PARTNER[finished[0]]
        rankmate=finished.index(mate)+1 if mate in finished else 4
        points[winner]=5-rankmate
    while seq<=1000:
        order=SEATS[SEATS.index(seat)+1:]+SEATS[:SEATS.index(seat)]
        req={'round':0,'stage':'DEBUG','game_no':game_no,'seq':seq,'seat':seat,'hand':list(hands[seat]),'current_trick':[rows.get(s,{'seat':s,'action':'pass','cards':None,'card_type':None}) for s in order],'finished':[{'seat':s,'rank':i+1} for i,s in enumerate(finished)],'level':'2'}
        t=time.monotonic();res=agents[seat].act(req);elapsed=time.monotonic()-t
        if team(seat)==0:latencies.append(elapsed*1000)
        error='TIMEOUT' if elapsed>2 else validate(hands[seat],res,target)
        if record_result(team(seat), error, violations, consecutive):
            points[1-team(seat)]=3;return points,violations,latencies,seq,'FORFEIT'
        if error:
            res=fallback(hands[seat],target)
        agents[seat].callback({'round':0,'stage':'DEBUG','game_no':game_no,'seq':seq,'seat':seat,'success':error is None,'reason':error})
        if res['action']=='play':
            target=classify(res['cards'],res.get('wildcard'));owner=seat;passes=0
            hands[seat]=sorted((Counter(hands[seat])-Counter(res['cards'])).elements(),key=card_key,reverse=True)
            rows[seat]={'seat':seat,'action':'play','cards':res['cards'],'card_type':target.kind,'wildcard':res.get('wildcard',{})}
            if not hands[seat]:
                finished.append(seat)
                if PARTNER[seat] in finished or len(finished)==3:
                    rank_finish();return points,violations,latencies,seq,'FINISHED'
        else:
            passes+=1;rows[seat]={'seat':seat,'action':'pass','cards':None,'card_type':None}
        threshold=4-len(finished)-(owner not in finished)
        if passes>=threshold and target is not None:
            seat=owner if owner not in finished else PARTNER[owner]
            rows={};target=None;owner=None;passes=0
        else:seat=next_seat(seat)
        seq+=1
    return points,violations,latencies,seq,'DEADLINE'

def main():
    profiles = ('danlm', 'balanced', 'greedy')
    p = argparse.ArgumentParser()
    p.add_argument('--games', type=int, default=10, help='Total games, including both sides of each pair')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--budget', type=float, default=.85)
    p.add_argument('--profile', choices=profiles, default='danlm')
    p.add_argument('--opponent', choices=profiles, default='greedy')
    p.add_argument('--opponent-budget', type=float, help='Opponent decision budget in seconds (defaults to --budget)')
    p.add_argument('--paired', action='store_true', help='Replay every deal once with teams swapped')
    p.add_argument('--output')
    a = p.parse_args()
    if a.games < 1 or (a.paired and a.games % 2):
        p.error('--games must be positive and must be even with --paired')
    opponent_budget = a.opponent_budget if a.opponent_budget is not None else a.budget
    scores=[0,0];fail=[0,0];distribution=Counter();lat=[];status=Counter();details=[];t=time.monotonic()
    for i in range(a.games):
        if a.paired:
            deal_seed = a.seed + i // 2
            team_a = ('S','N') if i % 2 == 0 else ('E','W')
        else:
            deal_seed = a.seed + i
            team_a = ('S','N') if i < a.games // 2 or a.games == 1 else ('E','W')
        result,viol,ms,steps,st=simulate(deal_seed,i+1,team_a,a.budget,a.profile,a.opponent,opponent_budget)
        scores=[x+y for x,y in zip(scores,result)];fail=[fail[j]+viol[j] for j in range(2)];lat+=ms;distribution[result[0]]+=1;status[st]+=1
        details.append({'game':i+1,'deal_seed':deal_seed,'own_seats':list(team_a),'score':result,'steps':steps,'status':st,'violations':[viol[0],viol[1]]})
        print(f'game {i+1}: {result}, steps={steps}, violations={dict(viol)}, {st}',flush=True)
    lat.sort();report={'games':a.games,'seed':a.seed,'budget_seconds':a.budget,'score':scores,'own_score_distribution':dict(distribution),'violations':fail,'status':dict(status),'latency_ms':{'mean':round(statistics.mean(lat),2),'p95':round(lat[min(len(lat)-1,int(len(lat)*.95))],2),'max':round(max(lat),2)} if lat else {},'elapsed_seconds':round(time.monotonic()-t,2),'details':details,'note':'Local approximate referee. Score and violation pairs are ordered [own, opponent].'}
    report['profile']=a.profile
    report['opponent'] = a.opponent
    report['opponent_budget_seconds'] = opponent_budget
    report['paired'] = a.paired
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if a.output:
        with open(a.output,'w',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
