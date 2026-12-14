"""Free leads after an ordinary retake and offers to a one-card partner."""
from collections import Counter
from math import ceil, isfinite
from time import monotonic, perf_counter

from chain_risk import make_risk
from endgame import public_remainder
from mc_rollout import simulate
from mc_search import _after_retake, MIN_SECONDS, RESERVE_SECONDS
from rules import PARTNER, SEATS, contains, mask, rank, strength, table_target
from support_play import SupportOpponent


def _last_pass(events, mate):
    """Upper bound suggested by a pass after the partner reached one card."""
    cap = 17
    for i in range(len(events)-1, -1, -1):
        event = events[i]
        if event.seat != mate:
            continue
        if event.response["action"] == "play":
            break
        previous = next((x for x in reversed(events[max(0,i-3):i])
                         if x.response["action"] == "play"), None)
        if previous and len(previous.response["cards"]) == 1:
            cap = min(cap, strength(previous.response["cards"][0]))
    return cap


def _options(hand, scored, best, mode, sizes, ceiling):
    """Compare distinct declarations, retaining the incumbent and its bomb reserve."""
    ranked = sorted(((m,q) for m,q in scored if m and isfinite(q)), key=lambda x:-x[1])
    top = next((x for x in ranked if x[0].response() == best),None)
    if not top or top[0].n >= len(hand) or top[0].tier != 1:
        return []
    first, high = top
    deny = mode=="feed" and 1 in sizes
    if deny and (first.n != 1 or first.main >= ceiling):
        return []
    whole = mask(hand)
    groups = {m.bits for m,q in ranked}
    if whole-first.bits in groups:
        return []  # Keep an existing two-turn exit.
    reserve = max((m for m,q in ranked if m.tier > 1 and contains(whole-first.bits,m.bits)),
                  key=lambda m:(m.tier,m.n,m.main,m.suit), default=None)
    free = whole-reserve.bits if reserve else whole
    freq = Counter(map(rank,hand))
    seen = {(first.kind,first.main)}
    eligible = []
    for move,q in ranked:
        key = (move.kind,move.main)
        if key in seen or not contains(free,move.bits) or move.wild_used > first.wild_used:
            continue
        if move.tier != 1 or move.n >= len(hand) or move.n in sizes and move.n <= 3:
            continue
        if deny:
            # An intervening singleton could finish before the intended receiver.
            if move.n == 1:
                continue
        elif mode == "feed":
            if (move.n != 1 or move.wild_used or freq[rank(move.cards[0])] != 1
                    or move.main >= ceiling or
                    first.n == 1 and move.main >= first.main or
                    first.n >= 5 and contains(first.bits,move.bits)):
                continue
        elif (high-q > .85 or move.n < first.n or
              move.kind == first.kind and move.main <= first.main):
            continue
        seen.add(key)
        used = Counter(map(rank,move.cards))
        broken = sum(n < freq[r] for r,n in used.items())
        finish = whole-move.bits in groups
        eligible.append((move,q,broken,finish))
    if not eligible:
        return []
    if mode == "feed" and not deny:
        # A slightly higher isolated card can leave a straight intact.
        picks = [min(eligible,key=lambda x:x[0].main),eligible[0]]
    else:
        # Include a shape which sheds more cards and one with a separate
        # ordinary answer still in hand. Never count the same cards twice.
        answers = {}
        for move,q in ranked:
            if move.tier == 1 and contains(free,move.bits):
                answers.setdefault(move.kind,[]).append(move)
        def rank_line(item):
            move,q,broken,finish = item
            rest = free-move.bits
            reply = any(m.main > move.main and contains(rest,m.bits) for m in answers[move.kind])
            return q + .10*move.n + .18*reply + .36*finish - .07*broken
        def backed(item):
            move,q,broken,finish = item
            if deny or finish or move.n != 2 or move.main >= 13:
                return True
            # A small pair is an easy target unless we can answer a higher
            # pair without borrowing the bomb or the cards just led.
            return (first.main < 16 and any(
                m.main >= 13 and not m.wild_used and contains(free-move.bits,m.bits)
                for m in answers[move.kind]))
        lines = sorted(filter(backed,eligible),key=rank_line,reverse=True)
        picks = []
        kinds = set()
        for item in lines:
            if item[0].kind not in kinds:
                picks.append(item)
                kinds.add(item[0].kind)
            if len(picks) == 3:
                break
    return [top] + list(dict.fromkeys((m,q) for m,q,_,_ in picks)) if picks else []


def _guard(mode, a, b, n, gap, verify=False):
    """Value the just-regained trick, not only control one trick further out."""
    head = b["head"]-a["head"]
    gain = b["control"]-a["control"]
    if b["enemy_exit"] > a["enemy_exit"] or b["single_exit"] > a["single_exit"]:
        return "exit_risk"
    if head < 0 or b["points"] < a["points"] or b["swept"] > a["swept"]+1:
        return "head_or_points"
    if mode == "deny":
        if b["single_exit"] >= a["single_exit"] or head <= 0 or b["partner_first"] < a["partner_first"]:
            return "weak_block"
    elif mode == "feed":
        # With one card, partner_control can only mean going out this trick.
        if b["partner_control"]-a["partner_control"] < (1 if verify else ceil(.12*n)):
            return "weak_feed"
        if b["partner_first"] < a["partner_first"] or (not verify and head < 1):
            return "weak_feed"
    else:
        # One extra direct bomb in a small batch is tolerable only with a
        # material head and control advantage. Check it again independently.
        tolerance = int(verify or (head >= ceil(.25*n) and gain >= ceil(.20*n)))
        if b["bomb_cut"] > a["bomb_cut"] + tolerance:
            return "bomb_risk"
        if gain < (-1 if verify and head > 0 else 0):
            return "lost_control"
        if not verify and gain < ceil(.12*n) and head < ceil(.20*n):
            return "weak_chain"
    if not verify:
        evidence = (head + .55*gain + .12*(b["points"]-a["points"])) / n
        if mode == "feed":
            # A successful handoff ends the head race. Losing our own next
            # lead is less important when the partner finishes immediately.
            offered = b["partner_control"]-a["partner_control"]
            evidence = (head + .60*offered + .18*min(gain,0)) / n
        elif mode == "deny":
            evidence += .4*(a["single_exit"]-b["single_exit"])/n
        if evidence < .06 + .26*max(0.,gap):
            return "q_cost"
    return None


def _measure(options, result, mode, verify=False):
    n = result["samples"]
    rows = []
    a = result["outcomes"][0]
    for i,((move,q),out) in enumerate(zip(options,result["outcomes"],strict=True)):
        why = _guard(mode,a,out,n,options[0][1]-q,verify) if i else "incumbent"
        rows.append(dict(action=move.response(),q=round(q,5),reason=why or "supported",
                         **{k:out[k] for k in ("head","points","against","control","continuation",
                            "partner_control","partner_first","bomb_cut","enemy_exit","swept")}))
    return rows


def review_lead(req, events, scored, best, deadline, search_stop, choices, profile, opponent, trace=None):
    """Extra comparison within the original shared MC time window."""
    stop = min(search_stop,deadline-RESERVE_SECONDS)
    if (req.get("finished") or req["stage"]=="CHECK" or len(events) != req["seq"]-1 or
            len(events)<4 or not 2 <= len(req["hand"]) <= 26 or
            stop-monotonic() < MIN_SECONDS or table_target(req["current_trick"])[0] is not None):
        return None
    me = req["seat"]
    mate = PARTNER[me]
    position = public_remainder(req,events)
    if position is None:
        return None
    counts, pool = position
    sizes = [counts[s] for s in SEATS if s not in (me,mate)]
    if counts[mate] == 1:
        mode = "feed"
        cap = max(strength(c) for c,v in pool.items() if v)
        if min(sizes) > 1:
            cap = min(_last_pass(events,mate),cap)
    elif min(sizes) > 1 and counts[mate] > 3 and _after_retake(req,events,None):
        mode,cap = "retake",None
    else:
        return None
    started = perf_counter()
    intent = "deny" if 1 in sizes else mode
    info = dict(mode=mode,intent=intent,original=best,selected=best,changed=False,applied=False,
                reason="no_candidate",partner_left=counts[mate],ceiling=cap)
    if trace is not None:
        trace["continuation"] = info
    try:
        options = _options(req["hand"],scored,best,mode,sizes,cap)
        if not options:
            return None
        total = sum(counts.values())
        n = 24 if total <= 36 else 16 if total <= 56 else 8
        if total > 60:
            options = options[:3]
        if stop-monotonic() < MIN_SECONDS:
            raise TimeoutError
        risk = make_risk(choices,req,counts,pool,events,profile,perf_counter()+stop-monotonic())
        policy = SupportOpponent(opponent,req)

        def compare(batch, size, verify=False):
            result = simulate(req,risk,[m for m,q in batch],stop,size,stress=verify,team_model=policy)
            if (monotonic() >= stop or result["samples"] != size or
                    len(result["outcomes"]) != len(batch)):
                raise TimeoutError
            return _measure(batch,result,intent,verify)

        rows = compare(options,n)
        info.update(samples=n,candidates=rows)
        eligible = [i for i,row in enumerate(rows) if row["reason"]=="supported"]
        if not eligible:
            info["reason"] = rows[1]["reason"]
            return None
        pick = max(eligible,key=lambda i: (rows[i]["head"],rows[i]["control"],rows[i]["points"]))
        if stop-monotonic() < .018:
            raise TimeoutError
        k = min(12,n)
        a,b = compare([options[0],options[pick]],k,True)
        info["verification"] = dict(samples=k,candidates=[a,b])
        if (b["reason"] != "supported" or
                mode=="retake" and rows[pick]["control"]+b["control"] <= rows[0]["control"]+a["control"]):
            info["reason"] = "sensitive"
            return None
        if monotonic() >= stop:
            raise TimeoutError
        info.update(changed=True,selected=rows[pick]["action"],reason="supported")
        return info["selected"]
    except TimeoutError:
        info["reason"] = "budget"
        return None
    finally:
        info["elapsed_ms"] = round((perf_counter()-started)*1000,2)
