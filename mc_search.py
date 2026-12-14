"""Bounded DanLM root search. Only visible cards and confirmed plays enter the sampler."""
from collections import Counter
from math import ceil, comb, isfinite, sqrt
from time import monotonic, perf_counter

from chain_risk import make_risk
from endgame import public_remainder
from mc_rollout import simulate
from mc_team import TEAM_FIELDS
from support_play import SupportOpponent, can_save_joker, cover_guard, support_mode
from rules import PARTNER, SEATS, contains, generate, mask, strength, table_target


# All local limits are subordinate to the HTTP agent's original deadline.
RESERVE_SECONDS = .055
MAX_SECONDS = .225
ADAPTIVE_MAX_SECONDS = .420
MIN_SECONDS = .045
RATES = ("head", "sweep", "swept", "points", "against", "bomb_cut", "plain_cut", "enemy_exit", "control")


def _response(move):
    return move.response() if move else {"action": "pass"}


def _mode(req, events, counts, owner):
    seat = req["seat"]
    team = (seat, PARTNER[seat])
    if owner in team:
        return None  # Existing cooperation and wind rules own these decisions.
    rivals = [s for s in SEATS if s not in team and counts[s]]
    if not rivals or not 2 <= counts[seat] <= 24:
        return None
    one = any(counts[s] == 1 for s in rivals)
    total = sum(counts.values())
    last = next((e for e in reversed(events) if e.response["action"] == "play"), None)
    post = False
    if owner is None and last and last.seat == seat:
        prev, _ = table_target([dict(last.response, seat=seat)])
        post = prev is not None and prev.tier > 1
    if req.get("finished"):
        if total > 32 and not (post or one):
            return None
        mode = "placement"
    elif post:
        mode = "post_bomb"
    elif one:
        mode = "single_enemy"
    elif total <= 28 or (total <= 42 and counts[seat] <= 10):
        mode = "endgame"
    else:
        return None
    return mode, one, post


def _after_retake(req, events, owner):
    """Our previous ordinary reply beat a rival and survived three passes."""
    if (owner is not None or req.get("finished") or len(events) < 5 or
            events[-4].seat != req["seat"] or events[-4].response["action"] != "play" or
            any(e.response["action"] != "pass" for e in events[-3:])):
        return False
    previous = next((e for e in reversed(events[-7:-4]) if e.response["action"]=="play"),None)
    if previous is None or previous.seat == PARTNER[req["seat"]]:
        return False
    reply, _ = table_target([dict(events[-4].response,seat=req["seat"])])
    return reply.tier == 1


def _team_mode(req, events, counts, target, owner, best, scored):
    """Cover sparse team opportunities even outside the ordinary endgame."""
    me = req["seat"]
    mate = PARTNER[me]
    enemies = [s for s in SEATS if s not in (me,mate) and counts[s]]
    if not enemies or not 2 <= counts[me] <= 24:
        return None
    short = min(counts[s] for s in enemies)
    next_seat = SEATS[(SEATS.index(me)+1)%4]
    if owner == mate:
        # Cooperate may return no override precisely because the incumbent
        # already passes to receive the wind. Overcalling reopens the trick
        # to an opponent who has already declined, even with a bomb.
        if not counts[mate] and best["action"] == "pass":
            return None
        # Cooperate() and the exact proofs take precedence. Consider
        # voluntarily yielding, or covering a real threat behind us.
        exposed = counts[next_seat] == target.n and target.tier == 1 and target.main < 15
        if best["action"] != "pass" or exposed:
            return ("placement" if req.get("finished") else "relay"), short == 1, False
        return None
    normal = _mode(req,events,counts,owner)
    if normal:
        return normal
    if req.get("finished"):
        return None
    if ((0 < counts[mate] <= 3 and counts[me] <= 16) or
            (owner in enemies and counts[owner] <= 3)):
        return "relay",short == 1,False
    if owner is None:
        # First free lead after our ordinary counter. The previous leader
        # must have been a rival, not a pass from our partner.
        if counts[me] <= 14 and _after_retake(req,events,owner):
            return "return_lead",False,False
    elif target.tier == 1 and owner in enemies:
        i = next((i for i in range(len(events)-1,-1,-1) if events[i].response["action"]=="play"),-1)
        prior = next((e for e in reversed(events[max(0,i-3):i]) if e.response["action"]=="play"),None)
        if (prior and prior.seat in (me,mate) and
                any(m and m.tier==1 for m,q in scored) and
                (counts[me] <= 14 or (best["action"] == "pass" and counts[owner] <= 12))):
            return "return_lead",False,False
    return None


def _shortlist(scored, best, hand, *, post, one, highest, allow_pass, limit, partner=None,
               retake=False):
    """Keep the fallback, then diversify Q-ranked alternatives by declaration.

    Avoid spending all slots on suit variants, on different kickers or on
    low singles a one-card rival can take. An outlying Q does not veto an
    entire shape when the previous bomb won us the lead.
    """
    ranked = sorted(((m, q) for m, q in scored if (m or allow_pass) and isfinite(q)),
                    key=lambda item: -item[1])
    prior = next((p for p in ranked if _response(p[0]) == best), None)
    if prior is None:
        return []
    opening = prior[0]
    whole = mask(hand)
    bombs = [m for m, q in ranked if m and m.tier > 1]
    strongest = max(bombs,key=lambda m:(m.tier,m.n,m.main,m.suit),default=None)
    preserve = strongest and contains(whole - (opening.bits if opening else 0), strongest.bits)
    used = set()
    kinds = set()
    rows = []

    def include(item, distinct):
        if len(rows) >= limit:
            return
        m, q = item
        kind = m.kind if m else "PASS"
        key = (kind, m.n, m.main, m.suit) if m else (kind,)
        if key in used or distinct and kind in kinds:
            return
        rows.append((m,q))
        used.add(key)
        kinds.add(kind)

    include(prior, False)
    if partner is not None:
        # Keep a pass available when the teammate can take over. A low
        # single/pair lead may deliver the final trick to a short partner.
        if allow_pass:
            alternative = next((item for item in ranked if item[0] is None),None)
            if alternative:
                include(alternative,False)
        elif not one and 1 <= partner <= 2:
            feeds = [(m,q) for m,q in ranked if m and m.n == partner and
                     (not preserve or contains(whole-m.bits,strongest.bits))]
            if feeds:
                include(min(feeds,key=lambda item:item[0].main),False)
    if retake and opening and not one:
        # Leave space for a forcing ordinary lead. Prefer a ready finish,
        # then a high group that sheds at least as many cards as the prior.
        groups = {m.bits for m, _ in ranked if m}
        forcing = [(m,q) for m,q in ranked if m and m.tier == 1 and
                   (m.n >= max(2,opening.n) or whole - m.bits in groups) and
                   (not preserve or contains(whole - m.bits,strongest.bits))]
        if forcing:
            include(max(forcing,key=lambda x:(whole-x[0].bits in groups,
                                               x[1]+.08*x[0].main+.06*x[0].n)),False)
    def preference(item):
        m,q = item
        if not m:
            return q
        cost = 0.
        if preserve and m.tier == 1 and not contains(whole - m.bits, strongest.bits):
            cost += .32
        if one and m.n == 1:
            cost += .18 if m.main >= highest else 2.
        return q - cost

    ranked.sort(key=preference, reverse=True)
    finisher = {m.bits for m, _ in ranked if m} if post else set()
    for distinct in (True, False):
        for item in ranked:
            # Expose multiple blocking shapes regardless of the original Q gap.
            m = item[0]
            if one and m and m.n == 1 and m.main < highest and (post or opening and opening.n > 1):
                continue
            if post and m and m.tier > 1 and whole - m.bits not in finisher:
                # A second free-lead bomb is too costly without a one-move
                # tail. A bomb already chosen by the baseline is retained.
                continue
            include(item, distinct)
            if len(rows) == limit:
                return rows
    return rows


def _short_tail(hand, bomb, deadline):
    """Can our remaining cards be partitioned into at most two legal plays?"""
    left = list((Counter(hand) - Counter(bomb.cards)).elements())
    if len(left) > 12:
        return False
    groups = {m.bits for m in generate(left, deadline)}
    if monotonic() >= deadline:
        raise TimeoutError
    whole = mask(left)
    return whole in groups or any(whole - part in groups for part in groups)


def _paired_tail(wins, losses):
    """One-sided sign score for discordant deals, not a calibrated win rate."""
    n = wins + losses
    return sum(comb(n, i) for i in range(losses + 1)) / (1 << n)


def _strong_finish(first, row, outcome, placement, samples, unique):
    # Do not count different random continuations of one known deal as
    # independent evidence. Fully visible two-seat endings use the solver.
    key = ("points_better", "points_worse") if placement else ("head_gained", "head_lost")
    wins, losses = (outcome[k] for k in key)
    tail = _paired_tail(wins, losses)
    row["paired_tail"] = round(tail, 6)
    net = row["points"] - first["points"] + first["against"] - row["against"]
    return (samples >= 8 and unique >= ceil(.625 * samples) and tail <= .05
            and wins - losses >= ceil(.125 * samples) and net >= .125
            and row["points"] >= first["points"] and row["swept"] <= first["swept"]
            and row["enemy_exit"] <= first["enemy_exit"] and first["q"] - row["q"] <= .85)


def _compare(rows, counts, *, mode, one, post, high, threat, samples, retake=False,
             enhanced=False, unique_deals=0):
    """Require paired support for giving up the incumbent network decision."""
    first = rows[0]
    placement = mode == "placement"
    exposed = post and first["bomb_cut"] >= .35 and first["control"] <= .5
    chosen, improvement = 0, 0.
    for i, (row, outcome) in enumerate(zip(rows, counts)):
        # Head is fixed once a player has gone out. Then both net points
        # and avoiding a 0-3 matter, even when our own score is fixed at 0.
        value = (row["points"] - row["against"]) * (.48 if placement else .14)
        value += (.12 if placement else .075) * (row["sweep"] - row["swept"])
        if not placement:
            value += 1.2 * row["head"]
        value += .04 * row["control"] - .12 * row["enemy_exit"]
        if post:
            # A bomb is especially expensive when we usually lose the
            # exchange. A move still needs paired evidence below.
            value -= (.20 if exposed else .095) * row["bomb_cut"]
        if one:
            value -= .30 * row["enemy_exit"]
        if "continuation" in row:
            # The second lead matters only when this team actually won the
            # first contest. Never reward a partner over our own first exit.
            value += .12*row["continuation"] + .14*row["plain_chain"] + .05*row["plain_retake"]
            if retake:
                value += .22*row["control"]
            value -= .45*row["single_exit"]
        row["value"] = round(value - .48 * max(0., first["q"] - row["q"]), 6)
        if not i:
            row["reason"] = "incumbent"
            continue
        delta = row["value"] - first["value"]
        gained = outcome["head_gained"]
        lost = outcome["head_lost"]
        better, worse = outcome["points_better"], outcome["points_worse"]
        lead_votes = gained - lost
        head_support = lead_votes >= max(2, ceil(1.35 * sqrt(gained + lost)))
        score_support = better - worse >= max(2, ceil(1.35 * sqrt(better + worse)))
        strong = False
        guard = row.get("guard")
        if enhanced:
            strong = _strong_finish(first, row, outcome, placement, samples, unique_deals)
            row["strong_finish"] = strong
            # A distant finish estimate cannot justify discounting Q for a
            # bomb which loses both immediate control and a second lead.
            if (strong and row["kind"] in ("BOMB", "STRAIGHT_FLUSH", "FOUR_JOKERS")
                    and row["control"] < first["control"]
                    and row["continuation"] < first["continuation"]):
                strong = row["strong_finish"] = False
            if strong:
                # In a convincing paired finish, reduce the soft Q penalty.
                # Preserve cover, partner, bomb and emergency constraints.
                row["value"] = round(value - .12 * max(0., first["q"] - row["q"]), 6)
                delta = row["value"] - first["value"]
                if (guard == "weak_retake" and not one and not threat
                        and row["kind"] not in ("BOMB", "FOUR_JOKERS", "STRAIGHT_FLUSH", "PASS")
                        and row["control"] >= first["control"]
                        and row["continuation"] >= first["continuation"]):
                    guard = None
        immediate = threat and row["next_exit"] > first["next_exit"] + 1e-9
        feeds_single = one and row["kind"] == "SINGLE" and row["main"] < high
        if guard:
            reason = guard
        elif feeds_single or immediate:
            reason = "last_card"
        elif row.get("single_exit",0.) > first.get("single_exit",0.):
            reason = "last_card"
        elif row.get("short_tail") is False:
            reason = "slow_bomb"
        elif lead_votes < 0 or (not placement and row["points"] + 1e-6 < first["points"]):
            reason = "head_or_points"
        elif enhanced and (row["points"] - row["against"] + 1e-5 <
                           first["points"] - first["against"]):
            reason = "net_loss"
        elif row["enemy_exit"] > first["enemy_exit"] + .05:
            reason = "exit_risk"
        elif retake and row["control"] < first["control"] and row["early_win"] <= first["early_win"]:
            reason = "break_chain"
        elif post and (row["bomb_cut"] > first["bomb_cut"] or
                       row["control"] + .15 < first["control"] and not exposed):
            reason = "bomb_risk"
        elif (post and first["kind"] != "SINGLE" and row["kind"] == "SINGLE"
              and lead_votes < 3 and not exposed):
            reason = "slow_exit"
        elif not (head_support or (score_support and (placement or lead_votes >= 0)) or
                  (retake and _chain_support(first, row, outcome, samples))):
            reason = "weak_votes"
        elif delta < (.04 if strong else .095 if placement else .08):
            reason = "q_cost"
        else:
            reason = "supported"
            if delta > improvement:
                chosen, improvement = i, delta
        row["reason"] = reason
    return chosen


def _chain_support(first, row, outcome, samples):
    """A tie on final results can still be broken by paired control wins."""
    gain, loss = outcome.get("control_gained",0), outcome.get("control_lost",0)
    return (gain - loss >= max(3, ceil(.2*samples), ceil(1.5*sqrt(gain + loss)))
            and row["kind"] not in ("BOMB","FOUR_JOKERS","STRAIGHT_FLUSH","PASS")
            and row["against"] <= first["against"] and row["swept"] <= first["swept"]
            and row["continuation"] >= first["continuation"]
            and row["bomb_cut"] <= first["bomb_cut"] and first["q"]-row["q"] <= .20)


def _guard(req, counts, target, owner, base, row):
    """Protect real public threats which a small random sample can miss."""
    me = req["seat"]
    mate = PARTNER[me]
    following = SEATS[(SEATS.index(me)+1)%4]
    if owner == mate:
        if row["kind"] == "PASS" and base["kind"] != "PASS":
            # An unseen full house or run can fall between all sampled
            # holdings. Do not remove an existing block in this situation.
            if counts[following] == target.n:
                return "keep_cover"
            if (counts[mate] > 3 and row["partner_first"] < base["partner_first"]
                    and row["continuation"] <= base["continuation"]):
                return "weak_relay"
        elif base["kind"] == "PASS" and counts[mate] and row["partner_first"] < base["partner_first"]:
            if row["enemy_exit"] >= base["enemy_exit"]:
                return "keep_partner"
    elif owner and base["kind"] == "PASS" and row["kind"] != "PASS":
        if row["control"] < .30 and counts[owner] > 3:
            return "weak_retake"
        if row["kind"] in ("BOMB","FOUR_JOKERS","STRAIGHT_FLUSH") and counts[owner] > 1:
            if (row["continuation"] < .25 or
                    (base["q"] - row["q"] > .55 and row["continuation"] < .55)):
                return "slow_bomb"
    return None


def _tempo_guard(mode, req, counts, owner, base, row, original, move, reserves):
    """In long games insist on near-term evidence, not only a distant score."""
    if req.get("finished"):
        return None
    mate = PARTNER[req["seat"]]
    threatened = owner not in (None, mate) and 1 <= counts[owner] <= 3
    if (threatened and move is None and original and
            row["control"] < base["control"] and row["partner_control"] <= base["partner_control"]):
        return "keep_cover"
    if mode not in ("relay", "return_lead"):
        return None
    # A handoff may trade our own control for a teammate's immediate exit.
    # Simply letting the opposing team lead is not a handoff.
    handoff = (0 < counts[mate] <= 3 and row["partner_control"] > base["partner_control"]
               and row["partner_first"] > base["partner_first"])
    if row["control"] < base["control"] and not handoff:
        return "break_chain"
    if move is None and owner != mate and not handoff:
        return "break_chain"
    if mode == "relay":
        if not handoff and row["continuation"] < base["continuation"] and row["early_win"] <= base["early_win"]:
            return "weak_relay"
        return None

    # Outside the endgame, spending the last bomb (or breaking it for an
    # ordinary reply) can distort a long rollout by removing all later options.
    if reserves and move and all(not contains(left, move.bits) for left in reserves):
        return "keep_reserve"
    if (row["continuation"] < base["continuation"] or row["continuation"] < .25
            or base["q"] - row["q"] > .30 or row["bomb_cut"] > base["bomb_cut"]
            or max(row["control"] - base["control"],
                   row["continuation"] - base["continuation"]) < .15):
        return "weak_retake"
    return None


def _confirm(result, placement, post, *, retake=False, preserve_tempo=False, strong=False):
    """Test the winner against a different response policy, without reranking on it."""
    base, new = result["outcomes"]
    net = new["points"] - base["points"] + base["against"] - new["against"]
    n = result["samples"]
    if new["head"] < base["head"] or new["points"] < base["points"] or net < 0:
        return False
    if new["swept"] > base["swept"] + 1 or new["enemy_exit"] > base["enemy_exit"] + 1:
        return False
    if post and (new["bomb_cut"] > base["bomb_cut"] + 1 or new["control"] + 1 < base["control"]):
        return False
    if preserve_tempo and (new["control"] < base["control"]
                           or new["continuation"] < base["continuation"]):
        return False
    if strong and new.get("single_exit", 0) > base.get("single_exit", 0):
        return False
    if retake:
        if new["control"] < base["control"]:
            return False
        if (new["control"] - base["control"] >= ceil(.2*n)
                and new["continuation"] >= base["continuation"]
                and new["enemy_exit"] <= base["enemy_exit"] and new["bomb_cut"] <= base["bomb_cut"]
                and new["swept"] <= base["swept"]):
            return True
    if (strong and n >= 8 and result.get("unique_deals", 0) >= ceil(.5 * n)
            and new["swept"] <= base["swept"] and new["enemy_exit"] <= base["enemy_exit"]
            and new["bomb_cut"] <= base["bomb_cut"] and new["control"] >= base["control"]
            and new.get("continuation", 0) >= base.get("continuation", 0)):
        # A tactical stress policy can tie on points. Only accept that tie
        # if the second sample also preserves control and the safety metrics.
        return True
    return net >= ceil(n * .1) or (not placement and new["head"] > base["head"])


def _verify_choices(rows, main, check, indices, mode, post, retake):
    """Compare each proposed switch to the incumbent and to the prior search.

    Both finalists share the same stress deals. Keep two-outcome confirmation
    traces for existing consumers, with a separate direct comparison if needed.
    """
    old, *alternatives = check["outcomes"]
    confirmations = {}
    for i, outcome in zip(indices, alternatives):
        candidate = rows[i]
        pair = dict(check, outcomes=[old, outcome])
        preserve = mode == "return_lead" or (mode == "relay" and
                    candidate["partner_first"] <= rows[0]["partner_first"])
        keep = _confirm(pair, mode == "placement", post, retake=retake,
                        preserve_tempo=preserve, strong=candidate.get("strong_finish", False))
        # Relax a weak ordinary retake only if both policies independently
        # improve first-place chances, not just the score conditional on a win.
        if mode in ("cover", "save_joker") or (mode != "placement" and
                                               candidate.get("guard") == "weak_retake"):
            keep = keep and outcome["head"] > old["head"]
        confirmations[i] = dict(pair, action=candidate["action"], supported=keep)
        if not keep:
            candidate["reason"] = "sensitive"

    pick = indices[0]
    if len(indices) == 2:
        baseline = indices[1]
        def margin(new, prior):
            return dict(head=new["head"] - prior["head"], points=new["points"] - prior["points"],
                        net=new["points"] - prior["points"] + prior["against"] - new["against"])

        primary = margin(main[pick], main[baseline])
        stress = margin(*alternatives)
        # A Q discount can reorder two candidates that both beat DanLM.
        # Preserve the earlier winner if the new one cannot outperform it.
        better = (min(*primary.values(), *stress.values()) >= 0
                  and (primary["head"] > 0 or primary["net"] > 0))
        selected = pick
        if confirmations[baseline]["supported"] and (not confirmations[pick]["supported"] or not better):
            if confirmations[pick]["supported"]:
                rows[pick]["reason"] = "prior_search"
            selected = baseline
        confirmations[selected]["comparison"] = dict(
            proposed=rows[pick]["action"], prior=rows[baseline]["action"],
            prior_supported=confirmations[baseline]["supported"],
            proposed_supported=confirmations[pick]["supported"], primary=primary, stress=stress)
        pick = selected
    info = confirmations[pick]
    return (pick if info["supported"] else 0), info


def monte_carlo_move(req, events, scored, best, deadline, choices, profile, trace=None,
                     *, threat=None, allow_pass=True, team_model=None, support=False, enhanced=False):
    """Return an improved response or None to keep the completed decision.

    Never commit partial samples, including when a timeout occurs while
    processing the last of several competing actions.
    """
    if (req.get("stage") == "CHECK" or len(events) != req["seq"] - 1 or len(scored) < 2
            or len(req["hand"]) < 2 or monotonic() >= deadline):
        return None
    started_at = perf_counter()
    start = monotonic()
    position = public_remainder(req, events)
    if position is None:
        return None
    counts, pool = position
    target, owner = table_target(req["current_trick"])
    advanced = team_model is not None
    enhanced = enhanced and advanced
    context = (_team_mode(req,events,counts,target,owner,best,scored) if advanced
               else _mode(req,events,counts,owner))
    # Immediate rival-response forecasts should not decide partner handoffs.
    # Keep the original policy and full sampling budget for relay positions.
    support = (support and advanced and not req.get("finished")
               and (context is None or context[0] != "relay"))
    highest = max((strength(c) for c, n in pool.items() if n), default=0)
    if support and allow_pass and threat is None:
        if context is None and support_mode(req,counts,target,owner,best,scored):
            context = ("cover",False,False)
        elif can_save_joker(req,counts,target,owner,best,scored,highest):
            context = ("save_joker",False,False)
    if context is None:
        return None
    mode, one, post = context
    retake = advanced and _after_retake(req,events,owner)
    info = dict(mode=mode, post_bomb=post, single_enemy=one, status="budget", team=advanced,
                after_retake=retake, samples=0, candidates=[], changed=False, original=best, selected=best)
    if trace is not None:
        trace["monte_carlo"] = info
    total = sum(counts.values())
    cap = MAX_SECONDS
    if enhanced:
        cap = .280 if total <= 24 else .360 if total <= 42 else ADAPTIVE_MAX_SECONDS
    stop = min(deadline - RESERVE_SECONDS, start + cap)
    adaptive = None
    if enhanced:
        adaptive = dict(cap_ms=round(max(0., stop - start)*1000, 2), batches=[], reduced=False)
        info["adaptive"] = adaptive
    try:
        remaining = stop - monotonic()
        if remaining < MIN_SECONDS:
            return None
        limit = 5 if one or post or total <= 26 or mode == "relay" else (4 if total <= 36 else 3)
        compact = support and total > 60 and not one and mode in ("post_bomb","return_lead")
        if compact:
            limit = 3
        mate_left = counts[PARTNER[req["seat"]]]
        team_option = mate_left if advanced and (mode == "relay" or 1 <= mate_left <= 3) else None
        options = _shortlist(scored,best,req["hand"],post=post,one=one,highest=highest,
                             allow_pass=allow_pass and target is not None,limit=limit,partner=team_option,
                             retake=retake)
        if len(options) < 2:
            info["status"] = "one_choice"
            return None
        if monotonic() >= stop:
            raise TimeoutError
        samples = 32 if total <= 24 else 24 if total <= 42 else 16 if total <= 60 else 12
        if compact:
            samples = 8
        if remaining < .13:
            samples = min(samples, 8 if enhanced else 12)
        info.update(requested=samples, width=len(options))
        risk = make_risk(choices,req,counts,pool,events,profile,perf_counter() + (stop - monotonic()))
        info["evidence"] = risk.belief.summary()
        if support:
            team_model = SupportOpponent(team_model,req)
        sample_start = perf_counter()
        extra = {"adaptive": adaptive} if enhanced else {}
        result = simulate(req,risk,[m for m,_ in options],stop,samples,team_model=team_model,**extra)
        elapsed = perf_counter() - sample_start
        if enhanced and adaptive["reduced"]:
            done = result["samples"]
            if (done < 8 or done >= samples or not adaptive["batches"]
                    or adaptive["batches"][-1] != done or samples not in (2 * done, 4 * done)):
                raise TimeoutError
            samples = done
        if (monotonic() >= stop or result["samples"] != samples
                or len(result["outcomes"]) != len(options)):
            raise TimeoutError
        incumbent = options[0][0]
        reserves = set()
        if mode == "return_lead":
            whole = mask(req["hand"])
            original_left = whole - (incumbent.bits if incumbent else 0)
            reserves = {whole-m.bits for m,_ in scored if m and m.tier > 1
                        and contains(original_left,m.bits)}
        rows = []
        for (move,q), values in zip(options, result["outcomes"]):
            row = dict(action=_response(move), q=round(q,6), kind=move.kind if move else "PASS",
                       main=move.main if move else None,
                       next_exit=threat.risk(move) if threat else None)
            row.update({k:round(values[k]/samples,6) for k in RATES})
            if advanced:
                row.update({k:round(values[k]/samples,6) for k in TEAM_FIELDS})
                row.update({k:values[k] for k in ("control_gained","control_lost")})
                if rows and mode == "cover":
                    row["guard"] = cover_guard(rows[0],row)
                elif rows and mode == "save_joker":
                    if rows[0]["bomb_cut"] < .5 or row["head"] <= rows[0]["head"]:
                        row["guard"] = "keep_joker_control"
                elif rows:
                    row["guard"] = _guard(req,counts,target,owner,rows[0],row)
                    if not row["guard"]:
                        row["guard"] = _tempo_guard(mode,req,counts,owner,rows[0],row,
                                                    incumbent,move,reserves)
            row.update({k:values[k] for k in ("head_gained","head_lost","points_better","points_worse")})
            if (options[0][0] is None and move and move.tier > 1 and mode not in ("placement","cover")
                    and counts[owner] != 1):
                # Only reverse a voluntary pass into a bomb on a short line.
                # Intercepting the actual one-card seat is the exception.
                row["short_tail"] = _short_tail(req["hand"],move,stop)
            rows.append(row)
        index = _compare(rows,result["outcomes"],mode=mode,one=one,post=post,high=highest,
                         threat=threat,samples=samples,retake=retake,
                         enhanced=enhanced,unique_deals=result["unique_deals"])
        # The early lead policy is a coarse approximation over a long game.
        # Only contest it on a credible immediate threat or in a short race.
        if (index and post and not one and total > 42 and rows[0]["bomb_cut"] < .20
                and rows[0]["enemy_exit"] < .1):
            rows[index]["reason"] = "long_horizon"
            index = 0
        if index:
            finalists = [index]
            if enhanced and any(row.get("strong_finish") for row in rows):
                prior = _compare([dict(row) for row in rows], result["outcomes"], mode=mode,
                                 one=one, post=post, high=highest, threat=threat, samples=samples,
                                 retake=retake)
                if prior and prior != index and rows[prior]["reason"] == "supported":
                    finalists.append(prior)
            verify_moves = [options[i][0] for i in [0, *finalists]]
            verify_n = min(16, samples)
            if enhanced:
                cost = max(.0001, elapsed * len(verify_moves) / (samples * len(options)))
                verify_n = min(verify_n, max(8, int((stop - monotonic()) / (1.2 * cost))))
                adaptive["verify_requested"] = verify_n
                adaptive["verify_width"] = len(verify_moves)
            if stop - monotonic() < MIN_SECONDS:
                raise TimeoutError
            confirm = simulate(req,risk,verify_moves,stop,verify_n,stress=True,team_model=team_model)
            if confirm["samples"] != verify_n or len(confirm["outcomes"]) != len(verify_moves):
                raise TimeoutError
            index, info["confirmation"] = _verify_choices(
                rows, result["outcomes"], confirm, finalists, mode, post, retake)
        if monotonic() >= stop:
            raise TimeoutError
        info.update(status="complete", changed=index != 0, samples=samples,
                    unique_deals=result["unique_deals"], candidates=rows, selected=rows[index]["action"])
        return rows[index]["action"] if index else None
    except TimeoutError:
        info.pop("confirmation",None)
        info["status"] = "timeout"
    finally:
        info["elapsed_ms"] = round((perf_counter()-started_at)*1000,2)
        if support and trace is not None:
            other = info["candidates"][1:]
            why = ("supported" if info["changed"] else
                   max(other,key=lambda r:r["value"])["reason"] if other else info["status"])
            trace["support"] = dict(mode=mode,reason=why,original=best,selected=info["selected"],
                                    changed=info["changed"],applied=False,elapsed_ms=info["elapsed_ms"],
                                    partner_left=counts[PARTNER[req["seat"]]])
    return None
