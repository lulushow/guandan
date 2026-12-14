"""Explain every decision with a legal bomb, including unchanged model passes."""
from collections import Counter

from hand_plan import has_bomb
from rules import PARTNER, classify, table_target


def _compact(row):
    return {k: round(v, 5) if isinstance(v, float) else v for k,v in row.items()}


def record_bombs(trace, req, legal, can_pass, scores, response, complete):
    """Log raw Q gaps separately from the expected utility of assessed candidates.

    Count all physical options but present the best representative of each
    evaluated bomb strength. Never assign an uncomputed risk or Q value.
    """
    if trace is None or req.get("stage") == "CHECK":
        return response
    bombs = [(i+int(can_pass),m) for i,m in enumerate(legal) if m.tier > 1]
    if not bombs:
        return response
    _, owner = table_target(req["current_trick"])
    played = response.get("cards", [])
    used = bool(played and classify(played, response.get("wildcard")).tier > 1)
    left = list((Counter(req["hand"]) - Counter(played)).elements())
    outcome = "used" if used else "held" if not played or has_bomb(left) else "split"
    override = trace.get("override", {}).get("reason")
    if trace.get("reason") == "forced_finish":
        reason = "forced_finish"
    elif override:
        reason = override
    elif trace.get("truncated") or trace.get("generation_budget_reached"):
        reason = "incomplete_scores"
    elif trace.get("counter_timeout"):
        reason = "counter_timeout"
    elif trace.get("head_trial", {}).get("timeout"):
        reason = "head_timeout"
    elif not complete:
        reason = "incomplete_history"
    elif owner == PARTNER[req["seat"]]:
        reason = "partner_out" if any(f["seat"] == owner for f in req["finished"]) else "partner_on_top"
    elif req.get("finished"):
        reason = "placement_q"
    elif trace.get("bomb_timing", {}).get("comparison_allowed") is False:
        reason = "q_gap"
    elif (outcome == "held" and (guard := (trace.get("bomb_timing", {}).get("follow") or {}).get("guard"))
          in ("stronger_reserve", "late_counter", "head_inconclusive", "head_loss", "fragile_chain")):
        reason = guard
    elif trace.get("bomb_timing"):
        reason = "adjusted_q" if trace["bomb_timing"]["adjustment"] else "model_q"
    else:
        reason = "model_q"
    best_plain = None
    raw = {}
    for i, q in enumerate(scores):
        m = None if can_pass and i == 0 else legal[i-int(can_pass)]
        if m is None or m.tier == 1:
            if best_plain is None or q > best_plain[0]:
                best_plain = (q, m.response() if m else {"action": "pass"})
        else:
            key = m.tier, m.n, m.main, m.suit
            if key not in raw or q > raw[key][0]:
                raw[key] = (q, m)
    baseline = best_plain[0] if best_plain else None
    assessed = trace.pop("bomb_candidates", [])
    candidates = []
    for row in assessed:
        item = _compact(row)
        follow = item.pop("follow")
        if follow:
            item.update(_compact({k: follow[k] for k in ("lead", "continuation", "turns", "route")}))
            item["next"] = follow["next_play"]
            if "interruption" in follow:
                item["interruption"] = _compact(follow["interruption"])
                item["uncontested_exit"] = round(follow["uncontested_exit"], 5)
            if "guard" in follow:
                item["guard"] = follow["guard"]
        candidates.append(item)
    if len(candidates) < 8:
        for q, m in sorted(raw.values(), key=lambda item: -item[0])[len(candidates):8]:
            candidates.append(_compact(dict(action=m.response(), q=q,
                                    gain=q-baseline if baseline is not None else None)))
    gap = max(q for q, _ in raw.values()) - baseline if baseline is not None and raw else None
    if reason == "model_q" and not assessed and gap is not None and abs(gap) > .10:
        reason = "q_gap"
    trace["bomb_decision"] = dict(outcome=outcome, reason=reason, owner=owner,
                                  count=len(bombs), scored=sum(i < len(scores) for i,_ in bombs),
                                  strengths=len(raw), evaluated=len(assessed),
                                  other=best_plain[1] if best_plain else None,
                                  other_q=round(baseline,5) if baseline is not None else None,
                                  candidates=candidates)
    return response
