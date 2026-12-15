"""Offline experiment for earlier intervention against a short rival."""
from math import ceil, isfinite
from time import monotonic, perf_counter

import danlm_policy
from chain_risk import make_risk
from endgame import public_remainder
from mc_rollout import simulate
from mc_search import _response
from rules import PARTNER, SEATS, contains, mask, table_target


_original = danlm_policy.monte_carlo_move
_diagnostics = None


def take_diagnostics():
    global _diagnostics
    result, _diagnostics = _diagnostics, None
    return result


def install():
    """Enable only in isolated experiment processes."""
    danlm_policy.monte_carlo_move = _with_trial


def _roots(scored, best, hand, leading):
    options = sorted(((m, q) for m, q in scored if isfinite(q)), key=lambda item: -item[1])
    base = next((item for item in options if _response(item[0]) == best), None)
    if base is None:
        return []
    own = mask(hand)
    reserve = max((m for m, _ in options if m and m.tier > 1 and
                   (not base[0] or contains(own-base[0].bits, m.bits))),
                  key=lambda m: (m.tier, m.n, m.main, m.suit), default=None)
    result = [base[0]]
    seen = {(base[0].kind, base[0].main)} if base[0] else set()
    for move, q in options:
        if (move is None or base[1]-q > .65 or (leading and move.tier != 1)
                or (leading and move.n < max(2, base[0].n))):
            continue
        key = (move.kind, move.main)
        if (key in seen or (move.tier == 1 and reserve and
                            not contains(own-move.bits, reserve.bits))):
            continue
        if move.tier > 1 and any(m and m.tier > 1 for m in result):
            continue
        seen.add(key)
        result.append(move)
        if len(result) == 4:
            break
    return result


def _advantage(result, index, *, stress):
    n = result["samples"]
    old, candidate = result["outcomes"][0], result["outcomes"][index]
    head = candidate["head"] - old["head"]
    net = candidate["points"] - candidate["against"] - old["points"] + old["against"]
    keep = (result["unique_deals"] >= ceil(.65*n) and head >= ceil((.12 if stress else .20)*n)
            and net >= ceil(.20*n) and candidate["points"] >= old["points"]
            and candidate["swept"] <= old["swept"] and candidate["enemy_exit"] <= old["enemy_exit"]
            and candidate["single_exit"] <= old["single_exit"])
    return keep, head, net


def _trial(req, events, scored, best, deadline, choices, profile, team_model, mode):
    global _diagnostics
    start = perf_counter()
    report = dict(mode=mode, status="budget", applied_candidate=None, evidence={})
    _diagnostics = report
    try:
        stop = min(deadline-.055, monotonic()+.19)
        if stop-monotonic() < .090:
            return None
        position = public_remainder(req, events)
        if position is None:
            report["status"] = "incomplete_history"
            return None
        counts, pool = position
        moves = _roots(scored, best, req["hand"], mode == "post_bomb")
        if len(moves) < 2:
            report["status"] = "one_choice"
            return None
        report["evidence"]["actions"] = [_response(m) for m in moves]
        risk = make_risk(choices, req, counts, pool, events, profile, perf_counter()+stop-monotonic())
        main = simulate(req, risk, moves, stop, 16, team_model=team_model)
        report["evidence"]["main"] = main
        supported = [(head, net, i) for i in range(1,len(moves))
                     for ok, head, net in [_advantage(main, i, stress=False)] if ok]
        report["status"] = "rejected"
        if not supported:
            return None
        _, _, index = max(supported)
        if stop-monotonic() < .035:
            raise TimeoutError
        check = simulate(req, risk, [moves[0], moves[index]], stop, 12,
                         stress=True, team_model=team_model)
        report["evidence"]["confirmation"] = check
        report["evidence"]["tested"] = _response(moves[index])
        if not _advantage(check, 1, stress=True)[0]:
            return None
        if monotonic() >= stop:
            raise TimeoutError
        report.update(status="complete", applied_candidate=_response(moves[index]))
        return report["applied_candidate"]
    except TimeoutError:
        report["status"] = "timeout"
        return None
    finally:
        report["elapsed_ms"] = round((perf_counter()-start)*1000, 2)


def _with_trial(req, events, scored, best, deadline, choices, profile, trace=None, *,
                threat=None, allow_pass=True, team_model=None, support=False, enhanced=False):
    old = _original(req, events, scored, best, deadline, choices, profile, trace,
                    threat=threat, allow_pass=allow_pass, team_model=team_model,
                    support=support, enhanced=enhanced)
    if (old is not None or req.get("finished") or req["stage"] == "CHECK" or not enhanced
            or team_model is None or threat is not None or len(events) != req["seq"]-1):
        return old
    seat = req["seat"]
    mate = PARTNER[seat]
    rivals = tuple(s for s in SEATS if s not in (seat,mate))
    counts = dict.fromkeys(SEATS, 27)
    for event in events:
        counts[event.seat] -= len(event.response.get("cards") or ())
    short = min(counts[s] for s in rivals)
    if not (3 <= short <= 8 and 4 <= counts[seat] <= 21 and counts[mate] >= 4):
        return None
    target, owner = table_target(req["current_trick"])
    if (allow_pass and best["action"] == "pass" and owner in rivals and
            counts[owner] <= 8 and target.tier == 1):
        mode = "short_rival_retakes"
    elif owner is None and short <= 7 and best["action"] == "play":
        last = next((event for event in reversed(events) if event.response["action"] == "play"), None)
        if not last or last.seat != seat:
            return None
        prev, _ = table_target([dict(last.response, seat=seat)])
        if prev.tier <= 1:
            return None
        mode = "post_bomb"
    else:
        return None
    result = _trial(req, events, scored, best, deadline, choices, profile, team_model, mode)
    if trace is not None and _diagnostics is not None:
        trace["early_interception"] = _diagnostics
    return result
