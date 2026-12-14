"""Local DanLM V1 inference for the competition's public observations."""
import logging
from heapq import nlargest
from operator import itemgetter
from pathlib import Path
from time import monotonic

import torch

from bomb_log import record_bombs
from bomb_timing import bomb_timing
from cooperation import cooperate
from continuation import review_lead
from counter_model import CounterChoices
from danlm_history import ObservedHistory
from delivery import review_delivery
from endgame import proven_endgame_play
from hand_plan import plan_play
from handoff import review_handoff
from head_threat import next_opponent, reduce_head_threat
from headrace import proven_first_play, second_place_play
from initiative import continue_lead
from mc_search import ADAPTIVE_MAX_SECONDS, MAX_SECONDS, monte_carlo_move
from opponent_model import OpponentModel
from pressure import compare_ordinary
from reserve_guard import cover_last_bomb, protect_reserve
from reserve_model import ReserveModel
from rollout_opponent import RolloutOpponent
import tail_belief
from rules import CODES, PARTNER, SEATS, table_target
from vendor.danlm.encoder import (
    CARD_STR_TO_INT, MAX_SEQ, PLAY_TYPE_TO_IDX, DanTokenizer, card2array, decision_feats,
)
from vendor.danlm.model import load_dansformer


CHECKPOINT = Path(__file__).resolve().parent / "models" / "DanLM_v1" / "dansformer_v1_best_eval.pt"
MODEL_CARD = {
    card: CARD_STR_TO_INT[{"RJ": "HR", "BJ": "SB"}.get(card, card.replace("10", "T"))]
    for card in CODES
}
MODEL_TYPE = {
    "SINGLE": "single", "PAIR": "double", "TRIPLET": "triple",
    "TRIPLET_WITH_PAIR": "fullhouse", "TRIPLE_PAIR": "tube", "STEEL_PLATE": "plate",
    "STRAIGHT": "straight", "BOMB": "normalbomb", "STRAIGHT_FLUSH": "flushbomb",
    "FOUR_JOKERS": "jokerbomb",
}


def model_move(move):
    """Encode physical cards, declared type and rank; DanLM numbers ranks from 2."""
    key_rank = {15: 0, 16: 13, 17: 14}.get(move.main, move.main - 2)
    if move.kind == "FOUR_JOKERS":
        key_rank = None
    return [MODEL_CARD[c] for c in move.cards], PLAY_TYPE_TO_IDX[MODEL_TYPE[move.kind]], key_rank


def history_tokens(seat, events):
    tokenizer = DanTokenizer(level=0, my_seat=SEATS.index(seat))
    rest = [27] * 4
    for event in events:
        index = SEATS.index(event.seat)
        if event.response["action"] == "play":
            # Incoming sequences may be valid but in a different wire order.
            move, _ = table_target([dict(event.response, seat=event.seat)])
            cards, play_type, key_rank = model_move(move)
            rest[index] = 0 if event.finished else max(1, rest[index] - len(cards))
        else:
            cards, play_type, key_rank = [], 0, None
        tokenizer.observe_play(index, cards, play_type, key_rank, rest)
    return tokenizer.decision_tokens()[-MAX_SEQ:]


def must_block_last_card(req, events, *, protect_bomb=False, deadline=float("inf"), trace=None):
    """Block an opponent's last lead when partner has already passed or cannot reply."""
    if req.get("finished") or len(events) != req["seq"] - 1:
        return False
    move, owner = table_target(req["current_trick"])
    seat = req["seat"]
    partner = PARTNER[seat]
    if move is None or owner in (seat, partner):
        return False

    # Before the first finisher, every seat acts in rotation starting with South.
    # Require the complete prefix instead of treating missing cards as known.
    if seat != SEATS[len(events) % 4]:
        return False
    remaining = dict.fromkeys(SEATS, 27)
    for index, event in enumerate(events):
        if event.seat != SEATS[index % 4] or event.finished:
            return False
        remaining[event.seat] -= len(event.response.get("cards") or ())
    if remaining[seat] != len(req["hand"]) or remaining[owner] != 1 or min(remaining.values()) < 1:
        return False
    if owner == SEATS[(SEATS.index(seat) + 1) % 4]:
        # Our pass would close the trick. That player can then lead their
        # last card, even if we could beat that single on a later turn.
        return (len(events) >= 3 and events[-3].response["action"] == "play"
                and all(e.response["action"] == "pass" for e in events[-2:]))
    if move.n > 1 and remaining[partner] == 1:
        return True
    return protect_bomb and cover_last_bomb(req, events, move, deadline, trace)


def fault_site(exc):
    """Innermost frame of an exception as file:function:line, for the decision trace."""
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is None:
        return None
    code = tb.tb_frame.f_code
    return "%s:%s:%d" % (Path(code.co_filename).name, code.co_name, tb.tb_lineno)


class DanLMPolicy:
    def __init__(self, checkpoint=CHECKPOINT, *, optimize_head=True, optimize_points=True,
                 optimize_bombs=True, two_stage=True, optimize_plan=True, optimize_control=True,
                 optimize_chain=True, optimize_pressure=True, optimize_mc=True, optimize_team=True,
                 optimize_support=True, optimize_continuation=True, optimize_delivery=True,
                 optimize_handoff=True, optimize_recovery=True, optimize_tail=True, optimize_phase2=True,
                 optimize_reserve_plan=True):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"DanLM V1 checkpoint missing: {checkpoint}")
        # Each seat has its own CPU process. Avoid oversubscribing small matrix operations.
        torch.set_num_threads(min(2, torch.get_num_threads()))
        self.net = load_dansformer(str(checkpoint))
        self.history = ObservedHistory()
        self.optimize_head = optimize_head
        self.optimize_points = optimize_points
        self.optimize_bombs = optimize_bombs
        self.two_stage = two_stage
        self.optimize_plan = optimize_plan
        self.optimize_control = optimize_control
        self.optimize_chain = optimize_chain
        self.optimize_pressure = optimize_pressure
        self.optimize_mc = optimize_mc
        self.optimize_team = optimize_team
        self.optimize_support = optimize_support
        self.optimize_continuation = optimize_continuation
        self.optimize_delivery = optimize_delivery
        self.optimize_handoff = optimize_handoff
        self.optimize_recovery = optimize_recovery
        self.optimize_tail = optimize_tail
        self.optimize_phase2 = optimize_phase2
        self.optimize_reserve_plan = optimize_reserve_plan
        self.rollout_opponent = RolloutOpponent()
        self.reserve_model = ReserveModel()
        self.counter_choices = CounterChoices()
        self.opponents = OpponentModel()

    @torch.inference_mode()
    def choose(self, req, legal, can_pass, deadline, trace=None, *, generated_all=True):
        """Pick a response. A fault in any optional layer costs only that layer.

        The opponent statistics, the searches and the proof layers sit on top
        of the model's own ranking. If one of them raises, rank the candidates
        again with all of them switched off and play the model's first choice,
        instead of letting the caller fall back to the smallest single or pass.
        """
        events = self.history.update(req)
        req = tail_belief.for_decision(req, self.optimize_tail, trace,
                                       calibrate=self.rollout_opponent.calibrate_bombs)
        before = None if trace is None else dict(trace)
        try:
            return self._choose(req, legal, can_pass, deadline, trace, generated_all, events, False)
        except Exception as exc:
            logging.exception("play logic failed; ranking the candidates again by Q alone")
            if trace is not None:
                trace.clear()
                trace.update(before, fallback_reason="optional_error:" + type(exc).__name__,
                             optional_error=fault_site(exc))
            return self._choose(req, legal, can_pass, deadline, trace, generated_all, events, True)

    def _choose(self, req, legal, can_pass, deadline, trace, generated_all, events, plain):
        """One pass over the candidates; plain=True skips everything but the model ranking."""
        observed = (not plain and self.optimize_bombs
                    and self.opponents.update(req, events, self.history.complete))
        if trace is not None:
            trace.update(candidate_count=len(legal) + int(can_pass), scored_count=0,
                         truncated=False, history_events=len(events), history_tokens=None,
                         top_candidates=[], pass_q=None)
        if not legal:
            if trace is not None:
                trace["reason"] = "no_legal_play"
            return {"action": "pass"}
        finish = [move for move in legal if move.n == len(req["hand"])]
        if finish:
            if trace is not None:
                trace["reason"] = "forced_finish"
            direct = max(finish, key=lambda move: (move.tier, move.main, move.suit)).response()
            if len(legal) > 1 and not plain:
                return record_bombs(trace, req, legal, can_pass, (), direct, self.history.complete)
            return direct

        scores = []
        tokens = torch.tensor([history_tokens(req["seat"], events)], dtype=torch.long)
        if trace is not None:
            trace.update(reason="model", history_tokens=tokens.shape[1])
        context = self.net.encode_seq(tokens, torch.tensor([tokens.shape[1]]))
        hand = card2array([MODEL_CARD[c] for c in req["hand"]])
        best_score = -float("inf")
        best = {"action": "pass"} if can_pass else legal[0].response()
        blocked_pass_q = None
        finished = req.get("finished", ())
        head_race = not plain and self.optimize_head and self.history.complete and not finished
        partner_first = (not plain and self.optimize_points and self.history.complete and bool(finished) and
                         any(p["seat"] == PARTNER[req["seat"]] and p["rank"] == 1 for p in finished))
        threat = next_opponent(req, events) if head_race else None
        # Leave the one-to-three card cases (including the split-five lead
        # exception) entirely to the existing next-opponent risk model.
        control = (not plain and self.optimize_control and generated_all and self.history.complete
                   and req["stage"] != "CHECK")
        profile = self.reserve_model if control and self.two_stage and self.optimize_chain else None
        consider_bombs = (observed and (can_pass or control) and not finished and threat is None and
                          self.opponents.counts[SEATS[(SEATS.index(req["seat"]) + 1) % 4]] > 3
                          and any(m.tier > 1 for m in legal))
        consider_plan = (self.optimize_plan and head_race and threat is None and
                         req["stage"] != "CHECK" and not any(m.tier > 1 for m in legal))
        compare = threat is not None or consider_bombs or consider_plan or control
        scored = []
        deny_pass = can_pass and must_block_last_card(
            req, events, protect_bomb=self.optimize_phase2 and head_race and generated_all
            and req["stage"] != "CHECK", deadline=deadline, trace=trace)
        # Compare pass exactly once. Reuse the history embedding across candidate batches.
        for start in range(0, len(legal), 64):
            moves = legal[start:start + 64]
            include_pass = can_pass and start == 0
            features = decision_feats([model_move(m) for m in moves], hand, include_pass)
            q = self.net.q_values(context, torch.from_numpy(features).unsqueeze(0))[0]
            if trace is not None or compare:
                values = q.tolist()
                if trace is not None:
                    scores.extend(values)
                if compare:
                    if include_pass:
                        scored.append((None, values[0]))
                    scored.extend(zip(moves, values[int(include_pass):]))
            index = int(q.argmax())
            if include_pass and index == 0 and deny_pass:
                # The opponents can otherwise pass back the lead for an immediate
                # finish. Rank all scored non-pass alternatives by their original Q.
                blocked_pass_q = float(q[0])
                index = 1 + int(q[1:].argmax())
            score = float(q[index])
            if score > best_score:
                best_score = score
                if include_pass and index == 0:
                    best = {"action": "pass"}
                else:
                    best = moves[index - int(include_pass)].response()
            if monotonic() >= deadline:
                break
        if trace is not None:
            # Only the initial batch can prepend pass. Stable ties follow the
            # candidate order, just like argmax and the cross-batch comparison.
            top = []
            for i, q_value in nlargest(5, enumerate(scores), key=itemgetter(1)):
                action = {"action": "pass"} if can_pass and i == 0 else legal[i - int(can_pass)].response()
                top.append({"response": action, "q": q_value})
            trace.update(scored_count=len(scores), truncated=len(scores) < trace["candidate_count"],
                         top_candidates=top, pass_q=scores[0] if can_pass else None)
            if blocked_pass_q is not None and blocked_pass_q >= best_score:
                trace["override"] = {"reason": "block_last_card", "model_action": "pass",
                                     "selected_q": best_score}
        def done(response):
            if plain:
                return response
            if trace is not None and "reserve_guard" in trace:
                detail = trace["reserve_guard"]
                detail["applied"] = detail["changed"] and detail["selected"] == response
            if trace is not None and "handoff" in trace:
                detail = trace["handoff"]
                detail["applied"] = detail["changed"] and detail["selected"] == response
            if trace is not None and "delivery" in trace:
                detail = trace["delivery"]
                detail["applied"] = detail["changed"] and detail["selected"] == response
            if trace is not None and "continuation" in trace:
                detail = trace["continuation"]
                detail["applied"] = detail["changed"] and detail["selected"] == response
            if trace is not None and "monte_carlo" in trace:
                report = trace["monte_carlo"]
                report["applied"] = bool(report["changed"] and report.get("selected") == response)
                if "support" in trace:
                    trace["support"]["applied"] = report["applied"]
            return record_bombs(trace, req, legal, can_pass, scores, response, self.history.complete)

        original_best = best
        if threat is not None and monotonic() < deadline:
            allow_pass = can_pass and not deny_pass
            safer = reduce_head_threat(threat, scored, best, allow_pass)
            if safer is not None:
                response, before, after = safer
                if trace is not None:
                    trace["override"] = {"reason": "immediate_head_threat", "model_response": best,
                                         "risk_before": before, "risk_after": after}
                best = response
        complete = len(scored) == len(legal) + int(can_pass)
        allow = generated_all and complete and monotonic() < deadline and not deny_pass
        if consider_bombs and allow:
            adjustment = bomb_timing(req, events, self.opponents, scored, best, deadline, trace,
                                     choices=self.counter_choices if self.two_stage else None,
                                     control=control and self.two_stage, profile=profile)
            if adjustment is not None:
                reason, response = adjustment
                if trace is not None:
                    trace["override"] = {"reason": reason, "model_response": best}
                best = response
        if consider_plan and allow:
            planned = plan_play(req, events, scored, best, deadline, trace)
            if planned is not None:
                if trace is not None:
                    trace["override"] = {"reason": "hand_plan", "model_response": best}
                best = planned
        team = None
        if control and allow and best == original_best:
            if can_pass or finished:
                team = cooperate(req, events, scored, best, deadline, trace)
                if team is not None:
                    reason, response = team
                    if trace is not None:
                        trace["override"] = {"reason": reason, "model_response": best}
                    best = response
            elif head_race and threat is None:
                response = continue_lead(req, events, scored, best, deadline, trace,
                                         choices=self.counter_choices if self.two_stage else None, profile=profile)
                if response is not None:
                    if trace is not None:
                        trace["override"] = {"reason": "continue_lead", "model_response": best}
                    best = response
        if (head_race and profile is not None and self.optimize_pressure and allow
                and threat is None and best == original_best and blocked_pass_q is None):
            pressure = compare_ordinary(req, events, scored, best, deadline, self.counter_choices, profile, trace)
            if pressure is not None:
                reason, response = pressure
                if trace is not None:
                    trace["override"] = {"reason": reason, "model_response": best}
                best = response
        # Keep proved finishes and partner handoffs above the sampled policy.
        # Never restore a pass excluded by the last-card guard.
        if (self.optimize_mc and self.optimize_pressure and profile is not None and complete
                and team is None and (head_race or (finished and self.optimize_points))):
            adaptive = self.optimize_phase2 and self.optimize_team
            search_stop = monotonic() + (ADAPTIVE_MAX_SECONDS if adaptive else MAX_SECONDS)
            choice = monte_carlo_move(req, events, scored, best, deadline, self.counter_choices,
                                      profile, trace, threat=threat, allow_pass=can_pass and allow,
                                      team_model=self.rollout_opponent if self.optimize_team else None,
                                      support=self.optimize_support, enhanced=adaptive)
            if choice is not None:
                if trace is not None:
                    trace["override"] = dict(reason="support" if "support" in trace else "monte_carlo",
                                             model_response=original_best,
                                             previous_response=best)
                best = choice
            if (head_race and self.optimize_team and self.optimize_support and self.optimize_continuation
                    and allow and not can_pass):
                choice = review_lead(req,events,scored,best,deadline,search_stop,
                                     self.counter_choices,profile,self.rollout_opponent,trace)
                if choice is not None:
                    if trace is not None:
                        trace["override"] = dict(reason="continuation",model_response=original_best,
                                                 previous_response=best)
                    best = choice
            if (head_race and self.optimize_team and self.optimize_support and self.optimize_continuation
                    and self.optimize_delivery and allow):
                args = (req,events,scored,best,deadline,search_stop,
                        self.counter_choices,profile,self.rollout_opponent,trace)
                choice = (review_handoff(*args,optimize_recovery=self.optimize_recovery)
                          if self.optimize_handoff else review_delivery(*args))
                if choice is not None:
                    if trace is not None:
                        trace["override"] = dict(reason="handoff" if self.optimize_handoff else "delivery",
                                                 model_response=original_best,
                                                 previous_response=best)
                    best = choice
        # Inspect the final ordinary choice, including any search substitution.
        # Emergency blocks, partner moves and proven finishes take precedence.
        if (self.optimize_phase2 and head_race and allow and profile is not None
                and threat is None and team is None and blocked_pass_q is None):
            saved = protect_reserve(req, events, scored, best, deadline, trace,
                                    plan=self.optimize_reserve_plan, committed=best != original_best)
            if saved is not None:
                if trace is not None:
                    trace["override"] = dict(reason="reserve_guard", model_response=original_best,
                                             previous_response=best)
                best = saved
        if head_race:
            first = proven_first_play(req, events, legal, best, deadline)
            if first is not None:
                if trace is not None:
                    trace["override"] = {"reason": "proven_team_first", "model_response":
                                         trace.get("override", {}).get("model_response", best)}
                return done(first)
        if partner_first and len(finished) == 1:
            pick = second_place_play(req, events, legal, best, deadline)
            if pick is not None:
                reason, response = pick
                if trace is not None:
                    trace["override"] = {"reason": reason, "model_response": best}
                return done(response)
        if not plain and self.history.complete and len(finished) == 2:
            exact = self.optimize_phase2 and self.optimize_points and req["stage"] != "CHECK"
            endgame_play = proven_endgame_play(req, events, legal, best, deadline,
                                              search=partner_first or exact, trace=trace, enhanced=exact)
            if endgame_play is not None:
                if trace is not None and ("override" not in trace or trace["override"]["reason"] == "monte_carlo"):
                    trace["override"] = {"reason": "two_turn_finish", "model_response": best}
                return done(endgame_play)
        return done(best)
