import json
from io import StringIO
import unittest

from analyze_game import replay_details, summarize


def line(event, **fields):
    item = dict(round=1, stage="R1", game_no=1, seq=5, seat="S", instance="A",
                event=event, game_id="a")
    item.update(fields)
    return "INFO GUANDAN_TRACE " + json.dumps(item)


class ReportTests(unittest.TestCase):
    def test_replay_is_distinguished_from_production_log(self):
        row = dict(seat="S", seq=79, local={"action":"pass"}, actual={"action":"play","cards":["D3"]},
                   reason="model", candidates=2, observed_hand=["SECRET"],
                   bomb_decision={"outcome":"held","reason":"q_gap"})
        doc = json.dumps({"games":[dict(game_no=9, decisions=[row], stage="DEBUG")]})
        report = replay_details(StringIO(doc), game_no=9, detail_seq=79)
        for token in ("离线重算", "保炸 1 手", "实战 play D3", "本地返回 pass"):
            self.assertIn(token, report)
        self.assertNotIn("SECRET", report)
        self.assertNotIn("裁判回执", report)
        self.assertNotIn("保炸", replay_details(StringIO(doc), game_no=8))

    def test_compact_bomb_diagnostics_and_cooperation_deduplicate_retries(self):
        move = {"action": "play", "cards": ["C6", "D6", "H6", "S6"]}
        act = line("act", response={"action": "pass"}, decision={
            "reason": "model", "override": {"reason": "yield_partner"},
            "cooperation": {"reason": "yield_partner", "basis": "partner_can_finish", "partner_left": 1},
            "bomb_decision": {"outcome": "held", "reason": "yield_partner",
                              "other": {"action": "pass"}, "other_q": .3,
                              "candidates": [{"action": move, "q": .22, "gain": -.08}]}})
        alt = line("act", seat="N", decision={"reason": "model", "belief": {"evidence": 3},
            "bomb_timing": {"uniform_capacity": .4, "capacity": .37},
            "bomb_decision": {"outcome": "used", "reason": "adjusted_q", "candidates": [
                {"action": move, "q": .1, "gain": .02, "adjustment": .01, "risk": .2,
                 "lead": .8, "continuation": .74, "next": {"action":"play","cards":["RJ"]}}]}})
        out = summarize([act, act, alt], detail_seq=5)
        for token in ("保炸 1 手", "出炸 1 手", "保炸原因 让搭档继续首出 × 1", "搭档可一手走完",
                      "原始 Q 差 -0.0800", "相对收益 0.0200", "0.4000 → 0.3700", "连出或清手 0.7400",
                      "下一手 play RJ"):
            self.assertIn(token, out)

    def test_two_stage_diagnostics_and_plan(self):
        event = line("act", decision={"reason": "model", "bomb_timing": {
            "capacity": .33, "willingness": .6, "counter_risk": .198, "method": "exact",
            "reserve_guard": True}})
        plan = line("act", seat="N", decision={"reason": "model", "hand_plan": {
            "complete": True, "turns_before": 6, "turns_after": 4,
            "singles_before": 2, "singles_after": 0}, "override": {"reason": "hand_plan"}})
        report = summarize([event, plan], detail_seq=5)
        for expected in ("0.3300", "0.6000", "0.1980", "6 → 4", "2 → 0", "无炸弹时保留手牌组合"):
            self.assertIn(expected, report)

    def test_bomb_decisions_keep_q_and_explain_risk(self):
        move = {"action": "play", "cards": ["C6", "D6", "H6", "S6"]}
        act = line("act", response={"action": "pass"}, decision={
            "reason": "model", "override": {"reason": "hold_bomb", "model_response": move},
            "bomb_timing": {"counter_risk": .55, "prior_games": 7, "similar": 9,
                            "q_bomb": .13, "q_other": .12, "adjustment": -.04}})
        out = summarize([act, act], detail_seq=5)
        self.assertIn("保留炸弹，改选 1 手", out)
        self.assertIn("反炸风险估计 0.5500", out)
        self.assertIn("炸牌 Q=0.1300", out)

    def test_correlates_callbacks_and_deduplicates(self):
        act = line("act", elapsed_ms=45, fallback_reason="policy_error",
                   decision={"reason": "model", "truncated": True},
                   request={"hand": ["SECRET-HAND"]})
        rejected = line("callback", success=False, reason="TIMEOUT")
        ok = line("callback", seat="N", success=True)
        out = summarize([rejected, act, act, rejected, line("act", seat="N", elapsed_ms=28), ok])
        self.assertIn("唯一出牌请求 2", out)
        self.assertIn("采纳 1，拒绝 1", out)
        self.assertIn("TIMEOUT × 1  S#5", out)
        self.assertIn("policy_error × 1", out)
        self.assertIn("预算截断 1/1", out)
        self.assertIn("最大 45.0 ms", out)
        self.assertNotIn("SECRET-HAND", out)

    def test_filters_and_separates_competitions(self):
        first = line("act", elapsed_ms=10)
        second = line("callback", game_id="b", success=True)
        legacy = "INFO game=1 stage=R1 seq=5 seat=S hand=19 action=pass ms=10.0"
        out = summarize([second, first, legacy, line("act", game_no=2)], game_no=1, stage="R1")
        self.assertIn("未见回执 1，仅见回执 0", out)
        self.assertIn("未见回执 0，仅见回执 1", out)
        self.assertNotIn("旧版日志", out)
        out = summarize([second, first], game_id="b", round_no=1)
        self.assertNotIn("game_id=a", out)
        self.assertIn("game_id=b", out)

    def test_legacy_and_truncated_logs(self):
        old = ["INFO game=1 stage=R1 seq=5 seat=S hand=19 action=pass ms=10.0",
               "WARNING callback failure game=1 seq=5 reason=TIMEOUT", "INFO GUANDAN_TRACE {"]
        out = summarize(old, game_no=1)
        self.assertIn("旧版未记录完整回执", out)
        self.assertIn("缺少阶段和座位", out)
        self.assertIn("无法解析的追踪记录 1", out)
        self.assertNotIn("采纳 0", out)
        self.assertNotIn("旧版回执告警", summarize(old, game_no=2))

    def test_health_check_and_conflicting_callbacks(self):
        out = summarize([line("act", stage="CHECK"), line("act"), line("callback", success=True),
                         line("callback", success=False, reason="TIMEOUT")])
        self.assertIn("体检按手册不发回执", out)
        self.assertIn("冲突 1", out)

    def test_observed_defensive_override_explains_difference_from_top_q(self):
        move = {"action": "play", "cards": ["C8", "D8", "H8", "H8"]}
        decision = {"reason": "model", "pass_q": 0.356,
                    "override": {"reason": "block_last_card", "model_action": "pass",
                                 "selected_q": 0.143}}
        out = summarize([line("act", response=move, decision=decision)], detail_seq=5)
        self.assertIn("过牌 Q=0.3560", out)
        self.assertIn("模型原选过牌，实际压牌 Q=0.1430", out)

    def test_head_race_overrides_group_steps_without_counting_retries(self):
        action = {"action": "play", "cards": ["C4", "D4"]}
        event = line("act", response=action, decision={"reason": "model", "override": {
            "reason": "immediate_head_threat", "model_response": {"action": "play", "cards": ["S7"]},
            "risk_before": 7 / 18, "risk_after": 0}})
        out = summarize([event, event], detail_seq=5)
        self.assertIn("防下家立即走完，改选 1 手  S#5", out)
        self.assertIn("0.3889 → 0.0000", out)

    def test_single_decision_details_and_legacy_callbacks(self):
        move = {"action": "play", "cards": ["S8", "S9", "S10", "H2", "H2"],
                "wildcard": {"H2": "SJ,SQ"}, "private": "SECRET"}
        decision = {"reason": "model", "scored_count": 4, "candidate_count": 5, "truncated": True,
                    "pass_q": -1.1, "top_candidates": [{"response": move, "q": -0.3}]}
        server_warning = "WARNING callback failure game=1 seq=5 reason=TIMEOUT stage=R1 seat=S"
        out = summarize([line("act", response=move, request={"hand": ["SECRET"]}, decision=decision),
                         line("callback", success=False, reason="TIMEOUT"), server_warning], detail_seq=5)
        self.assertIn("H2→SJ,SQ", out)
        self.assertIn("过牌 Q=-1.1000", out)
        self.assertIn("候选 Q=-0.3000", out)
        self.assertIn("已评分 4/5", out)
        self.assertNotIn("SECRET", out)
        self.assertNotIn("旧版日志", out)
        self.assertIn("回执告警 TIMEOUT", summarize([server_warning], detail_seq=5))


if __name__ == "__main__":
    unittest.main()
