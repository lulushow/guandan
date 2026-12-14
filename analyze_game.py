"""Summarize a bounded journal export from the two competition services."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
import math
import re
import sys


MARKER = "GUANDAN_TRACE "
OLD_ACT = re.compile(r"\bgame=(\d+) stage=(\w+) seq=(\d+) seat=([SENW]) hand=\d+ action=(play|pass) ms=(\d+(?:\.\d+)?)\s*$")
OLD_FAILURE = re.compile(r"\bcallback failure game=(\d+) seq=(\d+) reason=([A-Z_]+)(?: stage=(\w+) seat=([SENW]))?\s*$")
CARD = re.compile(r"(?:[SHDC](?:[2-9JQKA]|10)|BJ|RJ)")
HEAD_REASONS = {"proven_team_first": "确保本队头客", "immediate_head_threat": "防下家立即走完",
                "hand_plan": "无炸弹时保留手牌组合"}
BOMB_REASONS = {"hold_bomb": "保留炸弹", "play_bomb": "主动用炸弹抢牌权",
                "choose_bomb": "调整炸弹选择"}
PLACE_REASONS = {"secure_second": "搭档已拿头客，两手内可争得第二",
                 "secure_third": "双方余牌已确定，搜索找到保第三的走法"}
TEAM_REASONS = {"yield_partner": "让搭档继续首出", "receive_wind": "处理搭档接风",
                "deny_wind": "拦截对方接风", "cover_partner": "掩护搭档",
                "feed_partner": "送搭档最后一张", "continue_lead": "炸后连续首出"}
PRESSURE_REASONS = {"pressure": "普通牌连续压制", "draw_bomb": "保留更大炸弹尝试诱炸",
                    "reclaim_bomb": "对手用炸后反压夺权"}
OVERRIDES = HEAD_REASONS | BOMB_REASONS | PLACE_REASONS | TEAM_REASONS | PRESSURE_REASONS | {
    "reserve_guard": "避免普通牌拆散同花顺或高炸",
    "monte_carlo": "蒙特卡洛终局搜索", "support": "结合搭档余牌和对手拆牌代价的搜索",
    "continuation": "普通反压后续控或送搭档末张", "delivery":"搭档末张送牌与受阻后反压",
    "handoff": "结合搭档末张分布评估送牌和反压"}
OUTCOMES = {"used": "出炸", "held": "保炸", "split": "拆掉最后一炸"}
EXPLANATIONS = OVERRIDES | {
    "q_gap": "炸牌与其他动作的 Q 差超过调整范围", "model_q": "按模型原始 Q 选择",
    "adjusted_q": "比较调整后的 Q 仍维持原选", "partner_on_top": "搭档持牌权",
    "partner_out": "搭档已走完且仍持牌权", "placement_q": "头客已产生，按名次阶段决策",
    "incomplete_scores": "生成或评分未完成", "incomplete_history": "历史不完整",
    "counter_timeout": "反炸评估超时", "forced_finish": "直接走完",
    "stronger_reserve": "避免连出奖励诱导拆掉更大的炸弹", "reserve_guard": "保留原有留炸保护",
    "late_counter": "对手可能留炸截断下一手，并将余牌降到一张以内",
    "head_loss": "成对推演中出炸更难拿头客", "head_timeout": "头客推演超时，沿用已完成的评估",
    "head_inconclusive": "两条路线的头客差异不足", "fragile_chain": "连续走完的机会偏低",
    "short_seat": "有其他座位余牌至多三张", "ordinary_reply": "已有普通跟牌",
    "preserve_hand": "保护手牌组合和后手", "no_gain": "没有更好的压制路线",
    "no_recovery": "引出炸弹后接回牌权的把握不足", "head_risk": "头客或对手清手风险未通过检查",
    "no_team_gain": "本队接回牌权或抢头客的收益不足", "q_cost": "预期收益不足以弥补 Q 差",
    "post_bomb_risk": "刚出过炸，避免增加炸截风险", "unsafe_retake": "反压后仍易失去牌权",
    "slow_exit": "减少一次出牌张数后，抢头客的收益不足",
    "depends_on_bomb": "收益过于依赖本队后续用炸",
    "timeout": "评估超时，保留原选",
    "block_last_card": "拦截对手最后一张", "two_turn_finish": "双人残局两手走完"}
TEAM_BASIS = {"partner_can_finish": "搭档可一手走完", "safe_free_lead": "过牌后可直接首出",
              "guaranteed_two_turn_finish": "压牌可确保两手内走完", "short_partner_safe_lead": "搭档余牌少且能保住牌权",
              "all_remaining_singles_beat": "搭档的最后一张一定能接", "partner_cannot_block": "搭档无法拦截",
              "receiver_can_finish": "对方接风即可走完", "block_immediate_finish": "防对手下一手走完"}


@dataclass
class Turn:
    has_act: bool = False
    latency: float | None = None
    fallbacks: set = field(default_factory=set)
    model: bool = False
    truncated: bool = False
    head_reason: str | None = None
    bomb_outcome: str | None = None
    bomb_reason: str | None = None
    callbacks: set = field(default_factory=set)
    detail: str | None = None


def label(value):
    # Print short identifiers only. Free-form text may contain private data.
    return value if isinstance(value, str) and re.fullmatch(r"[\w.:/-]{1,100}", value) else "UNKNOWN"


def matches(value, requested):
    return requested is None or value == requested


def move_text(response):
    if not isinstance(response, dict):
        return "?"
    if response.get("action") == "pass":
        return "pass"
    cards = response.get("cards")
    if (response.get("action") != "play" or not isinstance(cards, list) or not 1 <= len(cards) <= 10
            or not all(isinstance(c, str) and CARD.fullmatch(c) for c in cards)):
        return "?"
    text = "play " + " ".join(cards)
    wild = response.get("wildcard")
    target = wild.get("H2") if isinstance(wild, dict) else None
    if isinstance(target, str) and len(target) <= 7 and all(CARD.fullmatch(c) for c in target.split(",")):
        text += "（H2→" + target + "）"
    return text


def q_text(value):
    return f"{value:.4f}" if type(value) in (int, float) and math.isfinite(value) else "?"


def interruption_text(data):
    return ("对手可炸 " + q_text(data.get("bomb_capacity")) +
            "，用炸截断 " + q_text(data.get("bomb_cut")) +
            "，普通牌截断 " + q_text(data.get("plain_cut")) +
            "，两名对手均过 " + q_text(data.get("survive")) +
            "，对手直接走完 " + q_text(data.get("immediate_exit")))


def trial_text(trial):
    if trial.get("timeout"):
        return "头客推演超时，未使用部分结果"
    return ("成对推演 " + label(str(trial.get("pairs"))) + " 组，候选与对照的本队头客数 " +
            label(str(trial.get("candidate_first"))) + " / " + label(str(trial.get("alternative_first"))) +
            "，由负转胜 " + label(str(trial.get("gained"))) + "，由胜转负 " + label(str(trial.get("lost"))))


def bomb_details(data):
    result = OUTCOMES.get(label(data.get("outcome")), "炸牌决策")
    reason = label(data.get("reason"))
    lines = [f"{result}，{EXPLANATIONS.get(reason, reason)}"]
    if data.get("other"):
        lines.append("最佳非炸动作 " + move_text(data["other"]) + "，Q=" + q_text(data.get("other_q")))
    candidates = data.get("candidates")
    for row in candidates[:8] if isinstance(candidates, list) else []:
        if not isinstance(row, dict):
            continue
        entry = "炸牌候选 " + move_text(row.get("action")) + "，Q=" + q_text(row.get("q"))
        if "adjustment" in row:
            entry += "，调整量 " + q_text(row["adjustment"]) + "，相对收益 " + q_text(row.get("gain"))
            entry += "，反炸 " + q_text(row.get("risk")) + "，夺权 " + q_text(row.get("lead"))
            if row.get("continuation") is not None:
                entry += "，连出或清手 " + q_text(row["continuation"]) + "，下一手 " + move_text(row.get("next"))
                if isinstance(row.get("interruption"), dict) and row.get("turns") != 1:
                    entry += "，夺权后的首出风险（" + interruption_text(row["interruption"]) + "）"
                    entry += "，整条路线未受对手干扰 " + q_text(row.get("uncontested_exit"))
            elif row.get("route") == "long_tail":
                entry += "，余牌超过搜索范围"
            else:
                entry += "，未找到三手内路线"
            if row.get("guard"):
                guard = label(row["guard"])
                entry += "，未加连出奖励（" + EXPLANATIONS.get(guard, guard) + "）"
        else:
            entry += "，原始 Q 差 " + q_text(row.get("gain")) + "，未估计连出"
        lines.append(entry)
    return lines


def pressure_details(data):
    mode = {"lead":"首出", "follow":"跟牌", "post_bomb":"炸后首出"}.get(label(data.get("mode")), "出牌")
    why = label(data.get("reason"))
    intent = PRESSURE_REASONS.get(label(data.get("intent")))
    lines = [mode + "比较，" + (intent + "，" if intent and data.get("intent") != why else "")
             + EXPLANATIONS.get(why,why)]
    for key, description in (("original","原选"),("proposal","备选")):
        row = data.get(key)
        if not isinstance(row,dict):
            continue
        line = description + " " + move_text(row.get("action"))
        if key == "proposal":
            line += "，与原选 Q 差 " + q_text(row.get("q_gap"))
        if "keep" in row:
            line += ("，普通截断 " + q_text(row.get("plain_cut")) + "，炸弹截断 " +
                     q_text(row.get("bomb_cut")) + "，普通截断且能反压 " +
                     q_text(row.get("plain_cover")) + "，遭炸且有更大炸弹 " + q_text(row.get("bomb_cover")))
            if "bomb_near_exit" in row:
                line += "，遭炸且对手可能只余至多一张的风险上界 " + q_text(row["bomb_near_exit"])
            if row.get("plain_reply"):
                line += "，普通后手 " + move_text(row["plain_reply"])
            if row.get("reserve"):
                line += "，保留 " + move_text(row["reserve"])
        lines.append(line)
    trial = data.get("trial")
    path = data.get("follow_up")
    if isinstance(path,dict):
        if isinstance(path.get("interruption"), dict):
            lines.append("反炸后计划首出 " + move_text(path.get("next_play")) +
                         "，预计遭炸 " + q_text(path["interruption"].get("bomb_cut")))
        else:
            lines.append("未找到反炸后三手内走完的路线")
    if isinstance(trial,dict):
        lines.append(trial_text(trial))
        if "held_candidate_first" in trial:
            lines.append("若本队本圈保炸（能清手时仍出），备选与原选的本队头客数 " +
                         label(str(trial.get("held_candidate_first"))) + " / " +
                         label(str(trial.get("held_alternative_first"))))
        for key, desc in (("candidate","备选"),("alternative","原选")):
            x = trial.get(key)
            if isinstance(x,dict):
                line = (desc + "推演中本队拿回首出或先走 " + label(str(x.get("team_lead"))) +
                        " 次，本队本圈用炸 " + label(str(x.get("team_bomb"))) + " 次")
                if not data.get("reclaim") or (key == "candidate" and data.get("intent") == "pressure"):
                    line += ("，直接引出炸弹 " + label(str(x.get("first_bomb"))) +
                             " 次，其中本队接回 " + label(str(x.get("first_bomb_retake"))) +
                             " 次，仅用普通牌反压成功 " + label(str(x.get("plain_retake"))) + " 次")
                lines.append(line)
    return lines


def mc_details(data):
    modes = {"post_bomb":"炸后首出", "single_enemy":"对手剩一张",
             "relay":"搭档接应与掩护", "return_lead":"普通牌反压",
             "cover":"比较出炸掩护搭档与过牌", "save_joker":"比较保王与立即夺权",
             "endgame":"残局", "placement":"头客已产生"}
    statuses = {"complete":"完整推演", "budget":"预算不足", "timeout":"达到局部时限",
                "one_choice":"无额外安全候选"}
    reasons = {"incumbent":"原选", "supported":"通过比较", "head_or_points":"头客或积分下降",
               "net_loss":"预期净分下降",
               "prior_search":"未超过原搜索优选动作",
               "weak_votes":"成对证据不足", "q_cost":"未抵消 Q 差与改选成本",
               "exposed_cover":"掩护后控权或反炸风险未通过检查",
               "no_head_gain":"掩护未提高本队头客率或损失积分",
               "keep_joker_control":"保王未改善抢头客机会或用王被炸风险较低",
               "exit_risk":"对手走完风险", "bomb_risk":"炸后截断或失权风险",
               "last_card":"防单张走完", "slow_exit":"走牌过慢", "slow_bomb":"出炸后缺少短路线",
               "weak_retake":"反压后控权不足", "keep_cover":"防下家按当前张数走完",
               "weak_relay":"掩护后搭档抢头客机会下降" if data.get("mode")=="cover" else "搭档接应或续控收益不足",
               "keep_partner":"保留搭档牌权",
               "break_chain":"避免交出牌权或打断连续出牌", "keep_reserve":"保留原选可留下的炸弹",
               "long_horizon":"长局面未见紧迫威胁", "sensitive":"另一种对手策略下未确认收益"}
    mode = modes.get(label(data.get("mode")), "其他局面")
    if data.get("after_retake"):
        mode += "，反压夺权后首出"
    if data.get("single_enemy") and mode != modes["single_enemy"]:
        mode += "，对手剩一张"
    status = label(data.get("status"))
    note = "，采用改选" if data.get("applied") else "，未采用改选"
    lines = [f"蒙特卡洛搜索，{mode}，{statuses.get(status,status)}，" +
             label(str(data.get("samples"))) + " 组，耗时 " + q_text(data.get("elapsed_ms")) + " ms" + note]
    budget = data.get("adaptive")
    if isinstance(budget, dict):
        batches = budget.get("batches")
        counts = [str(n) for n in batches if type(n) is int] if isinstance(batches, list) else []
        lines.append("搜索上限 " + q_text(budget.get("cap_ms")) + " ms，完成批次的累计样本 " +
                     (" → ".join(counts) or "无") + ("，提前收批" if budget.get("reduced") else ""))
    rows = data.get("candidates")
    if status == "complete" and isinstance(rows, list):
        for row in rows[:5]:
            if not isinstance(row,dict):
                continue
            why = label(row.get("reason"))
            prefix = "搜索首选 " if row.get("action")==data.get("selected") else "搜索候选 "
            lines.append(prefix + move_text(row.get("action")) + "，" + reasons.get(why,why) +
                         "，Q " + q_text(row.get("q")) + "，本队头客 " + q_text(row.get("head")) +
                         "，包揽前二 " + q_text(row.get("sweep")) + "，被双下 " + q_text(row.get("swept")) +
                         "，本队预期积分 " + q_text(row.get("points")) + "，对方预期积分 " +
                         q_text(row.get("against")) + "，直接遭炸 " + q_text(row.get("bomb_cut")) +
                         "，本队控权或先走 " + q_text(row.get("control")))
            if row.get("strong_finish"):
                lines.append("  终局配对优势达到门槛，降低 Q 差惩罚，仍需复核")
            if "continuation" in row:
                lines.append("  普通牌反压成功 " + q_text(row.get("plain_retake")) +
                             "，反压后续控 " + q_text(row.get("plain_chain")) +
                             "，本队连控两圈 " + q_text(row["continuation"]) +
                             "，搭档控权或先走 " + q_text(row.get("partner_control")) +
                             "，搭档头客 " + q_text(row.get("partner_first")) +
                             "，本圈我方先走 " + q_text(row.get("early_win")) +
                             "，本圈对方单张走完 " + q_text(row.get("single_exit")))
                if "control_gained" in row:
                    lines[-1] += ("，对比原选夺回 / 丢失牌权次数 " +
                                  label(str(row["control_gained"])) + " / " +
                                  label(str(row.get("control_lost"))))
    verify = data.get("confirmation")
    if isinstance(verify,dict):
        contest = verify.get("comparison")
        if isinstance(contest, dict):
            lines.append("新旧搜索动作同批复核，" + move_text(contest.get("proposed")) +
                         " 对比 " + move_text(contest.get("prior")))
            for key, title in (("primary", "主推演"), ("stress", "复核")):
                gap = contest.get(key)
                if isinstance(gap, dict):
                    lines.append("  " + title + "头客次数差 " + label(str(gap.get("head"))) +
                                 "，累计净分差 " + label(str(gap.get("net"))))
        results = verify.get("outcomes")
        if isinstance(results,list) and len(results)==2 and all(isinstance(x,dict) for x in results):
            a,b = results
            lines.append("保炸打法复核 " + move_text(verify.get("action")) + "，" +
                         label(str(verify.get("samples"))) + " 组，原选与备选头客数 " +
                         label(str(a.get("head"))) + " / " + label(str(b.get("head"))) +
                         "，本队总分 " + label(str(a.get("points"))) + " / " + label(str(b.get("points"))) +
                         ("，通过" if verify.get("supported") else "，未通过"))
    return lines


def continuation_details(info):
    mode = {"retake":"普通反压后首出", "feed":"搭档剩一张时送牌"}.get(label(info.get("mode")),"首出")
    if info.get("intent") == "deny":
        mode = "搭档和对手均剩一张时防守"
    reasons = {"incumbent":"原选", "no_candidate":"没有满足保护条件的其他候选",
               "exit_risk":"对手当圈走完风险上升", "head_or_points":"头客或得分风险过大",
               "weak_feed":"搭档当圈走完或头客收益不足", "lost_control":"本圈控权下降",
               "weak_chain":"续控收益不足", "weak_block":"改出组合后拦截或头客收益不足",
               "bomb_risk":"更容易被炸", "q_cost":"未抵消原选优势",
               "sensitive":"另一套对手打法未确认收益", "budget":"已到局部时限，保留原选",
               "supported":"通过比较"}
    lines = [mode + "，" + reasons.get(label(info.get("reason")),"未确定") +
             ("，已采用" if info.get("applied") else "，未改选") +
             "，耗时 " + q_text(info.get("elapsed_ms")) + " ms"]
    for section, batch in (("主推演",info),("复核",info.get("verification"))):
        if not isinstance(batch,dict) or not isinstance(batch.get("candidates"),list):
            continue
        n = batch.get("samples")
        if type(n) is not int or n <= 0:
            continue
        for row in batch["candidates"][:4]:
            if not isinstance(row,dict):
                continue
            values = [title + f"{row[k]}/{n}" for k,title in (
                ("control","本圈控权或先走 "),("partner_control","搭档控权或先走 "),
                ("head","本队头客 "),("enemy_exit","对手当圈先走 "),("bomb_cut","直接遭炸 "))
                if type(row.get(k)) is int]
            lines.append(section + " " + move_text(row.get("action")) + "，" +
                         "，".join(values + [reasons.get(label(row.get("reason")),"未确定")]))
    return lines


def handoff_details(row,n):
    lines = []
    fields = ("head_gained","head_lost","control_gained","control_head_gained",
              "control_head_lost","control_no_head")
    if all(type(row.get(k)) is int and 0<=row[k]<=n for k in fields):
        gained,lost,control,won,trap,same = (row[k] for k in fields)
        if row.get("reason")!="incumbent":
            lines.append(f"  相同暗牌对比，头客多抢 {gained} 次，丢掉 {lost} 次，"
                         f"净变化 {(gained-lost)/n:+.1%}。多控权 {control} 次，其中多抢头客 {won} 次，"
                         f"反丢头客 {trap} 次，头客归属不变 {same} 次")
        if isinstance(row.get("next_lead"),dict):
            lines.append("  如其余三家都过，模拟下一手出 " + move_text(row["next_lead"]))
    forecast = row.get("forecast")
    keys = ("reachable","answered","can_block","blocked","delivered")
    if isinstance(forecast,dict) and all(type(forecast.get(k)) in (float,int)
                                          and 0<=forecast[k]<=1 for k in keys):
        reach,answer,can,block,sent = (forecast[k] for k in keys)
        def rate(x,y):
            return f"{x/y:.1%}" if y else "无样本"
        lines.append(f"  暗牌加权预测，搭档可接 {reach:.1%}，中间家跟牌 {answer:.1%}，"
                     f"可接时能截 {rate(can,reach)}，能截时选择拦截 {rate(block,can)}，"
                     f"被截 {block:.1%}，直接送达 {sent:.1%}")
    keys = ("attempted_return","returned","ordinary_return","used_reserve")
    if all(type(row.get(k)) is int and 0<=row[k]<=n for k in keys):
        tries,won,plain,spent = (row[k] for k in keys)
        line = f"  反压 {tries}/{n}，自己夺回 {won} 次，其中普通牌夺回 {plain} 次，反压用炸 {spent} 次"
        if row.get("tail_turns") in (1,2):
            line += f"，余牌可分 {row['tail_turns']} 手"
        if row.get("ordinary_stop") is True:
            line += "，已无更大单张"
        lines.append(line)
    return lines


def delivery_details(info):
    modes = {"offer":"送牌前比较","recover":"送牌受阻后反压"}
    notes = {"incumbent":"原选", "supported":"通过比较", "budget":"局部时限已到",
             "no_candidate":"没有其他安全候选", "intercepted":"送牌被截且难以夺回",
             "no_delivery":"送达或头客收益不足", "no_recovery":"反压后夺权收益不足",
             "reserve":"保炸收益更好", "weak_delay":"延后送牌未改善局势",
             "lost_control":"头客收益不足以弥补当圈控权损失",
             "control_trap":"虽能多控权，但更容易丢掉头客",
             "uncertain_head":"成对推演未显示足够的头客净收益",
             "pass_margin":"过牌相比最佳出牌的头客优势不足",
             "fragile_counter":"反炸风险高，头客收益不足以支持出炸",
             "exposed_tail":"对手余牌少，动用大牌后缺乏连续走牌机会",
             "head_or_points":"头客或积分风险过大", "exit_risk":"对手提前走完风险上升",
             "q_cost":"未抵消原选优势", "sensitive":"另一套打法未确认收益"}
    def reason(row):
        return notes.get(label(row.get("reason")),"未确定")
    lines = [modes.get(label(info.get("mode")),"末张评估") + "，" + reason(info) +
             ("，已采用" if info.get("applied") else "，未改选") +
             "，耗时 " + q_text(info.get("elapsed_ms")) + " ms"]
    if info.get("mode")=="recover" and info.get("cut_by") in ("S","E","N","W"):
        lines.append(f"对手 {info['cut_by']} 持牌权，" +
                     ("中间家已跟牌" if info.get("middle_played") else "中间家已过牌"))
        exit_ = info.get("owner_exit")
        if (isinstance(exit_,dict) and type(exit_.get("left")) is int and
                all(type(exit_.get(k)) in (int,float) and 0<=exit_[k]<=1
                    for k in ("uniform","estimate"))):
            chance = exit_.get("after",exit_["estimate"])
            if type(chance) in (int,float) and 0<=chance<=1:
                lines.append(f"对手余 {exit_['left']} 张，若获首出可一手清牌的概率，"
                             f"均匀分牌 {exit_['uniform']:.1%}，模拟采用 {chance:.1%}")
    mass = info.get("posterior") or info.get("last_rank")
    if isinstance(mass,dict):
        ranks = [str(i) for i in range(3,11)] + ["J","Q","K","A","2","BJ","RJ"]
        possible = [r for r in ranks if type(mass.get(r)) in (float,int) and 0<mass[r]<=1]
        if possible:
            lines.append("搭档末张估计，概率最高的点数为 " + "、".join(
                f"{r} {mass[r]:.1%}" for r in sorted(possible,key=mass.get,reverse=True)[:4]))
    for title,section in (("主推演",info),("复核",info.get("verification"))):
        if not isinstance(section,dict) or not isinstance(section.get("candidates"),list):
            continue
        n = section.get("samples")
        if type(n) is not int or n<=0:
            continue
        for row in section["candidates"][:4]:
            if not isinstance(row,dict):
                continue
            fields = [title+" "+move_text(row.get("action")),reason(row)]
            for key,name in (("head","本队头客"),("control","本圈控权或先走"),
                             ("enemy_exit","对手当圈先走"),("points","本队累计积分")):
                if type(row.get(key)) is int:
                    fields.append(f"{name} {row[key]}/{n}" if key!="points" else f"平均积分 {row[key]/n:.2f}")
            lines.append("，".join(fields))
            lines.extend(handoff_details(row,n))
            if "delivery_rate" in row and info.get("mode")!="recover":
                def ratio(key,base):
                    count,denom = row.get(key),row.get(base) if base else n
                    if type(count) is int and type(denom) is int and denom>0:
                        return f"{count}/{denom}"
                    return "无样本"
                lines.append("  原本可接 " + ratio("reachable",None) +
                             "，可接时对手能截 " + ratio("can_block","reachable") +
                             "，能截时实际拦截 " + ratio("blocked","can_block") +
                             "，直接送达 " + ratio("delivered",None) +
                             "，受阻后夺回 " + ratio("reclaimed","blocked") +
                             "，其中普通牌夺回 " + ratio("plain_reclaimed","blocked"))
    return lines


def detail_text(record, decision):
    lines = ["本地返回 " + move_text(record.get("response"))]
    if decision:
        override = decision.get("override")
        reason = override.get("reason") if isinstance(override,dict) else decision.get("reason")
        lines[0] += f"  决策分支 {label(reason)}"
    if isinstance(decision.get("bomb_decision"), dict):
        lines.extend(bomb_details(decision["bomb_decision"]))
    if isinstance(decision.get("pressure"), dict):
        lines.extend(pressure_details(decision["pressure"]))
    if isinstance(decision.get("monte_carlo"), dict):
        lines.extend(mc_details(decision["monte_carlo"]))
    last = decision.get("last_bomb")
    if isinstance(last, dict):
        lines.append("上家出炸后剩一张，优先反炸，均匀分牌下搭档反炸能力上界 " +
                     q_text(last.get("partner_counter_upper_uniform")))
    reserve = decision.get("reserve_guard")
    if isinstance(reserve, dict):
        why = {"keep_shape":"换同型牌保炸", "keep_counter":"过牌保留反炸手段",
               "short_hand":"场上有短手", "budget":"达到时限", "possible_exit":"上家可能直接走完",
               "high_cost":"过早消耗高牌或抬高主牌", "break_chain":"保留连续牌型或短收尾路线",
               "yield_lead":"搭档余牌多于上家，避免让出牌权",
               "slow_exit":"保炸增加手数或散单", "lost_cover":"保留同型反压",
               "prior_choice":"保留先前的战术改选"}
        lines.append("高炸保护，" + why.get(label(reserve.get("reason")), "缺少安全替代") +
                     ("，已采用" if reserve.get("applied") else "，未采用") +
                     "，原选 " + move_text(reserve.get("original")) + "，Q " +
                     q_text(reserve.get("original_q")) + "，过牌 Q " + q_text(reserve.get("pass_q")))
        plan = reserve.get("plan")
        if isinstance(plan, dict):
            veto = plan.get("veto")
            veto = veto if isinstance(veto, dict) else {}
            if veto:
                lines.append("  放弃 " + move_text(veto.get("action")) + "，" +
                             why.get(label(veto.get("reason")), "未通过比较"))
            for name, route in (("原选余牌", plan.get("base")), ("放弃的保炸方案", veto.get("route")),
                                ("保留整炸时", plan.get("selected")),
                                ("保留高牌且允许拆炸时" if plan.get("saves_control") else
                                 "同强度跟牌后允许拆炸时", plan.get("flexible"))):
                if isinstance(route, dict):
                    lines.append("  " + name + "，最少 " + label(str(route.get("turns"))) +
                                 " 手，散单 " + label(str(route.get("singles"))) +
                                 " 张，连续牌型覆盖 " + label(str(route.get("run_cards"))) +
                                 " 张，独立反压手段" + ("可用" if route.get("cover") else "不足"))
        direct = reserve.get("direct")
        if isinstance(direct, dict):
            lines.append("  直接出炸 " + move_text(direct.get("action")) + "，Q " +
                         q_text(direct.get("q")) + "，余 " + label(str(direct.get("left"))) + " 张")
    exact = decision.get("endgame")
    if isinstance(exact, dict):
        status = {"override":"改选保第三", "unchanged":"保留原选", "timeout":"达到时限",
                  "unverified":"流水未通过校验"}
        lines.append("两人残局，" + status.get(label(exact.get("status")), "未完成") +
                     "，访问状态 " + label(str(exact.get("nodes", 0))) +
                     "，耗时 " + q_text(exact.get("ms")) + " ms")
    if isinstance(decision.get("continuation"),dict):
        lines.extend(continuation_details(decision["continuation"]))
    if isinstance(decision.get("delivery"),dict):
        lines.extend(delivery_details(decision["delivery"]))
    if isinstance(decision.get("handoff"),dict):
        lines.extend(delivery_details(decision["handoff"]))
    trial = decision.get("head_trial")
    if isinstance(trial, dict):
        lines.append(trial_text(trial))
        if not trial.get("timeout"):
            lines.append("推演候选 " + move_text(trial.get("action")) + "，对照 " +
                         move_text(trial.get("alternative")) + "，建议调整 " + q_text(trial.get("adjustment")) +
                         "，计入该候选的调整 " + q_text(trial.get("applied")))
            if "countered" in trial:
                lines.append("出炸分支被反炸 " + label(str(trial["countered"])) + " 次，其中本队仍拿头客 " +
                             label(str(trial.get("countered_wins"))) + " 次，搭档拿头客 " +
                             label(str(trial.get("countered_mate_first"))) + " 次，估计可回收的收益 " +
                             q_text(trial.get("recovery")))
    after = decision.get("post_bomb")
    if isinstance(after, dict):
        if after.get("timeout"):
            lines.append("炸后首出重算超时，保留原选")
        elif isinstance(after.get("interruption"), dict):
            lines.append("炸后重算首出 " + move_text(after.get("selected")) + "，" +
                         interruption_text(after["interruption"]))
            if isinstance(after.get("trial"), dict):
                lines.append("备选 " + move_text(after.get("proposed")) + "，原选 " +
                             move_text(after.get("original")) + "，" + trial_text(after["trial"]))
    coop = decision.get("cooperation")
    if isinstance(coop, dict):
        basis = label(coop.get("basis"))
        lines.append(TEAM_REASONS.get(label(coop.get("reason")), "协作") + "，" +
                     TEAM_BASIS.get(basis, basis) + "，搭档余牌 " + label(str(coop.get("partner_left"))))
    route = decision.get("initiative")
    if isinstance(route, dict):
        lines.append("炸后预计剩 " + label(str(route.get("turns"))) + " 手，第二手 " +
                     move_text(route.get("second")))
        if "safe_rate" in route:
            lines.append("该首出不被对手压制的估计概率 " + q_text(route["safe_rate"]))
    if decision.get("reason") == "model":
        n, total = decision.get("scored_count"), decision.get("candidate_count")
        if type(n) is int and type(total) is int:
            lines.append(f"已评分 {n}/{total}，预算截断 {decision.get('truncated') is True}")
        if decision.get("pass_q") is not None:
            lines.append("过牌 Q=" + q_text(decision["pass_q"]))
        override = decision.get("override")
        timing = decision.get("bomb_timing")
        if isinstance(timing, dict):
            lines.append("炸弹评估，历史调试局 " + label(str(timing.get("prior_games"))) +
                         "，相近局面观测 " + label(str(timing.get("similar"))) +
                         "，反炸风险估计 " + q_text(timing.get("counter_risk")) +
                         "，炸牌 Q=" + q_text(timing.get("q_bomb")) +
                         "，其他 Q=" + q_text(timing.get("q_other")) +
                         "，炸牌调整量 " + q_text(timing.get("adjustment")))
            if "capacity" in timing:
                method = "均匀先验精确计数" if timing.get("method") == "exact" else "均匀先验抽样"
                belief = decision.get("belief")
                if isinstance(belief, dict):
                    lines.append("暗牌推断，公开证据 " + label(str(belief.get("evidence"))) +
                                 " 条，反炸能力估计 " + q_text(timing.get("uniform_capacity")) +
                                 " → " + q_text(timing.get("capacity")))
                odds = timing.get("reserve_odds")
                if isinstance(odds, dict):
                    lines.append("持炸赔率修正倍数 " +
                                 "，".join(s + " " + q_text(odds[s]) for s in "SENW" if s in odds))
                willing = "不适用" if timing.get("capacity") == 0 else q_text(timing.get("willingness"))
                lines.append(method + "，至少一人能反炸 " + q_text(timing.get("capacity")) +
                             "，能反炸时的出炸概率 " + willing +
                             "，候选 " + move_text(timing.get("candidate")))
                if timing.get("reserve_guard"):
                    lines.append("抽样未排除对手保炸，保留原有留炸保护")
        if decision.get("counter_timeout"):
            lines.append("反炸概率计算未完成，保留原选")
        plan = decision.get("hand_plan")
        if isinstance(plan, dict):
            if plan.get("complete"):
                lines.append("无炸弹拆牌，余牌最少手数 " +
                             label(str(plan.get("turns_before"))) + " → " + label(str(plan.get("turns_after"))) +
                             "，散单数 " + label(str(plan.get("singles_before"))) + " → " +
                             label(str(plan.get("singles_after"))))
            else:
                lines.append("拆牌搜索未完成，保留原选")
        if isinstance(override, dict) and label(override.get("reason")) in BOMB_REASONS:
            lines.append(BOMB_REASONS[override["reason"]] + "，原选 " +
                         move_text(override.get("model_response")))
        if isinstance(override, dict) and label(override.get("reason")) in PLACE_REASONS:
            lines.append(PLACE_REASONS[override["reason"]] + "，原选 " +
                         move_text(override.get("model_response")))
        if isinstance(override, dict) and override.get("reason") == "block_last_card":
            lines.append("防守对手最后一张牌，模型原选过牌，实际压牌 Q=" +
                         q_text(override.get("selected_q")))
        if isinstance(override, dict) and override.get("reason") == "two_turn_finish":
            lines.append("双人残局可在两次出牌内走完，模型原选 " +
                         move_text(override.get("model_response")))
        if isinstance(override, dict) and override.get("reason") == "proven_team_first":
            lines.append("已找到能保证我方拿头客的走法，原选 " +
                         move_text(override.get("model_response")))
        if isinstance(override, dict) and override.get("reason") == "immediate_head_threat":
            lines.append("防止下家立即拿头客，原选 " + move_text(override.get("model_response")) +
                         "，按未知牌均匀分配估计的即时风险 " +
                         q_text(override.get("risk_before")) + " → " + q_text(override.get("risk_after")))
        top = decision.get("top_candidates")
        if isinstance(top, list):
            for entry in top[:5]:
                if isinstance(entry, dict):
                    lines.append(f"候选 Q={q_text(entry.get('q'))}  {move_text(entry.get('response'))}")
    return "\n      ".join(lines)


def locations(steps):
    return ", ".join(f"{seat}#{seq}" for seat, seq in sorted(steps, key=lambda t: (t[1], t[0]))[:12]) + (
        " …" if len(steps) > 12 else ""
    )


def render(group, turns, legacy, seq):
    round_no, stage, game_no, game_id = group
    heading = f"round={round_no if round_no is not None else '?'} stage={label(stage)} game_no={game_no}"
    if game_id:
        heading += f" game_id={label(game_id)}"
    lines = [heading + ("（旧版日志）" if legacy else "")]
    acts = [t for t in turns.values() if t.has_act]
    times = sorted(t.latency for t in acts if t.latency is not None)
    lines.append(f"  唯一出牌请求 {len(acts)}")
    if times:
        p95 = times[math.ceil(len(times) * .95) - 1]
        lines.append(f"  服务端处理耗时（每手取最长记录），P95 {p95:.1f} ms，最大 {times[-1]:.1f} ms")
    if seq is not None:
        for (seat, step), turn in sorted(turns.items()):
            if step == seq:
                lines.append(f"  {seat}#{step}  {turn.detail or '未见本地动作记录'}")
                if not legacy:
                    results = ["采纳" if ok else reason for ok, reason in sorted(turn.callbacks)]
                    lines.append("      裁判回执 " + (", ".join(results) or "未见"))
    if legacy:
        lines.append("  旧版未记录完整回执、候选评分和每手回退信息。")
        for (seat, step), turn in sorted(turns.items()):
            for _, reason in sorted(turn.callbacks):
                lines.append(f"    回执告警 {reason}  {seat}#{step}")
        return lines
    rejected = defaultdict(list)
    fallback = defaultdict(list)
    accepted = missing = conflicts = orphan = 0
    for step, turn in turns.items():
        for reason in turn.fallbacks:
            fallback[reason].append(step)
        if len(turn.callbacks) > 1:
            conflicts += 1
        elif turn.callbacks:
            success, reason = next(iter(turn.callbacks))
            if success:
                accepted += 1
            else:
                rejected[reason].append(step)
        elif turn.has_act:
            missing += 1
        if turn.callbacks and not turn.has_act:
            orphan += 1
    lines.append(f"  裁判回执：采纳 {accepted}，拒绝 {sum(map(len, rejected.values()))}，冲突 {conflicts}")
    if stage == "CHECK":
        lines.append("  体检按手册不发回执。")
    else:
        lines.append(f"  导出范围内未见回执 {missing}，仅见回执 {orphan}")
    for reason, steps in sorted(rejected.items()):
        lines.append(f"    裁判拒绝 {reason} × {len(steps)}  {locations(steps)}")
    count = sum(bool(t.fallbacks) for t in acts)
    lines.append(f"  本地回退 {count} 手")
    for reason, steps in sorted(fallback.items()):
        lines.append(f"    {reason} × {len(steps)}  {locations(steps)}")
    scored = [t for t in acts if t.model]
    if scored:
        lines.append(f"  候选评分因预算截断 {sum(t.truncated for t in scored)}/{len(scored)} 手")
    outcomes = Counter(t.bomb_outcome for t in acts if t.bomb_outcome)
    if outcomes:
        lines.append("  " + "，".join(f"{desc} {outcomes[name]} 手" for name, desc in OUTCOMES.items()))
        for reason, n in Counter(t.bomb_reason for t in acts if t.bomb_outcome == "held").most_common():
            lines.append(f"    保炸原因 {EXPLANATIONS.get(reason, reason)} × {n}")
    for reason, description in OVERRIDES.items():
        steps = [step for step, t in turns.items() if t.head_reason == reason]
        if steps:
            lines.append(f"  {description}，改选 {len(steps)} 手  {locations(steps)}")
    return lines


def summarize(stream, game_no=None, stage=None, round_no=None, game_id=None, detail_seq=None):
    groups = defaultdict(lambda: defaultdict(Turn))
    legacy = defaultdict(lambda: defaultdict(Turn))
    old_warnings = Counter()
    bad_lines = 0
    for line in stream:
        if MARKER not in line:
            hit = OLD_ACT.search(line)
            if hit:
                game, stg, seq, seat, action, ms = hit.groups()
                if round_no is None and game_id is None and matches(int(game), game_no) and matches(stg, stage):
                    t = legacy[None, stg, int(game), ""][seat, int(seq)]
                    t.has_act = True
                    t.latency = max(t.latency or 0, float(ms))
                    if int(seq) == detail_seq:
                        t.detail = "本地动作类型 " + action
            else:
                hit = OLD_FAILURE.search(line)
                if hit and matches(int(hit[1]), game_no):
                    game, seq, reason, stg, seat = hit.groups()
                    if stg is None:
                        if detail_seq is None or int(seq) == detail_seq:
                            old_warnings[int(game), reason] += 1
                    elif round_no is None and game_id is None and matches(stg, stage):
                        legacy[None, stg, int(game), ""][seat, int(seq)].callbacks.add((False, reason))
            continue

        try:
            r = json.loads(line.split(MARKER, 1)[1])
            if not isinstance(r, dict):
                raise ValueError
            rnd, stg, game, seq, seat = (r[k] for k in ("round", "stage", "game_no", "seq", "seat"))
            gid = r.get("game_id") or ""
            if (not all(type(v) is int for v in (rnd, game, seq)) or not isinstance(stg, str)
                    or not isinstance(gid, str) or seat not in ("S", "E", "N", "W")):
                raise ValueError
            if not (matches(rnd, round_no) and matches(stg, stage) and matches(game, game_no) and matches(gid, game_id)):
                continue
            event = r["event"]
            if event not in ("act", "callback"):
                continue
            if event == "callback" and type(r.get("success")) is not bool:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            bad_lines += 1
            continue

        turn = groups[rnd, stg, game, gid][seat, seq]
        if event == "callback":
            turn.callbacks.add((r["success"], "" if r["success"] else label(r.get("reason"))))
            continue
        turn.has_act = True
        ms = r.get("elapsed_ms")
        if isinstance(ms, (int, float)) and not isinstance(ms, bool) and math.isfinite(ms) and ms >= 0:
            turn.latency = max(turn.latency or 0, ms)
        if r.get("fallback_reason"):
            turn.fallbacks.add(label(r["fallback_reason"]))
        decision = r.get("decision")
        if seq == detail_seq and (turn.detail is None or isinstance(decision, dict) and decision.get("reason") == "model"):
            turn.detail = detail_text(r, decision if isinstance(decision, dict) else {})
        if isinstance(decision, dict) and isinstance(decision.get("bomb_decision"), dict):
            bomb = decision["bomb_decision"]
            if label(bomb.get("outcome")) in OUTCOMES and not r.get("fallback_reason"):
                turn.bomb_outcome = bomb["outcome"]
                turn.bomb_reason = label(bomb.get("reason"))
        if isinstance(decision, dict) and decision.get("reason") == "model":
            turn.model = True
            turn.truncated |= decision.get("truncated") is True
            override = decision.get("override")
            if isinstance(override, dict) and label(override.get("reason")) in OVERRIDES:
                turn.head_reason = override["reason"]

    # With tracing enabled the ordinary journal line may describe the same action.
    # Avoid treating these duplicates as a second match with an unknown round.
    traced_acts = defaultdict(set)
    traced_replies = defaultdict(set)
    for (_, stg, game, _), turns in groups.items():
        traced_acts[stg, game].update(step for step, t in turns.items() if t.has_act)
        traced_replies[stg, game].update((step, reply) for step, t in turns.items() for reply in t.callbacks)
    lines = []
    for group in sorted(groups):
        if detail_seq is None or any(step == detail_seq for seat, step in groups[group]):
            lines.extend(render(group, groups[group], False, detail_seq))
    for group, turns in sorted(legacy.items()):
        _, stg, game, _ = group
        remaining = {}
        for step, t in turns.items():
            if step in traced_acts[stg, game]:
                t.has_act, t.latency, t.detail = False, None, None
            t.callbacks = {r for r in t.callbacks if (step, r) not in traced_replies[stg, game]}
            if t.has_act or t.callbacks:
                remaining[step] = t
        if remaining and (detail_seq is None or any(step == detail_seq for seat, step in remaining)):
            lines.extend(render(group, remaining, True, detail_seq))
    if not lines:
        lines.append("未找到匹配的出牌或回执记录。请核对导出时间、两个服务的 journal、比赛筛选条件及追踪开关。")
    for (game, reason), count in sorted(old_warnings.items()):
        lines.append(f"旧版回执告警（仅按 game_no={game}，缺少阶段和座位，未归入以上统计）：{reason} {count} 行")
    if bad_lines:
        lines.append(f"导出中无法解析的追踪记录 {bad_lines} 行")
    return "\n".join(lines)


def replay_details(stream, game_no=None, stage=None, round_no=None, game_id=None, detail_seq=None):
    """Read replay_export.py output separately from actual live service logs."""
    report = json.load(stream)
    lines = ["以下为离线重算，后续每一步均沿用比赛原流水。"]
    for game in report["games"]:
        if not all(matches(game.get(key), value) for key, value in (
                ("game_no", game_no), ("stage", stage), ("round", round_no), ("game_id", game_id))):
            continue
        rows = game["decisions"]
        counts = Counter(row["bomb_decision"]["outcome"] for row in rows if row.get("bomb_decision"))
        lines.append("第 " + label(str(game["game_no"])) + " 局，" +
                     "，".join(f"{desc} {counts[key]} 手" for key, desc in OUTCOMES.items()))
        if detail_seq is None:
            continue
        row = next((d for d in rows if d["seq"] == detail_seq), None)
        if row is None:
            lines.append("  未找到该步的我方决策。")
            continue
        lines.append(f"  {label(row['seat'])}#{detail_seq}  实战 " + move_text(row.get("actual")))
        decision = dict(row, candidate_count=row.get("candidates"), top_candidates=row.get("raw_top"))
        lines.append("      " + detail_text({"response":row.get("local")}, decision))
    return "\n".join(lines) if len(lines) > 1 else "未找到匹配的回放。"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", default="-", help="journalctl -o cat 导出文件，默认从标准输入读取")
    parser.add_argument("--game-no", type=int)
    parser.add_argument("--stage")
    parser.add_argument("--round", type=int, dest="round_no")
    parser.add_argument("--game-id", help="可选的 X-Game-Id")
    parser.add_argument("--seq", type=int, help="在比赛摘要中展开指定一手的动作、Q 值和回执")
    parser.add_argument("--replay", action="store_true", help="读取 review/replay_export.py 生成的本地 JSON")
    args = parser.parse_args()
    stream = nullcontext(sys.stdin) if args.log == "-" else open(args.log, encoding="utf-8-sig", errors="replace")
    with stream as f:
        report = replay_details if args.replay else summarize
        print(report(f, args.game_no, args.stage, args.round_no, args.game_id, args.seq))


if __name__ == "__main__":
    main()
