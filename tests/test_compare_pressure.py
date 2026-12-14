"""Ensure a single bomb is attributed only to the play it actually beat."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_pressure as trial
from review.compare_control import Turn


def events(turns, left=7, reason="model"):
    details = [dict(left=left, kind="PAIR", reason=reason if i == 0 else "model",
                    pressure={"intent": reason, "proposal": {"keep": .7}, "original": {"keep": .35}},
                    action=dict(action="play",cards=["S7","D7"])) for i in range(len(turns))]
    first = next(t.seat for t in turns if t.before_first and t.out)
    return list(trial.ordinary_events(turns, details, first))


def metrics(rows, side="SN", group="all"):
    totals = Counter()
    for e in rows:
        if e["seat"] in side and group in trial.groups(e):
            trial.record(totals, e)
    return trial.rates(totals)


class PressureEventTests(unittest.TestCase):
    def test_ordinary_cut_then_bomb_is_not_a_direct_bomb(self):
        rows = events([Turn("S",None,7), Turn("E","S",8), Turn("N","E",6,bomb=True),
                       Turn("W","N",7,played=False), Turn("N",None,6,out=True)])
        self.assertEqual([e["outcome"] for e in rows], ["ordinary_cut", "bomb_cut"])
        self.assertEqual(metrics(rows,group="lead")["bomb_cut"]["hits"], 0)
        self.assertEqual(metrics(rows,"EW","follow")["bomb_cut"]["hits"], 1)
        self.assertEqual(sum(e["outcome"] == "bomb_cut" for e in rows), 1)
        self.assertFalse(rows[0]["plain_answer"])
        self.assertTrue(rows[0]["control"])
        self.assertFalse(rows[1]["control"])

    def test_plain_recovery_requires_a_same_trick_reply_and_separate_control(self):
        turns = [Turn("S",None,9), Turn("E","S",8), Turn("N","E",9)]
        kept = events([*turns, Turn("N",None,9,out=True)])
        lost = events([*turns, Turn("W","N",8,bomb=True,out=True)])
        for dataset, controls in ((kept,1), (lost,0)):
            report = metrics(dataset,group="lead")
            self.assertEqual(report["plain_answer"]["hits"],1)
            self.assertEqual(report["answer_control"], trial.ratio(controls,1))
        ended = events([Turn("S",None,6),Turn("E","S",4,out=True)])
        self.assertFalse(ended[0]["plain_answer"])
        self.assertFalse(ended[0]["control"])

    def test_early_threshold_immediate_exit_and_recovered_control(self):
        for left in (3,4):
            for success in (False,True):
                lines = [Turn("S",None,8), Turn("E","S",9,bomb=True,out=not success)]
                if success:
                    lines += [Turn("N","E",6,bomb=True), Turn("N",None,6,out=True)]
                rows = events(lines,left,"draw_bomb")
                self.assertEqual(rows[0]["pressure"]["proposal"]["keep"],.7)
                self.assertEqual(rows[0]["pressure"]["original"]["keep"],.35)
                report = metrics(rows,group="draw_bomb_lead")
                self.assertEqual(report["bomb_control"],trial.ratio(int(success),1))
                self.assertEqual(report["early_bomb"]["total"],int(left>3))
                self.assertEqual(report["early_control"]["hits"],int(success and left>3))
                self.assertEqual(report["early_first"]["hits"],int(success and left>3))
                self.assertIsNone(metrics(rows,group="follow")["early_bomb"]["rate"])

    def test_team_first_is_separate_from_recovery(self):
        rows = events([Turn("S",None,8), Turn("E","S",9,bomb=True),
                       Turn("E",None,9), Turn("N","E",5,out=True)])
        r = metrics(rows)
        self.assertEqual((r["bomb_control"]["hits"],r["bomb_first"]["hits"]),(0,1))
        self.assertEqual((r["early_control"]["hits"],r["early_first"]["hits"]),(0,1))

    def test_post_bomb_lead_and_follow_are_disjoint(self):
        rows = events([Turn("S","W",3,bomb=True),Turn("E","S",4,played=False),
                       Turn("S",None,3),Turn("S",None,3),Turn("N","S",6),
                       Turn("E","N",4,out=True),Turn("N","E",3,before_first=False)])
        self.assertEqual(metrics(rows)["plays"],3)
        self.assertEqual(metrics(rows,group="lead")["plays"],2)
        self.assertEqual(metrics(rows,group="follow_partner")["plays"],1)
        self.assertEqual(metrics(rows,group="post_bomb")["same_lead"]["hits"],1)
        self.assertEqual(metrics(rows,group="lead")["partner_take"]["hits"],1)

    def test_follow_override_credited_without_including_opening(self):
        rows = events([Turn("N","W",7),Turn("W","N",6,bomb=True),Turn("W",None,6,out=True)],
                      reason="pressure")
        self.assertEqual(metrics(rows,group="pressure_follow")["bomb_cut"]["hits"],1)
        self.assertEqual(metrics(rows,group="pressure_lead")["plays"],0)

    def test_reclaim_bomb_is_never_an_ordinary_action(self):
        turns = [Turn("N","W",7,bomb=True),Turn("N",None,7,out=True)]
        details = [dict(reason="reclaim_bomb",kind="BOMB",left=7,action={"action":"play"},
                        pressure=dict(intent="reclaim_bomb",reclaim=True)),dict(reason="forced_finish",action={})]
        self.assertEqual(list(trial.ordinary_events(turns,details,"N")),[])
        row, = trial.ordinary_events(turns,details,"N",reclaims=True)
        self.assertEqual((row["reason"],row["outcome"],row["control"]),("reclaim_bomb","same_lead",True))

    def test_reclaim_proposals_separate_bombs_and_plain(self):
        calls = Counter()
        for intent in ("pressure","reclaim_bomb","reclaim_bomb"):
            log = dict(intent=intent,selected=intent,mode="follow",reclaim=True)
            trial.count_call(calls,dict(pressure=log,override=dict(reason=intent)),20.,True)
        p = trial.proposals(calls)
        self.assertEqual((p["pressure"]["accepted"],p["reclaim_plain"]["accepted"],
                          p["reclaim_bomb"]["accepted"]),(1,1,2))

    def test_rejected_and_superseded_proposals_do_not_count_as_actions(self):
        calls = Counter()
        for trigger, final, reason in (("pressure","pressure","pressure"), ("pressure","model","q_cost"),
                                      ("pressure","proven_team_first","pressure"),
                                      ("draw_bomb","model","timeout"), (None,"model","preserve_hand")):
            log = dict(intent=trigger,selected=reason,reason=reason,mode="lead",timeout=reason == "timeout")
            trial.count_call(calls,dict(pressure=log,override=dict(reason=final)),12.,True)
        p = trial.proposals(calls)
        self.assertEqual(p["pressure"], dict(count=3,accepted=1,mode={"lead":3},
                                            rejected={"q_cost":1,"superseded_proven_team_first":1}))
        self.assertEqual(p["draw_bomb"]["rejected"],{"timeout":1})
        self.assertEqual(p["skipped"],{"preserve_hand":1})
        with self.assertRaises(ValueError):
            trial.count_call(calls,dict(override=dict(reason="pressure")),12.,False)

    def test_both_teams_have_chain_with_only_candidate_pressure(self):
        model = SimpleNamespace(net=object(), optimize_control=True, optimize_pressure=True)
        with patch.object(trial.chain.control,"template",SimpleNamespace(model=model),create=True):
            agents = trial.players("SN")
            self.assertTrue(all(a.model.optimize_chain for a in agents.values()))
            self.assertEqual({s for s,a in agents.items() if a.model.optimize_pressure}, set("SN"))
            self.assertFalse(any(a.model.optimize_pressure for a in trial.players("").values()))
            self.assertIsNot(agents["N"].model,agents["S"].model)
            self.assertIs(agents["N"].model.net,agents["S"].model.net)

    def test_isolated_continuation_disables_pressure_on_both_sides(self):
        class Seat:
            def act(self, req, trace):
                return dict(action="play",cards=req["hand"]) if req["seat"]=="N" else dict(action="pass")
        hands = dict(S=["C3","H3"],E=["D4"],N=["D6"],W=["S7"])
        divergence = dict(step=2,seat="E",candidate=dict(action=dict(action="play",cards=["D4"])),
                          baseline=dict(action=dict(action="pass")))
        with patch.object(trial,"players",side_effect=lambda _: {s:Seat() for s in "SENW"}) as player, \
                patch.object(trial,"observed_action") as seen:
            result = trial.isolated(hands,71,[dict(action="play",cards=["C3"])],divergence)
        self.assertEqual(result["flip"],"gained")
        self.assertEqual([call.args[0] for call in player.call_args_list],["",""])
        self.assertEqual([call.args[0]["game_no"] for call in seen.call_args_list],[71]*4)
