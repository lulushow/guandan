"""Controlled prefixes for the V3 versus V4 response audit, without loading a network."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from agent import Agent
from danlm_history import ObservedHistory
from review import recovery_trials as audit
from rules import SEATS


PASS = {"action":"pass"}


def play(*cards):
    return {"action":"play","cards":list(cards)}


def fixture(middle=True):
    hands = dict(S=["D3","SA","S4"],E=["C9","H6"],N=["H8"],W=["D9","H5"])
    state = audit.ReplayState(hands)
    path = []
    for action in (play("D3"),play("C9") if middle else PASS,PASS,PASS if middle else play("D9")):
        audit.trial.feed.append_turn(state,path,action)
    return hands,state,path


def players():
    agents = {s:Agent(profile="balanced") for s in SEATS}
    for agent in agents.values():
        agent.model = SimpleNamespace(net=object(),history=ObservedHistory(),optimize_delivery=True,
                                      optimize_handoff=False,optimize_recovery=True)
    return agents


class RecoveryAuditTests(TestCase):
    def test_public_selection_covers_middle_and_fourth_and_excludes_nonlead(self):
        for middle in (True,False):
            _,state,path = fixture(middle)
            self.assertTrue(audit.eligible(state,path))
            self.assertFalse(audit.eligible(state,path[:-1]))
            path[0]["lead"] = False
            self.assertFalse(audit.eligible(state,path))
            path[0]["lead"] = True
            state.hands["N"].append("HA")
            self.assertFalse(audit.eligible(state,path))

    def test_replay_does_not_read_future_actions_and_resumes_v3(self):
        hands,state,path = fixture()
        audit.trial.feed.append_turn(state,path,PASS)
        audit.trial.feed.append_turn(state,path,play("H6"))
        roots,replies = [],[]

        def policy(agent,req,stats):
            self.assertTrue(agent.model.optimize_handoff)
            trace = {}
            if req["seq"]==5:
                enabled = agent.model.optimize_recovery
                roots.append((enabled,req))
                choice = PASS if enabled else play("SA")
                rows = [dict(action=play("SA"),head=6)]
                if enabled:
                    rows.append(dict(action=PASS,head=7,head_rate=.65))
                    trace["override"] = dict(reason="handoff")
                info = dict(mode="recover",original=play("SA"),changed=enabled,applied=enabled,
                            selected=choice,candidates=rows,reason="supported",samples=8)
                if enabled:
                    info["recovery_policy"] = "paired_head"
                trace["handoff"] = info
            else:
                self.assertFalse(agent.model.optimize_recovery)
                if req["seq"]==6:
                    replies.append(req["current_trick"][-1]["action"])
                    choice = play("H6") if replies[-1]=="pass" else PASS
                else:
                    choice = play("S4") if req["seq"]==9 else PASS
            audit.observed_action(req,agent,choice)
            return choice,trace

        with patch.object(audit.trial,"players",side_effect=players), patch.object(
                audit.trial.feed,"deal",return_value=hands), patch.object(
                audit.trial.feed,"act",side_effect=policy):
            rows,_ = audit.replay((1,path))
        self.assertEqual([e for e,_ in roots],[False,True])
        self.assertEqual(roots[0][1],roots[1][1])
        self.assertEqual(replies,["play","pass"])
        case, = rows
        self.assertTrue(case["denied"])
        self.assertEqual(case["source"],"v4_only")
        self.assertEqual(case["options"][1]["v4"],.65)
        summary = audit.summary(rows)
        self.assertEqual(summary["team_first"],dict(v3=1,v4=0,gain=0,loss=1))
        self.assertEqual(summary["pass_added"],1)
        self.assertEqual(summary["pass_added_chosen"],1)
        self.assertEqual(summary["calibration"]["common_actions"],0)

    def test_union_uses_signature_and_final_rates(self):
        a,b,c = play("H4","D4","S4","C4"),play("C4","D4","S4","H4"),play("DA")
        v3 = dict(samples=10,candidates=[dict(action=a,head=4),dict(action=c,head=3)])
        v4 = dict(samples=5,candidates=[dict(action=b,head=2,head_rate=.8),dict(action=PASS,head=3)])
        rows,i,j = audit.options(a,PASS,v3,v4)
        self.assertEqual((len(rows),i,j),(3,0,1))
        self.assertEqual((rows[0]["v3"],rows[0]["v4"]),(.4,.8))
        self.assertNotIn("v3",rows[1])
        self.assertNotIn("v4",rows[2])

    def test_brier_is_paired_and_deal_weighted(self):
        def case(seed,pred):
            both = dict(v3=0.,v4=pred,outcome=dict(team_first=True))
            return dict(seed=seed,options=[both,both,dict(v4=0.,outcome=dict(team_first=True))])
        scores = audit.calibration([case(1,1.),case(1,1.),case(2,0.)])
        self.assertEqual((scores["events"],scores["deals"],scores["common_actions"]),(3,2,6))
        self.assertEqual((scores["v3_brier"],scores["v4_brier"],scores["delta"]),(1.,.5,-.5))

    def test_multiple_sources_do_not_require_case_labels_or_allow_overlap(self):
        with TemporaryDirectory() as folder:
            a,b = Path(folder)/"a.json",Path(folder)/"b.json"
            for seed,path in enumerate((a,b)):
                path.write_text(json.dumps(dict(results=[dict(seed=seed,baseline_path=None)])),encoding="utf8")
            tasks,inputs = audit.inputs([a,b])
            self.assertEqual((tasks,len(inputs)),([],2))
            with self.assertRaises(ValueError):
                audit.inputs([a,b,a])
