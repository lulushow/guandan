"""Ordinary-play receipts are attributed to the exact play answered."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from review.audit_pressure import events, run, summarize
from review.debug1_branches import ReplayState
from rules import classify

if __package__:
    from .test_build_opponents import game, snapshot
else:
    from test_build_opponents import game, snapshot


def audit(hands, moves):
    state = ReplayState(hands)
    steps = []
    for text in moves:
        move = classify(text.split()) if text else None
        action = move.response() if move else {"action": "pass"}
        steps.append(dict(action, seq=state.seq, seat=state.seat, cardType=move.kind if move else None))
        state.advance(action)
    return events(dict(gameNo=1, initialHands=hands, firstSeat="S", steps=steps, mySeats=["S","N"]))


class PressureAuditTests(unittest.TestCase):
    def test_self_recapture_and_relead_have_separate_denominators(self):
        first, reply = audit(dict(S=["S3","SA","S5"], E=["S4","SK"], N=["D6"], W=["C6"]),
                             ["S3","S4","","","SA","","","","S5"])
        self.assertEqual((first["mode"],first["outcome"]),("lead","ordinary_cut"))
        self.assertTrue(first["own_plain_above_reply"])
        self.assertTrue(first["own_repress"])
        self.assertTrue(first["team_secure"])
        self.assertEqual(first["boundary"]["step"],9)
        self.assertEqual((reply["mode"],reply["outcome"]),("over_enemy","self_lead"))
        report = summarize([first])["all"]
        self.assertEqual(report["ordinary_repress"]["hits"],1)
        self.assertIsNone(report["first_after_bomb"]["rate"])

    def test_draw_bomb_followed_by_own_counter_then_a_new_ordinary_lead(self):
        hands = dict(S="S3 SA DA CA HA S4 D5".split(), E="S8 C8 D8 H8 H7".split(), N=["D6"], W=["S7"])
        lead, after = audit(hands,["S3","S8 C8 D8 H8","","","SA DA CA HA","","","","S4","H7"])
        self.assertTrue(lead["early"])
        self.assertEqual(lead["outcome"],"bomb_cut")
        self.assertTrue(lead["bomber_had_plain"])
        self.assertTrue(lead["own_can_counter"])
        self.assertTrue(lead["own_counter"])
        self.assertTrue(lead["team_secure"])
        self.assertEqual((lead["team_bombs"],lead["enemy_bombs"]),(1,1))
        self.assertFalse(lead["team_first"])
        self.assertTrue(after["after_bomb"])
        self.assertEqual(after["outcome"],"ordinary_cut")
        self.assertFalse(after["team_secure"])
        self.assertIsNone(after["next_reply"])

    def test_later_bomb_is_charged_to_reply_that_drew_it(self):
        hands = dict(S=["S3","D5"], E=["S4","D6"], N=["SK","C3"], W="S9 C9 H9 D9".split())
        first, reply = audit(hands,["S3","S4","SK","S9 C9 H9 D9"])
        self.assertEqual(first["outcome"],"ordinary_cut")
        self.assertTrue(first["plain_repress"])
        self.assertFalse(first["own_repress"])
        self.assertEqual(reply["outcome"],"bomb_cut")
        self.assertFalse(reply["bomber_had_plain"])
        self.assertFalse(reply["early"])
        self.assertEqual(reply["boundary"]["step"],4)
        self.assertFalse(reply["team_secure"])
        report = summarize([first,reply])["all"]
        self.assertEqual(report["outcomes"]["bomb_cut"],1)
        self.assertIsNone(report["secure_after_early_bomb"]["rate"])

    def test_partner_exits_before_any_new_free_lead(self):
        hands = dict(S=["RJ","D5"], E="S8 C8 D8 H8 H7".split(), N="SK CK DK HK".split(), W=["D4"])
        lead, = audit(hands,["RJ","S8 C8 D8 H8","SK CK DK HK"])
        self.assertFalse(lead["own_can_counter"])
        self.assertTrue(lead["partner_can_counter"])
        self.assertTrue(lead["team_counter"])
        self.assertTrue(lead["team_secure"])
        self.assertFalse(lead["boundary"]["free"])
        self.assertTrue(lead["team_first"])
        self.assertEqual(lead["first"],"N")

    def test_partner_take_is_not_an_enemy_cut(self):
        lead, = audit(dict(S=["S3","S4"],E=["S5"],N=["D7"],W=["C5"]),["S3","","D7"])
        self.assertEqual(lead["outcome"],"partner_take")
        self.assertTrue(lead["team_secure"])
        self.assertNotIn("plain_repress",lead)

    def test_a_pass_can_conceal_a_bomb_without_an_ordinary_reply(self):
        lead, = audit(dict(S=["SA","H6"], E="C7 H7 D7 S7".split(), N=["RJ"],
                           W="C5 H5 D5 S5".split()), ["SA","","RJ"])
        self.assertEqual(lead["opportunities"], [dict(seat="E",bomb=True,plain=False,used=False)])
        rates = summarize([lead])["all"]
        self.assertEqual(rates["bomb_only_used"]["rate"],0.)
        self.assertIsNone(rates["bomb_and_plain_used"]["rate"])

    def test_counter_strength_and_next_lead_are_distinct(self):
        hands = dict(S="SA C3 S3 H3 D3".split(), E="H4 S4 D4 C4 D6".split(), N=["D5"], W=["CJ"])
        lead, = audit(hands,["SA","H4 S4 D4 C4","","","","D6"])
        self.assertTrue(lead["own_bomb"])
        self.assertFalse(lead["own_can_counter"])
        self.assertFalse(lead["team_secure"])
        self.assertFalse(lead["team_first"])
        self.assertEqual(lead["boundary"]["seat"],"E")

    def test_verified_games_only_and_deduplication(self):
        with TemporaryDirectory() as tmp:
            folder = snapshot(Path(tmp),[game(),game(),dict(game(2),kind="MATCH"),game(3,side="WE")])
            data = run(folder)
            self.assertEqual(data["games"],[1,3])
            self.assertEqual(data["summary"]["lead"]["all"]["n"],26)
            self.assertEqual(data["summary"]["lead"]["all"]["outcomes"]["self_lead"],26)
            self.assertEqual(data["summary"]["over_enemy"]["all"]["n"],0)
            bad = game(4)
            bad["result"]["myPoints"] = 1
            with self.assertRaisesRegex(ValueError,"Invalid final score"):
                run(snapshot(Path(tmp),[bad],suffix="000001"))

    def test_ambiguous_games_are_rejected(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"Ambiguous game number"):
                run(snapshot(Path(tmp),[game(),dict(game(),gameId="dup")]))
            with self.assertRaisesRegex(ValueError,"Conflicting copies"):
                run(snapshot(Path(tmp),[game(),game(side="WE")],suffix="000001"))
