"""Synthetic, fully legal trick sequences for delivery and interception metrics."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from review import compare_delivery as trial
from review.compare_control import Turn
from review.debug1_branches import ReplayState
from rules import PARTNER


PASS = dict(action="pass")


def play(cards):
    return dict(action="play", cards=cards.split()) if cards else PASS


def audit(hands, actions):
    state = ReplayState(hands)
    turns, details = [], []
    for cards in actions:
        seat, owner = state.seat, state.owner
        sizes = {s: len(h) for s, h in state.hands.items()}
        action = play(cards)
        state.advance(action)
        turns.append(Turn(seat, owner, sizes[PARTNER[seat]], played=bool(cards),
                          bomb=bool(cards and trial._move(action).tier > 1), out=not state.hands[seat],
                          can_reply=bool(owner and cards)))
        details.append(dict(action=action, sizes=sizes))
    _, feeds, _ = trial.prior.lead_events(turns, details, state.finished[0])
    return list(trial.offer_events(hands, turns, details, feeds))


class MiddleSeatTests(unittest.TestCase):
    def test_middle_follow_does_not_block_a_higher_partner(self):
        hands = dict(S=["C3", "D4"], E=["C5", "HA"], N=["H6"], W=["S7"])
        row, = audit(hands, ["C3", "C5", "H6"])
        self.assertTrue(row["playable"] and row["still_open"] and row["caught"])
        self.assertFalse(row["blocked"] or row["recover_turn"])
        self.assertNotIn("H6", str(row))

    def test_pass_then_partner_catches_without_intervention(self):
        row, = audit(dict(S=["C3", "D4"], E=["C7"], N=["H6"], W=["S7"]), ["C3", None, "H6"])
        self.assertTrue(row["caught"])
        self.assertFalse(row["blocked"] or row["middle_reply"] or row["still_open"])

    def test_already_unreachable_and_rival_finishing_are_distinct(self):
        reach = dict(S=["C3", "D4"], E=["C5"], N=["H6"], W=["S7"])
        already = dict(reach, N=["H3"])
        finish, = audit(reach, ["C3", "C5"])
        low, = audit(already, ["C3", "C5"])
        self.assertTrue(finish["middle_exit"] and finish["blocked_exit"] and finish["blocked"])
        self.assertFalse(finish["blocked_single"] or finish["recover_turn"])
        self.assertTrue(low["unplayable_reply"])
        self.assertFalse(low["blocked"])
        totals = trial.offer_summary([finish, low])
        self.assertEqual(totals["all"]["middle_reply"], trial.mc.ratio(2, 2))
        self.assertEqual(totals["all"]["blocked"], trial.mc.ratio(1, 2))
        self.assertEqual(totals["playable"]["blocked"], trial.mc.ratio(1, 1))

    def test_equal_rank_block_and_ordinary_sender_recovery(self):
        hands = dict(S=["C3", "D9"], E=["C6", "H9"], N=["H6"], W=["D5"])
        row, = audit(hands, ["C3", "C6", None, None, "D9"])
        self.assertTrue(row["blocked_single"] and row["recover_turn"] and row["ordinary_control"])
        self.assertTrue(row["reclaimed"] and row["plain_reclaimed"])
        self.assertEqual(row["recovery_steps"], [5])
        self.assertFalse(row["partner_exit"] or row["caught"])

    def test_bomb_block_can_be_countered(self):
        hands = dict(S=["C3", "C9", "D9", "H9", "S9"], E=["C6", "D6", "H6", "S6", "H9"],
                     N=["RJ"], W=["D5"])
        row, = audit(hands, ["C3", "C6 D6 H6 S6", None, None, "C9 D9 H9 S9"])
        self.assertTrue(row["middle_bomb"] and row["blocked_bomb"] and row["bomb"] and row["recovered"])
        self.assertTrue(row["reclaimed"] and not row["plain_reclaimed"])
        self.assertFalse(row["ordinary_control"])

    def test_recovery_must_survive_a_further_reply(self):
        hands = dict(S=["C3", "D9", "D4"], E=["C7", "HA"], N=["H6"], W=["D5"])
        row, = audit(hands, ["C3", "C7", None, None, "D9", "HA"])
        self.assertTrue(row["blocked"] and row["sender_reply"])
        self.assertFalse(row["recovered"])
        self.assertEqual(trial.offer_summary([row])["blocked"]["control_after_reply"], trial.mc.ratio(0, 1))

    def test_remaining_partner_card_is_reconstructed_after_earlier_play(self):
        hands = dict(S=["C9", "D3", "C3", "C3", "HA"], E=["C6", "D4"], N=["C5", "C5"], W=["D5"])
        # N has two physical copies. Play one, S regains a free lead and offers C3.
        row, = audit(hands, ["HA", None, None, None, "C3", None, "C5", None,
                             "C9", None, None, None, "C3", "C6", None, None, None, "D4"])
        self.assertTrue(row["blocked_single"])


class DeliveryIsolationTests(unittest.TestCase):
    def test_previous_switches_on_both_sides(self):
        model = SimpleNamespace(net=object(), optimize_control=True, optimize_chain=True,
                                optimize_pressure=True, optimize_team=False, optimize_mc=False,
                                optimize_support=False, optimize_continuation=False, optimize_delivery=True,
                                rollout_opponent=SimpleNamespace(key=None, calibrate_bombs=False))
        with patch.object(trial.mc.control, "template", SimpleNamespace(model=model), create=True):
            for side in ("SN", "EW", ""):
                for s, a in trial.players(side).items():
                    m = a.model
                    self.assertTrue(m.optimize_team and m.optimize_mc and m.optimize_support)
                    self.assertTrue(m.optimize_continuation and m.rollout_opponent.calibrate_bombs)
                    self.assertEqual(m.optimize_delivery, s in side)

    def test_supersession_and_rejection(self):
        log = dict(mode="offer", changed=True, applied=True, original=play("C9"), selected=play("C3"))
        detail = dict(action=play("C3"), override={"reason": "delivery"})
        self.assertTrue(trial.delivery_record(log, detail, True, 8, "W")["applied"])
        self.assertFalse(trial.prior.continuation_record(log, detail, True, 8, "W")["applied"])
        for stale in (dict(detail, action=play("C9")), dict(detail, fallback_reason="invalid"),
                      dict(detail, override={"reason": "proven_team_first"})):
            self.assertFalse(trial.delivery_record(log, stale, True, 8, "W")["applied"])
        with self.assertRaises(ValueError):
            trial.delivery_record(log, detail, False, 8, "W")
        with self.assertRaises(ValueError):
            trial.delivery_record(None, detail, True, 8, "W")

    def test_recovery_divergence_links_to_offer_in_both_games(self):
        class Seat:
            def __init__(self, enabled):
                self.enabled = enabled

            def act(self, req, trace):
                if req["seq"] == 1:
                    return play("C3")
                if req["seq"] == 2:
                    return play("S9")
                if req["seq"] == 5 and self.enabled:
                    trace.update(override={"reason": "delivery"},
                                 delivery=dict(mode="recover", reason="supported", changed=True, applied=True,
                                               original=PASS, selected=play("SJ")))
                    return play("SJ")
                if req["seq"] in (6, 9, 10) and all(x["action"] == "pass" for x in req["current_trick"]):
                    return dict(action="play", cards=req["hand"])
                return PASS

        hands = dict(S=["C3", "SJ"], E=["S9", "SK"], N=["D5"], W=["HA"])
        with patch.object(trial.mc, "deal", return_value=hands), \
                patch.object(trial, "players", side_effect=lambda side: {s: Seat(s in side) for s in "SENW"}):
            row, times = trial.pair((71, False))
            mirror, _ = trial.pair((71, True))
        self.assertIsNone(mirror["divergence"])
        d = row["divergence"]
        self.assertEqual((d["source"], d["step"], d["flip"]), ("recover", 5, "gained"))
        for v in trial.mc.VERSIONS:
            self.assertEqual(d[v+"_result"]["offer"]["step"], 1)
        report = trial.summarize([row], times)
        self.assertEqual(report["delivery"]["candidate"]["applied"], 1)
        self.assertEqual(report["delivery"]["baseline"]["attempts"], 0)
        self.assertEqual(report["attribution"]["recover"]["candidate_recovered"], 1)
        self.assertEqual(report["attribution"]["recover"]["baseline_recovered"], 0)


if __name__ == "__main__":
    unittest.main()
