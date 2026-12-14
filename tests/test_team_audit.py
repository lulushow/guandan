"""Audit the denominator at the actual reply opportunity, not an omniscient one."""
import unittest

from review.debug1_branches import ReplayState
from review.team_audit import EXPORT, events, run, summarize
from rules import SEATS, classify


def fixture(hands, prefix):
    initial = {s: h.split() for s, h in zip(SEATS, hands)}
    state = ReplayState(initial)
    steps = []
    while not state.over:
        if len(steps) < len(prefix):
            text = prefix[len(steps)]
        else:
            text = state.hands[state.seat][-1] if state.target is None else ""
        m = classify(text.split()) if text else None
        action = m.response() if m else {"action": "pass"}
        steps.append(dict(action, seat=state.seat, seq=state.seq, cardType=m.kind if m else None))
        state.advance(action)
    return events(dict(initialHands=initial, steps=steps, gameNo=1, firstSeat="S", mySeats=["S", "N"]))


class TeamAuditTests(unittest.TestCase):
    def test_repress_and_team_repeat_include_partner(self):
        data = fixture(("C3 D5", "C4 D6", "C7 C8", "D4 D3"),
                       ["C3", "C4", "C7", "", "", "", "C8"])
        root = data["ordinary"][0]
        self.assertEqual([t["seat"] for t in root["chances"]], ["N"])
        self.assertEqual((root["repress"], root["reply_by"], root["secure"]), (True, "N", True))
        self.assertEqual(summarize(data)["leads"], dict(total=1, secure=1, repeat=1, same=0, twice=1))
        self.assertEqual(summarize(data)["after_retake"], dict(total=1, immediate_finish=1, repeat=0, secure=1))
        self.assertEqual(data["retakes"][0]["reply_step"], 3)

    def test_retake_does_not_include_partner_overtake(self):
        data = fixture(("C3 D5", "C4 D6", "C7 C8", "D4 D3"),
                       ["C3", "", "C7", "", "", "", "C8"])
        self.assertEqual(data["retakes"], [])

    def test_censor_after_earlier_interruption_or_immediate_exit(self):
        data = fixture(("C3 RJ", "C4 C5", "C6 C7", "C8"), ["C3", "C4", "", "C8"])
        root = data["ordinary"][0]
        # South's joker cannot be credited after West has already gone out.
        self.assertEqual([t["seat"] for t in root["chances"]], ["N"])
        self.assertFalse(root["secure"] or root["repress"])
        data = fixture(("C3 RJ", "C4", "C6 C7", "C8"), ["C3", "C4", "C6"])
        self.assertEqual(data["ordinary"][0]["chances"], [])

    def test_last_blocker_and_bomb_split(self):
        data = fixture(("C3 S3 H3 D4", "D5", "C9 D9 H9 S9 CA HK", "C8 S8 H8 C4"),
                       ["C3 S3 H3", "", "", "C8 S8 H8", "", "", ""])
        t, = data["ordinary"][0]["chances"]
        self.assertTrue(t["can_plain"] and t["can_bomb"])
        self.assertFalse(t["safe_plain"])
        self.assertEqual(summarize(data)["last_to_block"],
                         dict(opportunities=1, answered=0, secure=0, passed_lost=1))

    def test_partner_yield_and_wind_differ_from_winning_replies(self):
        data = fixture(("C8 C5", "C4", "CA C3", "RJ"), ["C8", "", "", "RJ"])
        voluntary, = data["yields"]
        self.assertTrue(voluntary["passed"])
        self.assertFalse(voluntary["mate_leads"] or voluntary["secure"])
        self.assertTrue(data["wind"][0]["received"])
        data = fixture(("C3 C8", "C4", "C5", "D3"), ["C3", "C4", "C5", "", "C8"])
        self.assertTrue(data["wind_decisions"][0]["replied"])
        self.assertFalse(data["wind"][0]["received"])
        self.assertEqual(summarize(data)["wind"]["denied"], 1)

    @unittest.skipUnless((EXPORT / "matches.json").is_file(), "Ten-game local export unavailable")
    def test_verified_export_and_distinct_opportunities(self):
        result = run()
        self.assertEqual(result["games"], list(range(1, 11)))
        plain = result["summary"]["ordinary"]
        self.assertEqual((plain["total"], plain["direct"]["plain"], plain["can_repress"],
                          plain["repressed"], plain["secure_after_repress"]), (125, 82, 50, 41, 22))
        missed = [(r["game"], r["step"]) for r in result["events"]["blocks"]
                  if r["owner_left"] <= 3 and not r["replied"]]
        self.assertEqual(missed, [(2, 59), (3, 59)])
