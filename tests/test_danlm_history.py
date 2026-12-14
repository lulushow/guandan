import unittest

from danlm_history import Event, ObservedHistory
from rules import SEATS


def single(card):
    return {"action": "play", "cards": [card]}


PASS = {"action": "pass"}


def request(seat, seq, hand, plays=None, finished=(), game=1):
    plays = plays or {}
    i = SEATS.index(seat)
    order = SEATS[i + 1:] + SEATS[:i]
    return {
        "round": 1, "stage": "R1", "game_no": game, "seq": seq,
        "hand": hand.split(), "seat": seat,
        "finished": [{"seat": s, "rank": i + 1} for i, s in enumerate(finished)],
        "current_trick": [dict(plays.get(s, PASS), seat=s) for s in order],
    }


class HistoryTests(unittest.TestCase):
    def test_first_request_and_placeholders(self):
        events = ObservedHistory().update(request("N", 3, "DA D9", {"S": single("S3")}))
        self.assertEqual(events, [Event("S", single("S3"), False), Event("E", PASS, False)])

    def test_confirm_actual_lead_and_ignore_duplicate(self):
        history = ObservedHistory()
        first = request("S", 1, "S3 S7 D8")
        self.assertEqual(history.update(first), [])
        history.remember(single("D8"))
        self.assertEqual(history.update(first), [])
        second = request("S", 5, "S7 D8")
        expected = [Event("S", single("S3"), False)] + [Event(s, PASS, False) for s in "ENW"]
        self.assertEqual(history.update(second), expected)
        self.assertEqual(history.update(second), expected)
        self.assertEqual(history.update(request("S", 1, "SA", game=2)), [])

    def test_wildcard_declaration_survives_confirmation(self):
        history = ObservedHistory()
        history.update(request("S", 1, "S8 S9 S10 H2 H2 D4"))
        response = {"action": "play", "cards": ["S8", "S9", "S10", "H2", "H2"],
                    "wildcard": {"H2": "SJ,SQ"}}
        history.remember(response)
        events = history.update(request("S", 5, "D4"))
        self.assertEqual(events[0], Event("S", response, False))

    def test_handoff_can_repeat_other_seats_between_our_turns(self):
        history = ObservedHistory()
        # S has just gone out. E, N and W pass, then N takes S's lead.
        history.update(request("E", 60, "C4 CQ", {"S": single("RJ")}, finished="S"))
        history.remember(PASS)
        events = history.update(request("E", 65, "C4 CQ", {"N": single("D3"),
                                                            "W": single("D5")}, finished="S"))
        self.assertEqual(events, [
            Event("S", single("RJ"), True), Event("E", PASS, False), Event("N", PASS, False),
            Event("W", PASS, False), Event("N", single("D3"), False), Event("W", single("D5"), False),
        ])

    def test_skip_finished_player_and_mark_new_finish(self):
        history = ObservedHistory()
        history.update(request("S", 22, "C5 C9", finished="E"))
        history.remember(single("C5"))
        events = history.update(request("S", 25, "C9", {"N": single("D7")}, finished="EN"))
        self.assertEqual(events, [Event("S", single("C5"), False), Event("N", single("D7"), True),
                                  Event("W", PASS, False)])

    def test_missing_turns_do_not_invent_passes_or_repeat_old_play(self):
        history = ObservedHistory()
        history.update(request("S", 21, "C5 C9 CQ", {"W": single("H6")}))
        history.remember(PASS)
        events = history.update(request("S", 34, "CQ", {"E": single("D5"), "W": single("H6")}))
        self.assertEqual(events, [Event("W", single("H6"), False), Event("E", single("D5"), False)])
        self.assertFalse(history.complete)
        history.update(request("S", 1, "CA", game=2))
        self.assertTrue(history.complete)
